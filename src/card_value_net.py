"""Combo-, Character-, Stat- & Enemy-Aware Dueling Card Value Network (`CardValueNet` v2).

Learns weapon/item/character combinations purely from wave-centered survival outcomes:
  1. Learned 8-dim Character Embedding (`nn.Embedding`) -> discovers character passives & synergies
     (e.g., Cryptid + Tree + Regen, Doctor + Medical, Golem + pure Armor/HP/Dodge, Builder + Engineering)
  2. Full 18 live player stats (including explicit `engineering` and `range`)
  3. 18-dim Equipped Loadout Composition (16 weapon-set counts + avg weapon tier + weapon diversity ratio)
     -> understands mixed-weapon builds (e.g., 4 Precise + 2 Medical vs 6 Primitive)
  4. 6-dim Learned Enemy Forecast for `wave + 1` from `EnemyCodex`
  5. 20-dim Signed Card/Weapon Deltas with SEPARATED `d_lifesteal` vs `d_hp_regen`, explicit `d_engineering`,
     and mechanical passive synergy flags (defense/offense/economy)

Architecture: Zero-Centered Dueling Residual MLP
    Q(s, char, c) = V(s, char) + (A(s, char, c) - A(s, char, 0))
Trained with Wave-Baseline Centering `5.0 + (G_w - b(w))` to eliminate Simpson's Paradox!
"""
from __future__ import annotations

from pathlib import Path
import random
import re
from typing import Any
import numpy as np
import torch
import torch.nn as nn

from build_bandit import (
    KNOWN_WEAPON_SETS,
    _norm_set,
    card_archetype,
    extract_card_sets,
    infer_archetype,
    weapon_base_name,
)
from enemy_codex import ENEMY_FORECAST_DIM, EnemyCodex

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "stages" / "03_train" / "output"
CARD_NET_CKPT = OUT_DIR / "card_value_net.pt"
CARD_REPLAY_PATH = OUT_DIR / "card_replay.npz"

PLAYER_STAT_DIM = 18
LOADOUT_DIM = len(KNOWN_WEAPON_SETS) + 2  # 16 set counts + avg_tier + unique_ratio = 18
SYNERGY_DIM = 6  # total_items, trees, turrets, burn, explosive, pierce_bounce
STATE_FEAT_DIM = PLAYER_STAT_DIM + LOADOUT_DIM + SYNERGY_DIM + ENEMY_FORECAST_DIM  # 18 + 18 + 6 + 6 = 48
CARD_DELTA_DIM = 20
CARD_FEAT_DIM = STATE_FEAT_DIM + CARD_DELTA_DIM  # 68
MAX_CHAR_VOCAB = 64
CHAR_EMB_DIM = 8


def _clip(v: float, lo: float = -1.5, hi: float = 1.5) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _sum_signed_stat(txt: str, pattern: str) -> float:
    total = 0.0
    for m in re.finditer(pattern, txt):
        try:
            total += float(m.group(1))
        except Exception:
            pass
    return total


def _infer_wep_tier(wid: str) -> float:
    s = wid.lower().strip()
    if s.endswith("_4") or s.endswith("_iv"):
        return 4.0
    if s.endswith("_3") or s.endswith("_iii"):
        return 3.0
    if s.endswith("_2") or s.endswith("_ii"):
        return 2.0
    return 1.0


def encode_player_stats(wave: int, run_stats: dict[str, Any] | None) -> list[float]:
    """Encode all 18 live player stats objectively into normalized floats."""
    rs = run_stats or {}
    weapons = rs.get("weapons", []) or []
    return [
        _clip(float(wave) / 20.0, 0.0, 1.0),
        _clip(float(rs.get("gold", 0)) / 200.0, 0.0, 1.5),
        _clip(float(len(weapons)) / 6.0, 0.0, 1.0),
        _clip(float(rs.get("max_hp", 15)) / 100.0, 0.0, 1.5),
        _clip(float(rs.get("armor", 0)) / 25.0, -0.5, 1.5),
        _clip(float(rs.get("dodge", 0)) / 60.0, -0.5, 1.0),
        _clip(float(rs.get("life_steal", 0)) / 25.0, -1.5, 1.5),
        _clip(float(rs.get("hp_regen", 0)) / 25.0, -1.0, 1.5),
        _clip(float(rs.get("attack_speed", 0)) / 80.0, -1.0, 1.5),
        _clip(float(rs.get("melee_damage", 0)) / 35.0, -1.0, 1.5),
        _clip(float(rs.get("ranged_damage", 0)) / 35.0, -1.0, 1.5),
        _clip(float(rs.get("elemental_damage", 0)) / 35.0, -1.0, 1.5),
        _clip(float(rs.get("engineering", 0)) / 35.0, -1.0, 1.5),
        _clip(float(rs.get("percent_damage", 0)) / 80.0, -1.0, 1.5),
        _clip(float(rs.get("speed", 0)) / 35.0, -1.0, 1.0),
        _clip(float(rs.get("crit_chance", 0)) / 50.0, -1.0, 1.5),
        _clip((float(rs.get("harvesting", 0)) + float(rs.get("luck", 0))) / 80.0, -1.0, 1.5),
        _clip(float(rs.get("range", 0)) / 150.0, -1.0, 1.5),
    ]


def encode_loadout_composition(run_stats: dict[str, Any] | None) -> list[float]:
    """Encode equipped weapon-set mix (16 tags), average weapon tier, and weapon diversity."""
    rs = run_stats or {}
    raw_sets = [_norm_set(str(s)) for s in (rs.get("weapon_sets", []) or [])]
    set_vec = [_clip(float(raw_sets.count(tag)) / 6.0, 0.0, 1.0) for tag in KNOWN_WEAPON_SETS]

    weapons = [str(w) for w in (rs.get("weapons", []) or [])]
    if weapons:
        avg_tier = float(np.mean([_infer_wep_tier(w) for w in weapons])) / 4.0
        uniq_ratio = float(len({weapon_base_name(w) for w in weapons})) / float(len(weapons))
    else:
        avg_tier = 0.25
        uniq_ratio = 0.0
    return set_vec + [avg_tier, uniq_ratio]


def encode_owned_synergies(run_stats: dict[str, Any] | None) -> list[float]:
    """Encode 6 factual owned-item synergy counts exported from RunData (zero hardcoded combo rules)."""
    syn = (run_stats or {}).get("owned_synergies") or {}
    return [
        _clip(float(syn.get("total_items", 0)) / 25.0, 0.0, 1.5),
        _clip(float(syn.get("trees", 0)) / 6.0, 0.0, 1.5),
        _clip(float(syn.get("turrets", 0)) / 6.0, 0.0, 1.5),
        _clip(float(syn.get("burn", 0)) / 5.0, 0.0, 1.5),
        _clip(float(syn.get("explosive", 0)) / 5.0, 0.0, 1.5),
        _clip(float(syn.get("pierce_bounce", 0)) / 4.0, 0.0, 1.5),
    ]


def encode_card_deltas(
    card: dict[str, Any],
    run_stats: dict[str, Any] | None = None,
    fallback_weapon: str = "",
) -> list[float]:
    """Parse 20 objective signed stat deltas, weapon/set fit, and mechanical passive flags."""
    rs = run_stats or {}
    txt = str(card.get("text", "")).lower()
    cid = str(card.get("id", "")).lower()
    is_weapon = bool(card.get("is_weapon", False)) or cid.startswith("weapon_")
    tier = float(card.get("tier", 1))

    equipped = [str(w) for w in (rs.get("weapons", []) or [])]
    equipped_bases = {weapon_base_name(w) for w in equipped}
    arch = infer_archetype(equipped, fallback_weapon, character=str(rs.get("character", "")))

    matches_wep = 0.0
    matches_set = 0.0
    if is_weapon:
        c_base = weapon_base_name(cid)
        if c_base in equipped_bases:
            matches_wep = 1.0
        elif card_archetype(card) == arch:
            matches_wep = 0.5

        eq_sets = [_norm_set(str(s)) for s in (rs.get("weapon_sets", []) or [])]
        if eq_sets:
            for tag in extract_card_sets(card):
                cnt = eq_sets.count(tag)
                if cnt >= 1:
                    matches_set = max(matches_set, 1.0 if (cnt + 1) in (2, 4, 6) else 0.6)

    # Signed Brotato stat deltas (Brotato places a space before `%`, e.g. `+5 % Attack Speed`)
    d_max_hp = _sum_signed_stat(txt, r"([+-]\d+)\s*%?\s*max hp\b")
    d_armor = _sum_signed_stat(txt, r"([+-]\d+)\s*%?\s*armor\b")
    d_dodge = _sum_signed_stat(txt, r"([+-]\d+)\s*%?\s*dodge\b")
    d_ls = _sum_signed_stat(txt, r"([+-]\d+)\s*%?\s*life steal\b")
    d_regen = _sum_signed_stat(txt, r"([+-]\d+)\s*%?\s*hp regeneration\b")
    d_aspd = _sum_signed_stat(txt, r"([+-]\d+)\s*%?\s*attack speed\b")
    d_melee = _sum_signed_stat(txt, r"([+-]\d+)\s*%?\s*melee damage\b")
    d_ranged = _sum_signed_stat(txt, r"([+-]\d+)\s*%?\s*ranged damage\b")
    d_elem = _sum_signed_stat(txt, r"([+-]\d+)\s*%?\s*elemental damage\b")
    d_eng = _sum_signed_stat(txt, r"([+-]\d+)\s*%?\s*engineering\b")
    d_pct_dmg = _sum_signed_stat(txt, r"([+-]\d+)\s*%\s*damage\b")
    d_speed = _sum_signed_stat(txt, r"([+-]\d+)\s*%?\s*speed\b")
    d_crit = _sum_signed_stat(txt, r"([+-]\d+)\s*%?\s*crit chance\b")
    d_range = _sum_signed_stat(txt, r"([+-]\d+)\s*%?\s*range\b")
    d_harv = _sum_signed_stat(txt, r"([+-]\d+)\s*%?\s*harvesting\b")
    d_luck = _sum_signed_stat(txt, r"([+-]\d+)\s*%?\s*luck\b")

    if arch == "engineering":
        d_primary = d_eng
    elif arch == "ranged":
        d_primary = d_ranged
    elif arch == "elemental":
        d_primary = d_elem
    else:
        d_primary = d_melee

    has_def_passive = 1.0 if re.search(r"nullif|invulnerab|revive|extra life|heal .* when dodging", txt) else 0.0
    has_off_passive = 1.0 if re.search(r"pierc|bounce|ricochet|explod|explosion|burn|ignit|turret|landmine", txt) else 0.0
    has_econ_passive = 1.0 if re.search(r"tree|piggy bank|coupon|pickup range|gentle alien|crate", txt) else 0.0

    return [
        1.0 if is_weapon else 0.0,
        _clip(tier / 4.0, 0.0, 1.0),
        matches_wep,
        matches_set,
        _clip(d_max_hp / 10.0),
        _clip(d_armor / 5.0),
        _clip(d_dodge / 15.0),
        _clip(d_ls / 5.0),
        _clip(d_regen / 5.0),
        _clip(d_aspd / 20.0),
        _clip(d_primary / 6.0),
        _clip(d_pct_dmg / 20.0),
        _clip(d_eng / 6.0),
        _clip(d_speed / 15.0),
        _clip(d_crit / 15.0),
        _clip(d_range / 50.0),
        _clip((d_harv + d_luck) / 15.0),
        has_def_passive,
        has_off_passive,
        has_econ_passive,
    ]


class CardValueNet(nn.Module):
    """Combo-Aware Dueling MLP with Learned Character Embeddings:
        Q(s, char, c) = V(s, emb(char)) + (A(s, emb(char), c) - A(s, emb(char), 0))
    """

    def __init__(
        self,
        state_dim: int = STATE_FEAT_DIM,
        card_dim: int = CARD_DELTA_DIM,
        max_chars: int = MAX_CHAR_VOCAB,
        char_emb_dim: int = CHAR_EMB_DIM,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.card_dim = card_dim
        self.char_emb = nn.Embedding(max_chars, char_emb_dim)
        s_in = state_dim + char_emb_dim
        self.value_head = nn.Sequential(
            nn.Linear(s_in, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.adv_head = nn.Sequential(
            nn.Linear(s_in + card_dim, 96),
            nn.LayerNorm(96),
            nn.ReLU(),
            nn.Linear(96, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def _state_with_char(self, x: torch.Tensor, char_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = x[..., : self.state_dim]
        c = x[..., self.state_dim :]
        emb = self.char_emb(char_idx)
        return torch.cat([s, emb], dim=-1), c

    def forward(self, x: torch.Tensor, char_idx: torch.Tensor) -> torch.Tensor:
        sc_state, c = self._state_with_char(x, char_idx)
        zeros_c = torch.zeros_like(c)
        v = self.value_head(sc_state).squeeze(-1)
        a = self.adv_head(torch.cat([sc_state, c], dim=-1)).squeeze(-1)
        a0 = self.adv_head(torch.cat([sc_state, zeros_c], dim=-1)).squeeze(-1)
        return v + (a - a0)

    def advantage(self, x: torch.Tensor, char_idx: torch.Tensor) -> torch.Tensor:
        sc_state, c = self._state_with_char(x, char_idx)
        zeros_c = torch.zeros_like(c)
        a = self.adv_head(torch.cat([sc_state, c], dim=-1)).squeeze(-1)
        a0 = self.adv_head(torch.cat([sc_state, zeros_c], dim=-1)).squeeze(-1)
        return a - a0


class CardLearner:
    """Experience-replay learner for character/loadout/stat/enemy-aware card & weapon combinations."""

    def __init__(
        self,
        device: torch.device | None = None,
        ckpt: Path = CARD_NET_CKPT,
        replay_path: Path = CARD_REPLAY_PATH,
        replay_cap: int = 6000,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt = ckpt
        self.replay_path = replay_path
        self.replay_cap = replay_cap

        self.model = CardValueNet(STATE_FEAT_DIM, CARD_DELTA_DIM, MAX_CHAR_VOCAB, CHAR_EMB_DIM).to(self.device)
        # 3x higher LR on value_head so V(s, char) absorbs baseline rates while adv_head learns clean combo advantages!
        self.optimizer = torch.optim.Adam(
            [
                {"params": self.model.value_head.parameters(), "lr": 3e-3, "weight_decay": 1e-4},
                {"params": self.model.char_emb.parameters(), "lr": 1.5e-3, "weight_decay": 1e-4},
                {"params": self.model.adv_head.parameters(), "lr": 8e-4, "weight_decay": 5e-4},
            ]
        )
        self.updates = 0
        self.char_vocab: dict[str, int] = {}

        self.rep_x = np.zeros((0, CARD_FEAT_DIM), dtype=np.float32)
        self.rep_c = np.zeros((0,), dtype=np.int64)
        self.rep_y = np.zeros((0,), dtype=np.float32)
        self.episode_picks: list[tuple[int, np.ndarray, int]] = []
        # Per-wave running mean return G_w for Wave-Baseline Centering (eliminates Simpson's Paradox!)
        self.wave_baseline: dict[str, dict[str, float]] = {}
        self._load()

    def _char_to_idx(self, run_stats: dict[str, Any] | None) -> int:
        ch = str((run_stats or {}).get("character", "")).strip().lower()
        if not ch:
            return 0
        idx = self.char_vocab.get(ch)
        if idx is None:
            if len(self.char_vocab) + 1 < MAX_CHAR_VOCAB:
                idx = len(self.char_vocab) + 1
                self.char_vocab[ch] = idx
            else:
                idx = (abs(hash(ch)) % (MAX_CHAR_VOCAB - 1)) + 1
        return idx

    def _load(self) -> None:
        if self.ckpt.exists():
            try:
                data = torch.load(self.ckpt, map_location=self.device, weights_only=True)
                if data.get("in_dim") == CARD_FEAT_DIM and data.get("version") == 3:
                    self.model.load_state_dict(data["model_state_dict"])
                    self.updates = int(data.get("updates", 0))
                    wb = data.get("wave_baseline")
                    if isinstance(wb, dict):
                        self.wave_baseline = wb
                    cv = data.get("char_vocab")
                    if isinstance(cv, dict):
                        self.char_vocab = {str(k): int(v) for k, v in cv.items()}
            except Exception:
                pass
        if self.replay_path.exists():
            try:
                z = np.load(self.replay_path)
                if z["x"].ndim == 2 and z["x"].shape[1] == CARD_FEAT_DIM and "c" in z:
                    self.rep_x = z["x"].astype(np.float32)
                    self.rep_c = z["c"].astype(np.int64)
                    self.rep_y = z["y"].astype(np.float32)
            except Exception:
                pass

    def save(self) -> None:
        self.ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "version": 3,
                "model_state_dict": self.model.state_dict(),
                "in_dim": CARD_FEAT_DIM,
                "updates": self.updates,
                "wave_baseline": self.wave_baseline,
                "char_vocab": self.char_vocab,
            },
            self.ckpt,
        )
        if len(self.rep_y) > 0:
            np.savez_compressed(self.replay_path, x=self.rep_x, c=self.rep_c, y=self.rep_y)

    def _update_wave_baseline(self, wave: int, raw_g: float) -> float:
        """Update running mean return at `wave` and return the prior wave baseline b(w)."""
        k = str(int(wave))
        entry = self.wave_baseline.get(k)
        if entry is None:
            self.wave_baseline[k] = {"n": 1.0, "mean": float(raw_g)}
            return float(raw_g)
        n = float(entry.get("n", 1.0)) + 1.0
        lr = max(0.03, 1.0 / n)
        old_m = float(entry.get("mean", raw_g))
        entry["n"] = n
        entry["mean"] = old_m * (1.0 - lr) + float(raw_g) * lr
        return old_m

    def featurize(
        self,
        card: dict[str, Any],
        wave: int,
        run_stats: dict[str, Any] | None,
        enemy_codex: EnemyCodex | None,
        fallback_weapon: str = "",
    ) -> np.ndarray:
        p_vec = encode_player_stats(wave, run_stats)
        l_vec = encode_loadout_composition(run_stats)
        s_vec = encode_owned_synergies(run_stats)
        e_vec = enemy_codex.forecast_vector(wave + 1) if enemy_codex is not None else [0.1, 0.12, 0.4, 0.25, 0.0, 0.0]
        c_vec = encode_card_deltas(card, run_stats, fallback_weapon=fallback_weapon)
        return np.asarray(p_vec + l_vec + s_vec + e_vec + c_vec, dtype=np.float32)

    @property
    def blend_alpha(self) -> float:
        """Smoothly hand over residual control as CardValueNet trains (0.0 -> 0.85 over 35 runs)."""
        if len(self.rep_y) < 20:
            return 0.0
        return min(0.85, float(self.updates) / 35.0)

    def predict(
        self,
        card: dict[str, Any],
        wave: int,
        run_stats: dict[str, Any] | None,
        enemy_codex: EnemyCodex | None,
        fallback_weapon: str = "",
    ) -> float:
        feat = self.featurize(card, wave, run_stats, enemy_codex, fallback_weapon=fallback_weapon)
        c_idx = self._char_to_idx(run_stats)
        self.model.eval()
        with torch.no_grad():
            tx = torch.as_tensor(feat, dtype=torch.float32, device=self.device).unsqueeze(0)
            tc = torch.as_tensor([c_idx], dtype=torch.int64, device=self.device)
            val = float(self.model(tx, tc).item())
        return max(-3.0, min(16.0, val))

    def predict_advantage(
        self,
        card: dict[str, Any],
        wave: int,
        run_stats: dict[str, Any] | None,
        enemy_codex: EnemyCodex | None,
        fallback_weapon: str = "",
    ) -> float:
        """Wave-deconfounded marginal survival lift A(s, char, c) - A(s, char, 0)."""
        feat = self.featurize(card, wave, run_stats, enemy_codex, fallback_weapon=fallback_weapon)
        c_idx = self._char_to_idx(run_stats)
        self.model.eval()
        with torch.no_grad():
            tx = torch.as_tensor(feat, dtype=torch.float32, device=self.device).unsqueeze(0)
            tc = torch.as_tensor([c_idx], dtype=torch.int64, device=self.device)
            return float(self.model.advantage(tx, tc).item())

    def blend_score(
        self,
        prior_score: float,
        card: dict[str, Any],
        wave: int,
        run_stats: dict[str, Any] | None,
        enemy_codex: EnemyCodex | None,
        fallback_weapon: str = "",
        explore: bool = False,
    ) -> float:
        """Residual Dueling RL score: prior_score + alpha * wave-deconfounded advantage A(s, char, c)."""
        alpha = self.blend_alpha
        if alpha > 0.0:
            adv = self.predict_advantage(card, wave, run_stats, enemy_codex, fallback_weapon=fallback_weapon)
            delta = max(-4.0, min(4.0, 2.0 * adv))
            score = prior_score + alpha * delta
        else:
            score = prior_score

        if explore:
            sigma = max(0.25, 0.85 * (0.985 ** self.updates))
            score += random.gauss(0.0, sigma)
        return max(0.0, score)

    def track_pick(
        self,
        card: dict[str, Any],
        wave: int,
        run_stats: dict[str, Any] | None,
        enemy_codex: EnemyCodex | None,
        fallback_weapon: str = "",
    ) -> None:
        feat = self.featurize(card, wave, run_stats, enemy_codex, fallback_weapon=fallback_weapon)
        c_idx = self._char_to_idx(run_stats)
        self.episode_picks.append((max(1, int(wave)), feat, c_idx))

    def record_run(
        self,
        final_wave: int,
        wave_returns: dict[int, float] | None = None,
    ) -> float:
        """Credit every pick with wave-centered return `5.0 + (G_w - b(w))` to eliminate Simpson's Paradox!"""
        if not self.episode_picks:
            return 0.0

        wret = wave_returns or {}
        seen_waves = sorted({w for w, _, _ in self.episode_picks})
        baselines: dict[int, float] = {}
        for w in seen_waves:
            raw_g = float(wret.get(w, float(final_wave)))
            baselines[w] = self._update_wave_baseline(w, raw_g)

        new_x = np.stack([feat for _, feat, _ in self.episode_picks]).astype(np.float32)
        new_c = np.asarray([c_idx for _, _, c_idx in self.episode_picks], dtype=np.int64)
        new_y = np.asarray(
            [
                max(-2.0, min(14.0, 5.0 + (float(wret.get(w, float(final_wave))) - baselines[w])))
                for w, _, _ in self.episode_picks
            ],
            dtype=np.float32,
        )
        self.episode_picks.clear()

        if len(self.rep_y) == 0:
            self.rep_x, self.rep_c, self.rep_y = new_x, new_c, new_y
        else:
            self.rep_x = np.concatenate([self.rep_x, new_x], axis=0)[-self.replay_cap :]
            self.rep_c = np.concatenate([self.rep_c, new_c], axis=0)[-self.replay_cap :]
            self.rep_y = np.concatenate([self.rep_y, new_y], axis=0)[-self.replay_cap :]

        n = len(self.rep_y)
        batch_size = min(64, n)
        self.model.train()
        loss_val = 0.0
        for _ in range(12):
            idx = np.random.choice(n, size=batch_size, replace=False)
            tx = torch.as_tensor(self.rep_x[idx], dtype=torch.float32, device=self.device)
            tc = torch.as_tensor(self.rep_c[idx], dtype=torch.int64, device=self.device)
            ty = torch.as_tensor(self.rep_y[idx], dtype=torch.float32, device=self.device)
            preds = self.model(tx, tc)
            loss = nn.functional.smooth_l1_loss(preds, ty)
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            loss_val = float(loss.item())

        self.updates += 1
        self.save()
        return loss_val

    def explain_lacking_stats(
        self,
        wave: int,
        run_stats: dict[str, Any] | None,
        enemy_codex: EnemyCodex | None,
        fallback_weapon: str = "",
        top_k: int = 3,
    ) -> str:
        """Counterfactually probe CardValueNet v2 to show which stats/synergies the build currently lacks!"""
        if self.updates < 3:
            return "warming up (collecting combo outcomes...)"
        rs = run_stats or {}
        arch = infer_archetype([str(w) for w in rs.get("weapons", [])], fallback_weapon, character=str(rs.get("character", "")))
        if arch == "engineering":
            dmg_label, dmg_txt = "Eng", "+3 Engineering"
        elif arch == "ranged":
            dmg_label, dmg_txt = "Ranged Dmg", "+3 Ranged Damage"
        elif arch == "elemental":
            dmg_label, dmg_txt = "Elem Dmg", "+3 Elemental Damage"
        else:
            dmg_label, dmg_txt = "Melee Dmg", "+3 Melee Damage"

        probes = [
            ("Armor", "+3 Armor"),
            ("Max HP", "+6 Max HP"),
            ("Dodge", "+8 % Dodge"),
            ("HP Regen", "+3 HP Regeneration"),
            ("Life Steal", "+3 % Life Steal"),
            ("AtkSpd", "+10 % Attack Speed"),
            (dmg_label, dmg_txt),
            ("%Dmg", "+10 % Damage"),
            ("Speed", "+6 % Speed"),
            ("Crit", "+6 % Crit Chance"),
        ]
        c_idx = self._char_to_idx(run_stats)
        tc = torch.as_tensor([c_idx], dtype=torch.int64, device=self.device)
        scored: list[tuple[float, str]] = []
        self.model.eval()
        with torch.no_grad():
            for label, txt in probes:
                feat = self.featurize({"id": "probe", "text": txt}, wave, run_stats, enemy_codex, fallback_weapon=fallback_weapon)
                tx = torch.as_tensor(feat, dtype=torch.float32, device=self.device).unsqueeze(0)
                dq = float(self.model.advantage(tx, tc).item())
                scored.append((dq, label))
        scored.sort(key=lambda t: t[0], reverse=True)
        return ", ".join(f"{lbl}({dq:+.2f})" for dq, lbl in scored[:top_k])
