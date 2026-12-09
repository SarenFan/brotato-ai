"""Stat- & Enemy-Aware Neural Card Value Network (`CardValueNet`).

Instead of hardcoding rules like "buy Armor at Wave 7", this PyTorch MLP takes purely
OBJECTIVE features:
  1. Player's full 16 live stats (Max HP, Armor, Dodge, Life Steal, HP Regen, Attack Speed,
     Melee/Ranged/Elemental/% Damage, Speed, Crit, Harvesting+Luck, Wave, Gold, Weapons)
  2. Learned upcoming-wave enemy forecast from `EnemyCodex` (6 floats: enemy HP, damage/hit,
     speed, peak horde count, projectiles, empirical elite/death danger)
  3. Objective signed stat deltas parsed from the card / upgrade / crate (14 floats)

Total input: 36 floats -> 64 -> 64 -> 1 predicted discounted future-wave return `G_w`.

Trained via persistent Experience Replay (`stages/03_train/output/card_replay.npz`) on EVERY
shop buy, level-up upgrade, and crate item taken. Because the target is purely the real
discounted future-wave return `G_w`, the network discovers ON ITS OWN which stats are lacking
against upcoming enemies (e.g., low Armor vs high-damage Wave 11 enemies -> huge value for +Armor).
"""
from __future__ import annotations

from pathlib import Path
import random
import re
from typing import Any
import numpy as np
import torch
import torch.nn as nn

from build_bandit import card_archetype, extract_card_sets, infer_archetype, weapon_base_name, _norm_set
from enemy_codex import ENEMY_FORECAST_DIM, EnemyCodex

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "stages" / "03_train" / "output"
CARD_NET_CKPT = OUT_DIR / "card_value_net.pt"
CARD_REPLAY_PATH = OUT_DIR / "card_replay.npz"

PLAYER_STAT_DIM = 16
CARD_DELTA_DIM = 14
CARD_FEAT_DIM = PLAYER_STAT_DIM + ENEMY_FORECAST_DIM + CARD_DELTA_DIM  # 36


def _clip(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _sum_signed_stat(txt: str, pattern: str) -> float:
    total = 0.0
    for m in re.finditer(pattern, txt):
        try:
            total += float(m.group(1))
        except Exception:
            pass
    return total


def encode_player_stats(wave: int, run_stats: dict[str, Any] | None) -> list[float]:
    """Encode the player's full 16 live stats objectively into normalized floats."""
    rs = run_stats or {}
    weapons = rs.get("weapons", []) or []
    return [
        _clip(float(wave) / 20.0, 0.0, 1.0),
        _clip(float(rs.get("gold", 0)) / 200.0, 0.0, 1.0),
        _clip(float(len(weapons)) / 6.0, 0.0, 1.0),
        _clip(float(rs.get("max_hp", 15)) / 80.0, 0.0, 1.5),
        _clip(float(rs.get("armor", 0)) / 20.0, -0.5, 1.5),
        _clip(float(rs.get("dodge", 0)) / 60.0, -0.5, 1.0),
        _clip(float(rs.get("life_steal", 0)) / 25.0, -1.0, 1.0),
        _clip(float(rs.get("hp_regen", 0)) / 25.0, -1.0, 1.0),
        _clip(float(rs.get("attack_speed", 0)) / 60.0, -1.0, 1.5),
        _clip(float(rs.get("melee_damage", 0)) / 30.0, -1.0, 1.5),
        _clip(float(rs.get("ranged_damage", 0)) / 30.0, -1.0, 1.5),
        _clip(float(rs.get("elemental_damage", 0)) / 30.0, -1.0, 1.5),
        _clip(float(rs.get("percent_damage", 0)) / 60.0, -1.0, 1.5),
        _clip(float(rs.get("speed", 0)) / 30.0, -1.0, 1.0),
        _clip(float(rs.get("crit_chance", 0)) / 40.0, -1.0, 1.5),
        _clip((float(rs.get("harvesting", 0)) + float(rs.get("luck", 0))) / 60.0, -1.0, 1.5),
    ]


def encode_card_deltas(
    card: dict[str, Any],
    run_stats: dict[str, Any] | None = None,
    fallback_weapon: str = "",
) -> list[float]:
    """Parse purely objective signed stat deltas & weapon/set structure from any card/upgrade/crate."""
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

    return [
        1.0 if is_weapon else 0.0,
        _clip(tier / 4.0, 0.0, 1.0),
        matches_wep,
        matches_set,
        _clip(d_max_hp / 10.0, -1.5, 1.5),
        _clip(d_armor / 5.0, -1.5, 1.5),
        _clip(d_dodge / 15.0, -1.5, 1.5),
        _clip((d_ls + d_regen) / 6.0, -1.5, 1.5),
        _clip(d_aspd / 20.0, -1.5, 1.5),
        _clip(d_primary / 6.0, -1.5, 1.5),
        _clip(d_pct_dmg / 20.0, -1.5, 1.5),
        _clip(d_speed / 15.0, -1.5, 1.5),
        _clip((d_crit + d_range / 30.0) / 15.0, -1.5, 1.5),
        _clip((d_harv + d_luck) / 15.0, -1.5, 1.5),
    ]


STATE_FEAT_DIM = PLAYER_STAT_DIM + ENEMY_FORECAST_DIM  # 22


class CardValueNet(nn.Module):
    """Dueling MLP: Q(s, c) = V(s) + (A(s, c) - A(s, 0)).

    Separates wave/build survival baseline V(player_stats, enemy_forecast) from the marginal
    card-delta advantage A(player_stats, enemy_forecast, card_deltas) so the network cleanly
    learns which stats are lacking without wave-number confounding.
    """

    def __init__(self, state_dim: int = STATE_FEAT_DIM, card_dim: int = CARD_DELTA_DIM) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.card_dim = card_dim
        self.value_head = nn.Sequential(
            nn.Linear(state_dim, 48),
            nn.LayerNorm(48),
            nn.ReLU(),
            nn.Linear(48, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.adv_head = nn.Sequential(
            nn.Linear(state_dim + card_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x[..., : self.state_dim]
        c = x[..., self.state_dim :]
        zeros_c = torch.zeros_like(c)
        v = self.value_head(s).squeeze(-1)
        a = self.adv_head(torch.cat([s, c], dim=-1)).squeeze(-1)
        a0 = self.adv_head(torch.cat([s, zeros_c], dim=-1)).squeeze(-1)
        return v + (a - a0)

    def advantage(self, x: torch.Tensor) -> torch.Tensor:
        s = x[..., : self.state_dim]
        c = x[..., self.state_dim :]
        zeros_c = torch.zeros_like(c)
        a = self.adv_head(torch.cat([s, c], dim=-1)).squeeze(-1)
        a0 = self.adv_head(torch.cat([s, zeros_c], dim=-1)).squeeze(-1)
        return a - a0


class CardLearner:
    """Experience-replay learner that scores cards from live stats + learned enemy forecasts."""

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

        self.model = CardValueNet(STATE_FEAT_DIM, CARD_DELTA_DIM).to(self.device)
        # 3x higher LR on value_head so V(s) fully absorbs wave-death baselines (prevents Simpson's Paradox on Tier 3/4!)
        self.optimizer = torch.optim.Adam(
            [
                {"params": self.model.value_head.parameters(), "lr": 3e-3, "weight_decay": 1e-4},
                {"params": self.model.adv_head.parameters(), "lr": 8e-4, "weight_decay": 5e-4},
            ]
        )
        self.updates = 0

        self.rep_x = np.zeros((0, CARD_FEAT_DIM), dtype=np.float32)
        self.rep_y = np.zeros((0,), dtype=np.float32)
        self.episode_picks: list[tuple[int, np.ndarray]] = []
        self._load()

    def _load(self) -> None:
        if self.ckpt.exists():
            try:
                data = torch.load(self.ckpt, map_location=self.device, weights_only=True)
                if data.get("in_dim") == CARD_FEAT_DIM:
                    self.model.load_state_dict(data["model_state_dict"])
                    self.updates = int(data.get("updates", 0))
            except Exception:
                pass
        if self.replay_path.exists():
            try:
                z = np.load(self.replay_path)
                if z["x"].ndim == 2 and z["x"].shape[1] == CARD_FEAT_DIM:
                    self.rep_x = z["x"].astype(np.float32)
                    self.rep_y = z["y"].astype(np.float32)
            except Exception:
                pass

    def save(self) -> None:
        self.ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "in_dim": CARD_FEAT_DIM,
                "updates": self.updates,
            },
            self.ckpt,
        )
        if len(self.rep_y) > 0:
            np.savez_compressed(self.replay_path, x=self.rep_x, y=self.rep_y)

    def featurize(
        self,
        card: dict[str, Any],
        wave: int,
        run_stats: dict[str, Any] | None,
        enemy_codex: EnemyCodex | None,
        fallback_weapon: str = "",
    ) -> np.ndarray:
        p_vec = encode_player_stats(wave, run_stats)
        e_vec = enemy_codex.forecast_vector(wave + 1) if enemy_codex is not None else [0.1, 0.12, 0.4, 0.25, 0.0, 0.0]
        c_vec = encode_card_deltas(card, run_stats, fallback_weapon=fallback_weapon)
        return np.asarray(p_vec + e_vec + c_vec, dtype=np.float32)

    @property
    def blend_alpha(self) -> float:
        """Smoothly hand over control from prior -> learned CardValueNet (0.0 -> 0.85 over 35 runs)."""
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
        self.model.eval()
        with torch.no_grad():
            t = torch.as_tensor(feat, dtype=torch.float32, device=self.device).unsqueeze(0)
            val = float(self.model(t).item())
        return max(-3.0, min(16.0, val))

    def predict_advantage(
        self,
        card: dict[str, Any],
        wave: int,
        run_stats: dict[str, Any] | None,
        enemy_codex: EnemyCodex | None,
        fallback_weapon: str = "",
    ) -> float:
        """Wave-deconfounded marginal survival lift A(s, c) - A(s, 0)."""
        feat = self.featurize(card, wave, run_stats, enemy_codex, fallback_weapon=fallback_weapon)
        self.model.eval()
        with torch.no_grad():
            t = torch.as_tensor(feat, dtype=torch.float32, device=self.device).unsqueeze(0)
            return float(self.model.advantage(t).item())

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
        """Residual Dueling RL score: prior_score + alpha * wave-deconfounded advantage A(s, c).

        Using A(s, c) instead of V(s) + A(s, c) prevents Wave 8-10 death rates from collapsing
        all late-game and Tier 3/4 card scores down to ~1.0!
        """
        alpha = self.blend_alpha
        if alpha > 0.0:
            adv = self.predict_advantage(card, wave, run_stats, enemy_codex, fallback_weapon=fallback_weapon)
            delta = max(-4.0, min(4.0, 2.0 * adv))
            score = prior_score + alpha * delta
        else:
            score = prior_score

        if explore:
            # Smooth exploration jitter so the AI tests Armor/Dodge/HP/Damage/Tier-3-4 cards in varied contexts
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
        """Record a chosen shop card, level-up upgrade, or crate item for end-of-run credit assignment."""
        feat = self.featurize(card, wave, run_stats, enemy_codex, fallback_weapon=fallback_weapon)
        self.episode_picks.append((max(1, int(wave)), feat))

    def record_run(
        self,
        final_wave: int,
        wave_returns: dict[int, float] | None = None,
    ) -> float:
        """Credit every build pick with real discounted future-wave return `G_w` and train via replay."""
        if not self.episode_picks:
            return 0.0

        wret = wave_returns or {}
        new_x = np.stack([feat for _, feat in self.episode_picks]).astype(np.float32)
        new_y = np.asarray(
            [float(wret.get(w, float(final_wave))) for w, _ in self.episode_picks],
            dtype=np.float32,
        )
        self.episode_picks.clear()

        if len(self.rep_y) == 0:
            self.rep_x, self.rep_y = new_x, new_y
        else:
            self.rep_x = np.concatenate([self.rep_x, new_x], axis=0)[-self.replay_cap :]
            self.rep_y = np.concatenate([self.rep_y, new_y], axis=0)[-self.replay_cap :]

        n = len(self.rep_y)
        batch_size = min(64, n)
        self.model.train()
        loss_val = 0.0
        for _ in range(12):
            idx = np.random.choice(n, size=batch_size, replace=False)
            tx = torch.as_tensor(self.rep_x[idx], dtype=torch.float32, device=self.device)
            ty = torch.as_tensor(self.rep_y[idx], dtype=torch.float32, device=self.device)
            preds = self.model(tx)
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
        """Counterfactually probe CardValueNet to show which stats the AI currently thinks it lacks!"""
        if self.updates < 3:
            return "warming up (collecting build outcomes...)"
        arch = infer_archetype([str(w) for w in (run_stats or {}).get("weapons", [])], fallback_weapon)
        dmg_label = "Ranged Dmg" if arch == "ranged" else ("Elem Dmg" if arch == "elemental" else "Melee Dmg")
        dmg_txt = "+3 Ranged Damage" if arch == "ranged" else ("+3 Elemental Damage" if arch == "elemental" else "+3 Melee Damage")

        probes = [
            ("Armor", "+3 Armor"),
            ("Max HP", "+6 Max HP"),
            ("Dodge", "+8 % Dodge"),
            ("Healing", "+3 % Life Steal +3 HP Regeneration"),
            ("AtkSpd", "+10 % Attack Speed"),
            (dmg_label, dmg_txt),
            ("%Dmg", "+10 % Damage"),
            ("Speed", "+6 % Speed"),
            ("Crit", "+6 % Crit Chance"),
        ]
        scored: list[tuple[float, str]] = []
        self.model.eval()
        with torch.no_grad():
            for label, txt in probes:
                feat = self.featurize({"id": "probe", "text": txt}, wave, run_stats, enemy_codex, fallback_weapon=fallback_weapon)
                t = torch.as_tensor(feat, dtype=torch.float32, device=self.device).unsqueeze(0)
                dq = float(self.model.advantage(t).item())
                scored.append((dq, label))
        scored.sort(key=lambda t: t[0], reverse=True)
        return ", ".join(f"{lbl}({dq:+.2f})" for dq, lbl in scored[:top_k])
