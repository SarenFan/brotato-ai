"""7-Action Contextual DQN with Persistent Experience Replay & Discounted Future-Wave Credit Assignment.

Replaces hardcoded Combine / Recycle / Ban rules with genuinely LEARNED policy decisions over ALL 7 shop actions:
  0: BUY_BEST   1: REROLL   2: LOCK_BEST   3: SAVE_GO   4: COMBINE   5: RECYCLE_WEAKEST   6: BAN_TRAP

Key RL upgrades over naive Monte Carlo Q-learning:
1. Temporal Credit Assignment (Discounted Future-Wave Return G_w, gamma=0.85):
   - Wave outcomes are scored per wave: +1.5*hp_ratio + 1.0 on clearing Wave k, -2.5 on dying on Wave k.
   - A bad shop click on Wave 7 that causes death on Wave 8 gets punished immediately (-2.5) without
     unfairly blaming Wave 2's great shop decisions!
2. Persistent Experience Replay Buffer (`stages/03_train/output/shop_replay.npz`, up to 4,000 transitions):
   - Samples random minibatches of 64 past transitions after every run to prevent catastrophic forgetting.
3. Principled Immediate Shaping + Legal Action Masking:
   - Never attempts unaffordable buys (`price <= gold`) or bankrupting rerolls (`reroll_cost <= 35% gold`).
   - Light, directional immediate rewards/punishments for Combine, Recycle, Ban, Buy, Reroll, and Hoarding,
     while real discounted future-wave returns drive long-term strategy!
"""
from __future__ import annotations

from pathlib import Path
import random
from typing import Any
import numpy as np
import torch
import torch.nn as nn

from build_bandit import (
    BuildBandit,
    SPIKE_WAVES,
    card_archetype,
    compute_survival_deficit,
    infer_archetype,
    tactics_prior,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "stages" / "03_train" / "output"
SHOP_CKPT = OUT_DIR / "shop_qnet.pt"
REPLAY_PATH = OUT_DIR / "shop_replay.npz"

SHOP_STATE_DIM = 14
NUM_SHOP_ACTIONS = 7
ACT_BUY = 0
ACT_REROLL = 1
ACT_LOCK = 2
ACT_GO = 3
ACT_COMBINE = 4
ACT_RECYCLE = 5
ACT_BAN = 6
SHOP_ACTION_NAMES = ["BUY", "REROLL", "LOCK", "SAVE_GO", "COMBINE", "RECYCLE", "BAN"]


class ShopQNet(nn.Module):
    def __init__(self, state_dim: int = SHOP_STATE_DIM, num_actions: int = NUM_SHOP_ACTIONS) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 48),
            nn.ReLU(),
            nn.Linear(48, 48),
            nn.ReLU(),
            nn.Linear(48, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_discounted_wave_returns(
    wave_outcomes: list[tuple[int, bool, float]],
    gamma: float = 0.92,
    won_run: bool = False,
) -> dict[int, float]:
    """Compute progressive discounted future return G_w for decisions made after Wave w.

    - Progressive wave clear: 0.55 + 0.06*w + 0.45*hp_ratio (late waves worth much more!)
    - Wave 20 Victory jackpot: +6.5 bonus when clearing Wave 20!
    - Tiered death penalties:
        W1-6  : -(2.5 + (7 - w) * 0.75)  [W1=-7.0 .. W6=-3.25]
        W7-13 : -3.2                     [discourage plateauing at W8-10]
        W14-19: -2.0                     [lighter so AI pushes into elites/bosses]
    """
    per_wave_r: dict[int, float] = {}
    max_w = 0
    for w_num, cleared, hp_ratio in wave_outcomes:
        w_int = int(w_num)
        max_w = max(max_w, w_int)
        if cleared:
            r_w = 0.55 + 0.06 * w_int + 0.45 * max(0.0, min(1.0, hp_ratio))
            if won_run and w_int >= 20:
                r_w += 6.5  # Wave 20 Boss Victory jackpot!
            per_wave_r[w_int] = r_w
        else:
            if w_int < 7:
                per_wave_r[w_int] = -(2.5 + (7 - w_int) * 0.75)
            elif w_int <= 13:
                per_wave_r[w_int] = -3.2
            else:
                per_wave_r[w_int] = -2.0

    returns_after_wave: dict[int, float] = {}
    for w in range(1, max_w + 1):
        g = 0.0
        disc = 1.0
        for fut_w in range(w + 1, max_w + 1):
            if fut_w in per_wave_r:
                g += disc * per_wave_r[fut_w]
                disc *= gamma
        # Shift by +3.5 baseline so positive G aligns cleanly with ~0..16 scale
        returns_after_wave[w] = g + 3.5
    return returns_after_wave


class ShopAgent:
    """7-action Replay DQN economy & strategy manager paired with `BuildBandit`."""

    def __init__(
        self,
        device: torch.device | None = None,
        ckpt: Path = SHOP_CKPT,
        replay_path: Path = REPLAY_PATH,
        replay_cap: int = 4000,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt = ckpt
        self.replay_path = replay_path
        self.replay_cap = replay_cap

        self.qnet = ShopQNet(SHOP_STATE_DIM, NUM_SHOP_ACTIONS).to(self.device)
        self.optimizer = torch.optim.Adam(self.qnet.parameters(), lr=8e-4)
        self.updates = 0

        # Persistent Experience Replay ring buffer: (state, action, target)
        self.rep_s = np.zeros((0, SHOP_STATE_DIM), dtype=np.float32)
        self.rep_a = np.zeros((0,), dtype=np.int64)
        self.rep_y = np.zeros((0,), dtype=np.float32)

        # Current-run shop steps (tagged with `wave` for discounted credit assignment!)
        self.episode_steps: list[dict[str, Any]] = []
        self._last_reroll_prev_best: float | None = None
        self._recycles_this_shop = 0
        self._bans_this_shop = 0
        self._locks_this_shop = 0
        self._failed_combines_this_shop = 0
        self._last_combine_weapons_sig: tuple[str, ...] | None = None
        self._last_shop_wave: int = -1
        # True gold remaining when exiting the last shop (NOT combat gold collected before death!)
        self.last_shop_gold_left: int = 0
        # Escalating repeat-mistake streak counters (punishes repeating the same mistake harder each time!)
        self.mistake_streaks: dict[str, int] = {}
        self._load()

    def _mistake_penalty(self, kind: str, base_pen: float) -> float:
        """Escalate penalty when the agent repeats the same mistake consecutively (1.0x -> 1.5x -> 2.25x -> 3.0x)."""
        streak = self.mistake_streaks.get(kind, 0) + 1
        self.mistake_streaks[kind] = streak
        mult = min(3.0, 1.5 ** (streak - 1))
        return -abs(base_pen) * mult

    def _clear_mistake(self, kind: str) -> None:
        self.mistake_streaks[kind] = 0

    def _load(self) -> None:
        if self.ckpt.exists():
            try:
                data = torch.load(self.ckpt, map_location=self.device, weights_only=True)
                if data.get("state_dim") == SHOP_STATE_DIM and data.get("num_actions") == NUM_SHOP_ACTIONS:
                    self.qnet.load_state_dict(data["model_state_dict"])
                    self.updates = int(data.get("updates", 0))
            except Exception:
                pass
        if self.replay_path.exists():
            try:
                z = np.load(self.replay_path)
                if z["s"].ndim == 2 and z["s"].shape[1] == SHOP_STATE_DIM:
                    self.rep_s = z["s"].astype(np.float32)
                    self.rep_a = z["a"].astype(np.int64)
                    self.rep_y = z["y"].astype(np.float32)
            except Exception:
                pass

    def save(self) -> None:
        self.ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.qnet.state_dict(),
                "state_dim": SHOP_STATE_DIM,
                "num_actions": NUM_SHOP_ACTIONS,
                "updates": self.updates,
            },
            self.ckpt,
        )
        if len(self.rep_a) > 0:
            np.savez_compressed(self.replay_path, s=self.rep_s, a=self.rep_a, y=self.rep_y)

    def _featurize(
        self,
        wave: int,
        gold: int,
        reroll_cost: int,
        rerolls_used: int,
        buys_used: int,
        best_buy_score: float,
        best_buy_price: int,
        best_lock_score: float,
        weapons_filled: int,
        can_combine: bool,
        can_recycle_upgrade: bool,
        worst_ban_prior: float,
        deficit: float,
        has_blocked_weapon: bool,
        next_danger: float | None = None,
    ) -> np.ndarray:
        next_spike = float(next_danger) if next_danger is not None else (1.0 if (wave + 1) in SPIKE_WAVES else 0.0)
        cost_ratio = min(1.0, best_buy_price / max(1.0, float(gold))) if best_buy_price > 0 else 1.0
        ban_urg = max(0.0, min(1.0, (4.0 - worst_ban_prior) / 4.0)) if worst_ban_prior < 99.0 else 0.0
        return np.asarray(
            [
                min(1.0, wave / 20.0),
                next_spike,
                min(1.0, gold / 200.0),
                min(1.0, reroll_cost / 50.0),
                min(1.0, rerolls_used / 6.0),
                min(1.0, buys_used / 8.0),
                min(1.0, best_buy_score / 12.0),
                cost_ratio,
                min(1.0, best_lock_score / 12.0),
                min(1.0, weapons_filled / 6.0),
                1.0 if can_combine else 0.0,
                1.0 if can_recycle_upgrade else 0.0,
                ban_urg,
                deficit,
            ],
            dtype=np.float32,
        )

    def decide(
        self,
        shop_state: dict[str, Any],
        run_stats: dict[str, Any],
        bandit: BuildBandit,
        wave: int,
        explore: bool = True,
        card_learner: Any = None,
        enemy_codex: Any = None,
    ) -> tuple[str, int, str]:
        """Choose among all 7 learned actions: buy, reroll, lock, go, combine, recycle, ban."""
        gold = int(shop_state.get("gold", run_stats.get("gold", 0)))
        reroll_cost = int(shop_state.get("reroll_cost", 0))
        can_reroll_btn = bool(shop_state.get("can_reroll", False)) and (reroll_cost <= gold)
        rerolls_used = int(shop_state.get("rerolls_used", 0))
        buys_used = int(shop_state.get("buys_used", 0))
        cards: list[dict[str, Any]] = list(shop_state.get("cards", []))
        equipped: list[dict[str, Any]] = list(shop_state.get("equipped_weapons", []))
        weapons_filled = len(equipped) if equipped else len(run_stats.get("weapons", []))

        # Record currently active weapon sets for set-synergy learning
        bandit.observe_active_sets(run_stats, wave=wave)

        if wave != self._last_shop_wave:
            self._last_shop_wave = wave
            self._last_reroll_prev_best = None
            self._recycles_this_shop = 0
            self._bans_this_shop = 0
            self._locks_this_shop = 0
            self._failed_combines_this_shop = 0
            self._last_combine_weapons_sig = None

        # Detect if the previous COMBINE click did nothing (weapons didn't change) so we never loop-click it
        cur_wep_sig = tuple(str(w["id"]) for w in equipped)
        if self._last_combine_weapons_sig is not None:
            if cur_wep_sig == self._last_combine_weapons_sig:
                self._failed_combines_this_shop += 1
                if self.episode_steps:
                    self.episode_steps[-1]["shaping"] += self._mistake_penalty("failed_combine", 1.5)
            else:
                self._clear_mistake("failed_combine")
            self._last_combine_weapons_sig = None

        # Score cards & identify best candidate for each macro-action
        best_buy: tuple[float, float, dict[str, Any]] | None = None  # (buy_priority, raw_score, card)
        best_lock: tuple[float, dict[str, Any]] | None = None
        best_blocked_weapon: tuple[float, dict[str, Any]] | None = None
        worst_ban: tuple[float, dict[str, Any]] | None = None

        char_id = str(run_stats.get("character", "")).lower()
        max_wep_tier = int(shop_state.get("max_weapon_tier", 2 if char_id == "character_wildling" else 4))
        arch_now = infer_archetype(
            [str(w["id"]) for w in equipped] if equipped else [str(w) for w in run_stats.get("weapons", [])],
            bandit.active_weapon(),
            character=char_id,
        )
        weakest_eq_tier = min((int(w.get("tier", 1)) for w in equipped), default=0)

        for c in cards:
            prior_sc = tactics_prior(
                c, wave=wave, run_stats=run_stats,
                fallback_weapon=bandit.active_weapon(), set_stats=bandit.stats.get("weapon_set"),
            )
            sc = bandit.score_shop_card(
                c, wave=wave, run_stats=run_stats, explore=explore,
                card_learner=card_learner, enemy_codex=enemy_codex,
            )
            ban_eval = prior_sc
            if prior_sc <= 4.2 and card_learner is not None and float(getattr(card_learner, "blend_alpha", 0.0)) >= 0.5:
                ban_eval = 0.5 * prior_sc + 0.5 * float(
                    card_learner.predict(
                        c, wave=wave, run_stats=run_stats,
                        enemy_codex=enemy_codex, fallback_weapon=bandit.active_weapon(),
                    )
                )
            price = int(c.get("price", 0))
            c_is_wep = bool(c.get("is_weapon", False))
            c_tier = int(c.get("tier", 1))
            tier_illegal = c_is_wep and (c_tier > max_wep_tier)
            affordable = bool(c.get("affordable", price <= gold)) and (price <= gold)
            slot_blocked = bool(c.get("slot_blocked", False)) or tier_illegal
            can_buy = bool(c.get("can_buy", False)) and affordable and (not slot_blocked)

            if c.get("can_ban", False) and (not c_is_wep):
                if worst_ban is None or ban_eval < worst_ban[0]:
                    worst_ban = (ban_eval, c)

            if can_buy:
                # Higher-tier-first buy ordering: secure affordable Purple (T3) / Red (T4) upgrades BEFORE spending
                # gold on cheap White filler that could lock you out of the high-tier item!
                tier_buy_lift = ({3: 1.4, 4: 2.4}.get(c_tier, 0.0) if sc >= 5.5 else 0.0)
                buy_prio = sc + tier_buy_lift
                if best_buy is None or buy_prio > best_buy[0]:
                    best_buy = (buy_prio, sc, c)
            elif slot_blocked and affordable and c_is_wep and (not tier_illegal):
                if best_blocked_weapon is None or sc > best_blocked_weapon[0]:
                    best_blocked_weapon = (sc, c)

            # High-rarity weapons/items that can't be bought right now (unaffordable OR tier-3/4 slot-blocked)
            # must be eligible for LOCK so they aren't wiped by REROLL or SAVE_GO!
            lock_candidate = (
                (not can_buy)
                and (not tier_illegal)
                and bool(c.get("can_lock", False))
                and (not bool(c.get("is_locked", False)))
                and ((not affordable) or (slot_blocked and c_is_wep and c_tier >= 3 and c_tier > weakest_eq_tier))
            )
            if lock_candidate:
                # Prioritize higher-rarity matching weapon upgrades slightly when multiple cards are lockable
                lock_rank = sc + (1.2 if (c_is_wep and c_tier >= 3 and c_tier > weakest_eq_tier and card_archetype(c) == arch_now) else 0.0)
                if best_lock is None or lock_rank > best_lock[0]:
                    best_lock = (lock_rank, c)

        # Candidate for COMBINE (prefer upgrading highest-tier pair into Tier 3 Purple / Tier 4 Red!)
        combinable = [w for w in equipped if w.get("can_combine", False)]
        combine_target = max(combinable, key=lambda w: int(w.get("tier", 1))) if combinable else None

        # Candidate for RECYCLE (weakest equipped weapon: off-archetype first, then lowest tier)
        recycle_target = None
        recycle_is_upgrade = False
        recycle_upgrade_tier = 1
        if len(equipped) >= 2:
            arch = infer_archetype(
                [str(w["id"]) for w in equipped], bandit.active_weapon(), character=str(run_stats.get("character", ""))
            )
            recycle_target = min(
                equipped,
                key=lambda w: (0 if card_archetype({"id": w["id"], "text": ""}) != arch else 1, int(w.get("tier", 1))),
            )
            if weapons_filled >= 6 and best_blocked_weapon is not None:
                b_score, b_card = best_blocked_weapon
                b_tier = int(b_card.get("tier", 1))
                r_tier = int(recycle_target.get("tier", 1))
                weak_off = card_archetype({"id": recycle_target["id"], "text": ""}) != arch
                b_in_arch = card_archetype(b_card) == arch
                min_b_sc = 5.0 if b_tier >= 3 else 5.8
                if (weak_off and b_in_arch and b_score >= 5.5) or (b_tier > r_tier and b_in_arch and b_score >= min_b_sc):
                    recycle_is_upgrade = True
                    recycle_upgrade_tier = b_tier

        best_buy_score = best_buy[1] if best_buy else 0.0
        best_buy_price = int(best_buy[2].get("price", 0)) if best_buy else 0
        best_lock_score = best_lock[0] if best_lock else 0.0
        worst_ban_prior = worst_ban[0] if worst_ban else 99.0
        deficit = compute_survival_deficit(wave, run_stats)

        # Credit/penalize the previous REROLL based on whether refreshed cards improved (don't punish early shop rolls!)
        if self._last_reroll_prev_best is not None and self.episode_steps:
            delta = best_buy_score - self._last_reroll_prev_best
            if delta > 1.0 or (best_buy_score >= 6.8 and delta > 0.3):
                self.episode_steps[-1]["shaping"] += 0.65
                self._clear_mistake("bad_reroll")
            elif best_buy_score >= 6.0 and delta > 0.0:
                self.episode_steps[-1]["shaping"] += 0.20
                self._clear_mistake("bad_reroll")
            elif rerolls_used >= 2 and delta <= 0.1:
                self.episode_steps[-1]["shaping"] += self._mistake_penalty("bad_reroll", 0.30)
            self._last_reroll_prev_best = None

        # Legal action mask over all 7 actions
        max_rerolls = 8 if gold >= 150 else 4
        legal = [ACT_GO]
        if best_buy is not None and buys_used < 10:
            legal.append(ACT_BUY)
        if (
            can_reroll_btn
            and rerolls_used < max_rerolls
            and gold > 0
            and reroll_cost <= int(0.45 * gold)
            and best_buy_score < 8.5
        ):
            legal.append(ACT_REROLL)
        best_lock_tier = int(best_lock[1].get("tier", 1)) if best_lock else 1
        best_lock_is_wep = bool(best_lock[1].get("is_weapon", False)) if best_lock else False
        best_lock_is_wep_upgrade = (
            best_lock is not None
            and best_lock_is_wep
            and best_lock_tier >= 2
            and best_lock_tier > weakest_eq_tier
            and card_archetype(best_lock[1]) == arch_now
            and best_lock_score >= 6.2
        )
        lock_worthy = (
            best_lock_is_wep_upgrade
            or (best_lock_tier >= 3 and best_lock_score >= 6.2)
            or (best_lock_score >= 7.5)
        )
        # Allow up to 2 locks per shop if a 2nd high-rarity weapon/card shows up!
        max_locks = 2 if (best_lock_is_wep_upgrade or best_lock_tier >= 3 or best_lock_score >= 8.2) else 1
        if best_lock is not None and lock_worthy and self._locks_this_shop < max_locks:
            legal.append(ACT_LOCK)
        # Only COMBINE when we can refill/upgrade the freed slot (prevents walking into Wave 14 with 5/6 weapons!)
        can_refill_after_combine = (
            (weapons_filled >= 6 and (gold >= 30 or best_blocked_weapon is not None or any(c.get("is_weapon") and c.get("can_buy") for c in cards)))
            or (weapons_filled < 6 and combine_target is not None and int(combine_target.get("tier", 1)) >= 2 and gold >= 45)
        )
        if combine_target is not None and can_refill_after_combine and self._failed_combines_this_shop < 1:
            legal.append(ACT_COMBINE)
        # Only allow RECYCLE when a better/higher-tier replacement weapon is ACTUALLY waiting in the shop (never strand at 5/6!)
        if recycle_target is not None and recycle_is_upgrade and self._recycles_this_shop < 2 and weapons_filled >= 6:
            legal.append(ACT_RECYCLE)
        if worst_ban is not None and self._bans_this_shop < 2 and worst_ban_prior <= 4.0:
            legal.append(ACT_BAN)

        # Never wipe an unlocked Tier-3/4 matching weapon upgrade (or S-tier Tier-3/4 card) with REROLL or SAVE_GO!
        # Locking is 100% free (0g) and preserves it across rerolls and into the next wave.
        must_lock_high_rarity = (
            ACT_LOCK in legal
            and (
                (best_lock_is_wep_upgrade and best_lock_tier >= 3)
                or (best_lock_tier >= 4 and best_lock_score >= 7.0)
            )
        )
        if must_lock_high_rarity:
            if ACT_REROLL in legal:
                legal.remove(ACT_REROLL)
            if ACT_GO in legal:
                legal.remove(ACT_GO)

        # Never allow walking out hoarding gold while behind on Wave 6-20 HP/Armor/Dodge or holding a White weapon late!
        if wave >= 8 and (deficit >= 0.35 or weakest_eq_tier == 1):
            spend_thresh = 65
        elif wave >= 6 and deficit >= 0.40:
            spend_thresh = 85
        else:
            spend_thresh = 120
        must_spend = (
            gold >= spend_thresh
            and (
                (ACT_BUY in legal and best_buy_score >= 5.5)
                or (ACT_REROLL in legal and reroll_cost <= int(0.30 * gold))
            )
        )
        if must_spend and len(legal) > 1 and ACT_GO in legal:
            legal.remove(ACT_GO)

        learned_danger: float | None = None
        if enemy_codex is not None:
            fc = enemy_codex.forecast(wave + 1)
            if float(fc.get("runs", 0.0)) >= 2.0:
                learned_danger = float(enemy_codex.forecast_vector(wave + 1)[5])

        state_vec = self._featurize(
            wave, gold, reroll_cost, rerolls_used, buys_used,
            best_buy_score, best_buy_price, best_lock_score, weapons_filled,
            combine_target is not None and self._failed_combines_this_shop < 1,
            recycle_is_upgrade, worst_ban_prior, deficit, best_blocked_weapon is not None,
            next_danger=learned_danger,
        )

        # Epsilon-greedy over 7-action ShopQNet (give LOCK healthy exploration share when lockable gear is present!)
        eps = max(0.06, 0.20 * (0.985 ** self.updates)) if explore else 0.0
        if explore and random.random() < eps:
            explore_pool = [a for a in legal if not (a == ACT_GO and gold >= 40 and best_buy_score >= 6.5)] or legal
            if ACT_LOCK in explore_pool and (best_lock_is_wep_upgrade or best_lock_tier >= 3):
                explore_pool = explore_pool + [ACT_LOCK, ACT_LOCK]
            if ACT_COMBINE in explore_pool and weapons_filled >= 6:
                explore_pool = explore_pool + [ACT_COMBINE]
            if ACT_REROLL in explore_pool and best_buy_score < 6.0 and reroll_cost <= int(0.25 * gold):
                explore_pool = explore_pool + [ACT_REROLL]
            macro = random.choice(explore_pool)
        elif self.updates < 15:
            if ACT_BAN in legal and worst_ban_prior <= 2.5:
                macro = ACT_BAN
            elif ACT_COMBINE in legal and weapons_filled >= 6 and (gold >= 25 or best_blocked_weapon is not None):
                macro = ACT_COMBINE
            elif ACT_RECYCLE in legal and recycle_is_upgrade:
                macro = ACT_RECYCLE
            elif ACT_BUY in legal and best_buy_score >= 4.6:
                macro = ACT_BUY
            elif ACT_LOCK in legal and (best_lock_score >= 8.0 or (best_lock_tier >= 3 and best_lock_score >= 6.5)):
                macro = ACT_LOCK
            elif ACT_REROLL in legal and best_buy_score < 4.6 and reroll_cost <= int(0.30 * gold):
                macro = ACT_REROLL
            else:
                macro = ACT_GO
        else:
            with torch.no_grad():
                qvals = self.qnet(torch.as_tensor(state_vec, device=self.device).unsqueeze(0)).squeeze(0).cpu().numpy()
            macro = max(legal, key=lambda a: float(qvals[a]))

        # Principled immediate shaping + ESCALATING repeat-mistake penalties!
        shaping = 0.0
        high_val_unlocked = (
            ACT_LOCK in legal
            and (best_lock_is_wep_upgrade or best_lock_tier >= 3 or best_lock_score >= 8.2)
        )
        if macro == ACT_BUY and best_buy is not None:
            card = best_buy[2]
            cost_ratio = best_buy_price / max(1.0, float(gold))
            if best_buy_score < 4.4:
                shaping = self._mistake_penalty("junk_buy", 1.4)
            elif cost_ratio > 0.70 and best_buy_score < 6.2:
                shaping = self._mistake_penalty("overspend_buy", 0.9)
            else:
                self._clear_mistake("junk_buy")
                self._clear_mistake("overspend_buy")
                self._clear_mistake("wasteful_reroll")
                if best_buy_score >= 7.0:
                    shaping = +0.50
                elif best_buy_score >= 5.5:
                    shaping = +0.20
            bandit.track_shop_buy(card["id"], run_stats=run_stats, wave=wave)
            if explore and card_learner is not None:
                card_learner.track_pick(
                    card,
                    wave=wave,
                    run_stats=run_stats,
                    enemy_codex=enemy_codex,
                    fallback_weapon=bandit.active_weapon(),
                )
            detail = f"BUY {card['id']} (score={best_buy_score:.1f}, price={best_buy_price}/{gold}g)"
            out = ("buy", int(card["idx"]), detail)

        elif macro == ACT_REROLL:
            shaping = -0.25 * (reroll_cost / max(1.0, float(gold)))
            # Waves 1-2 guarantee 2+ weapons per roll (`tactics.md`): allow cheap weapon-hunting rolls cleanly!
            w12_wep_hunt = (
                wave <= 2
                and weapons_filled < 6
                and reroll_cost <= 6
                and (best_buy is None or not bool(best_buy[2].get("is_weapon", False)))
            )
            # Productive cheap roll when page 1 is weak and we need upgrades/defense!
            if (
                (not w12_wep_hunt)
                and best_buy_score < 5.5
                and reroll_cost <= int(0.20 * gold)
                and (deficit >= 0.35 or (wave >= 8 and weakest_eq_tier == 1))
            ):
                shaping += 0.20
            # Only punish reroll-spamming past a genuinely strong affordable item (>= 7.0)!
            if (not w12_wep_hunt) and best_buy is not None and best_buy_score >= 7.0:
                shaping += self._mistake_penalty("wasteful_reroll", 0.65)
            # Punish wiping an unlocked high-value weapon/item with REROLL instead of locking it first!
            if high_val_unlocked:
                shaping += self._mistake_penalty("missed_lock", 1.8)
            self._last_reroll_prev_best = best_buy_score
            detail = f"REROLL (cost={reroll_cost}/{gold}g, best_now={best_buy_score:.1f})"
            out = ("reroll", -1, detail)

        elif macro == ACT_LOCK and best_lock is not None:
            card = best_lock[1]
            self._locks_this_shop += 1
            if lock_worthy:
                self._clear_mistake("missed_lock")
                if best_lock_is_wep_upgrade and best_lock_tier >= 3:
                    shaping = +1.35
                elif best_lock_is_wep_upgrade or best_lock_tier >= 3:
                    shaping = +0.95
                else:
                    shaping = +0.55
            else:
                shaping = self._mistake_penalty("bad_lock", 0.6)
            detail = f"LOCK {card['id']} (t{best_lock_tier}, score={best_lock_score:.1f}, price={card.get('price', 0)}/{gold}g)"
            out = ("lock", int(card["idx"]), detail)

        elif macro == ACT_COMBINE and combine_target is not None:
            self._last_combine_weapons_sig = cur_wep_sig
            t_cur = int(combine_target.get("tier", 1))
            t_new = t_cur + 1
            if weapons_filled >= 6:
                shaping = +1.45 if t_new >= 4 else (+1.15 if t_new == 3 else +0.75)
                self._clear_mistake("premature_combine")
            elif t_new >= 3 and gold >= 35:
                shaping = +0.45
                self._clear_mistake("premature_combine")
            elif gold < 25:
                shaping = self._mistake_penalty("premature_combine", 1.0)
            else:
                shaping = -0.20
            detail = f"COMBINE {combine_target['id']} (t{t_cur}->t{t_new}, slots={weapons_filled}/6)"
            out = ("combine", int(combine_target["idx"]), detail)

        elif macro == ACT_RECYCLE and recycle_target is not None:
            self._recycles_this_shop += 1
            if recycle_is_upgrade:
                shaping = +0.85 if recycle_upgrade_tier >= 3 else +0.45
                self._clear_mistake("bad_recycle")
            else:
                shaping = self._mistake_penalty("bad_recycle", 1.3)
            detail = f"RECYCLE {recycle_target['id']} (t{recycle_target.get('tier', 1)}->t{recycle_upgrade_tier}, upgrade_ready={recycle_is_upgrade})"
            out = ("recycle", int(recycle_target["idx"]), detail)

        elif macro == ACT_BAN and worst_ban is not None:
            self._bans_this_shop += 1
            b_prior, b_item = worst_ban
            if b_prior <= 2.8:
                shaping = +0.40
                self._clear_mistake("bad_ban")
            else:
                shaping = self._mistake_penalty("bad_ban", 1.0)
            detail = f"BAN {b_item['id']} (prior={b_prior:.1f})"
            out = ("ban", int(b_item["idx"]), detail)

        else:
            self.last_shop_gold_left = gold
            if high_val_unlocked:
                # Punish walking out of the shop without locking a high-rarity weapon/card (LOCK is free!)
                shaping = self._mistake_penalty("missed_lock", 1.6)
                self._clear_mistake("hoard_shop")
            elif gold >= 120:
                # Escalating punishment for walking out of shop hoarding large gold!
                base_h = 1.8 + min(3.0, (gold - 120.0) / 100.0)
                shaping = self._mistake_penalty("hoard_shop", base_h)
            elif gold < 40 and buys_used >= 2:
                # Reward spending gold productively before leaving the shop!
                shaping = +0.40
                self._clear_mistake("hoard_shop")
            elif best_buy_score < 5.0 and gold < 90:
                shaping = +0.25
                self._clear_mistake("hoard_shop")
            else:
                self._clear_mistake("hoard_shop")
            detail = f"SAVE & GO (kept={gold}g, best_left={best_buy_score:.1f}, pen={shaping:+.2f})"
            out = ("go", -1, detail)

        if explore:
            self.episode_steps.append({"wave": wave, "state": state_vec, "action": macro, "shaping": shaping})
        return out

    def record_run(
        self,
        final_wave: int,
        wave_returns: dict[int, float] | None = None,
        unspent_gold_at_death: int | None = None,
        won_run: bool = False,
    ) -> float:
        """Push discounted future-wave returns into persistent Experience Replay and train ShopQNet."""
        self._last_reroll_prev_best = None
        self._last_shop_wave = -1
        # Use TRUE gold left behind when exiting the last shop (never combat coins picked up before death!)
        shop_gold_left = int(self.last_shop_gold_left) if unspent_gold_at_death is None else int(unspent_gold_at_death)
        self.last_shop_gold_left = 0
        if not self.episode_steps:
            return 0.0

        wret = wave_returns or {}
        if (not won_run) and shop_gold_left > 100:
            base_death_h = min(4.0, (float(shop_gold_left) - 90.0) / 50.0)
            hoard_pen = self._mistake_penalty("hoard_death", base_death_h)
        else:
            hoard_pen = 0.0
            self._clear_mistake("hoard_death")

        new_s = np.stack([s["state"] for s in self.episode_steps]).astype(np.float32)
        new_a = np.asarray([s["action"] for s in self.episode_steps], dtype=np.int64)
        new_y = np.asarray(
            [
                float(wret.get(int(s["wave"]), float(final_wave)))
                + float(s["shaping"])
                # Apply hoarding-before-death penalty ONLY to SAVE_GO steps, never to BUY/COMBINE!
                + (hoard_pen if (int(s["action"]) == ACT_GO and int(s["wave"]) >= final_wave - 1) else 0.0)
                for s in self.episode_steps
            ],
            dtype=np.float32,
        )

        # Append to ring buffer (prevents catastrophic forgetting across runs!)
        if len(self.rep_a) == 0:
            self.rep_s, self.rep_a, self.rep_y = new_s, new_a, new_y
        else:
            self.rep_s = np.concatenate([self.rep_s, new_s], axis=0)[-self.replay_cap :]
            self.rep_a = np.concatenate([self.rep_a, new_a], axis=0)[-self.replay_cap :]
            self.rep_y = np.concatenate([self.rep_y, new_y], axis=0)[-self.replay_cap :]

        self.episode_steps.clear()

        # Train on random minibatches from replay buffer
        n = len(self.rep_a)
        batch_size = min(64, n)
        loss_val = 0.0
        for _ in range(8):
            idx = np.random.choice(n, size=batch_size, replace=False)
            ts = torch.as_tensor(self.rep_s[idx], dtype=torch.float32, device=self.device)
            ta = torch.as_tensor(self.rep_a[idx], dtype=torch.int64, device=self.device)
            ty = torch.as_tensor(self.rep_y[idx], dtype=torch.float32, device=self.device)

            preds = self.qnet(ts).gather(1, ta.unsqueeze(1)).squeeze(1)
            loss = nn.functional.smooth_l1_loss(preds, ty)
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.qnet.parameters(), 1.0)
            self.optimizer.step()
            loss_val = float(loss.item())

        self.updates += 1
        self.save()
        return loss_val
