"""Empirical-Bayes UCB1 Bandit for Brotato builds, weapon sets, crates, and level-up rerolls.

Learned tables persisted in `stages/03_train/output/build_bandit.json`:
- `character`: pure UCB1 over unlocked characters
- `weapon` & `char_weapon`: hierarchical Empirical-Bayes UCB1 over `(character, weapon)` combos
- `weapon_set`: learned value of active set breakpoints (`primitive_2`, `primitive_4`, `medical_2`, ...)
- `upgrade` & `upgrade_reroll`: deficit-aware prior + learned level-up reroll utility
- `crate_choice`: competing UCB1 arms (`take_<item>` vs `recycle_<item>`) per crate drop
- `shop_item` & `arch_item`: learned `(archetype, item)` synergy credited by future waves survived
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import re
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BANDIT_PATH = ROOT / "stages" / "03_train" / "output" / "build_bandit.json"

CATEGORIES = (
    "character",
    "weapon",
    "char_weapon",
    "weapon_set",
    "upgrade",
    "upgrade_reroll",
    "crate_choice",
    "shop_item",
    "arch_item",
)
SPIKE_WAVES = {9, 11, 12, 14, 15, 17, 20}

RANGED_WEAPONS = (
    "smg", "pistol", "shotgun", "revolver", "slingshot", "crossbow",
    "shredder", "medical_gun", "minigun", "laser", "taser", "harpoon",
)
ELEMENTAL_WEAPONS = ("wand", "torch", "lightning", "taser", "icicle", "plank", "flamethrower")
KNOWN_WEAPON_SETS = (
    "primitive", "precise", "gun", "medical", "blunt", "ethereal", "unarmed",
    "blade", "heavy", "medieval", "support", "tool", "elemental", "explosive", "naval", "legendary",
)


def _norm_set(s: str) -> str:
    return re.sub(r"^set_", "", s.lower().strip())


def extract_card_sets(opt: dict[str, Any]) -> set[str]:
    out = {_norm_set(str(s)) for s in (opt.get("sets") or []) if str(s).strip()}
    if not out:
        txt = str(opt.get("text", "")).lower()
        for tag in KNOWN_WEAPON_SETS:
            if re.search(rf"\b{tag}\b", txt):
                out.add(tag)
    return out


def weapon_base_name(weapon_id: str) -> str:
    """Normalize equipped & shop weapon IDs (`weapon_spear_2` / `spear_ii` -> `spear`)."""
    s = weapon_id.lower().strip()
    s = re.sub(r"^weapon_", "", s)
    s = re.sub(r"(_[1-4]|_iv|_iii|_ii|_i)$", "", s)
    return s


def infer_archetype(weapons: list[str], fallback_weapon: str = "") -> str:
    joined = " ".join(weapons).lower() if weapons else fallback_weapon.lower()
    if not joined:
        return "melee"
    if any(k in joined for k in ELEMENTAL_WEAPONS):
        return "elemental"
    if any(k in joined for k in RANGED_WEAPONS):
        return "ranged"
    return "melee"


def card_archetype(opt: dict[str, Any]) -> str:
    wid = str(opt.get("id", "")).lower()
    txt = str(opt.get("text", "")).lower()
    if any(k in wid for k in ELEMENTAL_WEAPONS) or "elemental" in txt:
        return "elemental"
    if any(k in wid for k in RANGED_WEAPONS) or "(ranged)" in txt:
        return "ranged"
    return "melee"


def compute_survival_deficit(wave: int, run_stats: dict[str, Any] | None) -> float:
    """Return normalized [0, 1] survival stat deficit (HP, Armor, Healing) for ShopQNet state."""
    rs = run_stats or {}
    max_hp = int(rs.get("max_hp", 15))
    armor = int(rs.get("armor", 0))
    life_steal = int(rs.get("life_steal", 0))
    hp_regen = int(rs.get("hp_regen", 0))
    d_hp = max(0.0, 1.0 - max_hp / max(18.0, 18.0 + 2.5 * wave))
    d_arm = max(0.0, 1.0 - armor / max(2.0, float(wave - 2))) if wave >= 4 else 0.0
    d_heal = 1.0 if (wave >= 4 and (life_steal + hp_regen) <= 1) else 0.0
    return min(1.0, (d_hp + d_arm + d_heal) / 3.0)


def tactics_prior(
    opt: dict[str, Any],
    wave: int,
    run_stats: dict[str, Any] | None = None,
    fallback_weapon: str = "",
    set_stats: dict[str, dict[str, float]] | None = None,
) -> float:
    """Context-aware prior score (~0..12) using `_shared/tactics.md`, live deficits, and learned set values."""
    rs = run_stats or {}
    txt = str(opt.get("text", "")).lower()
    cid = str(opt.get("id", "")).lower()
    is_weapon = bool(opt.get("is_weapon", False)) or cid.startswith("weapon_")

    equipped: list[str] = [str(w) for w in rs.get("weapons", [])]
    equipped_bases = {weapon_base_name(w) for w in equipped}
    weapon_count = len(equipped)
    arch = infer_archetype(equipped, fallback_weapon)

    max_hp = int(rs.get("max_hp", 15))
    armor = int(rs.get("armor", 0))
    dodge = int(rs.get("dodge", 0))
    life_steal = int(rs.get("life_steal", 0))
    hp_regen = int(rs.get("hp_regen", 0))
    next_wave = wave + 1
    is_spike = next_wave in SPIKE_WAVES

    score = 4.0

    # 1. Weapon matching, LEARNED set synergy tags, filling 6 slots, and merging tiers
    if is_weapon:
        c_base = weapon_base_name(cid)
        c_arch = card_archetype(opt)
        if c_base in equipped_bases:
            score += 4.2 if weapon_count < 6 else 3.0
        elif c_arch == arch:
            score += 2.4 if weapon_count < 6 else 0.5
        else:
            score -= 2.5

        # Weapon Set Synergy: blend prior with LEARNED empirical wave performance of each set breakpoint!
        eq_sets_list = [_norm_set(str(s)) for s in rs.get("weapon_sets", [])]
        if eq_sets_list:
            c_sets = extract_card_sets(opt)
            best_set_bonus = 0.0
            stbl = set_stats or {}
            for tag in c_sets:
                cnt = eq_sets_list.count(tag)
                if cnt >= 1:
                    new_cnt = cnt + 1
                    prior_b = 2.6 if new_cnt in (2, 4, 6) else 1.6
                    bp_key = f"{tag}_{min(6, (new_cnt // 2) * 2)}" if new_cnt >= 2 else f"{tag}_2"
                    arm = stbl.get(bp_key)
                    if arm and arm.get("pulls", 0) > 0:
                        # Shift bonus up/down based on whether this set actually survived more waves than baseline (4.5w)
                        emp_mean = float(arm["total_wave"]) / float(arm["pulls"])
                        learned_b = max(-1.0, min(4.0, (emp_mean - 3.0) * 0.55))
                        m = 3.0
                        b = (m * prior_b + float(arm["pulls"]) * learned_b) / (m + float(arm["pulls"]))
                    else:
                        b = prior_b
                    if b > best_set_bonus:
                        best_set_bonus = b
            score += best_set_bonus

    # 2. Early economy (Waves 1-5)
    if wave <= 5:
        if re.search(r"\+\d+\s*%?\s*harvesting", txt):
            score += 2.2
        if re.search(r"\+\d+\s*%?\s*xp gain", txt):
            score += 1.4

    # 3. Live stat-deficit boosts & caps
    need_healing = (life_steal + hp_regen) <= 1 and wave >= 4
    need_hp = max_hp < int(18 + 2.5 * wave)
    need_armor = armor < max(2, wave - 4)
    dodge_capped = dodge >= 60

    if re.search(r"\+\d+\s*%?\s*attack speed", txt):
        score += 2.6 if wave >= 5 else 2.0
    if re.search(r"\+\d+\s*%?\s*life steal", txt):
        score += 3.6 if need_healing else (2.2 if wave >= 5 else 1.3)
    if re.search(r"\+\d+\s*%?\s*hp regeneration", txt):
        score += 3.4 if need_healing else (2.0 if wave >= 5 else 1.2)
    if re.search(r"\+\d+\s*%?\s*max hp", txt):
        w_hp = 2.8 if need_hp else 1.6
        score += w_hp + (0.8 if is_spike else 0.0)
    if re.search(r"\+\d+\s*%?\s*armor", txt):
        w_arm = 3.2 if (need_armor or wave >= 9) else 1.7
        score += w_arm + (1.0 if is_spike else 0.0)
    if re.search(r"\+\d+\s*%?\s*dodge", txt) and not dodge_capped:
        score += 2.8 if wave >= 10 else 0.9
    if re.search(r"\+\d+\s*%?\s*damage\b", txt):
        score += 1.9
    if re.search(r"\+\d+\s*%?\s*crit chance", txt):
        score += 1.4
    if re.search(r"\+\d+\s*%?\s*speed", txt):
        score += 1.3
    if re.search(r"\+\d+\s*%?\s*range", txt):
        score += 1.5 if arch == "melee" else 0.7
    if re.search(r"tree|pickup range", txt):
        score += 1.2

    # 4. Primary damage stat synergy
    if arch == "melee" and re.search(r"\+\d+\s*%?\s*melee damage", txt):
        score += 2.5
    elif arch == "ranged" and re.search(r"\+\d+\s*%?\s*ranged damage", txt):
        score += 2.5
    elif arch == "elemental" and re.search(r"\+\d+\s*%?\s*elemental damage", txt):
        score += 2.5

    # 5. Trap penalties
    for pat, pen in (
        (r"-\d+\s*%?\s*armor", -2.8),
        (r"-\d+\s*%?\s*attack speed", -2.6),
        (r"-\d+\s*%?\s*max hp", -2.2),
        (r"-\d+\s*%?\s*speed", -1.8),
        (r"-\d+\s*%?\s*damage\b", -2.2),
    ):
        if re.search(pat, txt):
            score += pen
    if arch == "melee" and re.search(r"-\d+\s*%?\s*melee damage", txt):
        score -= 3.2
    elif arch == "ranged" and re.search(r"-\d+\s*%?\s*ranged damage", txt):
        score -= 3.2
    elif arch == "elemental" and re.search(r"-\d+\s*%?\s*elemental damage", txt):
        score -= 3.2

    return max(0.0, min(12.0, score))


class BuildBandit:
    """Empirical-Bayes UCB1 bandit with learned combos, weapon sets, crate take/recycle, and level-up rerolls."""

    def __init__(self, path: Path = BANDIT_PATH, c: float = 1.4, epsilon: float = 0.10) -> None:
        self.path = path
        self.c = c
        self.epsilon = epsilon
        self.stats: dict[str, dict[str, dict[str, float]]] = {cat: {} for cat in CATEGORIES}
        self.current_run_choices: dict[str, list[tuple[str, int, float]]] = {cat: [] for cat in CATEGORIES}
        self._upgrade_rerolls_used = 0
        self._last_upgrade_reroll_prev_best: float | None = None
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for cat in CATEGORIES:
                if cat in data and isinstance(data[cat], dict):
                    self.stats[cat] = data[cat]
        except Exception:
            pass

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.stats, indent=2, sort_keys=True), encoding="utf-8")

    def active_character(self) -> str:
        cs = self.current_run_choices.get("character", [])
        return cs[-1][0] if cs else ""

    def active_weapon(self) -> str:
        ws = self.current_run_choices.get("weapon", [])
        return ws[-1][0] if ws else ""

    def observe_active_sets(self, run_stats: dict[str, Any] | None, wave: int) -> None:
        """Record any active >=2 weapon set breakpoints (`primitive_2`, `primitive_4`, ...) for set learning."""
        rs = run_stats or {}
        raw_sets = [_norm_set(str(s)) for s in rs.get("weapon_sets", [])]
        counts: dict[str, int] = {}
        for tag in raw_sets:
            if tag:
                counts[tag] = counts.get(tag, 0) + 1
        for tag, cnt in counts.items():
            for bp in (2, 4, 6):
                if cnt >= bp:
                    self._track("weapon_set", f"{tag}_{bp}", wave=wave)

    def score_shop_card(
        self,
        card: dict[str, Any],
        wave: int,
        run_stats: dict[str, Any] | None = None,
        explore: bool = True,
        card_learner: Any = None,
        enemy_codex: Any = None,
    ) -> float:
        rs = run_stats or {}
        arch = infer_archetype([str(w) for w in rs.get("weapons", [])], self.active_weapon())
        prior = tactics_prior(
            card,
            wave=wave,
            run_stats=rs,
            fallback_weapon=self.active_weapon(),
            set_stats=self.stats.get("weapon_set"),
        )

        pair_key = f"{arch}+{card['id']}"
        arch_tbl = self.stats.setdefault("arch_item", {})
        arm = arch_tbl.get(pair_key)
        pulls = float(arm["pulls"]) if arm else 0.0
        emp_sum = float(arm["total_wave"]) if arm else 0.0
        total_pulls = sum(int(v.get("pulls", 0)) for v in arch_tbl.values()) + 2

        m = 2.0
        post = (m * prior + emp_sum) / (m + pulls)
        bonus = (0.7 * math.sqrt(math.log(total_pulls) / (pulls + 1.0))) if explore else 0.0

        gold = max(1.0, float(rs.get("gold", 50)))
        price = float(card.get("price", 0))
        price_pen = 0.6 * min(1.5, price / gold)
        bandit_score = max(0.0, post + bonus - price_pen)

        if card_learner is not None:
            blended = float(
                card_learner.blend_score(
                    bandit_score,
                    card,
                    wave=wave,
                    run_stats=rs,
                    enemy_codex=enemy_codex,
                    fallback_weapon=self.active_weapon(),
                    explore=explore,
                )
            )
            alpha = float(getattr(card_learner, "blend_alpha", 0.0))
            return max(0.0, blended - alpha * 0.5 * price_pen)
        return bandit_score

    def track_shop_buy(self, item_id: str, run_stats: dict[str, Any] | None = None, wave: int = 1) -> None:
        rs = run_stats or {}
        arch = infer_archetype([str(w) for w in rs.get("weapons", [])], self.active_weapon())
        self._track("shop_item", item_id, wave=wave)
        self._track("arch_item", f"{arch}+{item_id}", wave=wave)

    def select(
        self,
        category: str,
        options: list[dict[str, Any]],
        explore: bool = True,
        wave: int = 1,
        run_stats: dict[str, Any] | None = None,
        card_learner: Any = None,
        enemy_codex: Any = None,
    ) -> dict[str, Any]:
        """Choose one option from `character`, `weapon`, `crate`, or `upgrade`."""
        if not options:
            raise ValueError("options must be non-empty")
        table = self.stats.setdefault(category, {})

        # ---- 1. Weapon selection conditioned on active character (Character x Weapon synergy) ----
        if category == "weapon":
            char_id = self.active_character() or str((run_stats or {}).get("character", ""))
            pair_tbl = self.stats.setdefault("char_weapon", {})
            total_pulls = sum(int(v.get("pulls", 0)) for v in pair_tbl.values()) + 2

            if explore:
                unseen = [o for o in options if pair_tbl.get(f"{char_id}+{o['id']}", {}).get("pulls", 0) == 0]
                if unseen and random.random() < 0.7:
                    chosen = random.choice(unseen)
                    self._track("weapon", chosen["id"], wave=0)
                    if char_id:
                        self._track("char_weapon", f"{char_id}+{chosen['id']}", wave=0)
                    return chosen
                if random.random() < self.epsilon:
                    chosen = random.choice(options)
                    self._track("weapon", chosen["id"], wave=0)
                    if char_id:
                        self._track("char_weapon", f"{char_id}+{chosen['id']}", wave=0)
                    return chosen

            best_opt = options[0]
            best_score = -1e9
            for o in options:
                g_arm = table.get(o["id"])
                g_mean = (float(g_arm["total_wave"]) / max(1.0, float(g_arm["pulls"]))) if g_arm else 4.0
                p_arm = pair_tbl.get(f"{char_id}+{o['id']}") if char_id else None
                p_pulls = float(p_arm["pulls"]) if p_arm else 0.0
                p_sum = float(p_arm["total_wave"]) if p_arm else 0.0
                m = 2.0
                post = (p_sum + m * g_mean) / (p_pulls + m)
                bonus = (self.c * math.sqrt(math.log(total_pulls) / (p_pulls + 1.0))) if explore else 0.0
                score = post + bonus + random.uniform(0.0, 1e-4)
                if score > best_score:
                    best_score = score
                    best_opt = o
            self._track("weapon", best_opt["id"], wave=0)
            if char_id:
                self._track("char_weapon", f"{char_id}+{best_opt['id']}", wave=0)
            return best_opt

        # ---- 2. Learned Crate Take vs. Recycle (competing UCB1 arms per item!) ----
        if category == "crate":
            take_opt = next((o for o in options if o.get("action") == "take"), options[0])
            rec_opt = next((o for o in options if o.get("action") == "recycle"), None)
            if rec_opt is None:
                return take_opt

            ctbl = self.stats.setdefault("crate_choice", {})
            total_c = sum(int(v.get("pulls", 0)) for v in ctbl.values()) + 2
            take_prior = tactics_prior(
                take_opt, wave=wave, run_stats=run_stats,
                fallback_weapon=self.active_weapon(), set_stats=self.stats.get("weapon_set"),
            )
            if card_learner is not None:
                take_prior = float(
                    card_learner.blend_score(
                        take_prior,
                        take_opt,
                        wave=wave,
                        run_stats=run_stats,
                        enemy_codex=enemy_codex,
                        fallback_weapon=self.active_weapon(),
                        explore=explore,
                    )
                )
            # Recycle baseline value scales mildly with recycle gold (~4.4 equivalent)
            rec_gold = int(rec_opt.get("recycle_gold", 10))
            rec_prior = 4.2 + min(1.5, rec_gold / 25.0)

            def _ucb_crate(arm_id: str, prior_val: float) -> float:
                arm = ctbl.get(arm_id)
                pulls = float(arm["pulls"]) if arm else 0.0
                emp_sum = float(arm["total_wave"]) if arm else 0.0
                m = 2.0
                post = (m * prior_val + emp_sum) / (m + pulls)
                bonus = (0.75 * math.sqrt(math.log(total_c) / (pulls + 1.0))) if explore else 0.0
                return post + bonus

            take_ucb = _ucb_crate(take_opt["id"], take_prior)
            rec_ucb = _ucb_crate(rec_opt["id"], rec_prior)

            # Small exploration rate so it genuinely tests take vs recycle on borderline crates
            if explore and random.random() < 0.08 and abs(take_prior - rec_prior) < 2.5:
                chosen = random.choice([take_opt, rec_opt])
            else:
                chosen = take_opt if take_ucb >= rec_ucb else rec_opt

            # Immediate shaping: slight penalty for taking hard traps, bonus for recycling hard traps
            shaping = 0.0
            if chosen is take_opt and take_prior < 3.0:
                shaping = -0.8
            elif chosen is rec_opt and take_prior < 3.5:
                shaping = +0.4
            elif chosen is rec_opt and take_prior > 7.0:
                shaping = -0.8
            self._track("crate_choice", chosen["id"], wave=wave, bonus=shaping)
            if chosen is take_opt:
                item_clean = re.sub(r"^take_", "", str(take_opt["id"]))
                self.track_shop_buy(item_clean, run_stats=run_stats, wave=wave)
                if explore and card_learner is not None:
                    card_learner.track_pick(
                        take_opt,
                        wave=wave,
                        run_stats=run_stats,
                        enemy_codex=enemy_codex,
                        fallback_weapon=self.active_weapon(),
                    )
            return chosen

        # ---- 3. Learned Level-Up Selection + Learned Level-Up Reroll ----
        if category == "upgrade":
            reroll_opt = next((o for o in options if o.get("is_reroll", False)), None)
            card_opts = [o for o in options if not o.get("is_reroll", False)]
            if not card_opts:
                return options[0]

            total_pulls = sum(int(v.get("pulls", 0)) for v in table.values()) + 2
            best_opt = card_opts[0]
            best_score = -1e9
            best_prior = 0.0
            for o in card_opts:
                prior = tactics_prior(o, wave=wave, run_stats=run_stats, fallback_weapon=self.active_weapon())
                arm = table.get(o["id"])
                pulls = float(arm["pulls"]) if arm else 0.0
                emp_sum = float(arm["total_wave"]) if arm else 0.0
                m = 2.0
                post = (m * prior + emp_sum) / (m + pulls)
                bonus = (0.8 * math.sqrt(math.log(total_pulls) / (pulls + 1.0))) if explore else 0.0
                bandit_sc = post + bonus
                if card_learner is not None:
                    score = float(
                        card_learner.blend_score(
                            bandit_sc,
                            o,
                            wave=wave,
                            run_stats=run_stats,
                            enemy_codex=enemy_codex,
                            fallback_weapon=self.active_weapon(),
                            explore=explore,
                        )
                    ) + random.uniform(0.0, 1e-4)
                else:
                    score = bandit_sc + random.uniform(0.0, 1e-4)
                if score > best_score:
                    best_score = score
                    best_opt = o
                    best_prior = score if (card_learner is not None and float(getattr(card_learner, "blend_alpha", 0.0)) >= 0.4) else prior

            # Score feedback for the PREVIOUS level-up reroll (did the refreshed cards actually improve?)
            if self._last_upgrade_reroll_prev_best is not None and self.current_run_choices["upgrade_reroll"]:
                delta = best_prior - self._last_upgrade_reroll_prev_best
                arm_id, w_p, old_b = self.current_run_choices["upgrade_reroll"][-1]
                adj = +0.7 if delta > 1.0 else (-0.4 if delta <= 0.2 else 0.0)
                self.current_run_choices["upgrade_reroll"][-1] = (arm_id, w_p, old_b + adj)
                self._last_upgrade_reroll_prev_best = None

            # Decide `take_best_now` vs `reroll_upgrade` using learned `upgrade_reroll` UCB1 arms by quality bucket!
            gold = int((run_stats or {}).get("gold", 0))
            if (
                reroll_opt is not None
                and self._upgrade_rerolls_used < 2
                and int(reroll_opt.get("cost", 999)) <= max(4, int(0.15 * gold))
            ):
                bucket = "weak" if best_prior < 4.8 else ("mid" if best_prior < 6.8 else "strong")
                rtbl = self.stats.setdefault("upgrade_reroll", {})
                tot_r = sum(int(v.get("pulls", 0)) for v in rtbl.values()) + 2

                def _r_ucb(key: str, prior_v: float) -> float:
                    arm = rtbl.get(key)
                    pulls = float(arm["pulls"]) if arm else 0.0
                    emp = float(arm["total_wave"]) if arm else 0.0
                    post = (2.0 * prior_v + emp) / (2.0 + pulls)
                    return post + ((0.7 * math.sqrt(math.log(tot_r) / (pulls + 1.0))) if explore else 0.0)

                reroll_key = f"reroll_{bucket}"
                keep_key = f"keep_{bucket}"
                reroll_prior = 5.6 if bucket == "weak" else (4.2 if bucket == "mid" else 2.0)
                keep_prior = 4.4 if bucket == "weak" else (5.5 if bucket == "mid" else 7.2)

                do_reroll = _r_ucb(reroll_key, reroll_prior) > _r_ucb(keep_key, keep_prior)
                if explore and bucket != "strong" and random.random() < 0.10:
                    do_reroll = not do_reroll

                if do_reroll:
                    cost = int(reroll_opt.get("cost", 1))
                    self._upgrade_rerolls_used += 1
                    self._last_upgrade_reroll_prev_best = best_prior
                    self._track("upgrade_reroll", reroll_key, wave=wave, bonus=-0.6 * (cost / max(1.0, float(gold))))
                    return reroll_opt
                else:
                    self._track("upgrade_reroll", keep_key, wave=wave, bonus=0.0)

            self._upgrade_rerolls_used = 0
            self._track("upgrade", best_opt["id"], wave=wave)
            if explore and card_learner is not None:
                card_learner.track_pick(
                    best_opt,
                    wave=wave,
                    run_stats=run_stats,
                    enemy_codex=enemy_codex,
                    fallback_weapon=self.active_weapon(),
                )
            return best_opt

        # ---- 4. Character selection: pure UCB1 (+ anti-lock-in re-exploration for Tier-4 chars) ----
        if explore:
            unseen = [o for o in options if table.get(o["id"], {}).get("pulls", 0) == 0]
            if unseen:
                chosen = random.choice(unseen)
                self._track(category, chosen["id"], wave=0)
                return chosen
            tot_c_pulls = sum(int(v.get("pulls", 0)) for v in table.values())
            max_c_share = (max((int(v.get("pulls", 0)) for v in table.values()), default=0) / tot_c_pulls) if tot_c_pulls > 0 else 0.0
            eff_eps = 0.18 if (category == "character" and max_c_share > 0.45) else self.epsilon
            if random.random() < eff_eps:
                chosen = random.choice(options)
                self._track(category, chosen["id"], wave=0)
                return chosen

        total_pulls = sum(int(v.get("pulls", 0)) for v in table.values()) + 1
        best_opt = options[0]
        best_score = -1e9
        for o in options:
            arm = table.get(o["id"])
            if not arm or arm.get("pulls", 0) == 0:
                score = 0.0
            else:
                pulls = float(arm["pulls"])
                mean_w = float(arm["total_wave"]) / pulls
                bonus = (self.c * math.sqrt(math.log(total_pulls) / pulls)) if explore else 0.0
                score = mean_w + bonus + random.uniform(0.0, 1e-4)
            if score > best_score:
                best_score = score
                best_opt = o
        self._track(category, best_opt["id"], wave=0)
        return best_opt

    def _track(self, category: str, arm_id: str, wave: int = 0, bonus: float = 0.0) -> None:
        if category in self.current_run_choices:
            self.current_run_choices[category].append((arm_id, int(wave), float(bonus)))

    def record_run(self, max_wave: int, run_reward: float, wave_returns: dict[int, float] | None = None) -> None:
        """Credit every decision using discounted future wave returns (removes survivorship bias!)."""
        mid_run_cats = {"upgrade", "upgrade_reroll", "crate_choice", "shop_item", "arch_item", "weapon_set"}
        wret = wave_returns or {}
        for cat, chosen_triples in self.current_run_choices.items():
            table = self.stats.setdefault(cat, {})
            earliest: dict[str, tuple[int, float]] = {}
            for arm_id, w_pick, bonus in chosen_triples:
                if arm_id not in earliest or w_pick < earliest[arm_id][0]:
                    earliest[arm_id] = (w_pick, bonus)
            for arm_id, (w_pick, bonus) in earliest.items():
                arm = table.setdefault(arm_id, {"pulls": 0, "total_wave": 0.0, "total_reward": 0.0, "best_wave": 0})
                if cat in mid_run_cats and w_pick > 0:
                    # Use discounted future-wave return if provided, else future waves survived + 2
                    base = float(wret[w_pick]) if w_pick in wret else float(max(0, max_wave - w_pick) + 2)
                    credit = base + bonus
                else:
                    # Punish character/weapon combos that die below Wave 7 harder (W1: -2.0 -> W6: +5.5 -> W7+: unchanged)
                    early_pen = max(0, 7 - int(max_wave)) * 0.5
                    credit = float(max_wave) - early_pen + bonus
                arm["pulls"] = int(arm["pulls"]) + 1
                arm["total_wave"] = float(arm["total_wave"]) + credit
                arm["total_reward"] = float(arm["total_reward"]) + float(run_reward)
                arm["best_wave"] = max(int(arm["best_wave"]), int(max_wave))
        self.current_run_choices = {cat: [] for cat in CATEGORIES}
        self._upgrade_rerolls_used = 0
        self._last_upgrade_reroll_prev_best = None
        self.save()

    def top_summary(self, category: str, k: int = 3) -> str:
        table = self.stats.get(category, {})
        if not table:
            return "none yet"
        ranked = sorted(
            table.items(),
            key=lambda kv: (kv[1]["total_wave"] / max(1, kv[1]["pulls"]), kv[1]["best_wave"]),
            reverse=True,
        )[:k]
        return ", ".join(
            f"{name}({v['total_wave']/max(1, v['pulls']):.1f}, n={int(v['pulls'])})"
            for name, v in ranked
        )
