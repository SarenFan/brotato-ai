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
    "char_item",
)
SPIKE_WAVES = {9, 11, 12, 14, 15, 17, 20}

RANGED_WEAPONS = (
    "smg", "pistol", "shotgun", "revolver", "slingshot", "crossbow",
    "shredder", "medical_gun", "minigun", "laser", "taser", "harpoon",
)
ELEMENTAL_WEAPONS = ("wand", "torch", "lightning", "taser", "icicle", "plank", "flamethrower")
ENGINEERING_WEAPONS = ("wrench", "screwdriver")
ENGINEERING_CHARS = ("character_engineer",)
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


def infer_archetype(weapons: list[str], fallback_weapon: str = "", character: str = "") -> str:
    ch = character.lower().strip()
    joined = " ".join(weapons).lower() if weapons else fallback_weapon.lower()
    if any(k in ch for k in ENGINEERING_CHARS) or any(k in joined for k in ENGINEERING_WEAPONS):
        return "engineering"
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
    if any(k in wid for k in ENGINEERING_WEAPONS) or "spawns a turret" in txt or "spawns a landmine" in txt:
        return "engineering"
    if any(k in wid for k in ELEMENTAL_WEAPONS) or "elemental" in txt:
        return "elemental"
    if any(k in wid for k in RANGED_WEAPONS) or "(ranged)" in txt:
        return "ranged"
    return "melee"


def compute_survival_deficit(wave: int, run_stats: dict[str, Any] | None) -> float:
    """Return normalized [0, 1] survival stat deficit (HP, Armor, Dodge, Healing) scaled all the way to Wave 20."""
    rs = run_stats or {}
    ch = str(rs.get("character", "")).lower()
    w = max(1, int(wave))
    max_hp = int(rs.get("max_hp", 15))
    armor = int(rs.get("armor", 0))
    dodge = int(rs.get("dodge", 0))
    life_steal = int(rs.get("life_steal", 0))
    hp_regen = int(rs.get("hp_regen", 0))

    target_hp = 20.0 + 3.5 * w
    target_arm = max(2.0, 0.9 * (w - 2))
    target_ddg = min(60.0, max(0.0, 3.8 * (w - 5)))
    target_heal = max(2.0, 0.8 * w)

    d_hp = max(0.0, min(1.0, (target_hp - max_hp) / max(15.0, target_hp)))
    d_arm = max(0.0, min(1.0, (target_arm - armor) / max(4.0, target_arm))) if w >= 4 else 0.0
    d_ddg = max(0.0, min(1.0, (target_ddg - dodge) / max(15.0, target_ddg))) if (w >= 7 and target_ddg > 0) else 0.0
    if ch == "character_golem":
        d_heal = 0.0
    else:
        eff_heal = max(0, hp_regen) + (0 if life_steal <= -50 else max(0, life_steal))
        d_heal = max(0.0, min(1.0, (target_heal - eff_heal) / max(3.0, target_heal))) if w >= 4 else 0.0
    return min(1.0, (d_hp * 1.2 + d_arm * 1.3 + d_ddg * 0.9 + d_heal * 0.9) / 3.8)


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
    arch = infer_archetype(equipped, fallback_weapon, character=str(rs.get("character", "")))
    tier = max(1, min(4, int(opt.get("tier", 1))))

    max_hp = int(rs.get("max_hp", 15))
    armor = int(rs.get("armor", 0))
    dodge = int(rs.get("dodge", 0))
    life_steal = int(rs.get("life_steal", 0))
    hp_regen = int(rs.get("hp_regen", 0))
    atk_spd = int(rs.get("attack_speed", 0))
    pct_dmg = int(rs.get("percent_damage", 0))
    speed = int(rs.get("speed", 0))
    next_wave = wave + 1
    is_spike = next_wave in SPIKE_WAVES

    score = 4.0

    # 1. Weapon matching, HIGHER-RARITY scaling (Tier 2/3/4), LEARNED set synergy tags, filling 6 slots
    if is_weapon:
        c_base = weapon_base_name(cid)
        c_arch = card_archetype(opt)
        tier_wep_bonus = {1: 0.0, 2: 1.0, 3: 2.2, 4: 3.6}.get(tier, 0.0)
        if c_base in equipped_bases:
            score += (4.5 if weapon_count < 6 else 3.4) + tier_wep_bonus
        elif c_arch == arch or weapon_count == 0:
            score += (2.5 if weapon_count < 6 else 1.1) + tier_wep_bonus * 0.85
        else:
            score -= 3.5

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
                        emp_mean = float(arm["total_wave"]) / float(arm["pulls"])
                        learned_b = max(-1.0, min(4.0, (emp_mean - 3.0) * 0.55))
                        m = 3.0
                        b = (m * prior_b + float(arm["pulls"]) * learned_b) / (m + float(arm["pulls"]))
                    else:
                        b = prior_b
                    if b > best_set_bonus:
                        best_set_bonus = b
            score += best_set_bonus

    # 2. Economy timing: Harvesting rocks early (W1-5), falls off hard late (W13-20)!
    if wave <= 5:
        if re.search(r"\+\d+\s*%?\s*harvesting", txt):
            score += 2.2
        if re.search(r"\+\d+\s*%?\s*xp gain", txt):
            score += 1.4
    elif wave >= 13 and (not is_weapon) and re.search(r"\+\d+\s*%?\s*harvesting", txt):
        has_combat_stat = bool(
            re.search(
                r"\+\d+\s*%?\s*(max hp|armor|dodge|attack speed|melee damage|ranged damage|elemental damage|engineering|crit chance)|\+\d+\s*%\s*damage\b",
                txt,
            )
        )
        if not has_combat_stat:
            score -= 2.6 if wave >= 16 else 1.8

    # 3. Continuous Wave 1 -> Wave 20 Defense (HP, Armor, Dodge, Sustain) & Multiplicative DPS Balance
    ch = str(rs.get("character", "")).lower()
    w_clamped = max(1, min(20, int(wave)))
    target_hp = 20.0 + 3.5 * w_clamped
    target_armor = max(2.0, 0.9 * (w_clamped - 2))
    target_dodge = min(60.0, max(0.0, 3.8 * (w_clamped - 5)))
    target_heal = max(2.0, 0.8 * w_clamped)
    target_atk_spd = min(70.0, 2.8 * w_clamped)
    target_pct_dmg = min(70.0, 2.5 * w_clamped)
    target_prim = 1.6 * w_clamped

    hp_gap = max(0.0, min(1.0, (target_hp - max_hp) / max(15.0, target_hp)))
    arm_gap = max(0.0, min(1.0, (target_armor - armor) / max(4.0, target_armor))) if w_clamped >= 4 else 0.0
    ddg_gap = max(0.0, min(1.0, (target_dodge - dodge) / max(15.0, target_dodge))) if (w_clamped >= 6 and target_dodge > 0) else 0.0
    no_lifesteal = (life_steal <= -50) or (ch == "character_golem")
    no_regen = (ch == "character_golem")
    eff_heal = (0 if no_regen else max(0, hp_regen)) + (0 if no_lifesteal else max(0, life_steal))
    heal_gap = max(0.0, min(1.0, (target_heal - eff_heal) / max(3.0, target_heal))) if (w_clamped >= 4 and not (no_lifesteal and no_regen)) else 0.0
    need_speed = speed < min(18, 2 + w_clamped // 2) and w_clamped >= 4
    dodge_capped = dodge >= 60

    if arch == "engineering":
        cur_prim = int(rs.get("engineering", 0))
    elif arch == "ranged":
        cur_prim = int(rs.get("ranged_damage", 0))
    elif arch == "elemental":
        cur_prim = int(rs.get("elemental_damage", 0))
    else:
        cur_prim = int(rs.get("melee_damage", 0))
    prim_gap = max(0.0, min(1.0, (target_prim - cur_prim) / max(6.0, target_prim)))
    aspd_gap = max(0.0, min(1.0, (target_atk_spd - atk_spd) / max(15.0, target_atk_spd)))
    pct_gap = max(0.0, min(1.0, (target_pct_dmg - pct_dmg) / max(15.0, target_pct_dmg)))

    if re.search(r"\+\d+\s*%?\s*attack speed", txt) and arch != "engineering":
        score += 1.8 + 1.8 * aspd_gap
    if re.search(r"\+\d+\s*%?\s*life steal", txt) and (not no_lifesteal) and arch != "engineering":
        fast_bonus = 0.5 if arch == "ranged" else 0.0
        score += 1.2 + 2.8 * heal_gap + fast_bonus
    if re.search(r"\+\d+\s*%?\s*hp regeneration", txt) and (not no_regen):
        slow_bonus = 0.5 if arch in ("melee", "engineering") else 0.0
        score += 1.2 + 2.8 * heal_gap + slow_bonus
    if re.search(r"\+\d+\s*%?\s*max hp", txt):
        score += 1.6 + 3.0 * hp_gap + (0.6 if is_spike else 0.0)
    if re.search(r"\+\d+\s*%?\s*armor", txt):
        score += 1.8 + 3.0 * arm_gap + (0.7 if is_spike else 0.0)
    if re.search(r"\+\d+\s*%?\s*dodge", txt) and not dodge_capped:
        score += 1.0 + 3.0 * ddg_gap
    if re.search(r"\+\d+\s*%\s*damage\b", txt) and arch != "engineering":
        score += 1.6 + 1.8 * pct_gap
    if re.search(r"\+\d+\s*%?\s*crit chance", txt) and arch != "engineering":
        score += 1.5
    if re.search(r"\+\d+\s*%?\s*speed\b", txt):
        score += 2.4 if need_speed else 1.2
    if re.search(r"\+\d+\s*%?\s*range\b", txt):
        score += 1.6 if arch == "melee" else 0.7
    if re.search(r"nullif|invulnerab|revive|extra life", txt):
        score += 2.8
    if re.search(r"pierc|bounce|ricochet|explod|explosion|burn|ignit|turret|landmine", txt):
        score += 1.8
    if re.search(r"tree|pickup range|crate", txt):
        score += 1.5
    elif wave <= 14 and re.search(r"piggy bank|coupon|gentle alien", txt):
        score += 1.5

    # 4. Primary damage stat synergy (scales continuously with Wave 1-20 DPS gap!)
    prim_boost = 2.0 + 1.8 * prim_gap
    if arch == "melee" and re.search(r"\+\d+\s*%?\s*melee damage", txt):
        score += prim_boost
    elif arch == "ranged" and re.search(r"\+\d+\s*%?\s*ranged damage", txt):
        score += prim_boost
    elif arch == "elemental" and re.search(r"\+\d+\s*%?\s*elemental damage", txt):
        score += prim_boost
    elif arch == "engineering" and re.search(r"\+\d+\s*%?\s*engineering", txt):
        score += prim_boost + 0.6
    # Builder keeps coherent equipped weapon scaling AND still values Engineering for its signature turret!
    if ch == "character_builder" and arch != "engineering":
        if re.search(r"\+\d+\s*%?\s*engineering", txt):
            score += 2.4
        if re.search(r"-\d+\s*%?\s*engineering", txt):
            score -= 2.2

    # 5. Trap penalties (now includes -Dodge so it never tanks Dodge to -26%!)
    for pat, pen in (
        (r"-\d+\s*%?\s*armor", -3.2 - 1.0 * arm_gap),
        (r"-\d+\s*%?\s*max hp", -2.6 - 1.0 * hp_gap),
        (r"-\d+\s*%?\s*dodge\b", -2.6 if (w_clamped >= 6 and dodge < target_dodge) else -1.4),
        (r"-\d+\s*%?\s*attack speed", -2.6 if arch != "engineering" else -0.4),
        (r"-\d+\s*%?\s*speed\b", -3.0 if need_speed else -1.8),
        (r"-\d+\s*%\s*damage\b", -2.2 if arch != "engineering" else -0.3),
    ):
        if re.search(pat, txt):
            score += pen
    if arch == "melee" and re.search(r"-\d+\s*%?\s*melee damage", txt):
        score -= 3.2
    elif arch == "ranged" and re.search(r"-\d+\s*%?\s*ranged damage", txt):
        score -= 3.2
    elif arch == "elemental" and re.search(r"-\d+\s*%?\s*elemental damage", txt):
        score -= 3.2
    elif arch == "engineering" and re.search(r"-\d+\s*%?\s*engineering", txt):
        score -= 3.5

    # 6. Higher-rarity bonus for all non-trap items (Tier 2/3/4 items carry bigger stats & unique passives!)
    if (not is_weapon) and score >= 3.2 and tier >= 2:
        score += {2: 0.7, 3: 1.8, 4: 3.0}.get(tier, 0.0)

    return max(0.0, min(12.5, score))


class BuildBandit:
    """Empirical-Bayes UCB1 bandit with learned combos, weapon sets, crate take/recycle, and level-up rerolls."""

    def __init__(self, path: Path = BANDIT_PATH, c: float = 2.2, epsilon: float = 0.12) -> None:
        self.path = path
        self.c = c
        self.epsilon = epsilon
        self.stats: dict[str, dict[str, dict[str, float]]] = {cat: {} for cat in CATEGORIES}
        self.current_run_choices: dict[str, list[tuple[str, int, float]]] = {cat: [] for cat in CATEGORIES}
        self._upgrade_rerolls_used = 0
        self._last_upgrade_reroll_prev_best: float | None = None
        self.last_character_id: str = ""
        self.w20_wins: int = 0
        # Per-wave running mean return G_w for wave-centered arch_item/shop_item credit (no early-vs-late bias!)
        self.wave_baseline: dict[str, dict[str, float]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for cat in CATEGORIES:
                if cat in data and isinstance(data[cat], dict):
                    self.stats[cat] = data[cat]
            meta = data.get("_meta")
            if isinstance(meta, dict):
                self.last_character_id = str(meta.get("last_character", ""))
                self.w20_wins = int(meta.get("w20_wins", 0))
            wb = data.get("_wave_baseline")
            if isinstance(wb, dict):
                self.wave_baseline = wb
            # Bootstrap/floor recency-weighted effective counts (Discounted UCB1) so stale arms never explode UCB
            for cat in ("character", "weapon", "char_weapon"):
                for arm in self.stats[cat].values():
                    p = float(arm.get("pulls", 0))
                    if p <= 0:
                        continue
                    if "eff_pulls" not in arm:
                        ep = min(p, 18.0)
                        mean_w = float(arm.get("total_wave", 0.0)) / p
                        arm["eff_pulls"] = ep
                        arm["eff_wave"] = mean_w * ep
                    else:
                        ep = float(arm["eff_pulls"])
                        floor_p = min(p, 1.5)
                        if ep < floor_p:
                            mean_w = (float(arm.get("eff_wave", 0.0)) / ep) if ep > 1e-6 else (float(arm.get("total_wave", 0.0)) / p)
                            arm["eff_pulls"] = floor_p
                            arm["eff_wave"] = mean_w * floor_p
        except Exception:
            pass

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = dict(self.stats)
        payload["_meta"] = {"last_character": self.last_character_id, "w20_wins": int(self.w20_wins)}
        payload["_wave_baseline"] = self.wave_baseline
        self.path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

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
        char_id = self.active_character() or str(rs.get("character", ""))
        arch = infer_archetype([str(w) for w in rs.get("weapons", [])], self.active_weapon(), character=char_id)
        prior = tactics_prior(
            card,
            wave=wave,
            run_stats=rs,
            fallback_weapon=self.active_weapon(),
            set_stats=self.stats.get("weapon_set"),
        )

        # 3-level Hierarchical Empirical Bayes: tactics_prior -> arch_item -> char_item (character x item combos!)
        pair_key = f"{arch}+{card['id']}"
        arch_tbl = self.stats.setdefault("arch_item", {})
        arm = arch_tbl.get(pair_key)
        pulls = float(arm["pulls"]) if arm else 0.0
        emp_sum = float(arm["total_wave"]) if arm else 0.0
        total_pulls = sum(int(v.get("pulls", 0)) for v in arch_tbl.values()) + 2
        arch_post = (2.0 * prior + emp_sum) / (2.0 + pulls)

        c_pulls = 0.0
        post = arch_post
        if char_id:
            char_tbl = self.stats.setdefault("char_item", {})
            c_arm = char_tbl.get(f"{char_id}+{card['id']}")
            if c_arm:
                c_pulls = float(c_arm["pulls"])
                c_sum = float(c_arm["total_wave"])
                post = (2.0 * arch_post + c_sum) / (2.0 + c_pulls)

        eff_n = pulls + c_pulls
        bonus = (0.7 * math.sqrt(math.log(total_pulls) / (eff_n + 1.0))) if explore else 0.0

        gold = max(1.0, float(rs.get("gold", 50)))
        price = float(card.get("price", 0))
        tier = max(1, min(4, int(card.get("tier", 1))))
        # Never penalize Tier 3/4 purple/red upgrades merely because they cost more gold!
        price_scale = 0.0 if tier >= 4 else (0.3 if tier == 3 else 1.0)
        price_pen = 0.55 * price_scale * min(1.5, price / gold)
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
            return max(0.0, blended)
        return bandit_score

    def track_shop_buy(self, item_id: str, run_stats: dict[str, Any] | None = None, wave: int = 1) -> None:
        rs = run_stats or {}
        char_id = self.active_character() or str(rs.get("character", ""))
        arch = infer_archetype([str(w) for w in rs.get("weapons", [])], self.active_weapon(), character=char_id)
        self._track("shop_item", item_id, wave=wave)
        self._track("arch_item", f"{arch}+{item_id}", wave=wave)
        if char_id:
            self._track("char_item", f"{char_id}+{item_id}", wave=wave)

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
            tot_eff = sum(float(v.get("eff_pulls", v.get("pulls", 0))) for v in pair_tbl.values()) + 2.0
            for o in options:
                g_arm = table.get(o["id"])
                if g_arm:
                    gp = max(1e-6, float(g_arm.get("eff_pulls", g_arm.get("pulls", 0))))
                    g_mean = float(g_arm.get("eff_wave", g_arm.get("total_wave", 0.0))) / gp
                else:
                    g_mean = 4.0
                p_arm = pair_tbl.get(f"{char_id}+{o['id']}") if char_id else None
                p_pulls = float(p_arm.get("eff_pulls", p_arm.get("pulls", 0))) if p_arm else 0.0
                p_sum = float(p_arm.get("eff_wave", p_arm.get("total_wave", 0.0))) if p_arm else 0.0
                m = 2.0
                post = (p_sum + m * g_mean) / (p_pulls + m)
                bonus = (self.c * math.sqrt(math.log(max(2.0, tot_eff)) / (p_pulls + 1.0))) if explore else 0.0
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

        # ---- 4. Character selection: 7-Run Fair Trial + 70/25/5 Tiered Sampling + STRICT no-back-to-back! ----
        cand_opts = options
        if explore and category == "character" and len(options) > 1 and self.last_character_id:
            non_repeat = [o for o in options if o["id"] != self.last_character_id]
            if non_repeat:
                cand_opts = non_repeat

        if explore and category == "character":
            # Guarantee every newly unlocked or under-tested character gets a fair 10-run trial (tests multiple weapons!)
            min_trial = 10
            under_trial = [o for o in cand_opts if int(table.get(o["id"], {}).get("pulls", 0)) < min_trial]
            if under_trial:
                min_p = min(int(table.get(o["id"], {}).get("pulls", 0)) for o in under_trial)
                least_tried = [o for o in under_trial if int(table.get(o["id"], {}).get("pulls", 0)) == min_p]
                chosen = random.choice(least_tried)
                self._track(category, chosen["id"], wave=0)
                return chosen
        elif explore:
            unseen = [o for o in cand_opts if table.get(o["id"], {}).get("pulls", 0) == 0]
            if unseen:
                chosen = random.choice(unseen)
                self._track(category, chosen["id"], wave=0)
                return chosen

        total_pulls = sum(float(v.get("eff_pulls", v.get("pulls", 0))) for v in table.values()) + 1.0
        scored_opts: list[tuple[float, dict[str, Any]]] = []
        for o in cand_opts:
            arm = table.get(o["id"])
            if not arm or float(arm.get("eff_pulls", arm.get("pulls", 0))) <= 1e-6:
                score = 0.0
            else:
                pulls = float(arm.get("eff_pulls", arm.get("pulls", 0)))
                mean_w = float(arm.get("eff_wave", arm.get("total_wave", 0.0))) / pulls
                bonus = (self.c * math.sqrt(math.log(max(2.0, total_pulls)) / (pulls + 1.0))) if explore else 0.0
                score = mean_w + bonus + random.uniform(0.0, 1e-4)
            scored_opts.append((score, o))
        scored_opts.sort(key=lambda pair: pair[0], reverse=True)

        if explore and category == "character" and len(scored_opts) > 1:
            # 70% Top-5 (Softmax weighted), 25% Ranks 6-15 (late bloomers), 5% Full tail (nothing ever exiled!)
            top5 = scored_opts[:5]
            mid10 = scored_opts[5:15]
            tail = scored_opts[15:]
            roll = random.random()
            if roll < 0.70 or not mid10:
                # Softmax temperature T=1.5 over Top-5 UCB scores
                max_s = top5[0][0]
                weights = [math.exp((sc - max_s) / 1.5) for sc, _ in top5]
                best_opt = random.choices([o for _, o in top5], weights=weights, k=1)[0]
            elif roll < 0.95 or not tail:
                best_opt = random.choice([o for _, o in mid10])
            else:
                best_opt = random.choice([o for _, o in tail])
        elif explore and random.random() < self.epsilon:
            best_opt = random.choice(cand_opts)
        else:
            best_opt = scored_opts[0][1]

        self._track(category, best_opt["id"], wave=0)
        return best_opt

    def _track(self, category: str, arm_id: str, wave: int = 0, bonus: float = 0.0) -> None:
        if category in self.current_run_choices:
            self.current_run_choices[category].append((arm_id, int(wave), float(bonus)))

    def record_run(
        self,
        max_wave: int,
        run_reward: float,
        wave_returns: dict[int, float] | None = None,
        won_run: bool = False,
    ) -> None:
        """Credit every decision using discounted returns, recency decay, and convex Wave-20 credit."""
        mid_run_cats = {"upgrade", "upgrade_reroll", "crate_choice", "shop_item", "arch_item", "char_item", "weapon_set"}
        wave_centered_cats = {"shop_item", "arch_item", "char_item", "upgrade"}
        recency_cats = {"character", "weapon", "char_weapon"}
        decay = 0.992
        wret = wave_returns or {}

        # Update per-wave baseline b(w) once per wave in this run (prior mean used for unbiased wave-centering)
        wave_means_prior: dict[int, float] = {}
        for w_int, raw_g in wret.items():
            wk = str(int(w_int))
            entry = self.wave_baseline.get(wk)
            if entry is None:
                self.wave_baseline[wk] = {"n": 1.0, "mean": float(raw_g)}
                wave_means_prior[int(w_int)] = float(raw_g)
            else:
                old_m = float(entry.get("mean", raw_g))
                n = float(entry.get("n", 1.0)) + 1.0
                lr = max(0.03, 1.0 / n)
                entry["n"] = n
                entry["mean"] = old_m * (1.0 - lr) + float(raw_g) * lr
                wave_means_prior[int(w_int)] = old_m

        # Gently decay old start-of-run arm weights (floored at >= 1.5 so skipped weak chars never explode UCB!)
        for rcat in recency_cats:
            for arm in self.stats.setdefault(rcat, {}).values():
                if "eff_pulls" in arm and float(arm.get("pulls", 0)) > 0:
                    old_ep = float(arm["eff_pulls"])
                    new_ep = max(min(float(arm["pulls"]), 1.5), old_ep * decay)
                    mean_w = (float(arm["eff_wave"]) / old_ep) if old_ep > 1e-6 else 0.0
                    arm["eff_pulls"] = new_ep
                    arm["eff_wave"] = mean_w * new_ep

        for cat, chosen_triples in self.current_run_choices.items():
            table = self.stats.setdefault(cat, {})
            earliest: dict[str, tuple[int, float]] = {}
            for arm_id, w_pick, bonus in chosen_triples:
                if arm_id not in earliest or w_pick < earliest[arm_id][0]:
                    earliest[arm_id] = (w_pick, bonus)
            for arm_id, (w_pick, bonus) in earliest.items():
                arm = table.setdefault(arm_id, {"pulls": 0, "total_wave": 0.0, "total_reward": 0.0, "best_wave": 0})
                if cat in wave_centered_cats and w_pick > 0 and w_pick in wret:
                    # Wave-centered item credit: 5.5 + (G_w - b(w)) so Wave 10 Purple items aren't penalized vs Wave 2 White!
                    b_w = wave_means_prior.get(w_pick, float(wret[w_pick]))
                    base = max(0.5, min(12.0, 5.5 + (float(wret[w_pick]) - b_w)))
                    credit = base + bonus
                elif cat in mid_run_cats and w_pick > 0:
                    base = float(wret[w_pick]) if w_pick in wret else float(max(0, max_wave - w_pick) + 2)
                    credit = base + bonus
                else:
                    # Convex Wave-20 credit: harsh below W7, quadratic boost above W10, +10 Wave-20 Victory jackpot!
                    mw = int(max_wave)
                    if mw < 7:
                        credit = float(mw) - (7 - mw) * 0.5 + bonus
                    elif mw <= 10:
                        credit = float(mw) + bonus
                    else:
                        credit = float(mw) + 0.10 * float((mw - 10) ** 2) + (10.0 if won_run else 0.0) + bonus
                arm["pulls"] = int(arm["pulls"]) + 1
                arm["total_wave"] = float(arm["total_wave"]) + credit
                arm["total_reward"] = float(arm["total_reward"]) + float(run_reward)
                arm["best_wave"] = max(int(arm["best_wave"]), int(max_wave))
                if cat in recency_cats:
                    arm["eff_pulls"] = float(arm.get("eff_pulls", 0.0)) + 1.0
                    arm["eff_wave"] = float(arm.get("eff_wave", 0.0)) + credit
        # Remember last played character so the next run strictly never repeats it back-to-back!
        finished_char = self.active_character()
        if finished_char:
            self.last_character_id = finished_char
        if won_run:
            self.w20_wins += 1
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
