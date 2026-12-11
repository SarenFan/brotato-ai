"""One-command CLI dashboard to inspect live Brotato RL training progress and learner stats.

Usage:
    python src/check_stats.py
    python src/check_stats.py --recent 50
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
from pathlib import Path
import numpy as np
import torch

from build_bandit import BuildBandit
from card_value_net import CardLearner, STATE_FEAT_DIM
from enemy_codex import EnemyCodex
from shop_agent import SHOP_ACTION_NAMES, ShopAgent

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "stages" / "03_train" / "output"
LOG_CSV = OUT / "live_training_log.csv"
TEL_CSV = OUT / "run_telemetry.csv"
PPO_CKPT = OUT / "ppo_live.pt"


def _era_line(label: str, rows: list[dict[str, str]]) -> str:
    ws = [int(r["max_wave"]) for r in rows]
    n = len(ws)
    return (
        f"  {label:18s} (n={n:3d}): mean={np.mean(ws):5.2f} med={np.median(ws):4.1f} "
        f"<=W6={sum(w <= 6 for w in ws) / n * 100:4.0f}% >=W10={sum(w >= 10 for w in ws) / n * 100:4.0f}% "
        f">=W12={sum(w >= 12 for w in ws) / n * 100:4.0f}% >=W15={sum(w >= 15 for w in ws) / n * 100:4.0f}% "
        f"W20={sum(w >= 20 for w in ws):2d} max=W{max(ws):2d}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect live Brotato Hierarchical RL stats.")
    parser.add_argument("--recent", type=int, default=50, help="Window size for recent telemetry breakdown (default 50).")
    args = parser.parse_args()

    if not LOG_CSV.exists():
        print(f"No training log found yet at {LOG_CSV}")
        return

    runs = list(csv.DictReader(LOG_CSV.open(encoding="utf-8")))
    tel = list(csv.DictReader(TEL_CSV.open(encoding="utf-8"))) if TEL_CSV.exists() else []
    ppo_upd = 0
    if PPO_CKPT.exists():
        d = torch.load(PPO_CKPT, map_location="cpu", weights_only=True)
        ppo_upd = int(d.get("updates", 0))

    all_ws = [int(r["max_wave"]) for r in runs]
    bandit = BuildBandit()
    codex = EnemyCodex()
    w20_cx = codex.waves.get("20", {})
    w20_wins = max(
        int(getattr(bandit, "w20_wins", 0)),
        max(0, int(w20_cx.get("runs", 0)) - int(w20_cx.get("deaths", 0))),
    )
    print(
        f"=== BROTATO AI STATUS | runs={len(runs)} | ppo_updates={ppo_upd} "
        f"| best=W{max(all_ws)} | W20_reached={sum(w >= 20 for w in all_ws)} | W20_wins={w20_wins} ==="
    )
    if len(runs) >= 30:
        print(_era_line("First 30", runs[:30]))
    if len(runs) >= 100:
        print(_era_line("Last 100", runs[-100:]))
    if len(runs) >= args.recent:
        print(_era_line(f"Last {args.recent}", runs[-args.recent :]))
    if len(runs) >= 25:
        print(_era_line("Last 25", runs[-25:]))

    if tel:
        rec = tel[-args.recent :]
        w8p = [r for r in rec if int(r["max_wave"]) >= 8]
        avg = lambda arr, k: float(np.mean([float(r[k]) for r in arr])) if arr else 0.0
        print(f"\n=== RECENT BUILD TELEMETRY (last {len(rec)} runs, W8+ n={len(w8p)}) ===")
        if w8p:
            print(
                f"  W8+ avg stats : hp={avg(w8p, 'max_hp'):4.1f} arm={avg(w8p, 'armor'):4.1f} ddg={avg(w8p, 'dodge'):4.1f}% "
                f"ls={avg(w8p, 'life_steal'):5.1f} reg={avg(w8p, 'hp_regen'):4.1f} wep={avg(w8p, 'weapons_count'):3.1f} "
                f"shop_kept={avg(rec, 'gold_unspent'):4.1f}g"
            )
        consec = sum(1 for i in range(1, len(rec)) if rec[i]["character"] == rec[i - 1]["character"])
        c_cnt = collections.Counter(r["character"] for r in rec)
        print(f"  Characters    : {len(c_cnt)} distinct | back-to-back repeats={consec}/{max(1, len(rec) - 1)}")
        for ch, cnt in c_cnt.most_common(8):
            cws = [int(r["max_wave"]) for r in rec if r["character"] == ch]
            print(f"    {ch.replace('character_', ''):16s}: n={cnt:2d}  mean={np.mean(cws):5.2f}  >=W10={sum(w >= 10 for w in cws):2d}  max=W{max(cws):2d}")

    chars = bandit.stats.get("character", {})
    if chars:
        tot = sum(float(v.get("eff_pulls", v.get("pulls", 0))) for v in chars.values()) + 1.0
        lt10 = sum(1 for v in chars.values() if int(v.get("pulls", 0)) < 10)
        ranked = sorted(
            [
                (
                    k.replace("character_", ""),
                    float(v.get("eff_wave", v.get("total_wave", 0.0))) / max(1e-6, float(v.get("eff_pulls", v.get("pulls", 1)))),
                    (float(v.get("eff_wave", v.get("total_wave", 0.0))) / max(1e-6, float(v.get("eff_pulls", v.get("pulls", 1)))))
                    + bandit.c * math.sqrt(math.log(max(2.0, tot)) / (float(v.get("eff_pulls", v.get("pulls", 1))) + 1.0)),
                    int(v.get("pulls", 0)),
                    int(v.get("best_wave", 0)),
                )
                for k, v in chars.items()
            ],
            key=lambda r: r[2],
            reverse=True,
        )
        print(f"\n=== TOP-8 CHARACTER UCB LEADERBOARD (unlocked={len(chars)}, in_10run_trial={lt10}) ===")
        for idx, (name, em, ucb, raw_p, bw) in enumerate(ranked[:8], 1):
            print(f"  {idx:2d}. {name:16s} eff_mean={em:5.2f}  ucb={ucb:5.2f}  pulls={raw_p:3d}  best=W{bw:2d}")

    shop = ShopAgent(device=torch.device("cpu"))
    cn = CardLearner(device=torch.device("cpu"))
    print(f"\n=== LEARNERS | ShopQNet(upd={shop.updates}, rep={len(shop.rep_a)}) | CardNet(upd={cn.updates}, a={cn.blend_alpha:.2f}, rep={len(cn.rep_y)}) ===")
    if len(shop.rep_a) > 0:
        cnts = collections.Counter(int(a) for a in shop.rep_a[-500:])
        print("  Shop last 500 :", {SHOP_ACTION_NAMES[k]: v for k, v in sorted(cnts.items())})
    if len(cn.rep_y) > 0:
        tiers = cn.rep_x[:, STATE_FEAT_DIM + 1] * 4.0
        is_wep = cn.rep_x[:, STATE_FEAT_DIM]
        t_parts = []
        for t in (1, 2, 3, 4):
            m = np.abs(tiers - t) < 0.1
            if m.any():
                t_parts.append(f"T{t}={int(m.sum())}(w={int((m & (is_wep > 0.5)).sum())})")
        print("  CardNet tiers :", ", ".join(t_parts))
        probe_rs = {
            "character": "character_cryptid", "gold": 100, "weapons": ["weapon_claw_2"] * 6, "weapon_sets": ["set_precise"] * 6,
            "max_hp": 48, "armor": 4, "dodge": 4, "life_steal": 0, "hp_regen": 10,
            "attack_speed": 20, "melee_damage": 10, "ranged_damage": 0, "elemental_damage": 0,
            "percent_damage": 15, "speed": 6, "crit_chance": 8, "harvesting": 10, "luck": 5,
        }
        print("  Stat Needs W14:", cn.explain_lacking_stats(14, probe_rs, codex, top_k=5))

    if codex.waves:
        print(f"\n=== ENEMY CODEX (waves={len(codex.waves)}, species={len(codex.enemies_by_type)}) — LATEST WAVES ===")
        for k, v in sorted(codex.waves.items(), key=lambda kv: int(kv[0]))[-8:]:
            rn = max(1, int(v["runs"]))
            print(
                f"  W{int(k):2d} (n={rn:3d}, death={int(v['deaths']) / rn * 100:4.0f}%): "
                f"hp={v['avg_hp']:5.1f}/{v['max_hp']:4.0f} dmg={v['avg_damage']:4.1f} hit={v['max_hit_taken']:4.1f} "
                f"E={v['peak_enemies']:4.1f} P={v['peak_projectiles']:4.1f}"
            )


if __name__ == "__main__":
    main()
