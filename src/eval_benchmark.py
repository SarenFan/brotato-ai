"""Stage 04 Portfolio Evaluation & Ablation Benchmark Runner.

Two modes:
1. Offline Ablation Report (default, safe to run anytime):
       python src/eval_benchmark.py
   Generates `stages/04_eval/output/ablation-report.md` from all logged real-Brotato runs,
   telemetry, EnemyCodex, and BuildBandit eras.

2. Live Greedy 1.0x Benchmark (zero exploration noise, deterministic PPO, F8 panic-stop):
       python src/eval_benchmark.py --live --episodes 5 --mode ppo --speed 1.0
   Runs N complete hands-free Danger 0 episodes on real Brotato and writes
   `stages/04_eval/output/run-report.md`.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import time
import numpy as np
import torch

from build_bandit import BuildBandit
from card_value_net import CardLearner
from enemy_codex import EnemyCodex
from medal_clip import trigger_medal_clip
from play_live import ModCommandSender, ensure_brotato_launched, is_f8_pressed
from policies import ActorCritic, HeuristicPolicy, NUM_ACTIONS
from shop_agent import ShopAgent
from state_bridge import OBS_DIM, StateReceiver, packet_to_obs, validate_packet

ROOT = Path(__file__).resolve().parent.parent
TRAIN_OUT = ROOT / "stages" / "03_train" / "output"
EVAL_OUT = ROOT / "stages" / "04_eval" / "output"
DEFAULT_CKPT = TRAIN_OUT / "ppo_live.pt"


def generate_ablation_report() -> Path:
    """Generate a reproducible Markdown ablation & progression report from logged training runs."""
    log_csv = TRAIN_OUT / "live_training_log.csv"
    tel_csv = TRAIN_OUT / "run_telemetry.csv"
    codex_path = TRAIN_OUT / "enemy_codex.json"

    runs = list(csv.DictReader(log_csv.open(encoding="utf-8"))) if log_csv.exists() else []
    tel = list(csv.DictReader(tel_csv.open(encoding="utf-8"))) if tel_csv.exists() else []
    codex = EnemyCodex(path=codex_path)
    ppo_upd = 0
    if DEFAULT_CKPT.exists():
        d = torch.load(DEFAULT_CKPT, map_location="cpu", weights_only=True)
        ppo_upd = int(d.get("updates", 0))

    if not runs:
        raise FileNotFoundError(f"No runs found in {log_csv}")

    all_ws = [int(r["max_wave"]) for r in runs]
    bandit_meta_wins = 0
    bp = TRAIN_OUT / "build_bandit.json"
    if bp.exists():
        try:
            bandit_meta_wins = int(json.loads(bp.read_text(encoding="utf-8")).get("_meta", {}).get("w20_wins", 0))
        except Exception:
            pass
    w20_cx = codex.waves.get("20", {})
    w20_wins = max(bandit_meta_wins, max(0, int(w20_cx.get("runs", 0)) - int(w20_cx.get("deaths", 0))))
    eras = [
        ("1. Early Sim-to-Real Transfer (Runs 1–30)", runs[:30]),
        ("2. 177-Dim Radar + Shop DQN (Runs 287–346)", runs[286:346]),
        ("3. Multi-Char Exploration + EnemyCodex (Runs 347–726)", runs[346:726]),
        ("4. UCB Fix + Residual Dueling CardNet (Runs 727+)", runs[726:]),
        ("5. Latest 50 Runs Snapshot", runs[-50:]),
    ]

    lines = [
        "# Stage 04 — Hierarchical RL Ablation & Progression Report",
        "",
        f"- **Generated:** `{datetime.now().isoformat(timespec='seconds')}`",
        f"- **Total Real-Brotato Runs:** `{len(runs)}` | **PPO Updates:** `{ppo_upd}` | **All-Time Best Wave:** `W{max(all_ws)}` | **Wave 20 Reached:** `{sum(w >= 20 for w in all_ws)}` | **Wave 20 Wins:** `{w20_wins}`",
        "",
        "## 1. Era-by-Era Progression (Ablation Timeline)",
        "",
        "| Architecture Era | Runs | Mean Wave | Median | `<= W6` Deaths | `>= W10` Rate | `>= W12` Rate | Best Wave |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, sl in eras:
        if not sl:
            continue
        ws = [int(r["max_wave"]) for r in sl]
        n = len(ws)
        lines.append(
            f"| {label} | {n} | `{np.mean(ws):.2f}` | `{np.median(ws):.1f}` | "
            f"`{sum(w <= 6 for w in ws) / n * 100:.0f}%` | `{sum(w >= 10 for w in ws) / n * 100:.0f}%` | "
            f"`{sum(w >= 12 for w in ws) / n * 100:.0f}%` | **W{max(ws)}** |"
        )

    lines.extend([
        "",
        "![Learning Curve](learning_curve.svg)",
        "",
        "## 2. Self-Discovered Top Characters (BuildBandit, Last 100 Telemetry Runs)",
        "",
        "| Character | Runs | Mean Wave | `>= W10` | Best Wave |",
        "|---|---:|---:|---:|---:|",
    ])
    rec_tel = tel[-100:]
    by_char: dict[str, list[int]] = {}
    for r in rec_tel:
        ch = r["character"].replace("character_", "")
        by_char.setdefault(ch, []).append(int(r["max_wave"]))
    for ch, ws in sorted(by_char.items(), key=lambda kv: (len(kv[1]) >= 3, np.mean(kv[1])), reverse=True)[:10]:
        lines.append(f"| `{ch}` | {len(ws)} | `{np.mean(ws):.2f}` | {sum(w >= 10 for w in ws)} | W{max(ws)} |")

    max_cx_w = max((int(k) for k in codex.waves), default=20)
    lines.extend([
        "",
        f"## 3. Live Self-Learned Enemy Difficulty Profile (`EnemyCodex`, Waves 8–{max_cx_w})",
        "",
        "| Wave | Runs Seen | Death Rate | Avg / Max HP | Avg Dmg | Max Hit Taken | Peak Enemies | Peak Projectiles |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for k, v in sorted(codex.waves.items(), key=lambda kv: int(kv[0])):
        w_int = int(k)
        if w_int < 8:
            continue
        rn = max(1, int(v["runs"]))
        dr = int(v["deaths"]) / rn * 100.0
        lines.append(
            f"| **W{w_int}** | {rn} | `{dr:.0f}%` | `{v['avg_hp']:.1f}` / `{v['max_hp']:.0f}` | "
            f"`{v['avg_damage']:.1f}` | `{v['max_hit_taken']:.1f}` | `{v['peak_enemies']:.1f}` | `{v['peak_projectiles']:.1f}` |"
        )

    out_path = EVAL_OUT / "ablation-report.md"
    EVAL_OUT.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote Stage 04 ablation report -> {out_path}")
    return out_path


def run_live_greedy_benchmark(mode: str, ckpt: Path, episodes: int, speed: float, no_launch: bool) -> Path:
    """Run N hands-free greedy episodes on real Brotato and log Stage 04 run-report.md."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if mode == "ppo":
        model = ActorCritic(OBS_DIM, NUM_ACTIONS, hidden=128).to(device)
        data = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(data["model_state_dict"])
        model.eval()
        policy_fn = lambda obs: model.act(obs, deterministic=True)
    elif mode == "heuristic":
        heur = HeuristicPolicy()
        policy_fn = heur.act
    else:
        rng = np.random.default_rng()
        policy_fn = lambda _o: int(rng.integers(0, NUM_ACTIONS))

    if not no_launch:
        ensure_brotato_launched()

    rx = StateReceiver(timeout=0.05)
    tx = ModCommandSender()
    bandit = BuildBandit()
    shop_agent = ShopAgent(device=device)
    enemy_codex = EnemyCodex()
    card_learner = CardLearner(device=device)

    results: list[dict] = []
    infer_times: list[float] = []
    run_active = False
    run_max_wave = 0
    run_start_t = time.perf_counter()
    last_rstats: dict = {}
    last_pick_t = 0.0
    prev_hp = 1.0
    prev_max_hp = 1.0
    w20_clipped_this_run = False

    print(f"Starting Stage 04 Live Greedy Benchmark: mode={mode}, episodes={episodes}, speed={speed}x (Press F8 to stop)")
    try:
        while len(results) < episodes:
            if is_f8_pressed():
                print("\n[F8] Panic-stop triggered during benchmark.")
                break
            pkt, _ = rx.recv_latest()
            if pkt is None or validate_packet(pkt):
                continue

            cur_mode = pkt.get("mode", "menu")
            wave = int(pkt.get("wave", 0))
            rstats = pkt.get("run_stats", {}) or {}
            if rstats.get("character") or rstats.get("weapons"):
                last_rstats = rstats

            if cur_mode != "combat" and (not w20_clipped_this_run):
                won_clip = bool(rstats.get("run_won", False) or last_rstats.get("run_won", False))
                if (not won_clip) and run_active and run_max_wave >= 20 and (prev_hp / max(1.0, prev_max_hp)) > 0.05:
                    won_clip = True
                if won_clip:
                    w20_clipped_this_run = True
                    ch_lbl = str(last_rstats.get("character", "")).replace("character_", "") or "unknown"
                    trigger_medal_clip(reason=f"Wave 20 cleared ({ch_lbl})")

            if run_active and cur_mode == "dead":
                run_active = False
                won = bool(rstats.get("run_won", False) or last_rstats.get("run_won", False))
                if (not won) and run_max_wave >= 20 and (prev_hp / max(1.0, prev_max_hp)) > 0.05:
                    won = True
                if won and (not w20_clipped_this_run):
                    w20_clipped_this_run = True
                    ch_lbl = str(last_rstats.get("character", "")).replace("character_", "") or "unknown"
                    trigger_medal_clip(reason=f"Wave 20 cleared ({ch_lbl})")
                dur = time.perf_counter() - run_start_t
                ep_rec = {
                    "ep": len(results) + 1,
                    "wave": max(1, run_max_wave),
                    "won": won,
                    "character": str(last_rstats.get("character", "")).replace("character_", ""),
                    "hp": int(last_rstats.get("max_hp", 0)),
                    "armor": int(last_rstats.get("armor", 0)),
                    "dodge": int(last_rstats.get("dodge", 0)),
                    "weapons": len(last_rstats.get("weapons", [])),
                    "dur_s": round(dur, 1),
                }
                results.append(ep_rec)
                print(
                    f"  [EVAL {ep_rec['ep']}/{episodes}] W{ep_rec['wave']} {'WIN!' if won else ''} "
                    f"| {ep_rec['character']} | hp={ep_rec['hp']} arm={ep_rec['armor']} ddg={ep_rec['dodge']}% wep={ep_rec['weapons']} ({ep_rec['dur_s']}s)"
                )
                run_max_wave = 0
                run_start_t = time.perf_counter()
                last_rstats = {}
                w20_clipped_this_run = False

            action = 0
            if cur_mode == "combat":
                if not run_active and run_max_wave == 0:
                    run_start_t = time.perf_counter()
                if wave == 1:
                    w20_clipped_this_run = False
                    if run_max_wave >= 2:
                        run_max_wave = 0
                        run_start_t = time.perf_counter()
                run_active = True
                run_max_wave = max(run_max_wave, wave)
                p_cur = pkt.get("player", {}) or {}
                prev_hp = float(p_cur.get("hp", prev_hp))
                prev_max_hp = max(1.0, float(p_cur.get("max_hp", prev_max_hp)))
                t0 = time.perf_counter()
                obs = np.asarray(packet_to_obs(pkt), dtype=np.float32)
                action = policy_fn(obs)
                infer_times.append((time.perf_counter() - t0) * 1000.0)
            else:
                now_t = time.perf_counter()
                if cur_mode == "shop":
                    sstate = pkt.get("shop_state", {}) or {}
                    if sstate and (now_t - last_pick_t) >= 0.55:
                        last_pick_t = now_t
                        act, sidx, _ = shop_agent.decide(
                            sstate, rstats or last_rstats, bandit, wave=max(1, run_max_wave), explore=False,
                            card_learner=card_learner, enemy_codex=enemy_codex,
                        )
                        tx.send_shop_action(act, sidx)
                else:
                    ui_cat = pkt.get("ui_category", "")
                    ui_opts = pkt.get("ui_options", [])
                    if ui_cat and ui_opts and (now_t - last_pick_t) >= 0.55:
                        last_pick_t = now_t
                        choice = bandit.select(
                            ui_cat, ui_opts, explore=False, wave=max(1, run_max_wave), run_stats=rstats or last_rstats,
                            card_learner=card_learner, enemy_codex=enemy_codex,
                        )
                        tx.send_ui_pick(ui_cat, int(choice["idx"]))

            tx.send_move(action, auto_ui=True, time_scale=speed, bandit_ui=True)
    except KeyboardInterrupt:
        print("\nBenchmark interrupted.")
    finally:
        tx.send_stop()
        tx.close()
        rx.close()

    p95_ms = float(np.percentile(infer_times, 95)) if infer_times else 0.0
    ws = [r["wave"] for r in results] or [0]
    lines = [
        "# Stage 04 — Live Greedy Evaluation Run Report",
        "",
        f"- **Timestamp:** `{datetime.now().isoformat(timespec='seconds')}`",
        f"- **Policy:** `{mode}` (`{ckpt.name}`), `explore=False`, `speed={speed}x`",
        f"- **Episodes Completed:** `{len(results)}` | **Mean Wave:** `{np.mean(ws):.2f}` | **Best Wave:** `W{max(ws)}` | **Wave 20 Wins:** `{sum(r['won'] for r in results)}`",
        f"- **Inference Latency (p95):** `{p95_ms:.3f} ms`",
        "",
        "| Episode | Wave | Result | Character | Max HP | Armor | Dodge | Weapons | Wall Time |",
        "|---:|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['ep']} | **W{r['wave']}** | {'WIN' if r['won'] else 'Died'} | `{r['character']}` | "
            f"{r['hp']} | {r['armor']} | {r['dodge']}% | {r['weapons']}/6 | {r['dur_s']}s |"
        )
    out_path = EVAL_OUT / "run-report.md"
    EVAL_OUT.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote Stage 04 live run report -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 04 Ablation Report & Live Greedy Benchmark.")
    parser.add_argument("--live", action="store_true", help="Run live hands-free greedy episodes on real Brotato.")
    parser.add_argument("--episodes", type=int, default=5, help="Number of live episodes (default 5).")
    parser.add_argument("--mode", choices=["ppo", "heuristic", "random"], default="ppo")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--no-launch", action="store_true")
    args = parser.parse_args()

    if args.live:
        run_live_greedy_benchmark(args.mode, args.ckpt, args.episodes, args.speed, args.no_launch)
    else:
        generate_ablation_report()


if __name__ == "__main__":
    main()
