"""Online PyTorch PPO trainer that trains directly on REAL Brotato at 4x-6x speed!

- Automatically launches Brotato.exe if not already running.
- Accelerates real Brotato combat via Godot's `Engine.time_scale` (default 4.0x).
- Automatically handles menus, build selection, level-up upgrades, shop, and death restarts.
- Runs a PyTorch PPO update on GPU every `--rollout` combat frames (default 1024).
- Saves checkpoints to `stages/03_train/output/ppo_live.pt` and logs every run to
  `stages/03_train/output/live_training_log.csv` for plotting your learning curve.
- Press F8 (or Ctrl+C) anytime to save progress, reset game speed to 1.0x, and exit cleanly.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from build_bandit import BuildBandit
from card_value_net import CardLearner
from enemy_codex import EnemyCodex
from medal_clip import trigger_medal_clip
from play_live import ACTION_NAMES, ModCommandSender, ensure_brotato_launched, is_f8_pressed
from policies import ActorCritic, NUM_ACTIONS
from shop_agent import ShopAgent, compute_discounted_wave_returns
from state_bridge import OBS_DIM, StateReceiver, packet_to_obs, validate_packet
from train_ppo import bc_warmstart

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "stages" / "03_train" / "output"
LIVE_CKPT = OUT_DIR / "ppo_live.pt"
SIM_CKPT = OUT_DIR / "ppo_brotato.pt"
LOG_CSV = OUT_DIR / "live_training_log.csv"
TELEMETRY_CSV = OUT_DIR / "run_telemetry.csv"


def append_telemetry(run_id: int, max_wave: int, rstats: dict, shop_gold_left: int | None = None) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    new_file = not TELEMETRY_CSV.exists()
    with TELEMETRY_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["run_id", "timestamp", "max_wave", "character", "weapons_count", "max_hp", "armor", "dodge", "life_steal", "hp_regen", "gold_unspent"])
        w.writerow([
            run_id,
            datetime.now().isoformat(timespec="seconds"),
            max_wave,
            rstats.get("character", ""),
            len(rstats.get("weapons", [])),
            rstats.get("max_hp", 0),
            rstats.get("armor", 0),
            rstats.get("dodge", 0),
            rstats.get("life_steal", 0),
            rstats.get("hp_regen", 0),
            int(shop_gold_left) if shop_gold_left is not None else rstats.get("gold", 0),
        ])


def append_run_log(run_id: int, updates: int, max_wave: int, frames: int, reward: float) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    new_file = not LOG_CSV.exists()
    with LOG_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["run_id", "timestamp", "ppo_updates", "max_wave", "combat_frames", "run_reward"])
        w.writerow([run_id, datetime.now().isoformat(timespec="seconds"), updates, max_wave, frames, f"{reward:.2f}"])


def ppo_update(
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    buf_obs: np.ndarray,
    buf_act: np.ndarray,
    buf_logp: np.ndarray,
    buf_rew: np.ndarray,
    buf_done: np.ndarray,
    buf_val: np.ndarray,
    last_val: float,
) -> tuple[float, float]:
    gamma = 0.99
    gae_lambda = 0.95
    clip_eps = 0.2
    ent_coef = 0.02
    vf_coef = 0.5
    n = len(buf_rew)

    adv = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(n)):
        nonterminal = 1.0 - buf_done[t]
        nv = last_val if t == n - 1 else buf_val[t + 1]
        delta = buf_rew[t] + gamma * nv * nonterminal - buf_val[t]
        last_gae = delta + gamma * gae_lambda * nonterminal * last_gae
        adv[t] = last_gae
    returns = adv + buf_val

    t_obs = torch.as_tensor(buf_obs, dtype=torch.float32, device=device)
    t_act = torch.as_tensor(buf_act, dtype=torch.int64, device=device)
    t_old_logp = torch.as_tensor(buf_logp, dtype=torch.float32, device=device)
    t_adv = torch.as_tensor(adv, dtype=torch.float32, device=device)
    t_adv = (t_adv - t_adv.mean()) / (t_adv.std() + 1e-8)
    t_ret = torch.as_tensor(returns, dtype=torch.float32, device=device)

    idxs = np.arange(n)
    last_loss, last_ent = 0.0, 0.0
    for _ in range(4):
        np.random.shuffle(idxs)
        for start in range(0, n, 128):
            mb = idxs[start : start + 128]
            logits, val = model(t_obs[mb])
            dist = Categorical(logits=logits)
            new_logp = dist.log_prob(t_act[mb])
            ent = dist.entropy().mean()

            ratio = torch.exp(new_logp - t_old_logp[mb])
            surr1 = ratio * t_adv[mb]
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * t_adv[mb]
            pg_loss = -torch.min(surr1, surr2).mean()
            vf_loss = 0.5 * ((val - t_ret[mb]) ** 2).mean()
            loss = pg_loss + vf_coef * vf_loss - ent_coef * ent

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            last_loss = float(loss.item())
            last_ent = float(ent.item())
    return last_loss, last_ent


def main() -> None:
    parser = argparse.ArgumentParser(description="Online PPO training directly on real Brotato (F8 to stop).")
    parser.add_argument("--speed", type=float, default=4.0, help="Godot Engine.time_scale on early waves (default 4.0).")
    parser.add_argument("--late-speed", type=float, default=2.0, help="Adaptive Engine.time_scale on late waves >= --late-wave (default 2.0).")
    parser.add_argument("--late-wave", type=int, default=11, help="Wave threshold to switch to --late-speed for tighter boss dodging (default 11).")
    parser.add_argument("--rollout", type=int, default=1024, help="Min combat frames per end-of-wave PPO update (default 1024).")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--fresh", action="store_true", help="Ignore existing checkpoints and train from scratch.")
    parser.add_argument("--no-launch", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ActorCritic(OBS_DIM, NUM_ACTIONS, hidden=128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    updates_done = 0
    run_id = 0
    best_wave_ever = 0
    loaded = False
    if not args.fresh and LIVE_CKPT.exists():
        data = torch.load(LIVE_CKPT, map_location=device, weights_only=True)
        if data.get("obs_dim") == OBS_DIM:
            model.load_state_dict(data["model_state_dict"])
            updates_done = int(data.get("updates", 0))
            run_id = int(data.get("runs", 0))
            best_wave_ever = int(data.get("best_wave", 0))
            loaded = True
            print(f"Resumed live PPO checkpoint: {LIVE_CKPT} (obs_dim={OBS_DIM}, updates={updates_done}, runs={run_id}, best_wave={best_wave_ever})")
        else:
            print(f"Skipping older {LIVE_CKPT.name} (obs_dim={data.get('obs_dim')} != {OBS_DIM}).")
    if not loaded and not args.fresh and SIM_CKPT.exists():
        data = torch.load(SIM_CKPT, map_location=device, weights_only=True)
        if data.get("obs_dim") == OBS_DIM:
            model.load_state_dict(data["model_state_dict"])
            loaded = True
            print(f"Warm-started from sim PPO checkpoint: {SIM_CKPT} (obs_dim={OBS_DIM})")
    if not loaded:
        print(f"Running quick 177-dim BC warm-start before live Brotato PPO...")
        bc_warmstart(model, device, samples=16_000, seed=42)

    if not args.no_launch:
        ensure_brotato_launched()

    rx = StateReceiver(timeout=0.05)
    tx = ModCommandSender()
    bandit = BuildBandit()
    shop_agent = ShopAgent(device=device)
    enemy_codex = EnemyCodex()
    card_learner = CardLearner(device=device)
    last_pick_time = 0.0
    last_pick_key: tuple[str, str] = ("", "")
    same_pick_streak = 0
    screen_blacklist: set[str] = set()
    last_ui_scene = ""
    last_run_stats: dict = {}
    print(
        f"Live Hierarchical RL active on {device} (PPO + Combo Bandit + ShopQNet upd={shop_agent.updates} "
        f"+ CardNet upd={card_learner.updates} a={card_learner.blend_alpha:.2f} "
        f"+ EnemyCodex w={len(enemy_codex.waves)} sp={len(enemy_codex.enemies_by_type)}) "
        f"| speed={args.speed}x (W{args.late_wave}+ -> {args.late_speed}x) | rollout={args.rollout} (end-of-wave) | Press F8 to stop & save!"
    )

    # Allocate 2x rollout capacity so PPO updates run cleanly BETWEEN waves (zero mid-bullet-swarm pauses!)
    buf_cap = max(args.rollout * 2, 2048)
    buf_obs = np.zeros((buf_cap, OBS_DIM), dtype=np.float32)
    buf_act = np.zeros(buf_cap, dtype=np.int64)
    buf_logp = np.zeros(buf_cap, dtype=np.float32)
    buf_rew = np.zeros(buf_cap, dtype=np.float32)
    buf_done = np.zeros(buf_cap, dtype=np.float32)
    buf_val = np.zeros(buf_cap, dtype=np.float32)
    ptr = 0

    in_combat = False
    run_active = False
    wave_pending_close = False
    last_end_hp_ratio: float = 0.5
    last_wave_hits_taken: int = 0
    prev_hp: float | None = None
    prev_max_hp: float = 20.0
    prev_mats: int | None = None
    prev_pos: tuple[float, float] | None = None
    prev_fruit_dist: float | None = None
    prev_crate_dist: float | None = None
    prev_crate_count: int = 0
    corner_streak: int = 0
    wave_hits_taken: int = 0
    prev_wave: int = 0
    run_max_wave = 0
    run_frames = 0
    run_reward = 0.0
    wave_outcomes: list[tuple[int, bool, float]] = []
    w20_clipped_this_run = False
    last_print = 0.0

    def save_ckpt() -> None:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "obs_dim": OBS_DIM,
                "act_dim": NUM_ACTIONS,
                "updates": updates_done,
                "runs": run_id,
                "best_wave": best_wave_ever,
            },
            LIVE_CKPT,
        )

    try:
        while True:
            if is_f8_pressed():
                print("\n[F8] Panic-stop triggered! Saving checkpoint and resetting game speed to 1.0x.")
                break

            pkt, _ = rx.recv_latest()
            if pkt is None:
                continue
            if validate_packet(pkt):
                continue

            mode = pkt.get("mode", "menu")
            wave = int(pkt.get("wave", 0))
            rstats = pkt.get("run_stats", {}) or {}
            if rstats.get("character") or rstats.get("weapons"):
                last_run_stats = rstats
            p = pkt["player"]
            hp = float(p.get("hp", 0.0))
            max_hp = max(1.0, float(p.get("max_hp", 1.0)))
            mats = int(p.get("materials", 0))

            # Fresh Wave 1 safety guard: if a new run ever starts without seeing EndRun, clear stale run state!
            if mode == "combat" and wave == 1:
                w20_clipped_this_run = False
                if run_max_wave >= 2:
                    run_max_wave = 0
                    run_frames = 0
                    run_reward = 0.0
                    prev_wave = 0
                    wave_outcomes = []
                    wave_pending_close = False

            # Freeze end-of-wave combat snapshot when leaving combat (survives transient unlock popups!)
            if in_combat and mode != "combat":
                in_combat = False
                last_end_hp_ratio = (prev_hp / max(1.0, prev_max_hp)) if prev_hp is not None else 0.5
                last_wave_hits_taken = wave_hits_taken
                prev_hp = None
                prev_mats = None
                prev_pos = None
                prev_fruit_dist = None
                prev_crate_dist = None
                prev_crate_count = 0
                corner_streak = 0
                wave_hits_taken = 0

            # One-shot Wave 20 Medal clip trigger (catches RunData.is_run_won() or surviving W20 even before EndRun!)
            if mode != "combat" and (not w20_clipped_this_run):
                won_clip = bool(rstats.get("run_won", False) or last_run_stats.get("run_won", False))
                if (not won_clip) and run_active and max(prev_wave, run_max_wave) >= 20 and last_end_hp_ratio > 0.05:
                    won_clip = True
                if won_clip:
                    w20_clipped_this_run = True
                    ch_lbl = str(last_run_stats.get("character", "")).replace("character_", "") or "unknown"
                    trigger_medal_clip(reason=f"Wave 20 cleared ({ch_lbl})")

            # Wave clear closeout (survives combat -> ChallengeCompletedUI popup -> level_up/shop!)
            if wave_pending_close and mode in ("level_up", "shop"):
                wave_pending_close = False
                if ptr > 0:
                    clear_r = 5.0 + 0.5 * max(1, prev_wave) + (2.0 if last_wave_hits_taken == 0 else 0.0)
                    buf_rew[ptr - 1] += clear_r
                    buf_done[ptr - 1] = 1.0
                    run_reward += clear_r
                if prev_wave > 0:
                    wave_outcomes.append((prev_wave, True, last_end_hp_ratio))
                    enemy_codex.finish_wave(prev_wave, cleared=True)
                if ptr >= args.rollout:
                    tx.send_move(0, auto_ui=True, time_scale=1.0, bandit_ui=True)
                    loss, ent = ppo_update(
                        model, optimizer, device,
                        buf_obs[:ptr], buf_act[:ptr], buf_logp[:ptr], buf_rew[:ptr], buf_done[:ptr], buf_val[:ptr],
                        0.0,
                    )
                    updates_done += 1
                    used_n = ptr
                    ptr = 0
                    save_ckpt()
                    print(
                        f"  *** PPO UPDATE #{updates_done} (between-wave, n={used_n}) | loss={loss:.3f} "
                        f"| entropy={ent:.3f} | best_wave={best_wave_ever} | saved -> {LIVE_CKPT.name} ***"
                    )

            # Run closeout on EndRun/RetryWave (works for combat->dead, combat->popup->dead, and combat->level_up->dead!)
            if run_active and mode == "dead":
                end_w = max(1, prev_wave, run_max_wave)
                won_run = bool(rstats.get("run_won", False) or last_run_stats.get("run_won", False))
                if (not won_run) and end_w >= 20 and last_end_hp_ratio > 0.05:
                    won_run = True
                if ptr > 0:
                    if won_run:
                        # Wave 20 Boss Victory jackpot (avoid double wave-clear bonus if level_up already paid it)
                        win_r = (35.0 if wave_pending_close else 20.0) + (2.0 if (wave_pending_close and last_wave_hits_taken == 0) else 0.0)
                        buf_rew[ptr - 1] += win_r
                        buf_done[ptr - 1] = 1.0
                        run_reward += win_r
                    elif wave_pending_close:
                        # Tiered PPO death penalty: harsh below W7 (W1=-10.1..W6=-5.85), -5.0 W7-13, -3.5 W14-19
                        if end_w < 7:
                            death_pen = 5.0 + (7 - end_w) * 0.85
                        elif end_w <= 13:
                            death_pen = 5.0
                        else:
                            death_pen = 3.5
                        buf_rew[ptr - 1] -= death_pen
                        buf_done[ptr - 1] = 1.0
                        run_reward -= death_pen

                if wave_pending_close:
                    wave_outcomes.append((end_w, won_run, last_end_hp_ratio if won_run else 0.0))
                    enemy_codex.finish_wave(end_w, cleared=won_run)
                    wave_pending_close = False

                if ptr >= args.rollout:
                    tx.send_move(0, auto_ui=True, time_scale=1.0, bandit_ui=True)
                    loss, ent = ppo_update(
                        model, optimizer, device,
                        buf_obs[:ptr], buf_act[:ptr], buf_logp[:ptr], buf_rew[:ptr], buf_done[:ptr], buf_val[:ptr],
                        0.0,
                    )
                    updates_done += 1
                    used_n = ptr
                    ptr = 0
                    save_ckpt()
                    print(
                        f"  *** PPO UPDATE #{updates_done} (end-of-run, n={used_n}) | loss={loss:.3f} "
                        f"| entropy={ent:.3f} | best_wave={best_wave_ever} | saved -> {LIVE_CKPT.name} ***"
                    )

                enemy_codex.save()
                wret = compute_discounted_wave_returns(wave_outcomes, gamma=0.92, won_run=won_run)
                run_id += 1
                best_wave_ever = max(best_wave_ever, run_max_wave)
                shop_kept_g = int(shop_agent.last_shop_gold_left)
                combat_g = int(last_run_stats.get("gold", 0))
                append_run_log(run_id, updates_done, run_max_wave, run_frames, run_reward)
                append_telemetry(run_id, run_max_wave, last_run_stats, shop_gold_left=shop_kept_g)
                run_weapon = bandit.active_weapon()
                bandit.record_run(run_max_wave, run_reward, wave_returns=wret, won_run=won_run)
                shop_loss = shop_agent.record_run(
                    run_max_wave, wave_returns=wret, unspent_gold_at_death=shop_kept_g, won_run=won_run
                )
                card_loss = card_learner.record_run(run_max_wave, wave_returns=wret)
                status_tag = "WAVE 20 VICTORY!" if won_run else "ENDED"
                print(
                    f"  === RUN #{run_id} {status_tag} | max_wave={run_max_wave} (best={best_wave_ever}) "
                    f"| hp={last_run_stats.get('max_hp', 0)} arm={last_run_stats.get('armor', 0)} "
                    f"ddg={last_run_stats.get('dodge', 0)} spd={last_run_stats.get('speed', 0)} "
                    f"wep={len(last_run_stats.get('weapons', []))} shop_kept={shop_kept_g}g (combat_g={combat_g}g) "
                    f"| shop_l={shop_loss:.2f} card_l={card_loss:.2f} (a={card_learner.blend_alpha:.2f}, n={len(card_learner.rep_y)}) ==="
                )
                print(f"      Enemy Codex: {enemy_codex.wave_summary(end_w)} | types={len(enemy_codex.enemies_by_type)}")
                print(
                    f"      Stat Needs : {card_learner.explain_lacking_stats(end_w, last_run_stats, enemy_codex, fallback_weapon=run_weapon)}"
                )
                print(f"      Top Combos : {bandit.top_summary('char_weapon')}")
                print(f"      Top Sets   : {bandit.top_summary('weapon_set')}")
                print(f"      Top Items  : {bandit.top_summary('arch_item')}")
                run_active = False
                run_max_wave = 0
                run_frames = 0
                run_reward = 0.0
                prev_wave = 0
                wave_outcomes = []
                last_run_stats = {}
                w20_clipped_this_run = False

            if mode != "combat":
                cur_scene = str(pkt.get("scene", ""))
                if cur_scene != last_ui_scene:
                    last_ui_scene = cur_scene
                    screen_blacklist.clear()
                    same_pick_streak = 0
                now_t = time.perf_counter()
                if mode == "shop":
                    sstate = pkt.get("shop_state", {}) or {}
                    if sstate and (now_t - last_pick_time) >= 0.55:
                        last_pick_time = now_t
                        act, sidx, detail = shop_agent.decide(
                            sstate, rstats or last_run_stats, bandit, wave=max(1, run_max_wave), explore=True,
                            card_learner=card_learner, enemy_codex=enemy_codex,
                        )
                        tx.send_shop_action(act, sidx)
                        print(f"  [SHOP w={max(1, run_max_wave)}] {detail}")
                else:
                    ui_cat = pkt.get("ui_category", "")
                    ui_opts = pkt.get("ui_options", [])
                    if ui_cat and ui_opts and (now_t - last_pick_time) >= 0.55:
                        last_pick_time = now_t
                        valid_opts = [o for o in ui_opts if o["id"] not in screen_blacklist] or ui_opts
                        choice = bandit.select(
                            ui_cat, valid_opts, explore=True, wave=max(1, run_max_wave), run_stats=rstats or last_run_stats,
                            card_learner=card_learner, enemy_codex=enemy_codex,
                        )
                        pick_key = (ui_cat, choice["id"])
                        if pick_key == last_pick_key and choice["idx"] >= 0:
                            same_pick_streak += 1
                            if same_pick_streak >= 3 and len(valid_opts) > 1:
                                screen_blacklist.add(choice["id"])
                                same_pick_streak = 0
                                valid_opts = [o for o in ui_opts if o["id"] not in screen_blacklist] or ui_opts
                                choice = bandit.select(
                                    ui_cat, valid_opts, explore=True, wave=max(1, run_max_wave), run_stats=rstats or last_run_stats,
                                    card_learner=card_learner, enemy_codex=enemy_codex,
                                )
                        else:
                            last_pick_key = pick_key
                            same_pick_streak = 0
                        tx.send_ui_pick(ui_cat, int(choice["idx"]))
                        print(f"  [BANDIT] {ui_cat:9s} -> {choice['id']} (from {len(valid_opts)} options)")
                tx.send_move(0, auto_ui=True, time_scale=1.0, bandit_ui=True)
                now = time.perf_counter()
                if now - last_print >= 2.0:
                    last_print = now
                    print(f"  [AUTO-UI] mode={mode:8s} scene={pkt.get('scene', '')} | updates={updates_done} | best_wave={best_wave_ever}")
                continue

            # Inside live combat!
            obs = np.asarray(packet_to_obs(pkt), dtype=np.float32)

            # Compute step reward for the PREVIOUS combat transition
            px = float(p.get("x", 0.0))
            py = float(p.get("y", 0.0))
            wave_active = float(pkt.get("time_left", 0.0)) > 0.25
            if wave_active:
                hp_lost_now = max(0.0, prev_hp - hp) if (in_combat and prev_hp is not None) else 0.0
                enemy_codex.observe_combat_packet(pkt, hp_lost=hp_lost_now)
            if in_combat and ptr > 0:
                r = 0.02 if wave_active else 0.0  # survival tick only during active wave
                if prev_hp is not None:
                    dhp = hp - prev_hp
                    if dhp < 0.0:
                        wave_hits_taken += 1
                        # Sharper hit penalty on Wave 7+ and when already low HP (dodging strictly beats coin greed!)
                        if wave >= 7:
                            r -= 2.0 + 4.0 * (abs(dhp) / prev_max_hp)
                            if (prev_hp / max(1.0, prev_max_hp)) < 0.50:
                                r -= 0.6
                        else:
                            r -= 1.5 + 3.0 * (abs(dhp) / prev_max_hp)
                    elif dhp > 0.0 and wave_active:
                        # High healing reward ONLY during active wave (ignore post-wave auto-vacuum!)
                        prev_ratio = prev_hp / max(1.0, prev_max_hp)
                        if prev_ratio < 0.45:
                            r += 1.8
                        elif prev_ratio < 0.75:
                            r += 1.4
                        else:
                            r += 0.65

                if wave_active:
                    # Compute nearest enemy & bullet distances first so coin reward is gated on safety!
                    enemies = pkt.get("enemies", [])
                    projs = pkt.get("projectiles", [])
                    spawns = pkt.get("spawns", [])
                    min_enemy_d = 9999.0
                    for e in enemies:
                        d = float(np.hypot(float(e.get("x", 0.0)) - px, float(e.get("y", 0.0)) - py))
                        if d < min_enemy_d:
                            min_enemy_d = d
                    min_proj_d = 9999.0
                    for pr in projs:
                        d = float(np.hypot(float(pr.get("x", 0.0)) - px, float(pr.get("y", 0.0)) - py))
                        if d < min_proj_d:
                            min_proj_d = d

                    # Anti-coin-greed: only reward coin pickups when healthy (>=65% HP) and clear of immediate danger!
                    if prev_mats is not None and mats > prev_mats:
                        if (hp / max_hp) >= 0.65 and min_enemy_d >= 140.0 and min_proj_d >= 140.0:
                            r += 0.05 * min(5, mats - prev_mats)

                    # Healing fruit & Crate approach + collection rewards (active wave only!)
                    pickups = pkt.get("pickups", [])
                    min_fruit_d = 9999.0
                    min_crate_d = 9999.0
                    crate_count = 0
                    for m in pickups:
                        kind_m = str(m.get("kind", ""))
                        if kind_m == "fruit":
                            fd = float(np.hypot(float(m.get("x", 0.0)) - px, float(m.get("y", 0.0)) - py))
                            if fd < min_fruit_d:
                                min_fruit_d = fd
                        elif kind_m == "crate":
                            crate_count += 1
                            cd = float(np.hypot(float(m.get("x", 0.0)) - px, float(m.get("y", 0.0)) - py))
                            if cd < min_crate_d:
                                min_crate_d = cd
                    if (hp / max_hp) < 0.80 and min_fruit_d < 450.0 and prev_fruit_dist is not None:
                        if min_fruit_d < prev_fruit_dist - 2.0:
                            r += 0.04  # actively moving toward healing fruit!
                    if min_crate_d < 500.0 and prev_crate_dist is not None:
                        if min_crate_d < prev_crate_dist - 2.0:
                            r += 0.05  # actively seeking free crate!
                    if prev_crate_count > crate_count and prev_crate_dist is not None and prev_crate_dist < 115.0:
                        r += 1.6  # collected a crate during combat!
                    prev_fruit_dist = min_fruit_d if min_fruit_d < 450.0 else None
                    prev_crate_dist = min_crate_d if min_crate_d < 500.0 else None
                    prev_crate_count = crate_count

                    # Dense dodge shaping: enemies, red bullets, FirePuddles, and imminent spawn Xs!
                    if min_enemy_d < 130.0:
                        r -= 0.07 * (1.0 - min_enemy_d / 130.0)
                    if min_proj_d < 150.0:
                        r -= 0.14 * (1.0 - min_proj_d / 150.0)

                    min_puddle_d = 9999.0
                    min_spawn_d = 9999.0
                    for sp in spawns:
                        sd = float(np.hypot(float(sp.get("x", 0.0)) - px, float(sp.get("y", 0.0)) - py))
                        if str(sp.get("kind", "")) == "puddle":
                            if sd < min_puddle_d:
                                min_puddle_d = sd
                        elif float(sp.get("ttl", 0.5)) < 0.45:
                            if sd < min_spawn_d:
                                min_spawn_d = sd
                    if min_puddle_d < 95.0:
                        r -= 0.14 * (1.0 - min_puddle_d / 95.0)  # stay out of FirePuddles!
                    if min_spawn_d < 85.0:
                        r -= 0.10 * (1.0 - min_spawn_d / 85.0)  # dodge imminent red spawn X!

                    # Anti-corner & anti-wall-hugging penalties (exact arena bounds)
                    arena = pkt.get("arena", {})
                    aw = max(1.0, float(arena.get("width", 1600.0)))
                    ah = max(1.0, float(arena.get("height", 1200.0)))
                    lx = px - float(arena.get("min_x", 0.0))
                    ly = py - float(arena.get("min_y", 0.0))
                    fx = min(max(0.0, lx), max(0.0, aw - lx)) / aw  # 0.0 at wall, 0.5 at center
                    fy = min(max(0.0, ly), max(0.0, ah - ly)) / ah
                    near_enemy = min_enemy_d < 300.0

                    if fx < 0.14 and fy < 0.14:
                        # Escalating repeat penalty for staying trapped in a corner (1.0x -> up to 2.5x!)
                        corner_streak += 1
                        c_mult = min(2.5, 1.0 + 0.05 * (corner_streak - 1))
                        r -= (0.15 if near_enemy else 0.08) * c_mult
                    else:
                        corner_streak = 0
                        if fx < 0.07 or fy < 0.07:
                            # Wall hugging cancels survival tick
                            r -= 0.035

                    # Punish pushing into a wall / standing stuck near a wall
                    if prev_pos is not None and (fx < 0.10 or fy < 0.10):
                        moved_sq = (px - prev_pos[0]) ** 2 + (py - prev_pos[1]) ** 2
                        if moved_sq < 4.0:
                            r -= 0.05

                    # Small bonus for active open-arena kiting away from corners
                    if fx >= 0.15 and fy >= 0.15 and near_enemy and prev_pos is not None:
                        if (px - prev_pos[0]) ** 2 + (py - prev_pos[1]) ** 2 >= 9.0:
                            r += 0.015
                else:
                    prev_fruit_dist = None
                    prev_crate_dist = None
                    prev_crate_count = 0
                    corner_streak = 0

                buf_rew[ptr - 1] = r
                run_reward += r

            # Overflow safeguard only if a single extra-long wave reaches 2x rollout capacity
            if ptr >= buf_cap:
                tx.send_move(0, auto_ui=True, time_scale=1.0, bandit_ui=True)
                with torch.no_grad():
                    _, last_v = model(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))
                loss, ent = ppo_update(
                    model, optimizer, device,
                    buf_obs[:ptr], buf_act[:ptr], buf_logp[:ptr], buf_rew[:ptr], buf_done[:ptr], buf_val[:ptr],
                    float(last_v.item()),
                )
                updates_done += 1
                used_n = ptr
                ptr = 0
                save_ckpt()
                print(
                    f"  *** PPO UPDATE #{updates_done} (overflow, n={used_n}) | loss={loss:.3f} "
                    f"| entropy={ent:.3f} | best_wave={best_wave_ever} | saved -> {LIVE_CKPT.name} ***"
                )

            # Sample next action from current policy
            with torch.no_grad():
                x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                logits, val = model(x)
                dist = Categorical(logits=logits)
                act = dist.sample()
                logp = dist.log_prob(act)

            a_int = int(act.item())
            buf_obs[ptr] = obs
            buf_act[ptr] = a_int
            buf_logp[ptr] = float(logp.item())
            buf_rew[ptr] = 0.0
            buf_done[ptr] = 0.0
            buf_val[ptr] = float(val.item())
            ptr += 1

            in_combat = True
            run_active = True
            wave_pending_close = True
            prev_hp = hp
            prev_max_hp = max_hp
            prev_mats = mats
            prev_pos = (px, py)
            prev_wave = wave
            run_max_wave = max(run_max_wave, wave)
            run_frames += 1

            cur_speed = args.late_speed if (wave >= args.late_wave and args.late_speed < args.speed) else args.speed
            tx.send_move(a_int, auto_ui=True, time_scale=cur_speed, bandit_ui=True)

            now = time.perf_counter()
            if now - last_print >= 1.5:
                last_print = now
                print(
                    f"  [TRAIN {cur_speed:.1f}x] buf={ptr:4d}/{args.rollout} | wave={wave} t={pkt['time_left']:4.1f}s "
                    f"| hp={hp:.0f}/{max_hp:.0f} E={len(pkt['enemies']):2d} | act={ACTION_NAMES[a_int]:4s} "
                    f"| upd={updates_done} best_w={best_wave_ever}"
                )
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        tx.send_stop()
        tx.close()
        rx.close()
        save_ckpt()
        enemy_codex.save()
        card_learner.save()
        print(f"Saved {LIVE_CKPT} (updates={updates_done}, runs={run_id}, best_wave={best_wave_ever}).")


if __name__ == "__main__":
    main()
