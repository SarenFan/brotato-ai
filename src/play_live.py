"""Fully autonomous live Brotato runner (Stage 04).

1. Automatically launches `Brotato/Brotato.exe` if it is not already running.
2. Receives 30 Hz exact game state over UDP 5055 from the Godot mod.
3. Sends native movement + auto-menu/shop commands over UDP 5056 back to the Godot mod
   (zero Windows SendInput issues, works even without window focus!).
4. Press F8 (or Ctrl+C) at any moment to immediately stop the AI and release all controls.
"""
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import socket
import subprocess
import time
import numpy as np
import torch

from build_bandit import BuildBandit
from card_value_net import CardLearner
from enemy_codex import EnemyCodex
from medal_clip import trigger_medal_clip
from policies import ActorCritic, HeuristicPolicy, NUM_ACTIONS
from shop_agent import ShopAgent
from state_bridge import OBS_DIM, StateReceiver, UDP_HOST, packet_to_obs, validate_packet

ROOT = Path(__file__).resolve().parent.parent
BROTATO_EXE = ROOT / "Brotato" / "Brotato.exe"
DEFAULT_CKPT = ROOT / "stages" / "03_train" / "output" / "ppo_live.pt"
CMD_PORT = 5056

user32 = ctypes.windll.user32
VK_F8 = 0x77

ACTION_NAMES = ["idle", "N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def is_f8_pressed() -> bool:
    return bool(user32.GetAsyncKeyState(VK_F8) & 0x8000)


def is_brotato_running() -> bool:
    out = subprocess.check_output(
        ["tasklist", "/FI", "IMAGENAME eq Brotato.exe"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    return "Brotato.exe" in out


def ensure_brotato_launched() -> None:
    if is_brotato_running():
        print("Brotato.exe is already running.")
        return
    if not BROTATO_EXE.exists():
        raise FileNotFoundError(f"Brotato.exe not found at {BROTATO_EXE}")
    print(f"Launching {BROTATO_EXE} (console logs silenced) ...")
    subprocess.Popen(
        [str(BROTATO_EXE)],
        cwd=str(BROTATO_EXE.parent),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


class ModCommandSender:
    """Sends JSON control commands over UDP 5056 directly to the Godot mod."""

    def __init__(self, host: str = UDP_HOST, port: int = CMD_PORT) -> None:
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send_move(self, action: int, auto_ui: bool = True, time_scale: float = 1.0, bandit_ui: bool = False) -> None:
        payload = json.dumps({
            "cmd": "move",
            "action": int(action),
            "auto_ui": bool(auto_ui),
            "bandit_ui": bool(bandit_ui),
            "time_scale": float(time_scale),
        }).encode("utf-8")
        self.sock.sendto(payload, self.addr)

    def send_ui_pick(self, category: str, idx: int) -> None:
        payload = json.dumps({"cmd": "ui_pick", "category": str(category), "idx": int(idx)}).encode("utf-8")
        self.sock.sendto(payload, self.addr)

    def send_shop_action(self, action: str, idx: int = -1) -> None:
        payload = json.dumps({"cmd": "shop_action", "action": str(action), "idx": int(idx)}).encode("utf-8")
        self.sock.sendto(payload, self.addr)

    def send_stop(self) -> None:
        payload = json.dumps({"cmd": "stop"}).encode("utf-8")
        for _ in range(3):
            self.sock.sendto(payload, self.addr)

    def close(self) -> None:
        self.sock.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-launch and play Brotato hands-free (F8 to stop).")
    parser.add_argument("--mode", choices=["ppo", "heuristic", "random"], default="ppo")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--no-launch", action="store_true", help="Do not auto-launch Brotato.exe.")
    parser.add_argument("--no-auto-ui", action="store_true", help="Disable auto menu/shop clicking.")
    parser.add_argument("--speed", type=float, default=1.0, help="Godot Engine.time_scale during combat (1.0 - 8.0).")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "ppo":
        if not args.ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}. Run `python src/train_ppo.py` first.")
        model = ActorCritic(OBS_DIM, NUM_ACTIONS, hidden=128).to(device)
        data = torch.load(args.ckpt, map_location=device, weights_only=True)
        if data.get("obs_dim") != OBS_DIM:
            raise ValueError(
                f"Checkpoint {args.ckpt} has obs_dim={data.get('obs_dim')}, expected {OBS_DIM}. "
                "Re-train with `python src/train_live_ppo.py` or `python src/train_ppo.py`."
            )
        model.load_state_dict(data["model_state_dict"])
        model.eval()
        policy_fn = lambda obs: model.act(obs, deterministic=True)
        print(f"Loaded PPO policy from {args.ckpt} on {device}")
    elif args.mode == "heuristic":
        heur = HeuristicPolicy()
        policy_fn = heur.act
        print("Using Heuristic potential-field kiting policy")
    else:
        rng = np.random.default_rng()
        policy_fn = lambda _o: int(rng.integers(0, NUM_ACTIONS))
        print("Using Random baseline policy")

    if not args.no_launch:
        ensure_brotato_launched()

    rx = StateReceiver(timeout=0.05)
    tx = ModCommandSender()
    bandit = BuildBandit()
    shop_agent = ShopAgent(device=device)
    enemy_codex = EnemyCodex()
    card_learner = CardLearner(device=device)
    auto_ui = not args.no_auto_ui
    last_pick_time = 0.0
    print(f"Autonomous runner active (mode={args.mode}, auto_ui={auto_ui}). Press F8 anytime to stop!")

    last_print = 0.0
    max_wave_seen = 0
    in_combat = False
    prev_wave = 0
    prev_hp = 1.0
    prev_max_hp = 1.0
    w20_clipped_this_run = False
    try:
        while True:
            if is_f8_pressed():
                print("\n[F8] Panic-stop triggered! Stopping AI cleanly.")
                break

            pkt, _ = rx.recv_latest()
            if pkt is None:
                continue
            if validate_packet(pkt):
                continue

            mode = pkt.get("mode", "menu")
            scene = pkt.get("scene", "")
            wave = int(pkt.get("wave", 0))
            max_wave_seen = max(max_wave_seen, wave)
            rstats_now = pkt.get("run_stats", {}) or {}
            p_now = pkt.get("player", {}) or {}

            if mode == "combat":
                if wave == 1:
                    w20_clipped_this_run = False
                in_combat = True
                prev_wave = max(prev_wave, wave)
                prev_hp = float(p_now.get("hp", prev_hp))
                prev_max_hp = max(1.0, float(p_now.get("max_hp", prev_max_hp)))
            else:
                won_now = bool(rstats_now.get("run_won", False))
                if (not won_now) and in_combat and prev_wave >= 20 and (prev_hp / max(1.0, prev_max_hp)) > 0.05:
                    won_now = True
                if won_now and (not w20_clipped_this_run):
                    w20_clipped_this_run = True
                    ch_lbl = str(rstats_now.get("character", "")).replace("character_", "") or "unknown"
                    trigger_medal_clip(reason=f"Wave 20 cleared ({ch_lbl})")
                in_combat = False
                if mode == "dead":
                    prev_wave = 0

            infer_ms = 0.0
            action = 0
            if mode == "combat":
                t0 = time.perf_counter()
                obs = np.asarray(packet_to_obs(pkt), dtype=np.float32)
                action = policy_fn(obs)
                infer_ms = (time.perf_counter() - t0) * 1000.0

            if mode != "combat" and auto_ui:
                now_t = time.perf_counter()
                rstats = pkt.get("run_stats", {}) or {}
                if mode == "shop":
                    sstate = pkt.get("shop_state", {}) or {}
                    if sstate and (now_t - last_pick_time) >= 0.55:
                        last_pick_time = now_t
                        act, sidx, detail = shop_agent.decide(
                            sstate, rstats, bandit, wave=max(1, wave), explore=False,
                            card_learner=card_learner, enemy_codex=enemy_codex,
                        )
                        tx.send_shop_action(act, sidx)
                        print(f"  [SHOP-GREEDY] {detail}")
                else:
                    ui_cat = pkt.get("ui_category", "")
                    ui_opts = pkt.get("ui_options", [])
                    if ui_cat and ui_opts and (now_t - last_pick_time) >= 0.55:
                        last_pick_time = now_t
                        choice = bandit.select(
                            ui_cat, ui_opts, explore=False, wave=max(1, wave), run_stats=rstats,
                            card_learner=card_learner, enemy_codex=enemy_codex,
                        )
                        tx.send_ui_pick(ui_cat, int(choice["idx"]))
                        print(f"  [BANDIT-GREEDY] {ui_cat} -> {choice['id']}")

            tx.send_move(action, auto_ui=auto_ui, time_scale=args.speed, bandit_ui=auto_ui)

            now = time.perf_counter()
            if now - last_print >= 1.0:
                last_print = now
                if mode == "combat":
                    p = pkt["player"]
                    print(
                        f"  [COMBAT] wave={wave} t={pkt['time_left']:4.1f}s | hp={p['hp']:.0f}/{p['max_hp']:.0f} "
                        f"| E={len(pkt['enemies']):2d} P={len(pkt['projectiles']):2d} M={len(pkt['pickups']):2d} "
                        f"| act={ACTION_NAMES[action]:4s} | infer={infer_ms:.2f}ms"
                    )
                else:
                    print(f"  [AUTO-UI] mode={mode:8s} scene={scene} (max_wave={max_wave_seen})")
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        tx.send_stop()
        tx.close()
        rx.close()
        print(f"Stopped cleanly. Max wave reached this session: {max_wave_seen}")


if __name__ == "__main__":
    main()
