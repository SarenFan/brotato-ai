"""PyTorch PPO trainer for Sim-to-Real Brotato combat (Stage 03).

Trains `ActorCritic` from scratch in `BrotatoSimEnv`, benchmarks Random vs. Heuristic vs. PPO
over 30 deterministic test waves, saves `stages/03_train/output/ppo_brotato.pt`, and writes
`stages/03_train/output/train-summary.md` + `check.md`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from policies import ActorCritic, HeuristicPolicy, NUM_ACTIONS
from sim_env import BrotatoSimEnv
from state_bridge import OBS_DIM

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "stages" / "03_train" / "output"


def evaluate_policy(policy_fn, episodes: int = 30, seed_base: int = 1000) -> dict[str, float]:
    env = BrotatoSimEnv()
    clears = 0
    rewards, surv_times, mats = [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed_base + ep)
        ep_ret = 0.0
        done = False
        info = {}
        while not done:
            action = policy_fn(obs)
            obs, r, term, trunc, info = env.step(action)
            ep_ret += r
            done = term or trunc
        clears += int(info.get("wave_cleared", False))
        rewards.append(ep_ret)
        surv_times.append(float(info.get("survival_time", 0.0)))
        mats.append(float(info.get("materials", 0)))
    return {
        "clear_rate": 100.0 * clears / episodes,
        "mean_reward": float(np.mean(rewards)),
        "mean_survival_s": float(np.mean(surv_times)),
        "mean_materials": float(np.mean(mats)),
    }


def benchmark_latency_ms(model: ActorCritic, device: torch.device, n: int = 300) -> float:
    dummy = torch.zeros((1, OBS_DIM), dtype=torch.float32, device=device)
    # Warmup
    with torch.no_grad():
        for _ in range(20):
            model(dummy)
    times = []
    with torch.no_grad():
        for _ in range(n):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[int(0.95 * (len(times) - 1))]


def bc_warmstart(model: ActorCritic, device: torch.device, samples: int = 16_000, seed: int = 7) -> None:
    """Imitation Learning warm-start from HeuristicPolicy before PPO fine-tuning."""
    env = BrotatoSimEnv(seed=seed)
    heur = HeuristicPolicy()
    obs_buf = np.zeros((samples, OBS_DIM), dtype=np.float32)
    act_buf = np.zeros(samples, dtype=np.int64)
    obs, _ = env.reset(seed=seed)
    for i in range(samples):
        a = heur.act(obs)
        obs_buf[i] = obs
        act_buf[i] = a
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            obs, _ = env.reset()

    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    t_obs = torch.as_tensor(obs_buf, dtype=torch.float32, device=device)
    t_act = torch.as_tensor(act_buf, dtype=torch.int64, device=device)
    idxs = np.arange(samples)
    for epoch in range(1, 16):
        np.random.shuffle(idxs)
        for start in range(0, samples, 256):
            mb = idxs[start : start + 256]
            logits, _ = model(t_obs[mb])
            loss = loss_fn(logits, t_act[mb])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        logits, _ = model(t_obs)
        acc = (logits.argmax(dim=-1) == t_act).float().mean().item() * 100.0
    print(f"BC warm-start done ({samples:,} frames) | train_acc={acc:.1f}%")


def train(total_steps: int, rollout_len: int, seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training IL+PPO on {device} | total_steps={total_steps:,} | rollout_len={rollout_len}")

    env = BrotatoSimEnv(seed=seed)
    model = ActorCritic(OBS_DIM, NUM_ACTIONS, hidden=128).to(device)
    bc_warmstart(model, device, samples=16_000, seed=seed + 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.5e-4, eps=1e-5)

    gamma = 0.99
    gae_lambda = 0.95
    clip_eps = 0.2
    ent_coef = 0.015
    vf_coef = 0.5
    epochs = 4
    minibatch_size = 256

    num_updates = max(1, total_steps // rollout_len)
    obs, _ = env.reset(seed=seed)
    t_start = time.perf_counter()
    recent_clears: list[int] = []
    recent_returns: list[float] = []
    ep_ret = 0.0

    for update in range(1, num_updates + 1):
        # Linear LR annealing
        frac = 1.0 - (update - 1) / num_updates
        optimizer.param_groups[0]["lr"] = 1.5e-4 * max(0.1, frac)

        buf_obs = np.zeros((rollout_len, OBS_DIM), dtype=np.float32)
        buf_act = np.zeros(rollout_len, dtype=np.int64)
        buf_logp = np.zeros(rollout_len, dtype=np.float32)
        buf_rew = np.zeros(rollout_len, dtype=np.float32)
        buf_done = np.zeros(rollout_len, dtype=np.float32)
        buf_val = np.zeros(rollout_len, dtype=np.float32)

        for t in range(rollout_len):
            buf_obs[t] = obs
            with torch.no_grad():
                x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                logits, val = model(x)
                dist = Categorical(logits=logits)
                act = dist.sample()
                logp = dist.log_prob(act)

            a_int = int(act.item())
            next_obs, r, term, trunc, info = env.step(a_int)
            done = term or trunc

            buf_act[t] = a_int
            buf_logp[t] = float(logp.item())
            buf_rew[t] = r
            buf_done[t] = float(done)
            buf_val[t] = float(val.item())
            ep_ret += r

            if done:
                recent_clears.append(int(info.get("wave_cleared", False)))
                recent_returns.append(ep_ret)
                ep_ret = 0.0
                obs, _ = env.reset()
            else:
                obs = next_obs

        # Bootstrap value + GAE
        with torch.no_grad():
            _, next_val = model(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))
            next_val_f = float(next_val.item())

        adv = np.zeros(rollout_len, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(rollout_len)):
            nonterminal = 1.0 - buf_done[t]
            nv = next_val_f if t == rollout_len - 1 else buf_val[t + 1]
            delta = buf_rew[t] + gamma * nv * nonterminal - buf_val[t]
            last_gae = delta + gamma * gae_lambda * nonterminal * last_gae
            adv[t] = last_gae
        returns = adv + buf_val

        # PPO update
        t_obs = torch.as_tensor(buf_obs, dtype=torch.float32, device=device)
        t_act = torch.as_tensor(buf_act, dtype=torch.int64, device=device)
        t_old_logp = torch.as_tensor(buf_logp, dtype=torch.float32, device=device)
        t_adv = torch.as_tensor(adv, dtype=torch.float32, device=device)
        t_adv = (t_adv - t_adv.mean()) / (t_adv.std() + 1e-8)
        t_ret = torch.as_tensor(returns, dtype=torch.float32, device=device)

        idxs = np.arange(rollout_len)
        for _ in range(epochs):
            np.random.shuffle(idxs)
            for start in range(0, rollout_len, minibatch_size):
                mb = idxs[start : start + minibatch_size]
                logits, val = model(t_obs[mb])
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(t_act[mb])
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_logp - t_old_logp[mb])
                surr1 = ratio * t_adv[mb]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * t_adv[mb]
                pg_loss = -torch.min(surr1, surr2).mean()
                vf_loss = 0.5 * ((val - t_ret[mb]) ** 2).mean()
                loss = pg_loss + vf_coef * vf_loss - ent_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        if update % max(1, num_updates // 10) == 0 or update == num_updates:
            elapsed = time.perf_counter() - t_start
            win_clears = recent_clears[-20:]
            win_rets = recent_returns[-20:]
            cr = (100.0 * sum(win_clears) / len(win_clears)) if win_clears else 0.0
            mr = float(np.mean(win_rets)) if win_rets else 0.0
            print(
                f"  update {update:3d}/{num_updates} | steps={update * rollout_len:7,d} "
                f"| recent_clear={cr:5.1f}% | recent_ret={mr:6.2f} | {elapsed:5.1f}s"
            )

    train_s = time.perf_counter() - t_start
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = OUT_DIR / "ppo_brotato.pt"
    torch.save({"model_state_dict": model.state_dict(), "obs_dim": OBS_DIM, "act_dim": NUM_ACTIONS}, ckpt_path)
    print(f"\nSaved checkpoint -> {ckpt_path}")

    # Deterministic benchmark: Random vs Heuristic vs PPO
    rng_eval = np.random.default_rng(42)
    rand_res = evaluate_policy(lambda _o: int(rng_eval.integers(0, NUM_ACTIONS)))
    heur = HeuristicPolicy()
    heur_res = evaluate_policy(heur.act)
    ppo_res = evaluate_policy(lambda o: model.act(o, deterministic=True))
    p95_ms = benchmark_latency_ms(model, device)

    reasons = []
    if ppo_res["mean_reward"] <= rand_res["mean_reward"]:
        reasons.append("PPO did not beat Random mean_reward")
    if p95_ms >= 5.0:
        reasons.append(f"p95 inference latency {p95_ms:.2f} ms >= 5 ms")
    verdict = "pass" if not reasons else "fail: " + "; ".join(reasons)

    summary = f"""# Stage 03 Training Summary (Sim-to-Real PPO)

- **Device:** `{device}` ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})
- **Total simulated steps:** {num_updates * rollout_len:,} ({train_s:.1f} s)
- **Checkpoint:** `stages/03_train/output/ppo_brotato.pt`
- **Inference p95 latency:** {p95_ms:.3f} ms

## Simulator Benchmark (30 deterministic test waves)

| Policy | Wave Clear Rate | Mean Survival (s) | Mean Materials | Mean Reward |
|---|---:|---:|---:|---:|
| Random | {rand_res['clear_rate']:.1f}% | {rand_res['mean_survival_s']:.1f} | {rand_res['mean_materials']:.1f} | {rand_res['mean_reward']:.2f} |
| Heuristic (Potential Field) | {heur_res['clear_rate']:.1f}% | {heur_res['mean_survival_s']:.1f} | {heur_res['mean_materials']:.1f} | {heur_res['mean_reward']:.2f} |
| **PyTorch PPO (Ours)** | **{ppo_res['clear_rate']:.1f}%** | **{ppo_res['mean_survival_s']:.1f}** | **{ppo_res['mean_materials']:.1f}** | **{ppo_res['mean_reward']:.2f}** |

- **Verdict:** `{verdict}`
"""
    (OUT_DIR / "train-summary.md").write_text(summary, encoding="utf-8")
    (OUT_DIR / "check.md").write_text(verdict + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Sim-to-Real PPO policy for Brotato.")
    parser.add_argument("--steps", type=int, default=120_000, help="Total simulated environment steps.")
    parser.add_argument("--rollout", type=int, default=2048, help="Steps per PPO rollout.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args.steps, args.rollout, args.seed)
