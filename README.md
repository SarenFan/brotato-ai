# Brotato AI — Hierarchical Reinforcement Learning Agent for Real Brotato

An autonomous PyTorch **Hierarchical Reinforcement Learning** agent that launches, fights, upgrades, shops, learns enemy stats, and discovers its own stat deficits directly inside **real Brotato** using a lightweight bidirectional Godot 3.7 engine bridge (`override.cfg` autoload) with `Engine.time_scale` acceleration.

> **Workspace architecture:** Structured with **ICM (Interpretable Context Methodology)**. Start at [AGENTS.md](AGENTS.md) or [CONTEXT.md](CONTEXT.md) to inspect every stage's contract, inputs, outputs, and pass/fail checks.

## Autonomous Wave 20 Clear Demo (Real Brotato, Danger 0)

![Autonomous Wave 20 Clear on Real Brotato](stages/04_eval/output/wave20_clear.gif)

*Live `2.0x` adaptive-speed PPO combat (`upd=2508`, full `49/49` HP) dodging Wave 20 boss bullet rings and unlocking the victory achievement (`Trick or Treat? — Win a run without locking any items in the shop`), auto-clipped via [medal_clip.py](src/medal_clip.py).*  
**Full 720p HD video (MP4 with audio):** [Download / Watch `wave20_clear_demo.mp4` (v0.8 Release)](https://github.com/SarenFan/brotato-ai/releases/download/v0.8/wave20_clear_demo.mp4)

## System Architecture

```mermaid
flowchart LR
    Brotato["Real Brotato (Godot 3.7)"] -->|"UDP 5055 (~30 Hz): Coords, 16 Stats, Owned Synergies, Enemies, Shop UI"| Bridge["state_bridge.py (177-float + Velocity/Elite Radar + recv_latest)"]
    Bridge --> PPO["Combat PPO (177 -> 128 -> 128 -> 9)"]
    Brotato --> Codex["EnemyCodex (Per-Wave & 24-Species Stats)"]
    Codex --> CardNet["Combo Dueling CardValueNet v3 (68-dim + 8-dim Char Embedding)"]
    CardNet --> Shop["7-Action Shop Replay DQN + BuildBandit"]
    PPO -->|"UDP 5056: Native Movement + Adaptive time_scale"| Brotato
    Shop -->|"UDP 5056: Buy / Reroll / Lock / Combine / Recycle / Ban / Go"| Brotato
```

## Key Engineering Highlights
- **Sub-Millisecond Bidirectional Engine Bridge (Zero Screen-Scraping):** Reads exact world coordinates, TileMap arena bounds (`min_x/min_y`), all 16 live player stats (`RunData`), 6 owned-item synergy counts (`trees`, `turrets`, `burn`, `explosive`, `pierce_bounce`), live enemy species & stats (`max_hp`, `damage`, `proj_damage`, `speed`, `is_elite`), `FirePuddles`, crates, and shop cards at **29.6 Hz** (`0.289 ms` p95 latency, `0` schema errors), drains stale UDP packets via `recv_latest()`, and drives native Godot inputs over UDP 5056 with a global **`F8` panic-stop** and 1.5s watchdog.
- **4-Brain Hierarchical RL Stack (Shared Discounted Future-Wave Credit $G_w$, $\gamma=0.92$):**
  1. **Combat PPO (`src/train_live_ppo.py`):** 177-float spatial observation + 16-sector velocity- & elite-weighted threat/wall/pickup radar trained online directly in real Brotato with end-of-wave GPU updates, adaptive late-wave speed (`4.0x` W1–10 → `2.0x` W11–20), progressive wave-clear credit, and anti-coin-greed gating.
  2. **7-Action Shop Replay DQN (`src/shop_agent.py`):** Learns `BUY`, `REROLL`, `LOCK`, `SAVE_GO`, `COMBINE`, `RECYCLE`, and `BAN` over a 4,000-step persistent Experience Replay buffer with high-rarity weapon locking, guarded 6/6 `COMBINE`/`RECYCLE`, and escalating repeat-mistake penalties.
  3. **Self-Learned Enemy Codex (`src/enemy_codex.py`):** Builds per-wave and per-species enemy stat profiles (`24` real species across **all 20 waves** including the `32,175 HP` Wave 20 boss: `avg_hp`, `damage`, actual `max_hit_taken`, `speed`, `peak_enemies`, `peak_projectiles`, `elite_rate`, `death_rate`) purely from live combat.
  4. **Combo-Aware Dueling `CardValueNet` v3 (`src/card_value_net.py`) + Anti-Monopoly `BuildBandit` (`src/build_bandit.py`):** Zero-centered Dueling Residual MLP with an 8-dim learned Character Embedding, 18 live stats, 18-dim weapon-set mix, 6 owned-item synergy counts, 6 `EnemyCodex` forecast floats, and 20 signed card deltas trained with Wave-Baseline Centering (`5.0 + (G_w - b(w))`) to eliminate Simpson's Paradox.

## Verified Metrics (GTX 1660 Super)
| Component | Metric | Measured |
|---|---|---:|
| Stage 01 Godot UDP Bridge | Stream rate / p95 parse latency | `29.6 Hz` / `0.289 ms` |
| Stage 03 PyTorch Actor-Critic | Inference p95 latency (CUDA) | `0.251 ms` |
| Stage 03 Sim Benchmark (30 waves) | Mean survival: Random vs. Heuristic vs. IL+PPO | `6.3s` → `13.4s` → `14.6s` |
| Stage 03 Live Training (1,309 runs, 2,511 PPO updates) | Mean wave (Runs 1–30 → Last 25) / `>= W10` / Best | `2.73` → **`9.68`** / **`56%`** / **Wave 20 Cleared (5x W20, 1 Win)** |
| **Stage 04 Live Greedy Eval (`1.0x`, `explore=False`, n=5)** | **Mean Wave / `>= W10` Rate / Best Wave / p95 Latency** | **`11.60`** / **`80%`** / **Wave 17** / **`4.966 ms`** |

![Live RL Learning Curve](stages/04_eval/output/learning_curve.svg)

See [CHANGELOG.md](CHANGELOG.md), [Stage 04 Ablation Report](stages/04_eval/output/ablation-report.md), and [Stage 04 Live Run Report](stages/04_eval/output/run-report.md) for full milestone logs and evaluation tables.

## Engineering Trade-offs & Failure Analysis
1. **Godot `override.cfg` over Steam Workshop / Screen-Capture CV:** Offline builds skip unsubscribed Workshop zips, and CV object detectors add 15–30 ms latency plus noisy boxes. A 2-line Godot `override.cfg` autoload delivers exact scene-tree telemetry at `<0.3 ms` without modifying `Brotato.pck`.
2. **Bidirectional Native Godot Input over Windows `SendInput`:** Driving `Input.action_press("button_move_*")` and native UI signals inside Godot works reliably even without window focus and allows clean `Engine.time_scale` acceleration.
3. **Wave-Centered Dueling Decomposition for Card Learning:** Standard MLPs suffer from Simpson's Paradox (early White items appear on waves with higher raw future returns than late Purple/Red items). Decomposing $Q(s, \text{char}, c) = V(s, \text{char}) + (A(s, \text{char}, c) - A(s, \text{char}, 0))$ on wave-centered returns isolates the true marginal survival lift of each item/weapon combo.

## Quick Start

```powershell
# 1. Install the Godot autoload bridge (zero changes to Brotato.pck)
python mod/pack_mod.py

# 2. Train online with adaptive speed (4x Waves 1-10 -> 2x Waves 11-20; F8 panic-stop)
python src/train_live_ppo.py --speed 4.0 --late-speed 2.0

# 3. Run the Stage 04 greedy 1.0x evaluation sweep (writes stages/04_eval/output/run-report.md)
python src/eval_benchmark.py --live --episodes 5 --mode ppo --speed 1.0

# 4. Inspect live stats, regenerate ablation report & learning curve SVG
python src/check_stats.py
python src/eval_benchmark.py
python src/plot_learning_curve.py

# 5. Optional: test automatic Medal.tv Numpad 4 clipping on Wave 20 clears
python src/medal_clip.py --test --delay 2.0
```

## ICM Workspace Integrity
```powershell
python -I _tools/links.py --graph _tools/graph.jsonl
python -I _tools/viz.py _tools/graph.jsonl
```
