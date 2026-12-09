# Brotato AI — Hierarchical Reinforcement Learning Agent for Real Brotato

An autonomous PyTorch **Hierarchical Reinforcement Learning** agent that launches, fights, upgrades, shops, learns enemy stats, and discovers its own stat deficits directly inside **real Brotato** using a lightweight bidirectional Godot 3.7 engine bridge (`override.cfg` autoload) with `Engine.time_scale` acceleration.

> **Workspace architecture:** Structured with **ICM (Interpretable Context Methodology)**. Start at [AGENTS.md](AGENTS.md) or [CONTEXT.md](CONTEXT.md) to inspect every stage's contract, inputs, outputs, and pass/fail checks.

## System Architecture

```mermaid
flowchart LR
    Brotato["Real Brotato (Godot 3.7)"] -->|"UDP 5055 (~30 Hz): Coords, 16 Player Stats, Enemy Stats, Shop UI"| Bridge["state_bridge.py (177-float + 16-Ray Radar)"]
    Bridge --> PPO["Combat PPO (177 -> 128 -> 128 -> 9)"]
    Brotato --> Codex["EnemyCodex (Per-Wave & Species Stats)"]
    Codex --> CardNet["Dueling CardValueNet (36-dim: Stats + Enemies + Card)"]
    CardNet --> Shop["7-Action Shop Replay DQN + BuildBandit"]
    PPO -->|"UDP 5056: Native Movement + time_scale"| Brotato
    Shop -->|"UDP 5056: Buy / Reroll / Lock / Combine / Recycle / Ban / Go"| Brotato
```

## Key Engineering Highlights
- **Sub-Millisecond Bidirectional Engine Bridge (Zero Screen-Scraping):** Reads exact world coordinates, TileMap arena bounds (`min_x/min_y`), all 16 live player stats (`RunData`), live enemy stats (`max_hp`, `damage`, `proj_damage`, `speed`, `is_elite`), `FirePuddles`, crates, and shop cards at **29.6 Hz** (`0.289 ms` p95 latency, `0` schema errors), and drives native Godot inputs over UDP 5056 with a global **`F8` panic-stop** and 1.5s watchdog.
- **4-Brain Hierarchical RL Stack (Shared Discounted Future-Wave Credit $G_w$, $\gamma=0.85$):**
  1. **Combat PPO (`src/train_live_ppo.py`):** 177-float spatial observation + 16-sector danger/wall/pickup radar trained online directly in real Brotato with active-wave shaping, escalating corner penalties, and stronger early-death penalties below Wave 7.
  2. **7-Action Shop Replay DQN (`src/shop_agent.py`):** Learns `BUY`, `REROLL`, `LOCK`, `SAVE_GO`, `COMBINE`, `RECYCLE`, and `BAN` over a 4,000-step persistent Experience Replay buffer with escalating repeat-mistake penalties and affordability/tier masks.
  3. **Self-Learned Enemy Codex (`src/enemy_codex.py`):** Builds per-wave and per-species enemy stat profiles (`avg_hp`, `damage`, actual `max_hit_taken`, `speed`, `peak_enemies`, `peak_projectiles`, `elite_rate`, `death_rate`) purely from live combat.
  4. **Dueling Stat- & Enemy-Aware `CardValueNet` (`src/card_value_net.py`) + Empirical-Bayes `BuildBandit` (`src/build_bandit.py`):** Predicts $Q(s, c) = V(s) + (A(s, c) - A(s, 0))$ from all 16 player stats + next-wave enemy forecast + signed card stat deltas, discovering lacking stats (e.g., low Armor before high-damage waves) purely from survival outcomes and explaining its top `Stat Needs` after each run.

## Verified Metrics (GTX 1660 Super)
| Component | Metric | Measured |
|---|---|---:|
| Stage 01 Godot UDP Bridge | Stream rate / p95 parse latency | `29.6 Hz` / `0.289 ms` |
| Stage 03 PyTorch Actor-Critic | Inference p95 latency (CUDA) | `0.251 ms` |
| Stage 03 Sim Benchmark (30 waves) | Mean survival: Random vs. Heuristic vs. IL+PPO | `6.3s` → `13.4s` → `14.6s` |
| Stage 03 Live Real Brotato (779 runs, 1,266 PPO updates) | Mean wave (Runs 1–30 → Last 50) / Best Wave | `2.73` → **`8.54`** / **Wave 17** |

![Live RL Learning Curve](stages/04_eval/output/learning_curve.svg)

See [CHANGELOG.md](CHANGELOG.md) for the full milestone log, root-cause fixes, and progression history.

## Engineering Trade-offs & Failure Analysis
1. **Godot `override.cfg` over Steam Workshop / Screen-Capture CV:** Offline builds skip unsubscribed Workshop zips, and CV object detectors add 15–30 ms latency plus noisy boxes. A 2-line Godot `override.cfg` autoload delivers exact scene-tree telemetry at `<0.3 ms` without modifying `Brotato.pck`.
2. **Bidirectional Native Godot Input over Windows `SendInput`:** Driving `Input.action_press("button_move_*")` and native UI signals inside Godot works reliably even without window focus and allows clean `Engine.time_scale` acceleration.
3. **Dueling Value/Advantage Decomposition for Card Learning:** Standard MLPs conflate wave-number baselines with card quality; decomposing $Q(s, c) = V(s) + (A(s, c) - A(s, 0))$ isolates the marginal survival lift of each stat delta given live player stats and learned enemy threat.

## Quick Start

```powershell
# 1. Install the Godot autoload bridge (zero changes to Brotato.pck)
python mod/pack_mod.py

# 2. Train online directly on real Brotato (Press F8 anytime to save & stop)
python src/train_live_ppo.py --speed 4.0

# 3. Watch the trained agent play greedily at 1x speed
python src/play_live.py --mode ppo --ckpt stages/03_train/output/ppo_live.pt --speed 1.0

# 4. Inspect live stats & plot the learning curve SVG
python src/check_stats.py
python src/plot_learning_curve.py
```

## ICM Workspace Integrity
```powershell
python -I _tools/links.py --graph _tools/graph.jsonl
python -I _tools/viz.py _tools/graph.jsonl
```
