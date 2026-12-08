# Brotato AI - the pipeline

The flow in one line: bridge exact game state and native inputs from real Brotato, distill pro tactics, train a 4-brain Hierarchical RL stack (sim warm-start + live accelerated Brotato), and benchmark hands-free wave survival.

| Stage | Job |
|---|---|
| [01_state-bridge](stages/01_state-bridge/CONTEXT.md) | export live Brotato state (UDP 5055) and accept native commands (UDP 5056) |
| [02_dataset](stages/02_dataset/CONTEXT.md) | distill pro-video tactics and reward-shaping signals |
| [03_train](stages/03_train/CONTEXT.md) | train Combat PPO, Shop DQN, Dueling CardValueNet, EnemyCodex, and BuildBandit |
| [04_eval](stages/04_eval/CONTEXT.md) | benchmark greedy live runs, plot learning curve, and capture demo clip |

Each stage's own `CONTEXT.md` holds its exact inputs, process, outputs, and check.

Factory (stable, every run):
- [state-schema.md](_shared/state-schema.md) — shared packet, command, and neural-network contracts across mod and Python learners
- [constraints.md](_shared/constraints.md) — GPU budgets, `F8` panic-stop, GDScript 3.x rules, and repo standards
- [tactics.md](_shared/tactics.md) — distilled movement, looting, and economy priors from pro Danger 5 videos

Product (new each run): each stage's `output/` folder.

Status is whatever exists on disk: a stage is complete when its `output/` holds the named artifact and any `check.md` there starts with `pass`.
