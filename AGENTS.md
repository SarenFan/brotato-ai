# Brotato AI

An ICM workspace for building a Hierarchical Reinforcement Learning agent that plays real Brotato hands-free (via a bidirectional Godot 3.7 engine bridge, Combat PPO, 7-Action Shop Replay DQN, Dueling Stat/Enemy CardValueNet, EnemyCodex, and Empirical-Bayes BuildBandit).

## Where things live

| Folder | What it holds |
|---|---|
| `stages/` | the 4-stage bridge, tactics, training, and evaluation pipeline |
| `_shared/` | factory: state/action schemas, hardware/safety constraints, and pro tactics |
| `_templates/` | blank starters copied for new benchmark reports |
| `_tools/` | workspace scripts (`links.py` checks links/inputs; `viz.py` renders the graph) |
| `_archive/` | superseded checkpoints preserved for provenance (never deleted) |
| `mod/` | real-time Brotato Godot 3.7 bridge (`override.cfg` autoload, UDP 5055/5056) |
| `src/` | real-time Python runtime (bridge, simulator, PPO, Shop DQN, CardNet, EnemyCodex, Bandit) |

## Route by what just happened

| If | Go to | Then stop at |
|---|---|---|
| starting from scratch or changing the Godot bridge | [01_state-bridge](stages/01_state-bridge/CONTEXT.md) | live state-stream check |
| `01_state-bridge` passed, or new pro tactics arrived | [02_dataset](stages/02_dataset/CONTEXT.md) | dataset & tactics check |
| `02_dataset` passed, ready to train sim or live RL | [03_train](stages/03_train/CONTEXT.md) | training metrics check |
| `03_train` passed, ready to benchmark or plot live runs | [04_eval](stages/04_eval/CONTEXT.md) | live wave benchmark check |
| asked for status | scan `stages/*/output/` and any `check.md` | report what exists |
| overview of the pipeline | [CONTEXT.md](CONTEXT.md) | route to the active stage |

## The one rule

Nothing moves to the next stage until the previous stage's check passes. Real-time 30–60 Hz gameplay lives in `mod/` and `src/`; ICM governs the repeatable engineering, data, training, and evaluation pipeline.
