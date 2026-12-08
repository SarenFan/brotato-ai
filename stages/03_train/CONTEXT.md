# 03_train - train Hierarchical Sim-to-Real and Live RL stack

One job: warm-start a 177-float Combat PPO policy in the fast Python simulator (`src/train_ppo.py`), then train the full 4-brain Hierarchical RL agent directly inside accelerated real Brotato (`src/train_live_ppo.py`).

## Inputs
- Working (this run): `../02_dataset/output/dataset-summary.md`
- Reference (every run): `../../_shared/state-schema.md`
- Reference (every run): `../../_shared/constraints.md`
- Reference (every run): `../../_shared/tactics.md`

Do NOT load: `stages/01_state-bridge/`, `stages/04_eval/`, or raw video files.

## Process
1. Confirm `../02_dataset/output/check.md` starts with `pass`.
2. (Warm-start) Run `python src/train_ppo.py` from the workspace root to train BC + PPO in `src/sim_env.py`, benchmark Random vs. Heuristic vs. PPO, and write `output/ppo_brotato.pt`, `output/train-summary.md`, and `output/check.md`.
3. (Live Hierarchical RL) Run `python src/train_live_ppo.py --speed 4.0` (press `F8` to stop & save) to train jointly on real Brotato:
   - **Combat PPO (`ppo_live.pt`):** 177-dim Actor-Critic with active-wave shaping, corner escalation, and stronger below-Wave-7 death penalties.
   - **Shop Economy DQN (`shop_qnet.pt`, `shop_replay.npz`):** 7-action Contextual Replay DQN (`BUY`, `REROLL`, `LOCK`, `SAVE_GO`, `COMBINE`, `RECYCLE`, `BAN`) using discounted future-wave returns $G_w$.
   - **Stat & Enemy Learners (`card_value_net.pt`, `card_replay.npz`, `enemy_codex.json`):** `EnemyCodex` learns live enemy stats per wave/species; Dueling `CardValueNet` predicts $G_w$ from all 16 player stats + enemy forecast + signed card deltas.
   - **Build Bandit (`build_bandit.json`):** Empirical-Bayes UCB1 over characters, weapons, weapon sets, crates, and level-up rerolls.
4. Preserve prior checkpoints by archiving superseded files to `../../_archive/` rather than deleting them.

## Outputs
- `train-summary.md` -> `output/`
- `check.md` -> `output/`
- `ppo_brotato.pt`, `ppo_live.pt`, `shop_qnet.pt`, `shop_replay.npz`, `card_value_net.pt`, `card_replay.npz`, `enemy_codex.json`, `build_bandit.json`, `live_training_log.csv`, `run_telemetry.csv` -> `output/`

## Check
`src/train_ppo.py` verifies PPO beats the random baseline with < 5 ms p95 CUDA inference latency (`output/check.md` starts with `pass`); live runs verify improving rolling mean wave, healthy PPO entropy, and zero NaN losses in `output/live_training_log.csv`.
