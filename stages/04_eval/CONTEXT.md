# 04_eval - benchmark live Brotato runs and plot learning curve

One job: run the trained Hierarchical RL stack greedily (`explore=False`, deterministic PPO) on real Brotato, regenerate the dark-mode learning curve SVG, document failure modes, and capture a demo clip for GitHub.

## Inputs
- Working (this run): `../03_train/output/train-summary.md`
- Working (this run): `../03_train/output/live_training_log.csv`
- Reference (every run): `../../_shared/constraints.md`
- Reference (every run): `../../_templates/run-report.md`

Do NOT load: `stages/01_state-bridge/`, `stages/02_dataset/`, or raw checkpoint weights.

## Process
1. Confirm `../03_train/output/check.md` starts with `pass` and `../03_train/output/ppo_live.pt` exists.
2. Run `python src/plot_learning_curve.py` from the workspace root to generate `output/learning_curve.svg`.
3. Copy `../../_templates/run-report.md` to `output/run-report.md` for the evaluation sweep.
4. Verify the `F8` panic-stop hotkey works, then run `python src/play_live.py --mode ppo --speed 1.0` for at least 5 hands-free Danger 0 episodes and log mean wave reached, max wave cleared, learned stat priorities, and p95 inference latency.
5. Capture a short gameplay clip/GIF of the best run, document top failure modes in `output/run-report.md`, and update root `README.md` with the latest verified benchmark table.

## Outputs
- `learning_curve.svg` -> `output/`
- `run-report.md` -> `output/`
- `check.md` -> `output/`

## Check
A person watches at least one full live greedy run, confirms `F8` panic-stop resets `Engine.time_scale = 1.0`, verifies `output/run-report.md` matches the logged runs, and writes `pass` (or `fail: <why>`) to `output/check.md`.
