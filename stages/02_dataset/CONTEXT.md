# 02_dataset - distill pro tactics and sim spec

One job: distill pro-player combat, looting, and shop tactics from YouTube runs into `_shared/tactics.md` to drive RL reward shaping and shop heuristics (and optionally hold human demo recordings later).

## Inputs
- Working (this run): `../01_state-bridge/output/bridge-verification.md`
- Reference (every run): `../../_shared/state-schema.md`
- Reference (every run): `../../_shared/tactics.md`

Do NOT load: `stages/03_train/`, `stages/04_eval/`, or `_shared/constraints.md`.

## Process
1. Confirm `../01_state-bridge/output/check.md` starts with `pass`.
2. Distill combat positioning, looting, and phased shop rules from pro Brotato YouTube runs into `../../_shared/tactics.md`.
3. Summarize sources, extracted reward-shaping signals, and v1 character/build target in `output/dataset-summary.md`.

## Outputs
- `dataset-summary.md` -> `output/`
- `check.md` -> `output/`

## Check
Confirm `../../_shared/tactics.md` contains concrete movement, looting, and phased shop rules with RL reward-shaping signals, and write `pass` to `output/check.md`.
