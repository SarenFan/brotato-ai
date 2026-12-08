# Project Constraints

Rules that apply across every stage and code change.

## Hardware & Dependency Budgets
- **Dev PC:** GTX 1660 Super (6 GB VRAM) — keep models lightweight (<5M params), GPU VRAM comfortably under 4 GB, and per-frame inference <5 ms.
- **Training Laptop:** RTX 5060 (8 GB VRAM) — use for longer live RL sweeps or ablations.
- Keep runtime dependencies minimal: Python 3.12, PyTorch, NumPy (plus stdlib only for `state_bridge.py`, `build_bandit.py`, `enemy_codex.py`, and `plot_learning_curve.py`).

## Live-Play Safety
- Every live controller (`src/play_live.py`, `src/train_live_ppo.py`) MUST bind a global panic-stop hotkey (`F8`) that sends `{"cmd": "stop"}`, releases all Godot inputs, resets `Engine.time_scale = 1.0`, and saves checkpoints before exiting.
- The Godot bridge (`mod/BrotatoAI-StateBridge/mod_main.gd`) MUST enforce a 1.5s command watchdog that auto-releases inputs and resets `Engine.time_scale = 1.0` if Python disconnects, and MUST force `Engine.time_scale = 1.0` on all non-combat screens.
- Never modify `Brotato.pck` directly; install the bridge only via Godot's native `override.cfg` autoload pointing to `user://brotato_ai_bridge.gd`.
- GDScript 3.x strict rule: never use `:=` type inference on ternaries, `.get()`, or untyped Variant expressions.

## Engineering & GitHub Standards
- Follow the single schema in [state-schema.md](state-schema.md); never duplicate packet keys across files.
- Real-time 60 FPS gameplay code lives in `mod/` and `src/`. Pipeline contracts, checkpoints, logs, and benchmarks live in `stages/*/output/`.
- Never commit `Brotato/` binaries or raw large weights; archive superseded checkpoints in `_archive/` instead of deleting user training history.
- Every checkpoint evaluated in Stage 04 must be compared against reproducible baselines and logged metrics, not anecdotes.
