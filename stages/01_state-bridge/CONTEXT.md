# 01_state-bridge - export live Brotato state and native controls

One job: build, install, and verify the bidirectional Brotato Godot 3.7 bridge (`mod/`) and Python receiver (`src/state_bridge.py`) so exact game state arrives at ~30 Hz (UDP 5055) and native movement/UI/shop actions execute cleanly (UDP 5056).

## Inputs
- Reference (every run): `../../_shared/state-schema.md`
- Reference (every run): `../../_shared/constraints.md`
- Working (this run): `../../mod/`
- Working (this run): `../../src/state_bridge.py`

Do NOT load: other stages' outputs, `_shared/tactics.md`, or training logs.

## Process
1. Edit `mod/BrotatoAI-StateBridge/mod_main.gd` to serialize arena bounds (`min_x/min_y/width/height`), player, enemies (with `max_hp`, `damage`, `proj_damage`, `speed`, `is_elite`), projectiles, spawns/`FirePuddles`, pickups (`material`/`fruit`/`crate`), all 16 live `run_stats`, `ui_options`, and `shop_state`, and to execute `move`/`ui_pick`/`shop_action`/`stop` over UDP 5056.
2. Run `python mod/pack_mod.py` from the workspace root to install `user://brotato_ai_bridge.gd` and generate `Brotato/override.cfg` without touching `Brotato.pck`.
3. Verify `src/state_bridge.py` parses packets cleanly into the 177-float combat observation vector (`OBS_DIM = 177`) and audit `mod_main.gd` for zero Godot 3.x `:=` type-inference traps.
4. Log live stream rate, schema errors, and p95 parse latency to `output/bridge-verification.md`.

## Outputs
- `bridge-verification.md` -> `output/`
- `check.md` -> `output/`

## Check
Verify byte-parity with `%APPDATA%\Brotato\brotato_ai_bridge.gd`, 0 GDScript 3.x `:=` traps, packet rate >= 25 Hz, 0 schema errors, and p95 parse latency < 5 ms; write `pass` (or `fail: <reason>`) to `output/check.md`.
