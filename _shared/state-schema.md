# State and Action Schema

Single source of truth for all data contracts between the Brotato Godot mod (`mod/`), the Python bridge & simulator (`src/`), and the 4-brain Hierarchical RL stack (`stages/03_train/`).

## 1. Raw Mod State Packet (UDP 5055, localhost, ~30 Hz)

```json
{
  "tick": 1024,
  "mode": "combat",
  "scene": "Main",
  "wave": 8,
  "time_left": 24.5,
  "arena": {"min_x": 64.0, "min_y": 64.0, "width": 1600.0, "height": 1200.0},
  "player": {"x": 812.0, "y": 590.0, "vx": 120.0, "vy": -40.0, "hp": 38, "max_hp": 48, "speed": 318.0, "materials": 45},
  "enemies": [
    {"x": 950.0, "y": 610.0, "vx": -80.0, "vy": 0.0, "hp": 45, "max_hp": 60, "damage": 9, "proj_damage": 0, "speed": 180, "is_elite": false, "type": "BabyAlien"}
  ],
  "projectiles": [{"x": 880.0, "y": 600.0, "vx": -250.0, "vy": 10.0}],
  "spawns": [{"x": 700.0, "y": 500.0, "ttl": 0.8, "kind": "spawn"}],
  "pickups": [{"x": 760.0, "y": 620.0, "kind": "fruit", "value": 1}],
  "run_stats": {
    "character": "character_wildling", "wave": 8, "gold": 84,
    "weapons": ["weapon_javelin_2"], "weapon_sets": ["set_primitive"],
    "max_hp": 48, "armor": 5, "dodge": 12, "life_steal": 4, "hp_regen": 5,
    "attack_speed": 20, "melee_damage": 12, "ranged_damage": 0, "elemental_damage": 0,
    "percent_damage": 15, "crit_chance": 8, "engineering": 0, "range": 10,
    "speed": 6, "luck": 5, "harvesting": 12, "run_won": false,
    "owned_synergies": {"total_items": 6, "trees": 2, "turrets": 0, "burn": 0, "explosive": 0, "pierce_bounce": 1}
  },
  "ui_category": "",
  "ui_options": [],
  "shop_state": {}
}
```

- `mode`: `"combat"` | `"level_up"` | `"shop"` | `"popup"` | `"dead"` | `"menu"`.
- `spawns[*].kind`: `"spawn"` (red spawn `X`) or `"puddle"` (`FirePuddles` ground hazard).
- `pickups[*].kind`: `"material"` | `"fruit"` | `"crate"`.
- `ui_category`: `"character"` | `"weapon"` | `"upgrade"` | `"crate"` (with `ui_options` carrying `idx`, `id`, `text`, and optional `action`/`is_reroll`/`cost`/`recycle_gold`).
- `shop_state`: `gold`, `reroll_cost`, `can_reroll`, `rerolls_used`, `buys_used`, `max_weapon_tier`, `equipped_weapons` (`idx`, `id`, `tier`, `can_combine`), and `cards` (`idx`, `id`, `is_weapon`, `tier`, `sets`, `price`, `affordable`, `slot_blocked`, `can_buy`, `can_lock`, `can_ban`, `is_locked`, `text`).

## 2. Bidirectional Control Commands (UDP 5056, Python -> Godot)

- `{"cmd": "move", "action": 0..8, "auto_ui": true, "bandit_ui": true, "time_scale": 1.0..8.0}` — drives native `button_move_*` inputs and combat `Engine.time_scale` (auto-resets to `1.0` on menus or after 1.5s watchdog timeout).
- `{"cmd": "ui_pick", "category": "<cat>", "idx": <int>}` — activates `InventoryElement` (`element_pressed`) or upgrade/crate button (`pressed`).
- `{"cmd": "shop_action", "action": "buy|reroll|lock|ban|combine|recycle|go", "idx": <int>}` — executes native shop actions.
- `{"cmd": "stop"}` — immediately releases all held inputs and resets `Engine.time_scale = 1.0`.

## 3. Combat PPO Observation (177 floats) & Action Space (Discrete 9)

Built by `src/state_bridge.py` (`OBS_DIM = 177`) in player-relative, arena-normalized coordinates (`lx = x - arena.min_x`, `ly = y - arena.min_y`):
- **Player self-state (7):** normalized `(x, y)` in `[-1, 1]`, distances to walls (`left`, `right`, `top`), `hp / max_hp`, `time_left / 60`.
- **Nearest K=12 enemies (48):** `(dx, dy, vx, vy)`.
- **Nearest K=8 enemy projectiles (32):** `(dx, dy, vx, vy)`.
- **Nearest K=6 spawn marks / FirePuddles (18):** `(dx, dy, ttl)`.
- **Nearest K=8 pickups (24):** `(dx, dy, kind_flag)` (`material=0.25`, `fruit=0.75`, `crate=1.0`).
- **16-Sector Compass Radar (48):** per 22.5° sector `[0, 1]` closeness for `(threat, wall_raycast, pickup)` where `threat` is velocity- & elite-weighted (approaching bullets `1.30x`, receding bullets `0.25x`, elites/bosses `1.25x`, heavy hitters `1.12x`, fast closing chargers `1.15x`).
- **Zero-lag UDP reception:** `StateReceiver.recv_latest()` drains queued stale frames so live policies always act on the newest state.
- **Actions (9):** `0: idle, 1: N, 2: NE, 3: E, 4: SE, 5: S, 6: SW, 7: W, 8: NW` (Brotato auto-aims weapons).

## 4. Strategic RL Schemas (Shop, Stats & Enemies)

- **EnemyCodex Forecast (6 floats, `src/enemy_codex.py`):** learned per-wave forecast for `wave + 1` — `log1p(avg_hp)`, `log1p(dmg_threat)`, `avg_speed`, `peak_enemies`, `peak_projectiles`, `max(elite_rate, death_rate)`.
- **ShopQNet State (14 floats) & Actions (Discrete 7, `src/shop_agent.py`):** `[wave, next_danger, gold, reroll_cost, rerolls_used, buys_used, best_buy_score, cost_ratio, best_lock_score, weapons_filled, can_combine, can_recycle_upgrade, ban_urgency, survival_deficit]` -> `0: BUY, 1: REROLL, 2: LOCK, 3: SAVE_GO, 4: COMBINE, 5: RECYCLE, 6: BAN`.
- **Combo-Aware Dueling CardValueNet v3 (`src/card_value_net.py`):** `68` numeric floats (`player_stats 18` + `equipped_loadout_composition 18` [16 weapon sets, avg tier, weapon diversity] + `owned_synergies 6` [total items, trees, turrets, burn, explosive, pierce/bounce] + `enemy_forecast 6` + signed `card_deltas 20` [split `life_steal` vs `hp_regen`, `engineering`, passive flags]) + learned `8`-dim Character Embedding (`nn.Embedding`) -> $Q(s, \text{char}, c) = V(s, \text{char}) + (A(s, \text{char}, c) - A(s, \text{char}, 0))$, trained on wave-centered returns $5.0 + (G_w - b(w))$.
