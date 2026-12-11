# Development Changelog & Engineering Log

Chronological record of architecture milestones, root-cause fixes, and measured RL progress on real Brotato.

---

## v0.8 — First Wave 20 Boss Victory, Exact HP Fix, Shop Reroll/Combine Rebalance & Medal Auto-Clipper

### Added & Fixed
- **Milestone Achieved — First Autonomous Wave 20 Clear (Danger 0):**
  - Reached **Wave 20 five times** (`1,309` live runs, `2,511` PPO updates) and achieved the **first autonomous Wave 20 clear** (unlocking `One-Armed`, `EnemyCodex` covering all **20 waves** and **24 species**).
  - `Last 25` live exploration mean wave reached **`9.68`** (`median = 10.0`, `>= W10 = 56%`, `>= W12 = 28%`, `>= W15 = 16%`), and `CardValueNet` v3 (`311` updates) autonomously ranked **`Armor (+0.19)`** and **`Max HP (+0.11)`** as top Wave 14 needs.
- **Exact `Max HP` Telemetry & Accurate W20 Tracking (`mod_main.gd`, `check_stats.py`, `eval_benchmark.py`, `build_bandit.py`):**
  - Removed the `+10` offset from `stat_max_hp` in `mod_main.gd` so live telemetry matches the in-game Stats panel identically.
  - Separated `W20_reached` vs `W20_wins` across `check_stats.py`, `eval_benchmark.py`, and `build_bandit.json` (`_meta.w20_wins`).
- **Shop Reroll/Combine Rebalance, Weapon Coherence & Late Harvesting Stop (`shop_agent.py`, `build_bandit.py`):**
  - Softened immediate `REROLL` cost penalty (`-0.6 -> -0.25`), stopped punishing the 1st/2nd shop roll for RNG, lowered `must_spend` to `65g` on Wave 8+ when holding a Tier-1 weapon or survival deficit, and restricted `RECYCLE` to in-archetype upgrades (`REROLL` jumped `15 -> 33`, `COMBINE` `2 -> 7`, `RECYCLE` thrashing dropped `59 -> 16`).
  - Removed `character_builder` from wrench-only `ENGINEERING_CHARS` so Builder builds coherent 6-weapon loadouts while retaining `+Engineering` turret priority, and penalized pure `+Harvesting` after Wave 12.
- **Popup-Safe End-of-Run Closeout (`train_live_ppo.py`, `eval_benchmark.py`):**
  - Replaced single-frame `in_combat` exit checks with persistent `run_active` + `wave_pending_close` flags so `combat -> ChallengeCompletedUI popup -> EndRun` always closes the run cleanly and awards Wave-20 Victory credit to the right character.
- **Medal.tv Wave 20 Auto-Clipper (`src/medal_clip.py`):**
  - Added a zero-dependency Win32 `SendInput` Numpad 4 (`VK_NUMPAD4 = 0x64`, scan `0x4B`) trigger wired into `train_live_ppo.py`, `play_live.py`, and `eval_benchmark.py` to clip Wave 20 clears automatically.

---

## v0.7 — Velocity/Elite Radar, Zero-Lag Adaptive PPO, Combo-Aware `CardValueNet` v3 & Stage 04 Benchmark

### Added & Fixed
- **Velocity- & Elite-Weighted Threat Radar (`src/state_bridge.py`):**
  - Upgraded the 16-sector `threat_radar` **in-place** (`OBS_DIM = 177` preserved — zero PPO weight reset!): approaching enemy projectiles stand out (`1.30x`), receding projectiles fade (`0.25x`), elites/bosses (`1.25x`), heavy-damage enemies (`1.12x`), and closing chargers (`1.15x`) register higher danger directly in the radar vector.
- **Zero-Lag UDP Latest-Frame Drain, Between-Wave PPO Updates & Adaptive Speed (`src/state_bridge.py`, `src/train_live_ppo.py`, `src/play_live.py`):**
  - Added `StateReceiver.recv_latest()` to drain stale queued UDP packets before every movement step so the agent never acts on stale frames during bullet-hell waves.
  - Moved PPO GPU gradient updates out of active combat ticks to **end-of-wave / death boundaries** (with a `2x` buffer overflow safety valve), eliminating mid-wave dodge freezes.
  - Added adaptive late-wave speed (`--speed 4.0 --late-speed 2.0 --late-wave 11`) so early waves train fast while Waves 11–20 run at `2.0x` for ~2x finer reaction granularity.
- **Combo-Aware `CardValueNet` v3 + Owned-Item Synergies (`mod_main.gd`, `src/card_value_net.py`, `src/build_bandit.py`):**
  - Exported 6 factual owned-item synergy counts from `RunData.players_data[0].items` (`total_items`, `trees`, `turrets`, `burn`, `explosive`, `pierce_bounce`).
  - Upgraded `CardValueNet` to a **68-dim** Zero-Centered Dueling Residual MLP with an **8-dim learned Character Embedding**, 18 player stats, 18-dim equipped weapon-set mix, 6 owned-item synergy counts, 6 `EnemyCodex` forecast floats, and 20 signed card deltas with separated `d_lifesteal` vs `d_hp_regen`.
  - Applied **Wave-Baseline Centering** (`5.0 + (G_w - b(w))`) across `CardValueNet` and `BuildBandit` to eliminate Simpson's Paradox (high-tier late-wave items no longer penalized for having fewer remaining waves).
- **High-Rarity Locking, Purple-First Ordering & Wave 1–20 Defense/DPS Balance (`src/shop_agent.py`, `src/build_bandit.py`):**
  - Enabled `LOCK` for unaffordable and `slot_blocked` Tier 3/4 weapons (`max_locks = 2`, wipe protection, escalating `missed_lock` penalty) and Higher-Tier-First purchase priority (`+1.4` T3, `+2.4` T4) plus passive item priors (*Tardigrade*, *Bandana*, etc.).
  - Extended continuous Defense + DPS curve (`HP`, `Armor`, `Dodge`, `Healing`, `Offense`) from Wave 1 through Wave 20, including negative-Dodge trap deterrence, dead-healing suppression on Golem/Cryptid/Chunky, and `85g` `must_spend` trigger when behind on survival stats.
- **Stage 04 Evaluation & Ablation Suite (`src/eval_benchmark.py`):**
  - Generates `stages/04_eval/output/ablation-report.md` from live training/telemetry/codex logs and supports `--live --episodes N --mode ppo|reactive --speed 1.0` greedy evaluation writing `stages/04_eval/output/run-report.md`.

---

## v0.6 — Wave-20 Convex Shaping, Residual Dueling RL, 10-Run Fair Trial & Multi-Character Wave 17

### Added & Fixed
- **Wave-20 Convex Reward Curve (`src/shop_agent.py`, `src/train_live_ppo.py`, `src/build_bandit.py`):**
  - Raised strategic discount factor $\gamma: 0.85 \to 0.92$ with progressive wave-clear credit, a **Wave 20 Boss Victory jackpot**, and tiered death penalties (`W1–6` harsh, `W7–13` mid, `W14–19` lighter).
  - Added progressive PPO wave-clear bonus (`+5.0 + 0.5 * wave` + `+2.0` no-hit bonus + `+35.0` Wave 20 Victory), sharper Wave 7+ hit penalties, and **anti-coin-greed gating** (coins pay only when `HP >= 65%` and clear of enemies/bullets within `140px`).
  - Exported `RunData.is_run_won` and real enemy scene species (`e.filename.get_file().get_basename()`) in `mod_main.gd` (`21` real enemy species learned live).
- **Fixed Shop `hoard_death` Bug, Reroll-Spam & 6/6 `COMBINE` Guard (`src/shop_agent.py`):**
  - Replaced combat-gold-at-death with true `last_shop_gold_left` captured at `SAVE_GO` (archived poisoned replay to `_archive/shop_hoard_bug/`), added escalating `wasteful_reroll` penalties, boosted Tier 3/4 `LOCK` and `COMBINE`, and guarded `RECYCLE`/`COMBINE` so runs no longer drop to `5/6` weapons on Wave 13–14.
- **Residual Dueling `CardValueNet` & Higher-Rarity Scaling (`src/card_value_net.py`, `src/build_bandit.py`):**
  - Fixed Wave-8 baseline collapse (`V(Wave 8) ≈ 0.9` crushing Tier 3/4 cards) by scoring via wave-deconfounded Dueling Advantage (`prior + alpha * clip(2 * A(s, c), -4, +4)`) with `3x` faster `value_head` LR (`3e-3` vs `8e-4`).
  - Expanded `_shared/tactics.md` with full Wave-20 stat checkpoints, Brotato Armor/DPS math, Tier 2/3/4 rarity scaling, and **Engineering archetype** support.
- **Anti-Monopoly Bandit (`src/build_bandit.py`) & CLI Dashboard (`src/check_stats.py`):**
  - Implemented **strict 1-run no-back-to-back character cap**, **10-run fair trial** for newly unlocked characters, **70% Top-5 / 25% Mid-10 / 5% Tail** weighted sampling, and floored Recency-Weighted UCB (`c = 2.2`, `decay = 0.992`, `eff_pulls >= 1.5`) to prevent `eff_pulls -> 0` UCB explosions.
  - Added `src/check_stats.py` for instant one-command progress inspection.

---

## v0.5 — Self-Learned Enemy Stats, Dueling `CardValueNet`, Early-Death Shaping & ICM Sync

### Added
- **Full 16-Stat Live Telemetry & Live Enemy Stats (`mod/BrotatoAI-StateBridge/mod_main.gd`):**
  - Exported all 16 player stats from `/root/RunData` (`max_hp`, `armor`, `dodge`, `life_steal`, `hp_regen`, `attack_speed`, `melee_damage`, `ranged_damage`, `elemental_damage`, `percent_damage`, `crit_chance`, `engineering`, `range`, `speed`, `luck`, `harvesting`).
  - Exported per-enemy live telemetry (`max_hp`, `damage`, `proj_damage`, `speed`, `is_elite`) alongside existing combat coordinates.
  - Fixed crate item ID extraction to read the visible `ItemDescription`'s `item_data.my_id` instead of a hidden `"Item Name"` placeholder label.
- **Self-Learned Enemy & Wave Codex (`src/enemy_codex.py`):**
  - Learns per-wave (`avg_hp`, `max_hp`, `avg_damage`, actual `max_hit_taken`, `avg_speed`, `peak_enemies`, `peak_projectiles`, `elite_rate`, empirical `death_rate`) and per-species stats directly from live combat packets (`stages/03_train/output/enemy_codex.json`).
  - Produces a 6-float `log1p`-scaled forecast of `wave + 1` (with smooth extrapolation for unseen waves) that replaces hardcoded spike-wave flags once observed.
- **Dueling Stat- & Enemy-Aware `CardValueNet` (`src/card_value_net.py`):**
  - Zero-centered Dueling MLP $Q(s, c) = V(s) + (A(s, c) - A(s, 0))$ taking 36 purely objective floats: 16 player stats + 6 learned enemy forecast floats + 14 signed card stat deltas.
  - Trained via persistent 6,000-step Experience Replay (`card_replay.npz`) on real discounted future-wave returns $G_w$, smoothly handing over card scoring (`blend_alpha: 0.0 -> 0.85`) and printing counterfactual `Stat Needs` after every run.
- **Stronger Early-Death Penalties (Below Wave 7):**
  - Scaled death punishment linearly for Wave 1–6 deaths across Combat PPO (`-10.1` on Wave 1 → `-5.0` at Wave 7+), discounted wave returns $G_{w-1}$ (`-2.75` on Wave 2 death → `+1.0` at Wave 7+), and character/weapon UCB1 credit.
- **ICM Workspace Sync:** Updated `_shared/state-schema.md`, `_shared/constraints.md`, `AGENTS.md`, `CONTEXT.md`, and all `stages/01–04/CONTEXT.md` contracts (`python -I _tools/links.py`: 0 broken).

---

## v0.4 — 7-Action Shop Replay DQN, Escalating Mistake Penalties & Game Feature Coverage

### Added & Fixed
- **7-Action Contextual Replay DQN (`src/shop_agent.py`):** Replaced hardcoded economy rules with a 14-dim → 7-action neural Q-network (`BUY`, `REROLL`, `LOCK`, `SAVE_GO`, `COMBINE`, `RECYCLE`, `BAN`) backed by a 4,000-step persistent Experience Replay buffer and discounted future-wave credit assignment ($G_w$, $\gamma = 0.85$).
- **Full Native Shop & UI Feature Coverage (`mod_main.gd` + `src/build_bandit.py`):**
  - Native weapon `COMBINE` & `RECYCLE` via `WeaponsContainer` → `ItemPopup`, `BAN` via `ShopItem.ban_item()`, crate `take` vs. `recycle` UCB1 arms, level-up `RerollButton`, and learned weapon-set breakpoints (`primitive_2/4`, etc.).
- **Critical Economy Bug Fixes:**
  - Checked `price <= shop_gold` explicitly (Brotato keeps `BuyButton.disabled == false` with red text when unaffordable) and 6/6 weapon slot auto-combine legality.
  - Read `max_weapon_tier` from `RunData` (e.g., Wildling caps weapons at Tier 2) + failed-combine circuit breaker to prevent infinite combine loops.
  - Fixed `_locks_this_shop` reset timing (once per wave instead of mid-shop) and added escalating `1.0x -> 3.0x` repeat-mistake penalties for hoarding, junk buys, and bad rerolls.
  - Fixed Brotato spaced-`%` stat parsing (`+5 % Attack Speed`) and weapon ID normalization (`weapon_spear_1` vs. `spear_ii`).

---

## v0.3 — 177-Float Spatial Radar, Active-Wave Reward Shaping & Online 4x Live PPO

### Added & Fixed
- **16-Sector Compass Radar (`src/state_bridge.py`):** Expanded combat observation from 129 → **177 floats** (7 self + 48 enemies + 32 projectiles + 18 spawns/`FirePuddles` + 24 pickups + 48 compass radar for threat, wall raycast, and pickups).
- **Exact Arena Bounds & Hazard Export:** Exported `TileMap` `min_x/min_y` world origin and `FirePuddles` ground hazards; added escalating corner-trap penalties (`1.0x -> 2.5x`), strong hit penalties (`-1.5 - 3 * dhp/max_hp`), and fruit/crate approach & pickup rewards gated on active wave (`time_left > 0.25s`) to prevent post-wave auto-vacuum reward leakage.
- **Reliable Hands-Free Menu Navigation:** Fixed `InventoryElement` (`element_pressed`), Danger 0 BFS traversal with padlock filtering, preview-panel skipping (Mage/Diver description panels), and 3-repeat screen blacklist failsafe.

---

## v0.1–v0.2 — ICM Foundation, Bidirectional Godot 3.7 Bridge & Sim-to-Real Baseline

- Scaffolded 4-stage **ICM (Interpretable Context Methodology)** workspace (`stages/01–04`, `_shared/`, `_templates/`, `_tools/`).
- Built native Godot 3.7 `override.cfg` autoload bridge (`mod/BrotatoAI-StateBridge/mod_main.gd` + `mod/pack_mod.py`) streaming state on UDP `5055` (**29.6 Hz**, **0.289 ms** p95 parse latency, **0** schema errors) and executing native inputs + `Engine.time_scale` on UDP `5056` with global `F8` panic-stop.
- Distilled movement, kiting, and economy priors from 8 Danger 5 pro Brotato runs into `_shared/tactics.md`.
- Built fast Python Gymnasium-compatible mini-Brotato simulator (`src/sim_env.py`) and BC + PPO warm-start trainer (`src/train_ppo.py`: `0.251 ms` CUDA p95 latency on GTX 1660 Super; mean survival `6.3s` Random → `13.4s` Heuristic → `14.6s` IL+PPO).

---

## Measured Live Training Progress (Snapshot)

| Milestone | Runs | Mean Wave | `<= W6` | `>= W10` | Best Wave | Notes |
|---|---:|---:|---:|---:|---:|---|
| Early Live PPO (Runs 1–30) | 30 | `2.73` | `97%` | `0%` | `7` | Initial post-sim transfer |
| Wildling Era (Runs 287–346) | 60 | `7.90` | `12%` | `25%` | `14` | Wildling Tier-2 monopoly (`87%`) |
| Multi-Char Exploration (Runs 347–726) | 380 | `6.13` | `52%` | `12%` | **`17`** | Unlocked 5 new characters (`32 -> 37`), `Cryptid` & `Old` hit **W17** |
| **Post-UCB Fix (Last 50 of 779 runs)** | 50 | `8.54` | `14%` | `36%` | `17` | 1,266 PPO updates, 19 chars tested (`0` back-to-back), `122` T3 + `6` T4 buys |
| **v0.7 Baseline (Last 50 of 997 runs)** | 50 | `9.02` | `6%` | `48%` | `17` | 1,822 PPO updates, 40 chars unlocked (`Doctor` 10.42 avg, `Cryptid` 10.30 avg, `0/49` repeats) |
| **v0.8 Wave 20 Clear (Last 25 of 1,309 runs)** | **25** | **`9.68`** | **`28%`** | **`56%`** | **`20 (WIN!)`** | 2,511 PPO updates, **5x W20 / 1st W20 Win**, `CardNet` v3 (`311` upd) self-discovered `Armor #1, HP #2` |
