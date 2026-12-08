# Pro-Player Tactics (Living Reference)

Distilled combat, movement, economy, and shop principles from pro Brotato runs and Danger 5 strategy guides. Used directly to design **RL reward shaping** (`stages/03_train/`) and **between-wave shop scoring** (`src/`).

## Sources Analyzed
- The Spiffing Brit — *I Became A GOD in BROTATO* (`Iaw3jLuIQ28`)
- Dex — *I Beat Brotato NIGHTMARE Mode Without Moving Once* (`kw_QEnfMIZ4`)
- Tizz — *I Played 100% of Brotato* (`wJO0WnlSOXo`)
- Dex — *The Most Broken MECHA Run* (`swze5PBbxik`)
- Rizzotto — *Using Loud to make the most BROKEN Brotato run* (`axmkDK2ziaI`)
- Dex — *I Became The True KING of Brotato* (`0Is8_SnfUsc`)
- RogueBrothers — *21 Tips and Tricks to MASH Brotato! (Danger 5 Guide)* (`3cS8SPKna-o`)
- RogueBrothers — *6 Tips and Tricks to Survive NIGHTMARE Difficulty* (`sgao68Baz6c`)

## 1. Movement & Positioning (Combat Policy / RL Rewards)
- **Perimeter loop over random zig-zag:** Move in a wide outer loop around the arena to herd enemies into a single predictable train behind you.
- **Corner avoidance:** Staying near corners risks getting boxed in during charger/elite waves—penalize low clearance to two walls simultaneously.
- **Spawn-X & projectile priority:** Red enemy projectiles and incoming spawn `X` marks are higher immediate threat than slow chasing mobs; dodge perpendicular to projectile velocity.
- **Controlled aggression:** Move only as much as needed to stay safe so you remain near material drops instead of starving your economy (`axmkDK2ziaI`).
- **Elite/Boss waves:** Never tunnel-vision an Elite; keep running the perimeter loop and chip it down while clearing regular mobs.

### Direct RL Reward-Shaping Signals
- `+survival_tick` for every frame alive.
- `-damage_taken` (large penalty scaled by `% max_hp` lost).
- `-corner_trap` small penalty when within danger radius of two walls while enemies are close.
- `+pickup_material` small reward for collecting materials (higher weight for healing fruits when `hp / max_hp < 0.75`).
- `+wave_clear` large terminal bonus on surviving to `time_left == 0`.

## 2. Looting & Economy
- **Active material sweeps:** Move through safe pockets to scoop materials mid-wave; uncollected materials roll into the next wave's double-bag, so don't die for low-value coins at low HP.
- **Trees & crates:** Extra trees spawn crates and healing fruits (`Iaw3jLuIQ28`), which massively accelerate item economy—break trees when safe, and recycle off-build crate items for cash (`axmkDK2ziaI`).
- **Pickup range:** Small investments in pickup range let the agent collect materials while kiting safely (`Iaw3jLuIQ28`).

## 3. Shop & Upgrade Priorities (Between-Wave Heuristic)
- **Single primary scaling stat:** Lock onto one weapon class / primary damage stat (e.g., Ranged Damage for SMGs/Slingshots, Melee for Knives/Spears, Engineering for Turrets). Reject or recycle items that penalize your primary stat, Armor, or Attack Speed (`0Is8_SnfUsc`, `axmkDK2ziaI`).
- **Early game (Waves 1–5):** Fill all **6 matching weapon slots** first, then prioritize **Harvesting**, **XP Gain**, and flat primary damage. Avoid over-rerolling early; don't prematurely combine two weapons if it leaves you with an empty slot and lower total DPS (`kw_QEnfMIZ4`).
- **Mid game (Waves 6–12):** Pivot from Harvesting into **Attack Speed**, **Crit / Pierce / Bounce**, and a reliable **healing engine** (**Life Steal** for fast-firing weapons or **HP Regen** for slower/turret builds—without healing, mid-game spikes end runs immediately, `kw_QEnfMIZ4`).
- **Late game (Waves 13–20+):** Prioritize **Armor (target 10+)**, **Max HP toward ~50**, then **Dodge (20%+ before Wave 14, scaling toward 60% cap)** since Dodge multiplies your effective HP pool (`3cS8SPKna-o`, `Iaw3jLuIQ28`, `0Is8_SnfUsc`).
- **Universal Attack Speed & Melee Range:** Attack Speed scales DPS, horde clear, elite kill time, and Life Steal procs across nearly every weapon class; on melee builds, extra **Range** improves safe spacing while dodging (`sgao68Baz6c`).
- **Fast vs. Slow Healing Rule:** Fast-attacking weapons scale best with **Life Steal**; slow-attacking weapons scale best with **HP Regeneration** (`3cS8SPKna-o`).
- **Shop Locking Discipline:** Do not lock mediocre items in early waves—locking eats slots that could roll needed weapon upgrades (`3cS8SPKna-o`).
- **Learned Build Discovery (`build_bandit.py`):** Rather than locking the AI to one gun, the live runner uses a **UCB1 Multi-Armed Bandit** to explore all unlocked characters, weapons (melee, ranged, elemental, engineering), upgrades, and shop items—tracking which combinations actually reach the highest waves.
