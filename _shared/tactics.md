# Pro-Player Tactics (Living Wave-20 Reference)

Distilled combat, movement, economy, rarity, and Wave-20 build strategy from 8 Danger 5 / Nightmare Brotato runs. Directly governs **RL reward shaping** (`src/train_live_ppo.py`), **build & rarity priors** (`src/build_bandit.py`), **shop macro-actions** (`src/shop_agent.py`), and **stat/enemy learning** (`src/card_value_net.py`, `src/enemy_codex.py`).

## Sources Analyzed
- The Spiffing Brit — *I Became A GOD in BROTATO* (`Iaw3jLuIQ28`)
- Dex — *I Beat Brotato NIGHTMARE Mode Without Moving Once* (`kw_QEnfMIZ4`)
- Tizz — *I Played 100% of Brotato* (`wJO0WnlSOXo`)
- Dex — *The Most Broken MECHA Run* (`swze5PBbxik`)
- Rizzotto — *Using Loud to make the most BROKEN Brotato run* (`axmkDK2ziaI`)
- Dex — *I Became The True KING of Brotato* (`0Is8_SnfUsc`)
- RogueBrothers — *21 Tips and Tricks to MASH Brotato! (Danger 5 Guide)* (`3cS8SPKna-o`)
- RogueBrothers — *6 Tips and Tricks to Survive NIGHTMARE Difficulty* (`sgao68Baz6c`)

---

## 1. Movement & Wave-by-Wave Combat Playbook (Combat PPO)
- **Wide perimeter loop:** Kite in a smooth outer circle to herd enemies into a single predictable train rather than zigzagging into ambushes (`3cS8SPKna-o`).
- **Corner avoidance:** Never linger near two walls simultaneously—Wave 8–15 chargers and bosses box corner-huggers in instantly.
- **Threat hierarchy:** (1) Incoming red projectiles (dodge perpendicular), (2) `FirePuddles` ground hazards, (3) imminent red spawn `X` marks, (4) fast chargers/elites, (5) slow mobs.
- **Anti-coin-greed in danger:** Uncollected materials roll into next wave's double-bag—never dive into enemies or bullets for coins when HP < 65% (`axmkDK2ziaI`). Only sweep materials when safe; prioritize healing fruits when HP < 80% and crates whenever reachable.
- **Key Wave Checkpoints (verified in `EnemyCodex`):**
  - **Waves 1–3:** Build momentum and sweep coins freely while dodging low-HP mobs.
  - **Waves 4–5:** First ranged Spitters—sidestep red projectiles cleanly.
  - **Waves 7–8:** Egg/Buffer & heavy HP jump (`avg_hp` 2.6x jump)—kill buffers quickly and stay clear of clusters.
  - **Wave 9:** High-speed swarm (`375+` speed)—maintain continuous wide circles; positive `% Speed` is critical.
  - **Waves 11–12 & 14–15:** Elites, dense hordes, and bullet swarms—never tunnel-vision an Elite; loop the arena perimeter and chip it down while clearing mobs (`0Is8_SnfUsc`).
  - **Wave 20 (Boss Wave):** Survival beats greed—dodge boss bullet patterns & AoE zones, rely on Armor + Dodge + Healing sustain, and burn down the bosses.

### Combat RL Reward-Shaping Contract (`src/train_live_ppo.py`)
- `+survival_tick` during active wave (`time_left > 0.25s`, preventing post-wave auto-vacuum reward leakage).
- Progressive wave-clear bonus (`+5.0 + 0.5 * wave`), `+2.0` no-hit clear bonus, and **`+35.0` Wave 20 Victory jackpot**.
- Stronger early-death punishment below Wave 7 (`W1: -10.1` → `W6: -5.85`, `W7–13: -5.0`, `W14–19: -3.5`).
- Sharper hit penalty on Wave 7+ (`-2.0 - 4.0 * dhp/max_hp`, extra `-0.6` below 50% HP) and coin-greed gating (coins pay only when `HP >= 65%` and no enemy/projectile within `140px`).
- Escalating corner-trap penalty (`1.0x -> 2.5x`) and dense enemy/projectile/`FirePuddle`/spawn-X proximity shaping.

---

## 2. Core Math: Scaling DPS & Effective HP to Wave 20
- **Multiplicative DPS:** $\text{DPS} \propto (\text{Base} + \text{Scale} \times \text{PrimaryDmg}) \times (1 + \text{\%Dmg}) \times (1 + \text{AtkSpd}) \times \text{Crit}$. Stacking *both* flat primary damage and multiplicative `% Damage` + `Attack Speed` scales exponentially faster than stacking only one stat (`3cS8SPKna-o`, `0Is8_SnfUsc`).
- **Armor Mitigation:** $\text{DmgTaken} = \frac{15}{15 + \text{Armor}}$ (`5 Armor = -25%`, `10 Armor = -40%`, `15 Armor = -50%`). Every Armor point adds +6.67% EHP (`3cS8SPKna-o`).
- **Dodge Multiplier:** Hard-capped at **60%**; scales EHP nonlinearly once Max HP & Armor are built (`Iaw3jLuIQ28`, `0Is8_SnfUsc`).
- **Fast vs. Slow Healing Rule:** Fast weapons (SMGs, Knives, Claws) scale best with **Life Steal**; slow or turret weapons scale best with **HP Regeneration** (`3cS8SPKna-o`, `kw_QEnfMIZ4`).
- **Speed Floor:** Never let `% Speed` go negative—target **+5% to +20% Speed** by Wave 9+ so you can outrun chargers and weave through Wave 14–20 bullet patterns (`sgao68Baz6c`).

### Target Wave-20 Stat Checkpoints (Learned & Validated via `CardValueNet`)
| Phase | Weapons & Sets | Max HP | Armor | Dodge | Healing | Speed & Offense |
|---|---|---:|---:|---:|---|---|
| **Waves 1–5** | 6/6 matching + 2/4/6 set | `25–35` | `1–3` | `0–6%` | `2–4` | Early `Harvesting` (`10–25`), flat primary dmg |
| **Waves 6–10** | Tier 2 (Blue) + first Tier 3 | `45–60` | **`5–9`** | `10–20%` | **`6–10`** (LS/Regen) | `AtkSpd 20%+`, `Speed 5–12%`, `%Dmg 15%+` |
| **Waves 11–15** | Tier 3 (Purple) upgrades | `60–80` | **`10–14`** | **`25–45%`** | `10–14` | `Speed 10–18%`, Pierce/Bounce/Crit |
| **Waves 16–20** | **Tier 4 (Red)** weapons | `75–100+` | **`14–20`** | **`45–60%`** | `12–20` | High multiplicative DPS for Wave 20 Bosses |

---

## 3. Weapon Rarity, Economy & Shop Discipline (`shop_agent.py`, `build_bandit.py`)
- **Waves 1–2 Weapon Lock-In:** Brotato guarantees 2+ weapons per shop on Waves 1–2 (`3cS8SPKna-o`, `sgao68Baz6c`)—reroll aggressively on Waves 1–2 (`2g–4g`) to fill **6/6 matching weapon slots** before buying generic items.
- **Prioritize Higher-Rarity (Tier 2 / 3 / 4) Gear:** Purple (Tier 3) and Red (Tier 4) weapons jump base damage, stat scaling ratios, attack speed, and crit multipliers dramatically (`0Is8_SnfUsc`). Do **not** penalize Tier 3/4 upgrades merely because they cost more gold.
- **Locking Discipline:** Never lock low-tier filler early (wastes shop slots, `3cS8SPKna-o`). **DO `LOCK` unaffordable Tier 3/4 matching weapons and S-tier survival/DPS items** so you buy them on the very next wave!
- **Combine vs. Recycle Discipline:**
  - Never combine on Waves 1–4 if it drops weapon count below 6 with no replacement (`kw_QEnfMIZ4`).
  - At 6/6 slots, `COMBINE` matching pairs to upgrade tiers and open slots—and `RECYCLE` the weakest/lowest-tier equipped weapon whenever a **higher-tier matching weapon** sits slot-blocked in the shop!
- **Spend Gold Before Combat:** Leaving shop with `< 40g` after buying meaningful power/defense beats hoarding; never reroll past strong (`score >= 6.0`) affordable items outside Waves 1–2 weapon filling.
- **Banning & Crates:** Only permanently `BAN` true trap items (negative primary damage, `-Armor`, `-Attack Speed`, `-Speed` when slow). Take synergy/economy crates (`Tree`, `Piggy Bank`, `Gentle Alien`); `RECYCLE` off-build or drawback crates (`axmkDK2ziaI`).

---

## 4. Archetypes & Character Diversity (Avoiding Early-Game Traps)
- **Single Scaling Archetype per Run:**
  - **Melee (`Crazy`, `Brawler`, `Gladiator`, `Well-Rounded`):** `Melee Damage` + `Attack Speed` + `Range` (extends safe hit reach, `sgao68Baz6c`) + `Crit` + `Armor/Regen`.
  - **Ranged (`Ranger`, `Well-Rounded`, `Loud`):** `Ranged Damage` + `Attack Speed` + `Pierce/Bounce` + `Life Steal`.
  - **Elemental (`Mage`, `Old`):** `Elemental Damage` + burn spread (`Snake`/`Sausage`) + AoE.
  - **Engineering (`Builder`, `Engineer`, `Mecha`):** Turrets scale **only with `Engineering`** (ignore `% Damage`, `Attack Speed`, and `Crit` for turrets, `swze5PBbxik`, `kw_QEnfMIZ4`).
- **Avoid Early-Game Ceiling Traps (e.g., Wildling's Tier-2 Cap):** Wildling excels on Waves 1–7 (`Primitive` HP + free life steal) but caps weapons at **Tier 2 (Blue)**, creating a Wave 10–14 DPS wall.
- **Anti-Monopoly Bandit Exploration:** `BuildBandit` uses **Recency-Weighted UCB1 (`c = 2.2`, `decay = 0.992`, `eff_pulls >= 1.5`)**, convex Wave-20 credit, a **10-run fair trial** for every newly unlocked character, **70% Top-5 / 25% Ranks 6–15 / 5% tail** weighted sampling, and a **strict 1-run consecutive cap** (no character may be picked twice in a row during training).
