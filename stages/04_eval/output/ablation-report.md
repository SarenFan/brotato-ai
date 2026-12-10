# Stage 04 — Hierarchical RL Ablation & Progression Report

- **Generated:** `2026-12-10T17:12:37`
- **Total Real-Brotato Runs:** `997` | **PPO Updates:** `1822` | **All-Time Best Wave:** `W17` | **Wave 20 Clears:** `0`

## 1. Era-by-Era Progression (Ablation Timeline)

| Architecture Era | Runs | Mean Wave | Median | `<= W6` Deaths | `>= W10` Rate | `>= W12` Rate | Best Wave |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. Early Sim-to-Real Transfer (Runs 1–30) | 30 | `2.73` | `2.0` | `97%` | `0%` | `0%` | **W7** |
| 2. 177-Dim Radar + Shop DQN (Runs 287–346) | 60 | `7.90` | `8.0` | `12%` | `25%` | `0%` | **W11** |
| 3. Multi-Char Exploration + EnemyCodex (Runs 347–726) | 380 | `6.13` | `6.0` | `52%` | `13%` | `6%` | **W17** |
| 4. UCB Fix + Residual Dueling CardNet (Runs 727+) | 271 | `8.57` | `8.0` | `17%` | `39%` | `13%` | **W17** |
| 5. Latest 50 Runs Snapshot | 50 | `9.02` | `9.0` | `6%` | `48%` | `8%` | **W15** |

![Learning Curve](learning_curve.svg)

## 2. Self-Discovered Top Characters (BuildBandit, Last 100 Telemetry Runs)

| Character | Runs | Mean Wave | `>= W10` | Best Wave |
|---|---:|---:|---:|---:|
| `doctor` | 25 | `10.76` | 21 | W14 |
| `cryptid` | 19 | `10.58` | 15 | W15 |
| `wildling` | 3 | `9.33` | 1 | W13 |
| `crazy` | 5 | `8.80` | 2 | W13 |
| `golem` | 4 | `8.25` | 1 | W10 |
| `builder` | 8 | `8.12` | 2 | W11 |
| `mage` | 4 | `7.00` | 0 | W8 |
| `cyborg` | 11 | `6.45` | 0 | W9 |
| `well_rounded` | 2 | `9.00` | 1 | W10 |
| `saver` | 2 | `9.00` | 1 | W10 |

## 3. Live Self-Learned Enemy Difficulty Profile (`EnemyCodex`, Waves 8–17)

| Wave | Runs Seen | Death Rate | Avg / Max HP | Avg Dmg | Max Hit Taken | Peak Enemies | Peak Projectiles |
|---|---:|---:|---:|---:|---:|---:|---:|
| **W8** | 287 | `36%` | `43.0` / `430` | `6.0` | `6.9` | `45.9` | `8.4` |
| **W9** | 183 | `12%` | `22.6` / `314` | `6.6` | `7.3` | `40.4` | `0.0` |
| **W10** | 161 | `47%` | `40.4` / `550` | `6.9` | `8.1` | `46.0` | `0.1` |
| **W11** | 86 | `33%` | `70.6` / `715` | `8.8` | `9.9` | `43.2` | `6.2` |
| **W12** | 58 | `19%` | `41.8` / `784` | `8.6` | `10.0` | `42.8` | `0.1` |
| **W13** | 47 | `43%` | `54.4` / `730` | `11.5` | `10.0` | `64.4` | `7.6` |
| **W14** | 27 | `67%` | `49.5` / `395` | `12.5` | `10.3` | `61.2` | `18.8` |
| **W15** | 8 | `38%` | `45.9` / `425` | `12.3` | `9.0` | `53.1` | `18.8` |
| **W16** | 5 | `0%` | `83.1` / `740` | `14.0` | `12.5` | `32.6` | `0.0` |
| **W17** | 5 | `100%` | `380.3` / `985` | `17.8` | `14.4` | `20.4` | `6.6` |
