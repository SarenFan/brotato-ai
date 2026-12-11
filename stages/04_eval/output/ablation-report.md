# Stage 04 — Hierarchical RL Ablation & Progression Report

- **Generated:** `2026-12-11T18:08:21`
- **Total Real-Brotato Runs:** `1309` | **PPO Updates:** `2511` | **All-Time Best Wave:** `W20` | **Wave 20 Reached:** `5` | **Wave 20 Wins:** `1`

## 1. Era-by-Era Progression (Ablation Timeline)

| Architecture Era | Runs | Mean Wave | Median | `<= W6` Deaths | `>= W10` Rate | `>= W12` Rate | Best Wave |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. Early Sim-to-Real Transfer (Runs 1–30) | 30 | `2.73` | `2.0` | `97%` | `0%` | `0%` | **W7** |
| 2. 177-Dim Radar + Shop DQN (Runs 287–346) | 60 | `7.90` | `8.0` | `12%` | `25%` | `0%` | **W11** |
| 3. Multi-Char Exploration + EnemyCodex (Runs 347–726) | 380 | `6.13` | `6.0` | `52%` | `13%` | `6%` | **W17** |
| 4. UCB Fix + Residual Dueling CardNet (Runs 727+) | 583 | `8.46` | `8.0` | `21%` | `37%` | `13%` | **W20** |
| 5. Latest 50 Runs Snapshot | 50 | `9.18` | `10.0` | `24%` | `52%` | `16%` | **W20** |

![Learning Curve](learning_curve.svg)

## 2. Self-Discovered Top Characters (BuildBandit, Last 100 Telemetry Runs)

| Character | Runs | Mean Wave | `>= W10` | Best Wave |
|---|---:|---:|---:|---:|
| `doctor` | 9 | `11.67` | 8 | W15 |
| `builder` | 22 | `10.91` | 10 | W20 |
| `lich` | 19 | `10.00` | 12 | W12 |
| `cryptid` | 10 | `9.10` | 5 | W11 |
| `engineer` | 4 | `8.50` | 1 | W11 |
| `chunky` | 3 | `6.67` | 0 | W8 |
| `crazy` | 4 | `6.50` | 0 | W7 |
| `buccaneer` | 3 | `6.00` | 0 | W8 |
| `explorer` | 3 | `4.67` | 0 | W6 |
| `one_arm` | 1 | `20.00` | 1 | W20 |

## 3. Live Self-Learned Enemy Difficulty Profile (`EnemyCodex`, Waves 8–20)

| Wave | Runs Seen | Death Rate | Avg / Max HP | Avg Dmg | Max Hit Taken | Peak Enemies | Peak Projectiles |
|---|---:|---:|---:|---:|---:|---:|---:|
| **W8** | 470 | `34%` | `41.0` / `430` | `5.8` | `7.8` | `38.6` | `7.0` |
| **W9** | 309 | `12%` | `21.2` / `314` | `6.5` | `8.2` | `34.8` | `0.0` |
| **W10** | 271 | `41%` | `39.2` / `550` | `6.9` | `8.8` | `36.9` | `0.5` |
| **W11** | 160 | `39%` | `79.5` / `715` | `8.8` | `11.6` | `36.5` | `4.5` |
| **W12** | 98 | `22%` | `49.4` / `784` | `8.9` | `11.1` | `40.9` | `0.8` |
| **W13** | 76 | `38%` | `59.0` / `730` | `11.7` | `11.4` | `53.2` | `5.3` |
| **W14** | 47 | `40%` | `48.8` / `395` | `12.3` | `10.5` | `54.9` | `16.6` |
| **W15** | 27 | `44%` | `46.3` / `425` | `12.2` | `10.6` | `58.0` | `16.4` |
| **W16** | 15 | `0%` | `83.8` / `1138` | `14.2` | `14.4` | `36.3` | `0.0` |
| **W17** | 15 | `53%` | `310.3` / `1101` | `17.9` | `16.5` | `33.2` | `4.8` |
| **W18** | 7 | `14%` | `84.1` / `515` | `17.6` | `17.6` | `43.3` | `10.3` |
| **W19** | 6 | `17%` | `92.2` / `1245` | `15.4` | `17.0` | `51.0` | `0.0` |
| **W20** | 6 | `83%` | `2929.4` / `32175` | `15.1` | `17.2` | `22.3` | `10.8` |
