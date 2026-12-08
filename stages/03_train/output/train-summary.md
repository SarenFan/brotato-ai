# Stage 03 Training Summary (Sim-to-Real PPO)

- **Device:** `cuda` (NVIDIA GeForce GTX 1660 SUPER)
- **Total simulated steps:** 79,872 (76.8 s)
- **Checkpoint:** `stages/03_train/output/ppo_brotato.pt`
- **Inference p95 latency:** 0.251 ms

## Simulator Benchmark (30 deterministic test waves)

| Policy | Wave Clear Rate | Mean Survival (s) | Mean Materials | Mean Reward |
|---|---:|---:|---:|---:|
| Random | 0.0% | 6.3 | 3.8 | -15.28 |
| Heuristic (Potential Field) | 6.7% | 13.4 | 6.2 | -12.77 |
| **PyTorch PPO (Ours)** | **3.3%** | **14.6** | **5.2** | **-14.57** |

- **Verdict:** `pass`
