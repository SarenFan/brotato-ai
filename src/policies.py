"""Shared action space, PyTorch Actor-Critic policy, and potential-field Heuristic baseline.

All policies consume the exact 129-float observation vector from `_shared/state-schema.md`
so they run identically in `sim_env.py` and live Brotato (`play_live.py`).
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from state_bridge import K_ENEMIES, K_PICKUPS, K_PROJECTILES, K_SPAWNS, OBS_DIM

# 0: idle, 1: N, 2: NE, 3: E, 4: SE, 5: S, 6: SW, 7: W, 8: NW
# Screen/Godot coordinates: +x is right (East), +y is down (South)
ACTION_DIRS: list[tuple[float, float]] = [
    (0.0, 0.0),
    (0.0, -1.0),
    (0.70710678, -0.70710678),
    (1.0, 0.0),
    (0.70710678, 0.70710678),
    (0.0, 1.0),
    (-0.70710678, 0.70710678),
    (-1.0, 0.0),
    (-0.70710678, -0.70710678),
]
NUM_ACTIONS = len(ACTION_DIRS)


def vec_to_action(vx: float, vy: float, deadzone: float = 0.08) -> int:
    """Snap a 2D desired movement vector (vx, vy) to the nearest discrete action 0..8."""
    mag = math.hypot(vx, vy)
    if mag < deadzone:
        return 0
    nx, ny = vx / mag, vy / mag
    best_a = 0
    best_dot = -2.0
    for a in range(1, NUM_ACTIONS):
        dx, dy = ACTION_DIRS[a]
        dot = nx * dx + ny * dy
        if dot > best_dot:
            best_dot = dot
            best_a = a
    return best_a


class ActorCritic(nn.Module):
    """Compact PyTorch Actor-Critic MLP (~35k params, <1ms inference on GTX 1660 Super)."""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = NUM_ACTIONS, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden, act_dim)
        self.critic = nn.Linear(hidden, 1)

        # Orthogonal init (standard PPO best practice)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.actor(h), self.critic(h).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> int:
        x = torch.as_tensor(obs, dtype=torch.float32, device=next(self.parameters()).device).unsqueeze(0)
        logits, _ = self.forward(x)
        if deterministic:
            return int(torch.argmax(logits, dim=-1).item())
        return int(Categorical(logits=logits).sample().item())


class HeuristicPolicy:
    """Potential-field kiting bot using only the 129-float observation vector.

    Implements `_shared/tactics.md`:
    - Strong repulsion from nearby enemies, red projectiles, and spawn X marks
    - Wall/corner avoidance + gentle tangential perimeter-loop bias
    - Safe attraction to materials and higher priority on healing fruits when low HP
    """

    def act(self, obs: np.ndarray) -> int:
        fx, fy = 0.0, 0.0
        px_norm, py_norm = float(obs[0]), float(obs[1])
        hp_ratio = float(obs[5])

        # Soft wall/corner repulsion + slight circular perimeter kiting bias
        if abs(px_norm) > 0.72:
            fx -= math.copysign((abs(px_norm) - 0.72) * 3.5, px_norm)
        if abs(py_norm) > 0.72:
            fy -= math.copysign((abs(py_norm) - 0.72) * 3.5, py_norm)
        # Tangential clockwise perimeter drift
        fx += -py_norm * 0.25
        fy += px_norm * 0.25

        # 1. Enemies (offset 7, 12 x 4)
        idx = 7
        for _ in range(K_ENEMIES):
            dx, dy, dvx, dvy = float(obs[idx]), float(obs[idx + 1]), float(obs[idx + 2]), float(obs[idx + 3])
            idx += 4
            if dx == 0.0 and dy == 0.0:
                continue
            # Lead enemy position slightly
            ex, ey = dx + dvx * 0.12, dy + dvy * 0.12
            d2 = ex * ex + ey * ey + 1e-4
            if d2 < 0.30:
                w = 0.09 / d2
                fx -= ex * w
                fy -= ey * w

        # 2. Enemy projectiles (offset 55, 8 x 4) — highest threat!
        for _ in range(K_PROJECTILES):
            dx, dy, dvx, dvy = float(obs[idx]), float(obs[idx + 1]), float(obs[idx + 2]), float(obs[idx + 3])
            idx += 4
            if dx == 0.0 and dy == 0.0:
                continue
            bx, by = dx + dvx * 0.18, dy + dvy * 0.18
            d2 = bx * bx + by * by + 1e-4
            if d2 < 0.35:
                w = 0.16 / d2
                fx -= bx * w
                fy -= by * w

        # 3. Spawn X marks (offset 87, 6 x 3)
        for _ in range(K_SPAWNS):
            dx, dy, ttl = float(obs[idx]), float(obs[idx + 1]), float(obs[idx + 2])
            idx += 3
            if dx == 0.0 and dy == 0.0:
                continue
            d2 = dx * dx + dy * dy + 1e-4
            if d2 < 0.12:
                w = (0.06 / d2) * (1.2 - min(1.0, ttl))
                fx -= dx * w
                fy -= dy * w

        # 4. Pickups (offset 105, 8 x 3)
        for _ in range(K_PICKUPS):
            dx, dy, kind_flag = float(obs[idx]), float(obs[idx + 1]), float(obs[idx + 2])
            idx += 3
            if dx == 0.0 and dy == 0.0:
                continue
            d = math.hypot(dx, dy) + 1e-4
            if d < 0.65:
                is_crate = kind_flag >= 0.95
                is_fruit = 0.7 <= kind_flag < 0.95
                if is_crate:
                    pull = 1.65
                elif is_fruit and hp_ratio < 0.80:
                    pull = 1.45
                else:
                    pull = 0.22
                fx += (dx / d) * pull
                fy += (dy / d) * pull

        return vec_to_action(fx, fy)
