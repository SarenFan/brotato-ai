"""Fast Gymnasium-compatible mini-Brotato arena simulator for Sim-to-Real PPO.

Outputs the exact 129-float normalized observation vector from `_shared/state-schema.md`
and implements the reward-shaping signals from `_shared/tactics.md`.
"""
from __future__ import annotations

import math
import numpy as np

from policies import ACTION_DIRS, NUM_ACTIONS
from state_bridge import OBS_DIM, packet_to_obs


class BrotatoSimEnv:
    """Fast 2D Brotato combat arena simulator (Gymnasium reset/step API)."""

    def __init__(self, seed: int | None = None, difficulty: float = 1.0) -> None:
        self.rng = np.random.default_rng(seed)
        self.difficulty = difficulty
        self.dt = 1.0 / 15.0  # 15 Hz control steps
        self.obs_dim = OBS_DIM
        self.act_dim = NUM_ACTIONS

        # Episode state
        self.arena_w = 1600.0
        self.arena_h = 1200.0
        self.wave_duration = 30.0
        self.time_left = 30.0
        self.tick = 0

        self.px = 800.0
        self.py = 600.0
        self.pvx = 0.0
        self.pvy = 0.0
        self.hp = 20.0
        self.max_hp = 20.0
        self.player_speed = 310.0
        self.invuln_timer = 0.0
        self.fire_cooldown = 0.0
        self.materials = 0

        self.enemies: list[dict] = []
        self.projectiles: list[dict] = []
        self.spawns: list[dict] = []
        self.pickups: list[dict] = []
        self.spawn_timer = 0.0

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # Domain randomization for Sim-to-Real transfer
        self.arena_w = float(self.rng.uniform(1400.0, 1800.0))
        self.arena_h = float(self.rng.uniform(1000.0, 1400.0))
        self.wave_duration = float(self.rng.uniform(25.0, 40.0))
        self.time_left = self.wave_duration
        self.tick = 0

        self.px = self.arena_w * 0.5 + float(self.rng.uniform(-120.0, 120.0))
        self.py = self.arena_h * 0.5 + float(self.rng.uniform(-120.0, 120.0))
        self.pvx = 0.0
        self.pvy = 0.0
        self.max_hp = float(self.rng.uniform(18.0, 26.0))
        self.hp = self.max_hp
        self.player_speed = float(self.rng.uniform(285.0, 340.0))
        self.invuln_timer = 0.0
        self.fire_cooldown = 0.0
        self.materials = 0

        self.enemies = []
        self.projectiles = []
        self.spawns = []
        self.pickups = []
        self.spawn_timer = 0.2

        # Initial spawn marks
        for _ in range(4):
            self._queue_spawn()

        return self._get_obs(), {"wave_cleared": False}

    def _queue_spawn(self) -> None:
        margin = 80.0
        for _ in range(8):
            sx = float(self.rng.uniform(margin, self.arena_w - margin))
            sy = float(self.rng.uniform(margin, self.arena_h - margin))
            if math.hypot(sx - self.px, sy - self.py) > 220.0:
                break
        is_shooter = bool(self.rng.random() < 0.28)
        self.spawns.append({
            "x": sx,
            "y": sy,
            "ttl": float(self.rng.uniform(0.65, 1.0)),
            "is_shooter": is_shooter,
        })

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        self.tick += 1
        dt = self.dt
        self.time_left = max(0.0, self.time_left - dt)
        reward = 0.02  # survival tick reward

        # 1. Move player
        ax, ay = ACTION_DIRS[int(action)]
        self.pvx = ax * self.player_speed
        self.pvy = ay * self.player_speed
        margin = 24.0
        self.px = float(np.clip(self.px + self.pvx * dt, margin, self.arena_w - margin))
        self.py = float(np.clip(self.py + self.pvy * dt, margin, self.arena_h - margin))

        if self.invuln_timer > 0.0:
            self.invuln_timer = max(0.0, self.invuln_timer - dt)

        # 2. Spawn queue progression (Danger-style pressure so random movement dies)
        self.spawn_timer -= dt
        if self.spawn_timer <= 0.0 and len(self.enemies) + len(self.spawns) < int(24 * self.difficulty):
            self._queue_spawn()
            if self.rng.random() < 0.35:
                self._queue_spawn()
            self.spawn_timer = float(self.rng.uniform(0.32, 0.65)) / self.difficulty

        remaining_spawns = []
        for s in self.spawns:
            s["ttl"] -= dt
            if s["ttl"] <= 0.0:
                spd = float(self.rng.uniform(170.0, 265.0)) * (0.78 if s["is_shooter"] else 1.0)
                self.enemies.append({
                    "x": s["x"],
                    "y": s["y"],
                    "vx": 0.0,
                    "vy": 0.0,
                    "hp": 16.0 if s["is_shooter"] else 22.0,
                    "speed": spd,
                    "is_shooter": s["is_shooter"],
                    "shoot_cd": float(self.rng.uniform(0.8, 1.8)),
                })
            else:
                remaining_spawns.append(s)
        self.spawns = remaining_spawns

        # 3. Auto-aiming ranged weapon (SMG/Slingshot style)
        self.fire_cooldown -= dt
        if self.fire_cooldown <= 0.0 and self.enemies:
            nearest_i = -1
            nearest_d2 = 380.0 * 380.0
            for i, e in enumerate(self.enemies):
                d2 = (e["x"] - self.px) ** 2 + (e["y"] - self.py) ** 2
                if d2 < nearest_d2:
                    nearest_d2 = d2
                    nearest_i = i
            if nearest_i >= 0:
                self.fire_cooldown = 0.24
                self.enemies[nearest_i]["hp"] -= 9.5
                if self.enemies[nearest_i]["hp"] <= 0.0:
                    dead = self.enemies.pop(nearest_i)
                    kind = "fruit" if self.rng.random() < 0.14 else "material"
                    self.pickups.append({"x": dead["x"], "y": dead["y"], "kind": kind, "value": 1})

        # 4. Update enemies & contact damage
        damage_taken = 0.0
        nearest_enemy_dist = 9999.0
        for e in self.enemies:
            dx = self.px - e["x"]
            dy = self.py - e["y"]
            dist = math.hypot(dx, dy) + 1e-6
            nearest_enemy_dist = min(nearest_enemy_dist, dist)

            if e["is_shooter"] and dist < 260.0:
                e["vx"] = 0.0
                e["vy"] = 0.0
            else:
                e["vx"] = (dx / dist) * e["speed"]
                e["vy"] = (dy / dist) * e["speed"]
                e["x"] = float(np.clip(e["x"] + e["vx"] * dt, margin, self.arena_w - margin))
                e["y"] = float(np.clip(e["y"] + e["vy"] * dt, margin, self.arena_h - margin))

            if e["is_shooter"]:
                e["shoot_cd"] -= dt
                if e["shoot_cd"] <= 0.0 and dist < 620.0:
                    e["shoot_cd"] = float(self.rng.uniform(1.6, 2.6))
                    pspd = float(self.rng.uniform(250.0, 340.0))
                    self.projectiles.append({
                        "x": e["x"],
                        "y": e["y"],
                        "vx": (dx / dist) * pspd,
                        "vy": (dy / dist) * pspd,
                    })

            if dist < 34.0 and self.invuln_timer <= 0.0:
                damage_taken += 4.0
                self.invuln_timer = 0.45

        # 5. Update enemy projectiles
        next_projs = []
        for pr in self.projectiles:
            pr["x"] += pr["vx"] * dt
            pr["y"] += pr["vy"] * dt
            if not (0.0 <= pr["x"] <= self.arena_w and 0.0 <= pr["y"] <= self.arena_h):
                continue
            if math.hypot(pr["x"] - self.px, pr["y"] - self.py) < 24.0:
                if self.invuln_timer <= 0.0:
                    damage_taken += 4.0
                    self.invuln_timer = 0.45
                continue
            next_projs.append(pr)
        self.projectiles = next_projs

        if damage_taken > 0.0:
            self.hp = max(0.0, self.hp - damage_taken)
            reward -= 2.0 * (damage_taken / 4.0)

        # 6. Corner-trap penalty (from _shared/tactics.md)
        near_x_wall = min(self.px, self.arena_w - self.px) < 130.0
        near_y_wall = min(self.py, self.arena_h - self.py) < 130.0
        if near_x_wall and near_y_wall and nearest_enemy_dist < 250.0:
            reward -= 0.03

        # 7. Pickups (magnetized within 110px)
        next_pickups = []
        for m in self.pickups:
            dx = self.px - m["x"]
            dy = self.py - m["y"]
            dist = math.hypot(dx, dy) + 1e-6
            if dist < 110.0:
                pull = 520.0 * dt
                m["x"] += (dx / dist) * pull
                m["y"] += (dy / dist) * pull
                dist = math.hypot(self.px - m["x"], self.py - m["y"])
            if dist < 28.0:
                if m["kind"] == "fruit":
                    low_hp = (self.hp / self.max_hp) < 0.75
                    self.hp = min(self.max_hp, self.hp + 4.0)
                    reward += 0.50 if low_hp else 0.15
                else:
                    self.materials += 1
                    reward += 0.15
            else:
                next_pickups.append(m)
        self.pickups = next_pickups

        terminated = self.hp <= 0.0
        truncated = (not terminated) and (self.time_left <= 0.0)
        if truncated:
            reward += 5.0  # wave cleared bonus!
        elif terminated:
            reward -= 5.0

        info = {
            "wave_cleared": truncated,
            "survival_time": self.wave_duration - self.time_left,
            "materials": self.materials,
            "hp_ratio": self.hp / self.max_hp,
        }
        return self._get_obs(), float(reward), terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        pkt = {
            "tick": self.tick,
            "mode": "combat",
            "wave": 1,
            "time_left": self.time_left,
            "arena": {"width": self.arena_w, "height": self.arena_h},
            "player": {
                "x": self.px,
                "y": self.py,
                "vx": self.pvx,
                "vy": self.pvy,
                "hp": self.hp,
                "max_hp": self.max_hp,
                "speed": self.player_speed,
                "materials": self.materials,
            },
            "enemies": self.enemies,
            "projectiles": self.projectiles,
            "spawns": self.spawns,
            "pickups": self.pickups,
        }
        return np.asarray(packet_to_obs(pkt), dtype=np.float32)
