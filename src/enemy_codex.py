"""Self-learned Enemy & Wave Threat Codex built purely from live combat observations.

Persisted to `stages/03_train/output/enemy_codex.json`.
Zero hardcoded wave difficulty tables or enemy stats: every wave's HP, contact/projectile
damage, actual max hit taken, movement speed, horde density, projectile count, elite rate,
and empirical death rate are learned directly from live Brotato combat packets.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CODEX_PATH = ROOT / "stages" / "03_train" / "output" / "enemy_codex.json"

ENEMY_FORECAST_DIM = 6


def normalize_enemy_type(raw_name: str) -> str:
    """Strip Godot node instance suffixes (`@BabyAlien@123`, `Charger42` -> `babyalien`, `charger`)."""
    s = raw_name.strip().lower()
    s = re.sub(r"^@+", "", s)
    s = re.sub(r"@\d+$", "", s)
    s = re.sub(r"\d+$", "", s)
    s = re.sub(r"[^a-z0-9_]+", "_", s).strip("_")
    return s or "unknown"


class EnemyCodex:
    """Online learner for per-wave enemy threat profiles and per-species enemy stats."""

    def __init__(self, path: Path = CODEX_PATH) -> None:
        self.path = path
        self.waves: dict[str, dict[str, float]] = {}
        self.enemies_by_type: dict[str, dict[str, float]] = {}
        self._reset_wave_accum()
        self._load()

    def _reset_wave_accum(self) -> None:
        self._cur_wave: int = 0
        self._frames: int = 0
        self._hp_sum: float = 0.0
        self._hp_n: int = 0
        self._max_hp: float = 0.0
        self._dmg_sum: float = 0.0
        self._dmg_n: int = 0
        self._max_dmg: float = 0.0
        self._spd_sum: float = 0.0
        self._spd_n: int = 0
        self._peak_enemies: int = 0
        self._peak_projs: int = 0
        self._saw_elite: bool = False
        self._max_hit_taken: float = 0.0
        self._total_dmg_taken: float = 0.0
        self._hits_taken: int = 0

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data.get("waves"), dict):
                self.waves = data["waves"]
            if isinstance(data.get("enemies_by_type"), dict):
                self.enemies_by_type = data["enemies_by_type"]
        except Exception:
            pass

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "waves": self.waves,
            "enemies_by_type": self.enemies_by_type,
        }
        self.path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    def observe_combat_packet(self, pkt: dict[str, Any], hp_lost: float = 0.0) -> None:
        """Record live enemy stats, projectiles, elites, and actual damage taken on this frame."""
        wave = int(pkt.get("wave", 0))
        if wave <= 0:
            return
        if self._cur_wave > 0 and wave != self._cur_wave and self._frames > 0:
            # Safety flush if a wave number jumped unexpectedly
            self.finish_wave(self._cur_wave, cleared=True)

        self._cur_wave = wave
        self._frames += 1

        if hp_lost > 0.0:
            self._hits_taken += 1
            self._total_dmg_taken += float(hp_lost)
            if hp_lost > self._max_hit_taken:
                self._max_hit_taken = float(hp_lost)

        enemies = pkt.get("enemies", []) or []
        projs = pkt.get("projectiles", []) or []
        if len(enemies) > self._peak_enemies:
            self._peak_enemies = len(enemies)
        if len(projs) > self._peak_projs:
            self._peak_projs = len(projs)

        # Sample enemy stats (every 3rd frame to keep CPU overhead negligible at 30 Hz)
        if self._frames % 3 != 1 or not enemies:
            return

        for e in enemies:
            hp = float(e.get("hp", 1.0))
            max_hp = max(hp, float(e.get("max_hp", hp)))
            dmg = float(e.get("damage", 0.0))
            proj_dmg = float(e.get("proj_damage", 0.0))
            eff_dmg = max(dmg, proj_dmg)
            spd = float(e.get("speed", 0.0))
            if spd <= 0.0:
                vx = float(e.get("vx", 0.0))
                vy = float(e.get("vy", 0.0))
                spd = math.hypot(vx, vy)
            is_elite = bool(e.get("is_elite", False)) or (max_hp >= 300.0)

            self._hp_sum += max_hp
            self._hp_n += 1
            if max_hp > self._max_hp:
                self._max_hp = max_hp
            if eff_dmg > 0.0:
                self._dmg_sum += eff_dmg
                self._dmg_n += 1
                if eff_dmg > self._max_dmg:
                    self._max_dmg = eff_dmg
            if spd > 1.0:
                self._spd_sum += spd
                self._spd_n += 1
            if is_elite:
                self._saw_elite = True

            # Update per-species codex entry
            etype = normalize_enemy_type(str(e.get("type", "")))
            if etype != "unknown":
                entry = self.enemies_by_type.get(etype)
                if entry is None:
                    self.enemies_by_type[etype] = {
                        "samples": 1.0,
                        "avg_hp": round(max_hp, 2),
                        "max_hp": round(max_hp, 2),
                        "avg_damage": round(eff_dmg, 2),
                        "avg_proj_damage": round(proj_dmg, 2),
                        "avg_speed": round(spd, 2),
                        "elite_rate": 1.0 if is_elite else 0.0,
                        "min_wave": float(wave),
                        "max_wave": float(wave),
                    }
                else:
                    n = float(entry.get("samples", 1.0)) + 1.0
                    lr = max(0.02, 1.0 / n)
                    entry["samples"] = n
                    entry["avg_hp"] = round(float(entry["avg_hp"]) * (1.0 - lr) + max_hp * lr, 2)
                    entry["max_hp"] = round(max(float(entry["max_hp"]), max_hp), 2)
                    if eff_dmg > 0.0:
                        entry["avg_damage"] = round(float(entry["avg_damage"]) * (1.0 - lr) + eff_dmg * lr, 2)
                    if proj_dmg > 0.0:
                        entry["avg_proj_damage"] = round(float(entry["avg_proj_damage"]) * (1.0 - lr) + proj_dmg * lr, 2)
                    if spd > 1.0:
                        entry["avg_speed"] = round(float(entry["avg_speed"]) * (1.0 - lr) + spd * lr, 2)
                    entry["elite_rate"] = round(float(entry["elite_rate"]) * (1.0 - lr) + (1.0 if is_elite else 0.0) * lr, 3)
                    entry["min_wave"] = float(min(int(entry.get("min_wave", wave)), wave))
                    entry["max_wave"] = float(max(int(entry.get("max_wave", wave)), wave))

    def finish_wave(self, wave: int, cleared: bool) -> None:
        """Fold the finished wave's observed combat telemetry into the persistent Wave Codex."""
        w = int(wave) if wave > 0 else self._cur_wave
        if w <= 0 or self._frames == 0:
            self._reset_wave_accum()
            return

        avg_hp = (self._hp_sum / self._hp_n) if self._hp_n > 0 else 10.0
        avg_dmg = (self._dmg_sum / self._dmg_n) if self._dmg_n > 0 else max(1.0, self._max_hit_taken)
        avg_spd = (self._spd_sum / self._spd_n) if self._spd_n > 0 else 140.0
        key = str(w)
        prev = self.waves.get(key)

        if prev is None:
            self.waves[key] = {
                "runs": 1.0,
                "deaths": 0.0 if cleared else 1.0,
                "avg_hp": round(avg_hp, 2),
                "max_hp": round(self._max_hp, 2),
                "avg_damage": round(avg_dmg, 2),
                "max_damage": round(self._max_dmg, 2),
                "max_hit_taken": round(self._max_hit_taken, 2),
                "avg_speed": round(avg_spd, 2),
                "peak_enemies": float(self._peak_enemies),
                "peak_projectiles": float(self._peak_projs),
                "elite_rate": 1.0 if self._saw_elite else 0.0,
            }
        else:
            runs = float(prev.get("runs", 0.0)) + 1.0
            lr = max(0.05, 1.0 / runs)
            prev["runs"] = runs
            prev["deaths"] = float(prev.get("deaths", 0.0)) + (0.0 if cleared else 1.0)
            prev["avg_hp"] = round(float(prev.get("avg_hp", avg_hp)) * (1.0 - lr) + avg_hp * lr, 2)
            prev["max_hp"] = round(max(float(prev.get("max_hp", 0.0)), self._max_hp), 2)
            prev["avg_damage"] = round(float(prev.get("avg_damage", avg_dmg)) * (1.0 - lr) + avg_dmg * lr, 2)
            prev["max_damage"] = round(max(float(prev.get("max_damage", 0.0)), self._max_dmg), 2)
            if self._max_hit_taken > 0.0:
                old_hit = float(prev.get("max_hit_taken", 0.0))
                prev["max_hit_taken"] = round(old_hit * (1.0 - lr) + self._max_hit_taken * lr if old_hit > 0 else self._max_hit_taken, 2)
            prev["avg_speed"] = round(float(prev.get("avg_speed", avg_spd)) * (1.0 - lr) + avg_spd * lr, 2)
            prev["peak_enemies"] = round(float(prev.get("peak_enemies", 0.0)) * (1.0 - lr) + float(self._peak_enemies) * lr, 2)
            prev["peak_projectiles"] = round(float(prev.get("peak_projectiles", 0.0)) * (1.0 - lr) + float(self._peak_projs) * lr, 2)
            prev["elite_rate"] = round(float(prev.get("elite_rate", 0.0)) * (1.0 - lr) + (1.0 if self._saw_elite else 0.0) * lr, 3)

        self._reset_wave_accum()

    def forecast(self, next_wave: int) -> dict[str, float]:
        """Predict enemy stats for `next_wave` using learned history (extrapolates smoothly if unseen)."""
        w = max(1, int(next_wave))
        entry = self.waves.get(str(w))
        if entry is not None and float(entry.get("runs", 0.0)) >= 1.0:
            runs = max(1.0, float(entry.get("runs", 1.0)))
            return {
                "avg_hp": float(entry.get("avg_hp", 15.0)),
                "max_hp": float(entry.get("max_hp", 20.0)),
                "avg_damage": float(entry.get("avg_damage", 2.0)),
                "max_damage": float(entry.get("max_damage", 3.0)),
                "max_hit_taken": float(entry.get("max_hit_taken", 0.0)),
                "avg_speed": float(entry.get("avg_speed", 140.0)),
                "peak_enemies": float(entry.get("peak_enemies", 10.0)),
                "peak_projectiles": float(entry.get("peak_projectiles", 0.0)),
                "elite_rate": float(entry.get("elite_rate", 0.0)),
                "death_rate": float(entry.get("deaths", 0.0)) / runs,
                "runs": runs,
            }

        # Extrapolate smoothly from the highest seen wave below `w` (if any)
        seen_below = sorted(int(k) for k in self.waves.keys() if k.isdigit() and int(k) < w)
        if seen_below:
            ref_w = seen_below[-1]
            ref = self.forecast(ref_w)
            dw = w - ref_w
            return {
                "avg_hp": ref["avg_hp"] * (1.14 ** dw),
                "max_hp": ref["max_hp"] * (1.14 ** dw),
                "avg_damage": ref["avg_damage"] * (1.09 ** dw),
                "max_damage": ref["max_damage"] * (1.09 ** dw),
                "max_hit_taken": ref["max_hit_taken"] * (1.09 ** dw),
                "avg_speed": min(350.0, ref["avg_speed"] * (1.02 ** dw)),
                "peak_enemies": min(60.0, ref["peak_enemies"] * (1.06 ** dw)),
                "peak_projectiles": min(35.0, ref["peak_projectiles"] + 0.8 * dw),
                "elite_rate": ref["elite_rate"],
                "death_rate": ref["death_rate"],
                "runs": 0.0,
            }

        # Cold-start neutral estimate before the very first wave is observed
        return {
            "avg_hp": 10.0 + 4.0 * w,
            "max_hp": 15.0 + 6.0 * w,
            "avg_damage": 1.0 + 0.8 * w,
            "max_damage": 2.0 + 1.0 * w,
            "max_hit_taken": 0.0,
            "avg_speed": 130.0 + 4.0 * w,
            "peak_enemies": 8.0 + 1.5 * w,
            "peak_projectiles": 0.0,
            "elite_rate": 0.0,
            "death_rate": 0.0,
            "runs": 0.0,
        }

    def forecast_vector(self, next_wave: int) -> list[float]:
        """Return 6 normalized floats [0, 1] for neural networks (`CardValueNet`).

        Uses log1p scaling on HP and damage so both early waves (HP 10->40) and
        late elite/boss waves (HP 200->2500) keep sharp resolution without saturating.
        """
        f = self.forecast(next_wave)
        dmg_threat = max(f["avg_damage"], f["max_damage"] * 0.75, f["max_hit_taken"])
        danger = max(f["elite_rate"], f["death_rate"])
        return [
            min(1.0, math.log1p(max(0.0, f["avg_hp"])) / math.log1p(2500.0)),
            min(1.0, math.log1p(max(0.0, dmg_threat)) / math.log1p(50.0)),
            min(1.0, max(0.0, f["avg_speed"]) / 350.0),
            min(1.0, max(0.0, f["peak_enemies"]) / 60.0),
            min(1.0, max(0.0, f["peak_projectiles"]) / 30.0),
            min(1.0, max(0.0, danger)),
        ]

    def wave_summary(self, wave: int) -> str:
        f = self.forecast(wave)
        tag = f"n={int(f['runs'])}" if f["runs"] >= 1.0 else "extrap"
        return (
            f"W{wave}({tag}): hp~{f['avg_hp']:.0f} dmg~{f['avg_damage']:.1f} "
            f"(hit={f['max_hit_taken']:.1f}) spd~{f['avg_speed']:.0f} "
            f"E~{f['peak_enemies']:.0f} P~{f['peak_projectiles']:.0f} "
            f"elite={f['elite_rate']*100:.0f}% death={f['death_rate']*100:.0f}%"
        )
