"""UDP receiver, schema validator, and 129-float observation vectorizer for Brotato.

Matches `_shared/state-schema.md` exactly. Standard-library only so it runs anywhere;
returns a list[float] of length 129 (easily wrapped with numpy.asarray(..., dtype=np.float32)).
"""
from __future__ import annotations

import json
import math
import socket
import time
from typing import Any

UDP_HOST = "127.0.0.1"
UDP_PORT = 5055

K_ENEMIES = 12
K_PROJECTILES = 8
K_SPAWNS = 6
K_PICKUPS = 8
RADAR_SECTORS = 16
RADAR_RANGE = 450.0
OBS_DIM = 7 + K_ENEMIES * 4 + K_PROJECTILES * 4 + K_SPAWNS * 3 + K_PICKUPS * 3 + RADAR_SECTORS * 3  # 177

REQUIRED_KEYS = {"tick", "mode", "wave", "time_left", "arena", "player", "enemies", "projectiles", "spawns", "pickups"}


def validate_packet(pkt: dict[str, Any]) -> list[str]:
    """Return a list of schema error messages (empty if valid)."""
    errors: list[str] = []
    missing = REQUIRED_KEYS - pkt.keys()
    if missing:
        errors.append(f"missing keys: {sorted(missing)}")
        return errors
    if not isinstance(pkt["player"], dict) or "x" not in pkt["player"] or "y" not in pkt["player"]:
        errors.append("player must be a dict with x, y")
    if not isinstance(pkt["arena"], dict) or pkt["arena"].get("width", 0) <= 0 or pkt["arena"].get("height", 0) <= 0:
        errors.append("arena must have positive width and height")
    for list_key in ("enemies", "projectiles", "spawns", "pickups"):
        if not isinstance(pkt[list_key], list):
            errors.append(f"{list_key} must be a list")
    return errors


def _clip(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _dist2(ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = ax - bx, ay - by
    return dx * dx + dy * dy


def packet_to_obs(pkt: dict[str, Any]) -> list[float]:
    """Convert a validated Brotato state packet into a 129-float normalized vector."""
    arena_min_x = float(pkt["arena"].get("min_x", 0.0))
    arena_min_y = float(pkt["arena"].get("min_y", 0.0))
    arena_w = max(1.0, float(pkt["arena"].get("width", 1600.0)))
    arena_h = max(1.0, float(pkt["arena"].get("height", 1200.0)))
    half_w = arena_w * 0.5
    half_h = arena_h * 0.5
    vel_scale = 500.0

    p = pkt["player"]
    px = float(p.get("x", 0.0))
    py = float(p.get("y", 0.0))
    # Player position relative to arena top-left (exact regardless of TileMap world origin)
    lx = px - arena_min_x
    ly = py - arena_min_y
    hp = float(p.get("hp", 0.0))
    max_hp = max(1.0, float(p.get("max_hp", 1.0)))
    time_left = float(pkt.get("time_left", 0.0))

    # 7 player self-state floats
    obs: list[float] = [
        _clip((lx / arena_w) * 2.0 - 1.0),
        _clip((ly / arena_h) * 2.0 - 1.0),
        _clip(lx / arena_w, 0.0, 1.0),
        _clip((arena_w - lx) / arena_w, 0.0, 1.0),
        _clip(ly / arena_h, 0.0, 1.0),
        _clip(hp / max_hp, 0.0, 1.0),
        _clip(time_left / 60.0, 0.0, 1.0),
    ]

    # Nearest K=12 enemies (48 floats)
    enemies = sorted(pkt["enemies"], key=lambda e: _dist2(px, py, float(e.get("x", 0.0)), float(e.get("y", 0.0))))[:K_ENEMIES]
    for e in enemies:
        obs.extend([
            _clip((float(e.get("x", 0.0)) - px) / half_w),
            _clip((float(e.get("y", 0.0)) - py) / half_h),
            _clip(float(e.get("vx", 0.0)) / vel_scale),
            _clip(float(e.get("vy", 0.0)) / vel_scale),
        ])
    obs.extend([0.0] * ((K_ENEMIES - len(enemies)) * 4))

    # Nearest K=8 enemy projectiles (32 floats)
    projs = sorted(pkt["projectiles"], key=lambda pr: _dist2(px, py, float(pr.get("x", 0.0)), float(pr.get("y", 0.0))))[:K_PROJECTILES]
    for pr in projs:
        obs.extend([
            _clip((float(pr.get("x", 0.0)) - px) / half_w),
            _clip((float(pr.get("y", 0.0)) - py) / half_h),
            _clip(float(pr.get("vx", 0.0)) / vel_scale),
            _clip(float(pr.get("vy", 0.0)) / vel_scale),
        ])
    obs.extend([0.0] * ((K_PROJECTILES - len(projs)) * 4))

    # Nearest K=6 spawn marks (18 floats)
    spawns = sorted(pkt["spawns"], key=lambda s: _dist2(px, py, float(s.get("x", 0.0)), float(s.get("y", 0.0))))[:K_SPAWNS]
    for s in spawns:
        obs.extend([
            _clip((float(s.get("x", 0.0)) - px) / half_w),
            _clip((float(s.get("y", 0.0)) - py) / half_h),
            _clip(float(s.get("ttl", 0.5)) / 2.0, 0.0, 1.0),
        ])
    obs.extend([0.0] * ((K_SPAWNS - len(spawns)) * 3))

    # Nearest K=8 pickups (24 floats)
    pickups = sorted(pkt["pickups"], key=lambda m: _dist2(px, py, float(m.get("x", 0.0)), float(m.get("y", 0.0))))[:K_PICKUPS]
    kind_map = {"material": 0.25, "fruit": 0.75, "crate": 1.0}
    for m in pickups:
        obs.extend([
            _clip((float(m.get("x", 0.0)) - px) / half_w),
            _clip((float(m.get("y", 0.0)) - py) / half_h),
            kind_map.get(str(m.get("kind", "material")), 0.25),
        ])
    obs.extend([0.0] * ((K_PICKUPS - len(pickups)) * 3))

    # 16-Sector Danger / Wall / Pickup Radar (48 floats, each in [0, 1])
    threat_radar = [0.0] * RADAR_SECTORS
    pickup_radar = [0.0] * RADAR_SECTORS
    two_pi = 2.0 * math.pi

    def _sector(dx: float, dy: float) -> int:
        ang = math.atan2(dy, dx)
        if ang < 0.0:
            ang += two_pi
        return int((ang / two_pi) * RADAR_SECTORS) % RADAR_SECTORS

    for e in pkt["enemies"]:
        dx = float(e.get("x", 0.0)) - px
        dy = float(e.get("y", 0.0)) - py
        d = math.hypot(dx, dy)
        if d < RADAR_RANGE:
            s = _sector(dx, dy)
            base_c = 1.0 - (d / RADAR_RANGE)
            # Threat perception upgrade (in-place, OBS_DIM=177 preserved):
            # Weight elites/bosses, heavy-damage enemies, and fast chargers closing toward player!
            mult = 1.0
            if bool(e.get("is_elite", False)) or float(e.get("max_hp", 0.0)) >= 300.0:
                mult *= 1.25
            if float(e.get("damage", 1.0)) >= 12.0:
                mult *= 1.12
            if d > 1e-3:
                evx = float(e.get("vx", 0.0))
                evy = float(e.get("vy", 0.0))
                closing = (-dx * evx - dy * evy) / d
                if closing > 120.0:
                    mult *= 1.15
            c = min(1.0, base_c * mult)
            if c > threat_radar[s]:
                threat_radar[s] = c

    for pr in pkt["projectiles"]:
        dx = float(pr.get("x", 0.0)) - px
        dy = float(pr.get("y", 0.0)) - py
        d = math.hypot(dx, dy)
        if d < RADAR_RANGE:
            s = _sector(dx, dy)
            base_c = 1.0 - (d / RADAR_RANGE)
            # Velocity-aligned bullet threat: bullets flying AT you stand out (1.30x); bullets moving away fade (0.25x)!
            p_mult = 1.15
            pvx = float(pr.get("vx", 0.0))
            pvy = float(pr.get("vy", 0.0))
            pspd = math.hypot(pvx, pvy)
            if d > 1e-3 and pspd > 1e-3:
                cos_toward = (-dx * pvx - dy * pvy) / (d * pspd)
                if cos_toward > 0.25:
                    p_mult = 1.30
                elif cos_toward < -0.20:
                    p_mult = 0.25
                else:
                    p_mult = 0.85
            c = min(1.0, base_c * p_mult)
            if c > threat_radar[s]:
                threat_radar[s] = c

    for sp in pkt["spawns"]:
        dx = float(sp.get("x", 0.0)) - px
        dy = float(sp.get("y", 0.0)) - py
        d = math.hypot(dx, dy)
        if d < RADAR_RANGE * 0.7:
            s = _sector(dx, dy)
            c = (1.0 - (d / (RADAR_RANGE * 0.7))) * 0.85
            if c > threat_radar[s]:
                threat_radar[s] = c

    for m in pkt["pickups"]:
        dx = float(m.get("x", 0.0)) - px
        dy = float(m.get("y", 0.0)) - py
        d = math.hypot(dx, dy)
        if d < RADAR_RANGE:
            s = _sector(dx, dy)
            c = 1.0 - (d / RADAR_RANGE)
            if c > pickup_radar[s]:
                pickup_radar[s] = c

    wall_radar = [0.0] * RADAR_SECTORS
    for s in range(RADAR_SECTORS):
        ang = (s + 0.5) * (two_pi / RADAR_SECTORS)
        ux, uy = math.cos(ang), math.sin(ang)
        t_min = RADAR_RANGE
        if ux > 1e-6:
            t_min = min(t_min, max(0.0, (arena_w - lx) / ux))
        elif ux < -1e-6:
            t_min = min(t_min, max(0.0, -lx / ux))
        if uy > 1e-6:
            t_min = min(t_min, max(0.0, (arena_h - ly) / uy))
        elif uy < -1e-6:
            t_min = min(t_min, max(0.0, -ly / uy))
        wall_radar[s] = _clip(1.0 - (t_min / RADAR_RANGE), 0.0, 1.0)

    for s in range(RADAR_SECTORS):
        obs.extend([threat_radar[s], wall_radar[s], pickup_radar[s]])

    assert len(obs) == OBS_DIM, f"Expected {OBS_DIM} floats, got {len(obs)}"
    assert all(math.isfinite(x) for x in obs), "Non-finite value in observation vector"
    return obs


class StateReceiver:
    """Non-blocking/timeout UDP receiver for Brotato state packets."""

    def __init__(self, host: str = UDP_HOST, port: int = UDP_PORT, timeout: float = 0.25) -> None:
        self.host = host
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.sock.settimeout(timeout)

    def recv(self) -> tuple[dict[str, Any] | None, float]:
        """Return (packet_dict, parse_ms) or (None, 0.0) on timeout."""
        try:
            raw, _ = self.sock.recvfrom(65535)
        except socket.timeout:
            return None, 0.0
        t0 = time.perf_counter()
        pkt = json.loads(raw.decode("utf-8"))
        parse_ms = (time.perf_counter() - t0) * 1000.0
        return pkt, parse_ms

    def recv_latest(self) -> tuple[dict[str, Any] | None, float]:
        """Wait for a packet, then drain any queued stale UDP frames and return ONLY the newest packet."""
        try:
            raw, _ = self.sock.recvfrom(65535)
        except socket.timeout:
            return None, 0.0
        prev_timeout = self.sock.gettimeout()
        self.sock.settimeout(0.0)
        try:
            while True:
                try:
                    raw, _ = self.sock.recvfrom(65535)
                except (BlockingIOError, socket.timeout, OSError):
                    break
        finally:
            self.sock.settimeout(prev_timeout)
        t0 = time.perf_counter()
        pkt = json.loads(raw.decode("utf-8"))
        parse_ms = (time.perf_counter() - t0) * 1000.0
        return pkt, parse_ms

    def close(self) -> None:
        self.sock.close()
