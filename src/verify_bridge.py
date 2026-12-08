"""Stage 01 verifier: listens to the Brotato Godot mod UDP stream and writes output/bridge-verification.md + check.md."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from state_bridge import StateReceiver, packet_to_obs, validate_packet

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "stages" / "01_state-bridge" / "output"


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify live Brotato UDP state bridge (Stage 01).")
    parser.add_argument("--seconds", type=float, default=30.0, help="Capture duration in seconds after first packet.")
    parser.add_argument("--wait", type=float, default=60.0, help="Max seconds to wait for first packet.")
    args = parser.parse_args()

    rx = StateReceiver()
    print(f"Listening on udp://{rx.host}:{rx.port} ... Launch Brotato and start Wave 1!")

    wait_start = time.perf_counter()
    first_pkt = None
    while time.perf_counter() - wait_start < args.wait:
        pkt, _ = rx.recv()
        if pkt is not None:
            first_pkt = pkt
            break

    if first_pkt is None:
        rx.close()
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "check.md").write_text("fail: no UDP packets received within wait timeout\n", encoding="utf-8")
        print("FAIL: No UDP packets received. Check %APPDATA%\\Brotato\\logs\\modloader.log.")
        return

    print(f"Connected! First packet mode={first_pkt.get('mode')} scene={first_pkt.get('scene')}. Capturing for {args.seconds:.0f}s...")
    t_start = time.perf_counter()
    count = 0
    schema_errors = 0
    latencies_ms: list[float] = []
    modes_seen: set[str] = set()
    max_enemies = 0
    max_projs = 0
    max_pickups = 0
    last_print = 0.0

    while time.perf_counter() - t_start < args.seconds:
        pkt, parse_ms = rx.recv()
        if pkt is None:
            continue
        t0 = time.perf_counter()
        errs = validate_packet(pkt)
        if errs:
            schema_errors += 1
        else:
            packet_to_obs(pkt)
        total_ms = parse_ms + (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(total_ms)
        count += 1
        modes_seen.add(str(pkt.get("mode")))
        max_enemies = max(max_enemies, len(pkt.get("enemies", [])))
        max_projs = max(max_projs, len(pkt.get("projectiles", [])))
        max_pickups = max(max_pickups, len(pkt.get("pickups", [])))

        now = time.perf_counter()
        if now - last_print >= 1.0:
            last_print = now
            p = pkt.get("player", {})
            print(
                f"  t={now - t_start:4.1f}s | mode={pkt.get('mode'):8s} | wave={pkt.get('wave')} "
                f"| pos=({p.get('x', 0):.0f},{p.get('y', 0):.0f}) hp={p.get('hp', 0):.0f}/{p.get('max_hp', 1):.0f} "
                f"| E={len(pkt.get('enemies', []))} P={len(pkt.get('projectiles', []))} "
                f"S={len(pkt.get('spawns', []))} M={len(pkt.get('pickups', []))}"
            )

    elapsed = max(0.001, time.perf_counter() - t_start)
    rx.close()

    hz = count / elapsed
    latencies_ms.sort()
    p95_ms = latencies_ms[int(0.95 * (len(latencies_ms) - 1))] if latencies_ms else 999.0

    reasons: list[str] = []
    if hz < 25.0:
        reasons.append(f"packet rate {hz:.1f} Hz < 25 Hz")
    if schema_errors > 0:
        reasons.append(f"{schema_errors} schema validation errors")
    if p95_ms >= 5.0:
        reasons.append(f"p95 parse+vectorize latency {p95_ms:.2f} ms >= 5 ms")

    verdict = "pass" if not reasons else "fail: " + "; ".join(reasons)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = f"""# Stage 01 Bridge Verification

- **Capture duration:** {elapsed:.1f} s
- **Packets received:** {count}
- **Packet rate:** {hz:.1f} Hz
- **Schema errors:** {schema_errors}
- **p95 parse + vectorize latency:** {p95_ms:.3f} ms
- **Modes observed:** {", ".join(sorted(modes_seen))}
- **Max entities seen:** enemies={max_enemies}, projectiles={max_projs}, pickups={max_pickups}
- **Verdict:** `{verdict}`
"""
    (OUT_DIR / "bridge-verification.md").write_text(report, encoding="utf-8")
    (OUT_DIR / "check.md").write_text(verdict + "\n", encoding="utf-8")
    print(f"\nDone! Wrote {OUT_DIR / 'bridge-verification.md'} | Verdict: {verdict}")


if __name__ == "__main__":
    main()
