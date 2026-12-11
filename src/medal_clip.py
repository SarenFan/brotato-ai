"""Windows hotkey trigger to clip Wave 20 clears in Medal.tv (default: Numpad 4).

Uses Win32 `SendInput` with both Virtual-Key (`VK_NUMPAD4 = 0x64`) and hardware
scan code (`MapVirtualKeyW`, `0x4B`) so Medal, OBS, and ShadowPlay detect the
keypress reliably without third-party dependencies.

Quick test (presses Numpad 4 after a short countdown):
    python src/medal_clip.py --test
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import sys
import threading
import time

VK_NUMPAD4 = 0x64
SCAN_NUMPAD4 = 0x4B  # Hardware make code for Numpad 4 (non-extended; extended 0x4B is Left Arrow)
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
MAPVK_VK_TO_VSC = 0


# Full Win32 INPUT union (MOUSEINPUT / KEYBDINPUT / HARDWAREINPUT) so ctypes.sizeof(INPUT) == 40 on x64 Windows!
class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", _INPUT_UNION),
    ]


def press_numpad_4(hold_sec: float = 0.08) -> bool:
    """Send a hardware+VK Numpad 4 keydown/keyup pulse via Win32 SendInput. Returns True on success."""
    if sys.platform != "win32":
        return False
    user32 = ctypes.windll.user32
    scan = int(user32.MapVirtualKeyW(VK_NUMPAD4, MAPVK_VK_TO_VSC)) or SCAN_NUMPAD4

    down = _INPUT(
        type=INPUT_KEYBOARD,
        union=_INPUT_UNION(ki=_KEYBDINPUT(wVk=VK_NUMPAD4, wScan=scan, dwFlags=0, time=0, dwExtraInfo=0)),
    )
    up = _INPUT(
        type=INPUT_KEYBOARD,
        union=_INPUT_UNION(ki=_KEYBDINPUT(wVk=VK_NUMPAD4, wScan=scan, dwFlags=KEYEVENTF_KEYUP, time=0, dwExtraInfo=0)),
    )

    cb_size = ctypes.sizeof(_INPUT)
    sent_down = int(user32.SendInput(1, ctypes.byref(down), cb_size))
    time.sleep(max(0.02, float(hold_sec)))
    sent_up = int(user32.SendInput(1, ctypes.byref(up), cb_size))
    return (sent_down == 1) and (sent_up == 1)


def trigger_medal_clip(
    reason: str = "Wave 20 cleared",
    delay_sec: float = 0.6,
    hold_sec: float = 0.08,
    async_run: bool = True,
) -> bool:
    """Trigger Medal's clip hotkey (Numpad 4). Non-blocking by default so UDP control never stalls."""

    def _fire() -> bool:
        if delay_sec > 0.0:
            time.sleep(delay_sec)
        ok = press_numpad_4(hold_sec=hold_sec)
        status = "OK" if ok else "FAILED (check if Medal is running as Admin)"
        print(f"  [MEDAL CLIP] Pressed Numpad 4 ({reason}) -> {status}", flush=True)
        return ok

    if async_run:
        t = threading.Thread(target=_fire, name="medal-clip", daemon=True)
        t.start()
        return True
    return _fire()


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Numpad 4 Medal.tv clip trigger.")
    parser.add_argument("--test", action="store_true", help="Press Numpad 4 now (after --delay seconds).")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds before pressing Numpad 4 (default 1.0).")
    args = parser.parse_args()

    print(f"Win32 INPUT struct size: {ctypes.sizeof(_INPUT)} bytes (expected 40 on x64)")
    if args.test:
        print(f"Triggering Numpad 4 in {args.delay:.1f}s...")
        ok = trigger_medal_clip(reason="manual CLI test", delay_sec=args.delay, async_run=False)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
