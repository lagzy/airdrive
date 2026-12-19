#!/usr/bin/env python3
"""AT-SPI2 accessible-control probe for AirDrive on Linux.

Run by the system Python (which usually supplies `pyatspi` from distro packages):
    /usr/bin/python3 airdrive/linux_atspi.py --probe
    /usr/bin/python3 airdrive/linux_atspi.py --limit 400

Prints a JSON list of visible named controls in the active window:
    [{"name": "...", "role": "push button", "x": 0, "y": 0, "w": 0, "h": 0}, ...]
Exit code 0 on success; non-zero with a short message on stderr when pyatspi or
the AT-SPI bus is unavailable. AirDrive falls back to Tesseract OCR.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque


def _load_pyatspi():
    import pyatspi  # type: ignore

    return pyatspi


def _probe(pyatspi) -> None:
    desktop = pyatspi.Registry.getDesktop(0)
    if desktop is None:
        raise RuntimeError("AT-SPI desktop registry is empty")


def _find_window(pyatspi, desktop):
    candidates = []
    active = []
    try:
        app_count = int(desktop.childCount)
    except Exception:
        return None
    for ai in range(min(app_count, 64)):
        try:
            app = desktop.getChildAtIndex(ai)
        except Exception:
            continue
        if app is None:
            continue
        try:
            app_name = str(app.name or "")
        except Exception:
            app_name = ""
        try:
            win_count = int(app.childCount)
        except Exception:
            win_count = 0
        for wi in range(min(win_count, 24)):
            try:
                win = app.getChildAtIndex(wi)
            except Exception:
                continue
            if win is None:
                continue
            try:
                states = win.getState()
                showing = states.contains(pyatspi.STATE_SHOWING)
                is_active = states.contains(pyatspi.STATE_ACTIVE)
            except Exception:
                continue
            if not showing:
                continue
            if is_active:
                active.append((app_name, win))
            candidates.append((app_name, win))
    if active:
        return active[0]
    return candidates[0] if candidates else None


def _collect(pyatspi, window, *, limit: int, timeout_s: float) -> list[dict]:
    out: list[dict] = []
    deadline = time.monotonic() + max(0.1, timeout_s)
    queue: deque = deque([(window, 0)])
    while queue and len(out) < limit and time.monotonic() < deadline:
        node, depth = queue.popleft()
        try:
            name = str(node.name or "").strip()
            role = str(node.getRoleName() or "").strip().lower()
            states = node.getState()
            showing = states.contains(pyatspi.STATE_SHOWING)
            if showing and name and role not in ("application", "frame", "window", "unknown"):
                try:
                    extents = node.queryComponent().getExtents(pyatspi.DESKTOP_COORDS)
                    x, y = float(extents.x), float(extents.y)
                    w, h = float(extents.width), float(extents.height)
                    if w > 2.0 and h > 2.0:
                        out.append({"name": name[:200], "role": role, "x": x, "y": y, "w": w, "h": h})
                except Exception:
                    pass
            if depth < 12:
                try:
                    count = int(node.childCount)
                except Exception:
                    count = 0
                for i in range(min(count, 64)):
                    try:
                        child = node.getChildAtIndex(i)
                    except Exception:
                        child = None
                    if child is not None:
                        queue.append((child, depth + 1))
        except Exception:
            continue
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true", help="check pyatspi/AT-SPI availability")
    parser.add_argument("--limit", type=int, default=400, help="max controls to return")
    parser.add_argument("--timeout", type=float, default=1.2, help="traversal time budget in seconds")
    args = parser.parse_args(argv)
    try:
        pyatspi = _load_pyatspi()
        if args.probe:
            _probe(pyatspi)
            print(json.dumps({"ok": True}))
            return 0
        desktop = pyatspi.Registry.getDesktop(0)
        found = _find_window(pyatspi, desktop) if desktop is not None else None
        controls = _collect(pyatspi, found[1], limit=max(1, args.limit), timeout_s=args.timeout) if found else []
        print(json.dumps(controls, ensure_ascii=False))
        return 0
    except Exception as exc:
        try:
            print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        except Exception:
            pass
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
