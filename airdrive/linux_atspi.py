#!/usr/bin/env python3
"""AT-SPI2 accessible-control probe for AirDrive on Linux.

Run by the system Python (which usually supplies `pyatspi` from distro packages):
    /usr/bin/python3 airdrive/linux_atspi.py --probe
    /usr/bin/python3 airdrive/linux_atspi.py --limit 400
    /usr/bin/python3 airdrive/linux_atspi.py --focus < payload.json

Prints a JSON list of visible named controls across showing windows:
    [{"name": "...", "role": "push button", "x": 0, "y": 0, "w": 0, "h": 0,
      "enabled": true, "focused": false, "help": "", "description": ""}, ...]
Exit code 0 on success; non-zero with a short message on stderr when pyatspi or
the AT-SPI bus is unavailable. AirDrive falls back to Tesseract OCR.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import deque

try:
    from airdrive.core.act.mapping import frame_to_screen, frame_to_screen_rect
except ImportError:  # standalone script under /usr/bin/python3: add package root
    _PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _PACKAGE_ROOT not in sys.path:
        sys.path.insert(0, _PACKAGE_ROOT)
    from airdrive.core.act.mapping import frame_to_screen, frame_to_screen_rect

_EXCLUDED_ROLES = {"application", "frame", "window", "unknown"}
_SUPPORTED_ROLES = {
    "push button",
    "button",
    "link",
    "label",
    "text",
    "entry",
    "edit",
    "list item",
    "menu item",
    "check box",
    "radio button",
    "toggle button",
    "page tab",
    "tab",
    "combo box",
    "table cell",
    "tree item",
    "icon",
}
_SUFFIX = re.compile(r" (?:button|tab|link|icon|app|application|shortcut|item)$")
_FOCUS_VERIFY_WAIT_S = 0.18
_FOCUS_POLL_S = 0.02
_COORD_TEXT = re.compile(r"^\s*\(\s*[-+]?\d+(?:\.\d+)?\s*,\s*[-+]?\d+(?:\.\d+)?\s*\)\s*$")
_COORD_SKIP_ROLES = frozenset(
    {
        "panel",
        "scroll pane",
        "document",
        "tree",
        "list",
        "table",
        "page tab list",
        "tool bar",
        "menu bar",
    }
)


def _load_pyatspi():
    import pyatspi  # type: ignore

    return pyatspi


def _probe(pyatspi) -> None:
    desktop = pyatspi.Registry.getDesktop(0)
    if desktop is None:
        raise RuntimeError("AT-SPI desktop registry is empty")


def _has_state(pyatspi, states, name: str, default: bool = False) -> bool:
    candidates = []
    const = getattr(pyatspi, f"STATE_{name}", None)
    if const is not None:
        candidates.append(const)
    state_type = getattr(pyatspi, "StateType", None)
    if state_type is not None and hasattr(state_type, name):
        candidate = getattr(state_type, name)
        if candidate not in candidates:
            candidates.append(candidate)
    if not candidates:
        return default
    for candidate in candidates:
        try:
            if states.contains(candidate):
                return True
        except Exception:
            continue
    return False


def _node_text(node, *names: str) -> str:
    for name in names:
        try:
            value = getattr(node, name, None)
            if callable(value):
                value = value()
            if value:
                return str(value)
        except Exception:
            continue
    return ""


def _node_automation_id(node) -> str:
    try:
        attrs = node.getAttributes()
    except Exception:
        return ""
    if isinstance(attrs, dict):
        items = attrs.items()
    elif isinstance(attrs, str):
        pairs = []
        for part in attrs.split(";"):
            if ":" in part:
                k, v = part.split(":", 1)
                pairs.append((k, v))
        items = pairs
    else:
        try:
            items = list(attrs or [])
        except Exception:
            items = []
    for key, value in items:
        key_s = str(key or "").strip().lower()
        if key_s in {"id", "automation_id", "automation-id", "automationid", "xml:id"}:
            text = str(value or "").strip()
            if text:
                return text
    return ""


def _node_role(node) -> str:
    try:
        return str(node.getRoleName() or "").strip().lower()
    except Exception:
        return ""


def _node_extents(pyatspi, node):
    try:
        comp = node.queryComponent()
        coords = getattr(pyatspi, "DESKTOP_COORDS", 0)
        try:
            extents = comp.getExtents(coords)
        except Exception:
            extents = comp.getExtents(0)
        return float(extents.x), float(extents.y), float(extents.width), float(extents.height)
    except Exception:
        return None


def _scroll_into_view(pyatspi, node) -> bool:
    where = getattr(pyatspi, "SCROLL_TYPE_ANYWHERE", 6)
    for target in (node,):
        try:
            comp = target.queryComponent()
        except Exception:
            comp = None
        for obj in (comp, target):
            if obj is None:
                continue
            scroll = getattr(obj, "scrollTo", None)
            if callable(scroll):
                try:
                    scroll(where)
                    return True
                except Exception:
                    continue
    return False


def _node_row(pyatspi, node, *, check_scroll: bool = True) -> dict | None:
    try:
        name = str(node.name or "").strip()
        role = _node_role(node)
        states = node.getState()
        showing = _has_state(pyatspi, states, "SHOWING", False)
        enabled = _has_state(pyatspi, states, "ENABLED", True)
        focused = _has_state(pyatspi, states, "FOCUSED", False)
        if not showing and check_scroll and name and enabled and role in _SUPPORTED_ROLES:
            if _scroll_into_view(pyatspi, node):
                states = node.getState()
                showing = _has_state(pyatspi, states, "SHOWING", False)
                enabled = _has_state(pyatspi, states, "ENABLED", True)
                focused = _has_state(pyatspi, states, "FOCUSED", False)
        if not showing or not name or role in _EXCLUDED_ROLES:
            return None
        extents = _node_extents(pyatspi, node)
        if extents is None:
            return None
        x, y, w, h = extents
        if w <= 2.0 or h <= 2.0:
            return None
        description = _node_text(node, "description", "get_description")
        help_text = _node_text(node, "help", "get_help")
        return {
            "name": name[:200],
            "role": role,
            "automation_id": _node_automation_id(node),
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "enabled": enabled,
            "focused": focused,
            "help": help_text[:300],
            "description": description[:300],
        }
    except Exception:
        return None


def _find_windows(pyatspi, desktop) -> list[tuple[str, object]]:
    """All showing top-level windows across apps, active/focused first."""
    if desktop is None:
        return []
    preferred: list[tuple[str, object]] = []
    others: list[tuple[str, object]] = []
    seen: set[int] = set()
    try:
        app_count = int(desktop.childCount)
    except Exception:
        return []
    for ai in range(min(app_count, 96)):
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
        for wi in range(min(win_count, 48)):
            try:
                win = app.getChildAtIndex(wi)
            except Exception:
                continue
            if win is None or id(win) in seen:
                continue
            try:
                states = win.getState()
            except Exception:
                continue
            if not _has_state(pyatspi, states, "SHOWING", False):
                continue
            seen.add(id(win))
            entry = (app_name, win)
            if _has_state(pyatspi, states, "ACTIVE", False) or _has_state(pyatspi, states, "FOCUSED", False):
                preferred.append(entry)
            else:
                others.append(entry)
    return preferred + others


def _find_window(pyatspi, desktop):
    windows = _find_windows(pyatspi, desktop)
    return windows[0] if windows else None


def _iter_window_nodes(pyatspi, windows, *, limit: int, timeout_s: float, max_depth: int = 14, child_cap: int = 64):
    """Breadth-first, round-robin traversal across showing windows."""
    queues: list[deque] = []
    for win in windows:
        if win is not None:
            queues.append(deque([(win, 0)]))
    deadline = time.monotonic() + max(0.1, timeout_s)
    visited_cap = max(limit * 6, 1500)
    visited = 0
    index = 0
    while queues and visited < visited_cap and time.monotonic() < deadline:
        pos = index % len(queues)
        q = queues[pos]
        if not q:
            queues.pop(pos)
            continue
        node, depth = q.popleft()
        index += 1
        visited += 1
        yield node, depth
        if depth < max_depth:
            try:
                count = int(node.childCount)
            except Exception:
                count = 0
            for i in range(min(count, child_cap)):
                try:
                    child = node.getChildAtIndex(i)
                except Exception:
                    child = None
                if child is not None:
                    q.append((child, depth + 1))


def _collect_windows(pyatspi, windows, *, limit: int, timeout_s: float) -> list[dict]:
    out: list[dict] = []
    for node, _depth in _iter_window_nodes(pyatspi, windows, limit=limit, timeout_s=timeout_s):
        if len(out) >= limit:
            break
        row = _node_row(pyatspi, node)
        if row is not None:
            out.append(row)
    return out


def _collect(pyatspi, window, *, limit: int, timeout_s: float) -> list[dict]:
    return _collect_windows(pyatspi, [window], limit=limit, timeout_s=timeout_s)


# ---------------------------------------------------------------- focus refs
def _norm(text) -> str:
    s = str(text or "").casefold()
    return " ".join("".join(ch if ch.isalnum() else " " for ch in s).split())


def _wanted_names(text: str) -> set[str]:
    full = _norm(text)
    if full.startswith("the "):
        full = full[4:].strip()
    names = {full} if full else set()
    cur = full
    for _ in range(2):
        nxt = _SUFFIX.sub("", cur).strip()
        if nxt and nxt != cur:
            names.add(nxt)
            cur = nxt
        else:
            break
    return names


def _opt_float(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _ref_fields(ref) -> dict | None:
    if not isinstance(ref, dict):
        return None
    aid = str(ref.get("automation_id") or "")
    text = str(ref.get("text") or ref.get("name") or "")
    ctype = str(ref.get("control_type") or ref.get("role") or "")
    source = str(ref.get("source") or ref.get("kind") or "")
    x = _opt_float(ref.get("x"))
    y = _opt_float(ref.get("y"))
    w = _opt_float(ref.get("w", ref.get("width")))
    h = _opt_float(ref.get("h", ref.get("height")))
    has_rect = x is not None and y is not None
    if not (aid or text or has_rect):
        return None
    return {
        "automation_id": aid,
        "text": text,
        "control_type": ctype,
        "source": source,
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "has_rect": has_rect,
    }


def _is_coord_ref(ref, data: dict) -> bool:
    source = str((ref.get("source") if isinstance(ref, dict) else "") or data.get("source") or "").strip().lower()
    if source == "coords":
        return bool(data.get("has_rect"))
    if data.get("automation_id"):
        return False
    text = str(data.get("text") or "").strip()
    if not text:
        return bool(data.get("has_rect"))
    if _COORD_TEXT.match(text):
        return bool(data.get("has_rect"))
    return False


def _point_candidates(data: dict, display, frame_w: int, frame_h: int):
    if not data.get("has_rect"):
        return []
    px, py = float(data["x"]), float(data["y"])
    point = frame_to_screen(px, py, display, frame_w, frame_h)
    return [point if point is not None else (px, py)]


def _row_contains_point(row: dict, point) -> bool:
    try:
        rx, ry, rw, rh = (float(row.get(k, 0.0)) for k in ("x", "y", "w", "h"))
    except (TypeError, ValueError):
        return False
    if rw <= 0.0 or rh <= 0.0:
        return False
    px, py = point
    return rx - 0.01 <= px <= rx + rw + 0.01 and ry - 0.01 <= py <= ry + rh + 0.01


def _ref_to_screen(data: dict, display, frame_w: int, frame_h: int):
    if not data.get("has_rect"):
        return None
    x, y = float(data["x"]), float(data["y"])
    w = float(data["w"]) if data.get("w") is not None else 0.0
    h = float(data["h"]) if data.get("h") is not None else 0.0
    rect = frame_to_screen_rect((x, y, w, h), display, frame_w, frame_h)
    return rect if rect is not None else (x, y, w, h)


def _rect_candidates(data: dict, display, frame_w: int, frame_h: int):
    rect = _ref_to_screen(data, display, frame_w, frame_h)
    if rect is None:
        return []
    out = [rect]
    raw = (
        float(data["x"]),
        float(data["y"]),
        float(data["w"]) if data.get("w") is not None else 0.0,
        float(data["h"]) if data.get("h") is not None else 0.0,
    )
    if any(abs(a - b) > 0.01 for a, b in zip(rect, raw)):
        out.append(raw)
    return out


def _text_matches(row_name: str, wanted: str) -> bool:
    rn = _norm(row_name)
    if not rn:
        return False
    names = _wanted_names(wanted)
    if rn in names or rn == _norm(wanted):
        return True
    return bool(_wanted_names(row_name) & names)


def _type_matches(row_type: str, wanted: str) -> bool:
    a = _norm(row_type)
    b = _norm(wanted)
    if not b or not a:
        return True
    if a == b:
        return True
    ca = a[:-7].strip() if a.endswith("control") else a
    cb = b[:-7].strip() if b.endswith("control") else b
    if ca == cb:
        return True
    ta, tb = set(ca.split()), set(cb.split())
    return bool(ta & tb) and (ta <= tb or tb <= ta)


def _rect_matches(row: dict, rect) -> bool:
    try:
        rx, ry, rw, rh = (float(row.get(k, 0.0)) for k in ("x", "y", "w", "h"))
    except (TypeError, ValueError):
        return False
    fx, fy, fw, fh = rect
    tol = max(8.0, 0.5 * min(max(1.0, rw), max(1.0, rh), max(1.0, fw or rw), max(1.0, fh or rh)))
    rcx, rcy = rx + rw / 2.0, ry + rh / 2.0
    if fw > 0 and fh > 0:
        fcx, fcy = fx + fw / 2.0, fy + fh / 2.0
        if abs(rcx - fcx) <= tol and abs(rcy - fcy) <= tol:
            return True
        ix = max(0.0, min(rx + rw, fx + fw) - max(rx, fx))
        iy = max(0.0, min(ry + rh, fy + fh) - max(ry, fy))
        inter = ix * iy
        smaller = min(max(1.0, rw * rh), max(1.0, fw * fh))
        return inter / smaller >= 0.5
    return abs(rcx - fx) <= tol and abs(rcy - fy) <= tol


def _row_matches_ref(row: dict, ref: dict, rect) -> bool:
    aid_req = _norm(ref.get("automation_id"))
    text_req = str(ref.get("text") or "")
    row_name = str(row.get("name") or row.get("text") or "")
    row_aid = _norm(row.get("automation_id"))
    if aid_req:
        if row_aid:
            if row_aid != aid_req:
                return False
        elif text_req:
            if not _text_matches(row_name, text_req):
                return False
        else:
            return False
    elif text_req:
        if not _text_matches(row_name, text_req):
            return False
    else:
        return False
    ctype_req = str(ref.get("control_type") or "")
    row_type = str(row.get("role") or row.get("control_type") or "")
    if ctype_req and row_type and not _type_matches(row_type, ctype_req):
        return False
    if rect is not None and not _rect_matches(row, rect):
        return False
    return True


def _focus_ref(pyatspi, windows, ref, *, display=(0, 0, 0, 0), frame_w: int = 0, frame_h: int = 0) -> bool:
    data = _ref_fields(ref)
    if data is None:
        return False
    coords_mode = _is_coord_ref(ref, data)
    points = []
    rects = []
    if coords_mode:
        points = _point_candidates(data, display, frame_w, frame_h)
        if not points:
            return False
    else:
        rects = _rect_candidates(data, display, frame_w, frame_h)

    matches: list[tuple[object, dict]] = []
    seen: set[tuple] = set()
    for node, _depth in _iter_window_nodes(pyatspi, windows, limit=500, timeout_s=1.6):
        row = _node_row(pyatspi, node)
        if row is None:
            continue
        if coords_mode:
            enabled = row.get("enabled", True)
            if enabled is not None and not bool(enabled):
                continue
            if str(row.get("role") or "") in _COORD_SKIP_ROLES:
                continue
            if not any(_row_contains_point(row, point) for point in points):
                continue
        else:
            if not any(_row_matches_ref(row, data, rect) for rect in (rects or [None])):
                continue
        key = (
            round(float(row.get("x", 0.0))),
            round(float(row.get("y", 0.0))),
            round(float(row.get("w", 0.0))),
            round(float(row.get("h", 0.0))),
            _norm(row.get("automation_id")),
            _norm(row.get("name")),
        )
        if key in seen:
            continue
        seen.add(key)
        matches.append((node, row))
    if coords_mode:
        if not matches:
            return False
        def area(row: dict) -> float:
            try:
                return max(0.0, float(row.get("w", 0.0))) * max(0.0, float(row.get("h", 0.0)))
            except (TypeError, ValueError):
                return 0.0
        best_area = min(area(row) for _node, row in matches)
        matches = [(node, row) for node, row in matches if abs(area(row) - best_area) <= 1e-6]
    if len(matches) != 1:
        return False
    node, row = matches[0]
    grabbed = False
    candidates = [node]
    try:
        candidates.append(node.queryComponent())
    except Exception:
        pass
    for target in candidates:
        try:
            grab = getattr(target, "grabFocus", None)
            if callable(grab):
                grab()
                grabbed = True
                break
        except Exception:
            continue
    if not grabbed:
        return False
    deadline = time.monotonic() + _FOCUS_VERIFY_WAIT_S
    while True:
        try:
            states = node.getState()
        except Exception:
            return False
        if _has_state(pyatspi, states, "FOCUSED", False):
            if not coords_mode:
                return True
            # Coordinate focus must still be on a control containing the point.
            extents = _node_extents(pyatspi, node)
            if extents is not None:
                current = {"x": extents[0], "y": extents[1], "w": extents[2], "h": extents[3]}
                if any(_row_contains_point(current, point) for point in points):
                    return True
            elif any(_row_contains_point(row, point) for point in points):
                return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(_FOCUS_POLL_S)

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true", help="check pyatspi/AT-SPI availability")
    parser.add_argument("--limit", type=int, default=400, help="max controls to return")
    parser.add_argument("--timeout", type=float, default=1.2, help="traversal time budget in seconds")
    parser.add_argument("--focus", action="store_true", help="focus a control described by JSON on stdin")
    args = parser.parse_args(argv)
    try:
        pyatspi = _load_pyatspi()
        if args.probe:
            _probe(pyatspi)
            print(json.dumps({"ok": True}))
            return 0
        desktop = pyatspi.Registry.getDesktop(0)
        if args.focus:
            payload = json.loads(sys.stdin.read() or "{}")
            ref = payload.get("ref") if isinstance(payload, dict) else None
            if not isinstance(ref, dict):
                raise ValueError("focus payload needs a ref object")
            display = payload.get("display") or (0, 0, 0, 0)
            frame_w = int(payload.get("frame_w") or 0)
            frame_h = int(payload.get("frame_h") or 0)
            windows = [win for _name, win in _find_windows(pyatspi, desktop)] if desktop is not None else []
            ok = _focus_ref(
                pyatspi,
                windows,
                ref,
                display=tuple(display),
                frame_w=frame_w,
                frame_h=frame_h,
            )
            print(json.dumps({"ok": bool(ok)}))
            return 0 if ok else 3
        windows = [win for _name, win in _find_windows(pyatspi, desktop)] if desktop is not None else []
        controls = (
            _collect_windows(pyatspi, windows, limit=max(1, args.limit), timeout_s=args.timeout)
            if windows
            else []
        )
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
