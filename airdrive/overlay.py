"""Full-screen drawing overlay for AirDrive (draw commands, pointer, virtual cursor).

`AirDriveOverlay` is a transparent, click-through, always-on-top panel covering
the primary screen. It renders AirDrive's annotations, target pointer and
virtual cursor (including synchronized drag paths) in the Porcelain Light look,
excludes itself from screen capture, and offers a small hover close badge to
dismiss drawings.
"""
from __future__ import annotations


import math
import os
import sys
import time
from typing import Any

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QTimer, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QFont,
    QFontMetricsF,
    QGuiApplication,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QApplication, QWidget

try:  # package import
    from . import draw_render as dr
    from . import theme
except ImportError:  # pragma: no cover - direct script execution
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from airdrive import draw_render as dr
    from airdrive import theme

__all__ = ["AirDriveOverlay", "CloseButton"]

MAX_ITEMS = 40
ANIM_MS = 33
IDLE_MS = 100
CAPTURE_MS = 5000
# Real drag execution takes ~161 ms (hover 15 ms + 50 ms down pause +
# 8 x 12 ms steps + mouse-up). The cursor reaches the start before movement
# begins and traverses the path in step, so it is stationary when the drag ends.
CURSOR_DRAG_LEAD_S = 0.045
CURSOR_DRAG_TOTAL_S = 0.14


# ---- small parsing helpers --------------------------------------------------
def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        v = float(value)
    elif isinstance(value, str):
        try:
            v = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    return v if math.isfinite(v) else None


def _num(args: dict, key: str) -> float | None:
    return _as_float(args.get(key))


def _nums(args: dict, *keys: str) -> list[float] | None:
    vals = [_as_float(args.get(k)) for k in keys]
    if any(v is None for v in vals):
        return None
    return [float(v) for v in vals]  # type: ignore[arg-type]


def _element(args: dict) -> tuple[float, float, float, float] | None:
    el = args.get("element")
    if not isinstance(el, dict):
        return None
    vals = [_as_float(el.get(k)) for k in ("x", "y", "w", "h")]
    if any(v is None for v in vals):
        return None
    x, y, w, h = (float(v) for v in vals)  # type: ignore[arg-type]
    if w <= 0 or h <= 0:
        return None
    return x, y, w, h


def _parse_size(value: str | None) -> tuple[int, int] | None:
    if not value:
        return None
    try:
        parts = value.lower().replace("×", "x").split("x")
        if len(parts) != 2:
            return None
        w, h = int(float(parts[0].strip())), int(float(parts[1].strip()))
        if w < 16 or h < 16:
            return None
        return w, h
    except Exception:
        return None


def _width(args: dict, default: float) -> float:
    w = _as_float(args.get("width"))
    if w is None:
        return default
    return float(min(24.0, max(1.0, w)))


# ---- the hover close badge --------------------------------------------------
class CloseButton(QWidget):
    """A 24x24 circular, non-activating, capture-excluded "x" badge."""

    clicked = Signal()

    def __init__(self) -> None:
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        super().__init__(None, flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFixedSize(int(dr.CLOSE_SIZE), int(dr.CLOSE_SIZE))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.setWindowTitle("AirDrive dismiss")
        self._hover = False
        self._excluded = True
        self._capture_forced = False

    # capture exclusion
    def set_excluded(self, excluded: bool) -> None:
        self._excluded = bool(excluded)
        if not self._excluded:
            self._capture_forced = False
            self._set_affinity(theme.WDA_NONE)
        else:
            self.apply_exclusion()

    def set_capture_hidden(self, hidden: bool) -> None:
        """Force capture exclusion on/off (bypasses the env gate when on)."""
        self._capture_forced = bool(hidden)
        self.apply_exclusion()

    def _set_affinity(self, value: int) -> None:
        try:
            hwnd = int(self.winId())
        except Exception:
            return
        if not hwnd:
            return
        if int(value) == int(theme.WDA_NONE):
            theme.restore_from_capture(hwnd)
        else:
            theme.exclude_from_capture(hwnd, force=True)

    def apply_exclusion(self) -> None:
        if not self._excluded and not self._capture_forced:
            return
        try:
            hwnd = int(self.winId())
        except Exception:
            return
        if self._capture_forced:
            theme.exclude_from_capture(hwnd, force=True)
        elif self._excluded and not theme.capture_visible():
            theme.exclude_from_capture(hwnd)
        else:
            theme.restore_from_capture(hwnd)

    # events
    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        self.apply_exclusion()

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()
        else:
            event.ignore()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        event.accept()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        dr.paint_close_button(p, QRectF(0.0, 0.0, float(self.width()), float(self.height())), self._hover)
        p.end()


# ---- the overlay ------------------------------------------------------------
class AirDriveOverlay(QWidget):
    #: ('dismissed', [id]) or ('cleared', []) for user actions only.
    draw_event = Signal(str, list)

    def __init__(self, bridge, parent=None, *, preview_size: tuple[int, int] | None = None) -> None:
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        super().__init__(parent, flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setWindowTitle("AirDrive Overlay")

        env_size = _parse_size(os.environ.get("AIRDRIVE_PREVIEW"))
        self._preview = bool(preview_size is not None or env_size is not None)
        if preview_size is not None:
            pw, ph = int(preview_size[0]), int(preview_size[1])
            self.setGeometry(0, 0, max(16, pw), max(16, ph))
        elif env_size is not None:
            self.setGeometry(0, 0, env_size[0], env_size[1])
        else:
            screen = QGuiApplication.primaryScreen()
            geo = screen.geometry() if screen is not None else QRect(0, 0, 1280, 800)
            self.setGeometry(geo)

        self._bridge = bridge
        self._items: list[dr.DrawItem] = []
        self._seq = 0
        self._clock = time.monotonic
        self._now = self._clock()
        self._pointer: dict[str, Any] | None = None
        self._say: dict[str, Any] | None = None
        self._say_anchor_provider: Any = None
        self._numbers: list[dict[str, Any]] = []
        self._cursor: dict[str, Any] | None = None   # AirDrive's virtual mouse
        self._task_state: str = "idle"
        self._hover_id: str | None = None
        self._close_btn: CloseButton | None = None
        self._capture_excluded = True
        self._capture_forced = False
        self._preview_hover_id: str | None = None

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(ANIM_MS)
        self._timer.timeout.connect(self._tick)

        self._capture_timer = QTimer(self)
        self._capture_timer.setInterval(CAPTURE_MS)
        self._capture_timer.timeout.connect(self._capture_tick)

        if bridge is not None:
            bridge.draw_cmd.connect(self.apply_command)
            bridge.pointer.connect(self.show_pointer)
            # AI replies are rendered by the Control Capsule, never as an
            # overlay speech bubble (show_say remains available for previews).
            if hasattr(bridge, "agent_action"):
                bridge.agent_action.connect(self.show_agent_action)
            if hasattr(bridge, "agent_drag"):
                bridge.agent_drag.connect(self.show_agent_drag)
            if hasattr(bridge, "state_changed"):
                bridge.state_changed.connect(self.on_agent_state)
            if hasattr(bridge, "numbers"):
                bridge.numbers.connect(self.set_numbers)

    # ------------------------------------------------------------------ public API
    def apply_command(self, cmd, frame_w: int, frame_h: int) -> None:
        """Apply one airdrive.commands.Command (draw line / point / clear / erase)."""
        try:
            now = self._clock()
            self._now = now
            verb_raw = str(getattr(cmd, "verb", "") or "").strip().lower()
            raw_args = getattr(cmd, "args", None)
            args = dict(raw_args) if isinstance(raw_args, dict) else {}
            was_el = verb_raw.startswith("el_")
            verb = verb_raw[3:] if was_el else verb_raw

            if verb == "clear":
                self.clear_all(by_user=False)
                return
            if verb == "erase":
                self._erase(args, frame_w, frame_h)
                return
            if verb in ("point_at", "point"):
                el = _element(args)
                label = args.get("label") if isinstance(args.get("label"), str) else None
                if el is not None and (was_el or "x" not in args or "y" not in args):
                    fx, fy = el[0] + el[2] / 2.0, el[1] + el[3] / 2.0
                else:
                    fx, fy = _num(args, "x"), _num(args, "y")
                    if fx is None or fy is None:
                        return
                self.show_pointer(fx, fy, frame_w, frame_h, label=label)
                return
            if verb not in ("box", "highlight", "circle", "ellipse", "line", "arrow", "underline",
                            "stroke", "pen", "marker", "step", "label", "card", "text", "answer"):
                return
            item = self._build_item(verb, args, frame_w, frame_h, now)
            if item is not None:
                self._add_item(item, now)
        except Exception:
            # A malformed line must never take the overlay down.
            return

    def show_pointer(self, x: float, y: float, frame_w: int, frame_h: int, label: str | None = None) -> None:
        """Show the animated target glow at frame pixel (x, y) for ~0.9 s."""
        try:
            now = self._clock()
            self._now = now
            sx, sy = self._scales(frame_w, frame_h)
            fx = float(x) * sx
            fy = float(y) * sy
            sw, sh = float(self.width()), float(self.height())
            fx = dr.clamp(fx, 0.0, max(0.0, sw))
            fy = dr.clamp(fy, 0.0, max(0.0, sh))
            text = label.strip() if isinstance(label, str) and label.strip() else None
            self._pointer = {"start": now, "x": fx, "y": fy, "dur": dr.POINTER_DURATION, "label": text}
            self.update()
            self._schedule(now)
        except Exception:
            return

    def set_numbers(self, payload: object) -> None:
        """Show numbered control badges from engine frame coordinates, or clear."""
        try:
            points: list[dict[str, Any]] = []
            if isinstance(payload, dict) and isinstance(payload.get("points"), list):
                fw = float(payload.get("width") or 0.0)
                fh = float(payload.get("height") or 0.0)
                if fw > 0 and fh > 0:
                    sx, sy = self._scales(fw, fh)
                    for pt in payload["points"]:
                        if not isinstance(pt, dict):
                            continue
                        try:
                            points.append({
                                "x": float(pt.get("x", 0.0)) * sx,
                                "y": float(pt.get("y", 0.0)) * sy,
                                "number": int(pt.get("number", 0)),
                            })
                        except (TypeError, ValueError):
                            continue
            self._numbers = points
            now = self._clock()
            self._now = now
            self.update()
            self._schedule(now)
        except Exception:
            pass

    def show_say(self, text: str) -> None:
        """Show a transient glass speech bubble below the orb."""
        try:
            if not isinstance(text, str) or not text.strip():
                return
            now = self._clock()
            self._now = now
            self._say = {
                "start": now,
                "text": text.strip(),
                "anchor": self._say_anchor_local(),
            }
            self.update()
            self._schedule(now)
        except Exception:
            return

    def set_say_anchor_provider(self, provider: Any) -> None:
        """Register a callback returning the global QRect occupied above a say bubble.

        The host returns the orb geometry (expanded over the live caption pill
        when one is visible), or None when there is no anchor. The overlay keeps
        the reply bubble outside that rectangle instead of drawing it inside the
        orb.
        """
        self._say_anchor_provider = provider if callable(provider) else None

    def _say_anchor_local(self) -> QRectF | None:
        provider = self._say_anchor_provider
        if not callable(provider):
            return None
        try:
            rect = provider()
            if rect is None:
                return None
            if isinstance(rect, QRectF):
                r = QRectF(rect)
            elif isinstance(rect, QRect):
                r = QRectF(rect)
            else:
                r = QRectF(rect)
            if r.width() <= 0.0 or r.height() <= 0.0:
                return None
            local = r.translated(-float(self.x()), -float(self.y()))
            if not local.intersects(QRectF(self.rect())):
                return None
            return local
        except Exception:
            return None

    # ---- AirDrive's own visible mouse cursor ----
    def on_agent_state(self, state: str, detail: str = "") -> None:
        """Show the virtual cursor while the agent thinks/works; fade when idle."""
        try:
            st = str(state or "").strip().lower()
            self._task_state = st
            now = self._clock()
            self._now = now
            sw, sh = float(self.width()), float(self.height())
            cur = self._cursor
            if st in ("thinking", "working"):
                if cur is None:
                    # Park beside the orb (above the ask panel) so the
                    # AirDrive cursor is always visible while it works.
                    bx = dr.clamp(sw / 2.0 + 120.0, 70.0, max(70.0, sw - 130.0))
                    by = 44.0
                    cur = {
                        "born": now, "until": now + 1.5,
                        "fx": bx, "fy": by, "tx": bx, "ty": by,
                        "start": now, "glide": 0.01,
                        "label": "AirDrive", "click_at": now - 5.0,
                    }
                    self._cursor = cur
                cur["until"] = max(cur["until"], now + 1.45)
            elif st == "done":
                if cur is not None:
                    cur["until"] = max(cur["until"], now + 1.5)
            elif cur is not None and st in ("idle", "listening", "error", "stopped"):
                cur["until"] = min(cur["until"], now + 0.45)
            self.update()
            self._schedule(now)
        except Exception:
            pass

    def show_agent_action(self, label: str, x: float, y: float,
                          frame_w: int, frame_h: int) -> None:
        """Glide the AirDrive cursor to an action target (frame pixel coords)."""
        try:
            now = self._clock()
            self._now = now
            sx, sy = self._scales(frame_w, frame_h)
            sw, sh = float(self.width()), float(self.height())
            tx = dr.clamp(float(x) * sx, 0.0, max(0.0, sw))
            ty = dr.clamp(float(y) * sy, 0.0, max(0.0, sh))
            text = str(label or "").strip()[:22] or "AirDrive"
            cur = self._cursor
            if cur is None:
                bx = dr.clamp(sw / 2.0 + 120.0, 70.0, max(70.0, sw - 130.0))
                by = 44.0
                glide = dr.clamp(math.hypot(tx - bx, ty - by) / 1600.0, 0.06, 0.16)
                cur = {
                    "born": now, "until": now + 1.7,
                    "fx": bx, "fy": by, "tx": tx, "ty": ty,
                    "start": now, "glide": glide,
                    "label": text, "click_at": now,
                }
                self._cursor = cur
            else:
                cx, cy = dr.agent_cursor_pos(cur, now)
                glide = dr.clamp(math.hypot(tx - cx, ty - cy) / 1600.0, 0.06, 0.16)
                cur.pop("legs", None)
                cur.update(
                    fx=cx, fy=cy, tx=tx, ty=ty, start=now, glide=glide,
                    label=text, click_at=now,
                )
                cur["until"] = max(cur["until"], now + 1.7)
            self.update()
            self._schedule(now)
        except Exception:
            pass

    def show_agent_drag(self, label: str, x1: float, y1: float, x2: float, y2: float,
                        frame_w: int, frame_h: int) -> None:
        """Follow the real drag: reach the start, then traverse to the end so the
        visible cursor is already at the endpoint when mouse-up finishes."""
        try:
            now = self._clock()
            self._now = now
            sx, sy = self._scales(frame_w, frame_h)
            sw, sh = float(self.width()), float(self.height())
            ax1 = dr.clamp(float(x1) * sx, 0.0, max(0.0, sw))
            ay1 = dr.clamp(float(y1) * sy, 0.0, max(0.0, sh))
            ax2 = dr.clamp(float(x2) * sx, 0.0, max(0.0, sw))
            ay2 = dr.clamp(float(y2) * sy, 0.0, max(0.0, sh))
            text = str(label or "Drag").strip()[:22] or "Drag"
            cur = self._cursor
            if cur is None:
                cx = dr.clamp(sw / 2.0 + 120.0, 70.0, max(70.0, sw - 130.0))
                cy = 44.0
                cur = {
                    "born": now, "until": now + 1.7,
                    "fx": cx, "fy": cy, "tx": ax2, "ty": ay2,
                    "start": now, "glide": CURSOR_DRAG_TOTAL_S,
                    "label": text, "click_at": now + CURSOR_DRAG_TOTAL_S,
                    "legs": [],
                }
                self._cursor = cur
            else:
                cx, cy = dr.agent_cursor_pos(cur, now)
                cur["until"] = max(cur.get("until", now), now + 1.7)
                cur.update(
                    fx=cx, fy=cy, tx=ax2, ty=ay2,
                    start=now, glide=CURSOR_DRAG_TOTAL_S,
                    label=text, click_at=now + CURSOR_DRAG_TOTAL_S,
                )
            lead_end = now + CURSOR_DRAG_LEAD_S
            end = now + CURSOR_DRAG_TOTAL_S
            cur["legs"] = [
                (now, lead_end, cx, cy, ax1, ay1, "out"),
                (lead_end, end, ax1, ay1, ax2, ay2, "linear"),
            ]
            self.update()
            self._schedule(now)
        except Exception:
            pass

    def clear_all(self, by_user: bool = False) -> None:
        """Remove every drawing. A user clear reports ('cleared', [])."""
        had = bool(self._items)
        self._items.clear()
        if had:
            self._emit_drawing_count()
        self._hover_id = None
        if self._close_btn is not None and self._close_btn.isVisible():
            self._close_btn.hide()
        now = self._clock()
        self._now = now
        self.update()
        self._schedule(now)
        if by_user and had:
            self.draw_event.emit("cleared", [])

    def dismiss(self, drawing_id: str, by_user: bool = True) -> bool:
        """Remove one drawing by id. A user dismiss reports ('dismissed', [id])."""
        idx = next((i for i, it in enumerate(self._items) if it.id == drawing_id), None)
        if idx is None:
            return False
        self._items.pop(idx)
        self._emit_drawing_count()
        if self._hover_id == drawing_id:
            self._hover_id = None
            if self._close_btn is not None and self._close_btn.isVisible():
                self._close_btn.hide()
        now = self._clock()
        self._now = now
        self.update()
        self._schedule(now)
        if by_user:
            self.draw_event.emit("dismissed", [drawing_id])
        return True

    def items(self) -> list[dr.DrawItem]:
        """Snapshot of the live drawings (oldest first)."""
        return list(self._items)

    def drawing_count(self) -> int:
        """Number of live drawings on the overlay."""
        return len(self._items)

    def _emit_drawing_count(self) -> None:
        sig = getattr(self._bridge, "drawings_changed", None)
        if sig is None:
            return
        try:
            sig.emit(len(self._items))
        except Exception:
            pass

    def set_capture_excluded(self, excluded: bool) -> None:
        """Turn screen-capture exclusion (WDA_EXCLUDEFROMCAPTURE) on or off.

        ``True`` forces exclusion even when ``capture_visible()`` is true
        (controller shared frames). ``False`` restores the launch-time policy:
        WDA_NONE unless ``--hide-from-capture`` keeps the overlay hidden.
        """
        self._capture_forced = bool(excluded)
        if self._capture_forced:
            self._apply_capture_exclusion()
        elif not theme.capture_visible():
            self._apply_capture_exclusion()
        else:
            self._set_affinity(theme.WDA_NONE)
        if self._close_btn is not None:
            self._close_btn.set_capture_hidden(self._capture_forced)

    # ------------------------------------------------------------------ geometry / time helpers
    def _scales(self, frame_w: int, frame_h: int) -> tuple[float, float]:
        w, h = float(self.width()), float(self.height())
        sx = w / float(frame_w) if frame_w and frame_w > 0 else 1.0
        sy = h / float(frame_h) if frame_h and frame_h > 0 else 1.0
        return sx, sy

    def _next_id(self, args: dict) -> str:
        given = args.get("id")
        if isinstance(given, str) and given.strip():
            return given.strip()
        self._seq += 1
        return f"d{self._seq}"

    def _pointer_active(self, now: float) -> bool:
        p = self._pointer
        return p is not None and p["start"] <= now < p["start"] + p["dur"]

    def _say_active(self, now: float) -> bool:
        s = self._say
        return s is not None and s["start"] <= now < s["start"] + dr.SAY_HOLD + dr.SAY_FADE_OUT

    def _needs_fast(self, now: float) -> bool:
        if self._pointer_active(now) or self._say_active(now) or self._cursor is not None:
            return True
        return any(it.animating(now) for it in self._items)

    def _needs_paint(self, now: float) -> bool:
        if self._pointer_active(now) or self._cursor is not None:
            return True
        s = self._say
        if s is not None and s["start"] <= now < s["start"] + dr.SAY_HOLD + dr.SAY_FADE_OUT:
            t = now - s["start"]
            if t < dr.SAY_FADE_IN + 0.1 or t > dr.SAY_HOLD - 0.02:
                return True
        return any(it.animating(now) for it in self._items)

    def _set_interval(self, ms: int) -> None:
        if self._timer.interval() != ms:
            self._timer.setInterval(ms)

    def _schedule(self, now: float) -> None:
        if self._needs_fast(now):
            self._set_interval(ANIM_MS)
            if not self._timer.isActive():
                self._timer.start()
        elif self._items:
            # Drawings persist: keep a slow cursor poll for the hover close badge.
            self._set_interval(IDLE_MS)
            if not self._timer.isActive():
                self._timer.start()
        else:
            self._timer.stop()

    # ------------------------------------------------------------------ item construction
    def _build_item(self, verb: str, args: dict, frame_w: int, frame_h: int, now: float) -> dr.DrawItem | None:
        sx, sy = self._scales(frame_w, frame_h)
        el = _element(args)
        el_rect = QRectF(el[0] * sx, el[1] * sy, el[2] * sx, el[3] * sy) if el is not None else None
        color = theme.resolve_draw_color(args.get("color"), theme.DRAW_DEFAULT)
        text = args.get("text")
        text = text.strip() if isinstance(text, str) else ""
        label = args.get("label")
        label = label.strip() if isinstance(label, str) else ""
        icon = args.get("icon") if isinstance(args.get("icon"), str) and args.get("icon").strip() else None
        keep = bool(args.get("keep"))
        item_id = self._next_id(args)

        def new(verb_: str, **kw: Any) -> dr.DrawItem:
            base = dict(
                id=item_id, verb=verb_, color=QColor(color), keep=keep, icon=icon, start=now,
                draw_time=dr.DRAW_TIME, until=math.inf,
            )
            base.update(kw)
            return dr.DrawItem(**base)

        if verb in ("box", "highlight"):
            if el_rect is not None:
                r = el_rect.adjusted(-4.0, -4.0, 4.0, 4.0)
            else:
                vals = _nums(args, "x", "y", "w", "h")
                if vals is None:
                    return None
                x, y, w, h = vals
                if w <= 0 or h <= 0:
                    return None
                r = QRectF(x * sx, y * sy, w * sx, h * sy)
            return new(verb, rect=r, width=_width(args, 3.0), text=label)

        if verb == "ellipse":
            if el_rect is not None:
                r = el_rect.adjusted(-10.0, -8.0, 10.0, 8.0)
            else:
                vals = _nums(args, "x", "y", "w", "h")
                if vals is None:
                    return None
                x, y, w, h = vals
                if w <= 0 or h <= 0:
                    return None
                r = QRectF(x * sx, y * sy, w * sx, h * sy)
            return new("ellipse", rect=r, width=_width(args, 3.0), text=label)

        if verb == "circle":
            if el_rect is not None:
                cx, cy = el_rect.center().x(), el_rect.center().y()
                r = math.hypot(el_rect.width(), el_rect.height()) / 2.0 + 4.0
            else:
                vals = _nums(args, "x", "y", "r")
                if vals is None:
                    return None
                x, y, r = vals
                r *= (sx + sy) / 2.0
                cx, cy = x * sx, y * sy
                if r <= 0:
                    return None
            return new("circle", rect=QRectF(cx - r, cy - r, 2.0 * r, 2.0 * r), width=_width(args, 3.0), text=label)

        if verb == "underline":
            if el_rect is not None:
                uy = el_rect.bottom() + 2.0
                a, b = QPointF(el_rect.left(), uy), QPointF(el_rect.right(), uy)
            else:
                vals = _nums(args, "x1", "y1", "x2", "y2")
                if vals is None:
                    return None
                x1, y1, x2, y2 = vals
                a, b = QPointF(x1 * sx, y1 * sy), QPointF(x2 * sx, y2 * sy)
            if a == b:
                return None
            return new("underline", a=a, b=b, width=_width(args, 3.0), text=label)

        if verb in ("line", "arrow"):
            if verb == "arrow" and el_rect is not None:
                bounds = QRectF(0.0, 0.0, float(self.width()), float(self.height()))
                a, b = dr.arrow_to_element(el_rect, bounds)
            else:
                vals = _nums(args, "x1", "y1", "x2", "y2")
                if vals is None:
                    return None
                x1, y1, x2, y2 = vals
                a, b = QPointF(x1 * sx, y1 * sy), QPointF(x2 * sx, y2 * sy)
            width_default = 3.5 if verb == "arrow" else 3.0
            return new(verb, a=a, b=b, width=_width(args, width_default),
                       text=label if verb == "arrow" else "",
                       straight=bool(args.get("straight")) if verb == "arrow" else False)

        if verb == "stroke":
            raw = args.get("pts")
            if not isinstance(raw, (list, tuple)) or len(raw) < 2:
                return None
            pts: list[QPointF] = []
            for p in raw:
                if not isinstance(p, (list, tuple)) or len(p) < 2:
                    return None
                px, py = _as_float(p[0]), _as_float(p[1])
                if px is None or py is None:
                    return None
                pts.append(QPointF(px * sx, py * sy))
            speed = dr.speed_value(args, "stroke")
            draw_time = dr.ink_draw_time(dr.polyline_length(pts), speed)
            return new("stroke", pts=pts, width=_width(args, 3.5), speed=speed, draw_time=draw_time)

        if verb in ("pen", "marker"):
            start = _nums(args, "x", "y")
            moves = args.get("moves")
            if start is None or not isinstance(moves, (list, tuple)):
                return None
            cx, cy = start[0] * sx, start[1] * sy
            pts = [QPointF(cx, cy)]
            for m in moves:
                if not isinstance(m, (list, tuple)) or len(m) < 2:
                    return None
                dx, dy = _as_float(m[0]), _as_float(m[1])
                if dx is None or dy is None:
                    return None
                cx += dx * sx
                cy += dy * sy
                pts.append(QPointF(cx, cy))
            if len(pts) < 2:
                return None
            speed = dr.speed_value(args, verb)
            draw_time = dr.ink_draw_time(dr.polyline_length(pts), speed)
            default_w = 16.0 if verb == "marker" else 3.5
            return new(verb, pts=pts, width=_width(args, default_w), speed=speed, draw_time=draw_time)

        if verb == "step":
            n_val = _as_float(args.get("n"))
            n = int(n_val) if n_val is not None else 1
            n = max(1, min(99, n))
            if el_rect is not None:
                anchor = QPointF(el_rect.left() - 4.0, el_rect.center().y())
            else:
                vals = _nums(args, "x", "y")
                if vals is None:
                    return None
                anchor = QPointF(vals[0] * sx, vals[1] * sy)
            return new("step", badge_n=n, anchor=anchor, text=label, width=3.0)

        if verb == "label":
            if el_rect is not None:
                anchor = QPointF(el_rect.center().x(), el_rect.bottom() + 6.0)
            else:
                vals = _nums(args, "x", "y")
                if vals is None:
                    return None
                anchor = QPointF(vals[0] * sx, vals[1] * sy)
            body = text or label
            if not body:
                return None
            return new("label", anchor=anchor, text=body, width=3.0)

        if verb == "text":
            vals = _nums(args, "x", "y")
            if vals is None or not text:
                return None
            return new("text", anchor=QPointF(vals[0] * sx, vals[1] * sy), text=text, width=3.0)

        if verb == "card":
            if not text:
                return None
            mode = "default"
            anchor = None
            anchor_rect = None
            if el_rect is not None:
                mode, anchor_rect = "rect", el_rect
            else:
                vals = _nums(args, "x", "y")
                if vals is not None:
                    mode, anchor = "point", QPointF(vals[0] * sx, vals[1] * sy)
            return new("card", text=text, place_mode=mode, anchor=anchor, el_rect=anchor_rect, width=3.0)

        if verb == "answer":
            if not text:
                return None
            mode = "default"
            anchor = None
            anchor_rect = None
            if el_rect is not None:
                mode, anchor_rect = "rect", el_rect
            else:
                vals = _nums(args, "x", "y")
                if vals is not None:
                    mode, anchor = "point", QPointF(vals[0] * sx, vals[1] * sy)
            item = new("answer", text=text, place_mode=mode, anchor=anchor, el_rect=anchor_rect, width=3.0)
            item.keep = True  # answers stay until cleared or dismissed
            return item

        return None

    def _add_item(self, item: dr.DrawItem, now: float) -> None:
        item.invalidate()
        if item.keep:
            item.until = math.inf
        else:
            item.until = now + item.draw_time + dr.LIFE
        existing = next((i for i, it in enumerate(self._items) if it.id == item.id), None)
        before = len(self._items)
        if existing is not None:
            self._items[existing] = item
        else:
            while len(self._items) >= MAX_ITEMS:
                idx = next((i for i, it in enumerate(self._items) if not it.is_persistent), None)
                if idx is None:
                    idx = 0
                gone = self._items.pop(idx)
                if self._hover_id == gone.id:
                    self._clear_hover()
            self._items.append(item)
        if len(self._items) != before:
            self._emit_drawing_count()
        self._now = now
        self.update()
        self._schedule(now)

    def _erase(self, args: dict, frame_w: int, frame_h: int) -> None:
        sx, sy = self._scales(frame_w, frame_h)
        erase_id = args.get("id")
        if isinstance(erase_id, str) and erase_id:
            self.dismiss(erase_id, by_user=False)
            return
        vals = _nums(args, "x", "y", "w", "h")
        if vals is None:
            return
        x, y, w, h = vals
        if w <= 0 or h <= 0:
            return
        r = QRectF(x * sx, y * sy, w * sx, h * sy).normalized()
        sw, sh = float(self.width()), float(self.height())
        kept: list[dr.DrawItem] = []
        removed: list[dr.DrawItem] = []
        for it in self._items:
            lay = dr.item_layout(it, sw, sh)
            hit = lay.hit_rect
            anchor_inside = it.anchor is not None and r.contains(it.anchor)
            if (hit.isValid() and (hit.intersects(r) or r.intersects(hit))) or anchor_inside:
                removed.append(it)
            else:
                kept.append(it)
        if not removed:
            return
        self._items = kept
        self._emit_drawing_count()
        if self._hover_id in {it.id for it in removed}:
            self._clear_hover()
        now = self._clock()
        self._now = now
        self.update()
        self._schedule(now)

    # ------------------------------------------------------------------ timer / hover
    def _tick(self, now: float | None = None) -> None:
        now = self._clock() if now is None else float(now)
        self._now = now
        changed = False
        if any(it.gone(now) for it in self._items):
            gone_ids = {it.id for it in self._items if it.gone(now)}
            self._items = [it for it in self._items if it.id not in gone_ids]
            self._emit_drawing_count()
            if self._hover_id in gone_ids:
                self._clear_hover()
            changed = True
        if self._say is not None and now >= self._say["start"] + dr.SAY_HOLD + dr.SAY_FADE_OUT:
            self._say = None
            changed = True
        if self._pointer is not None and now >= self._pointer["start"] + self._pointer["dur"]:
            self._pointer = None
            changed = True
        cur = self._cursor
        if cur is not None:
            if self._task_state in ("thinking", "working"):
                cur["until"] = max(cur["until"], now + 1.2)
            if now >= cur["until"]:
                self._cursor = None
                changed = True
        if changed or self._needs_paint(now):
            self.update()
        self._update_hover(now)
        self._schedule(now)

    def _ensure_close_button(self) -> CloseButton:
        if self._close_btn is None:
            btn = CloseButton()
            btn.clicked.connect(self._on_close_clicked)
            btn.set_excluded(self._capture_excluded)
            btn.set_capture_hidden(self._capture_forced)
            self._close_btn = btn
        return self._close_btn

    def _clear_hover(self) -> None:
        self._hover_id = None
        if self._close_btn is not None and self._close_btn.isVisible():
            self._close_btn.hide()

    def _position_close_button(self) -> None:
        if self._hover_id is None or self._close_btn is None:
            return
        item = next((it for it in self._items if it.id == self._hover_id), None)
        if item is None:
            self._clear_hover()
            return
        sw, sh = float(self.width()), float(self.height())
        lay = dr.item_layout(item, sw, sh)
        pos = dr.close_button_top_left(lay.visual_rect or lay.hit_rect, sw, sh)
        g = self.mapToGlobal(QPoint(int(pos.x()), int(pos.y())))
        rect = QRect(g.x(), g.y(), int(dr.CLOSE_SIZE), int(dr.CLOSE_SIZE))
        btn = self._close_btn
        if btn.geometry() != rect:
            btn.setGeometry(rect)

    def _show_close_for(self, item_id: str) -> None:
        btn = self._ensure_close_button()
        self._hover_id = item_id
        self._position_close_button()
        if self._hover_id is None:
            return
        if not btn.isVisible():
            btn.show()
            btn.raise_()
        btn.apply_exclusion()

    def _set_hover(self, item_id: str | None) -> None:
        if item_id == self._hover_id:
            if item_id is not None:
                self._ensure_close_button()
                self._position_close_button()
                btn = self._close_btn
                if btn is not None and not btn.isVisible():
                    btn.show()
                    btn.raise_()
                    btn.apply_exclusion()
            return
        if item_id is None:
            self._clear_hover()
            return
        self._show_close_for(item_id)

    def _update_hover(self, now: float) -> None:
        if self._preview or not self.isVisible() or not self._items:
            self._clear_hover()
            return
        cursor_global = QCursor.pos()
        btn = self._close_btn
        if self._hover_id is not None and btn is not None and btn.isVisible() and btn.geometry().contains(cursor_global):
            self._position_close_button()
            return
        local = self.mapFromGlobal(cursor_global)
        if not self.rect().contains(local):
            self._set_hover(None)
            return
        lp = QPointF(float(local.x()), float(local.y()))
        sw, sh = float(self.width()), float(self.height())
        hover_id: str | None = None
        for it in reversed(self._items):
            if it.gone(now) or it.opacity(now) < 0.08:
                continue
            lay = dr.item_layout(it, sw, sh)
            if lay.hit_rect.contains(lp):
                hover_id = it.id
                break
        if hover_id != self._hover_id:
            self._set_hover(hover_id)
        else:
            self._position_close_button()

    def _on_close_clicked(self) -> None:
        hover_id = self._hover_id
        self._clear_hover()
        if hover_id:
            self.dismiss(hover_id, by_user=True)

    # ------------------------------------------------------------------ capture exclusion
    def _set_affinity(self, value: int) -> None:
        try:
            hwnd = int(self.winId())
        except Exception:
            return
        if not hwnd:
            return
        if int(value) == int(theme.WDA_NONE):
            theme.restore_from_capture(hwnd)
        else:
            theme.exclude_from_capture(hwnd, force=True)

    def _apply_capture_exclusion(self) -> None:
        forced = bool(getattr(self, "_capture_forced", False))
        if not forced and (not self._capture_excluded or theme.capture_visible()):
            return
        try:
            theme.exclude_from_capture(int(self.winId()), force=forced)
        except Exception:
            pass
        if self._close_btn is not None and self._close_btn.isVisible():
            self._close_btn.apply_exclusion()

    def _capture_tick(self) -> None:
        if self._capture_forced or (
            self._capture_excluded and not theme.capture_visible()
        ):
            self._apply_capture_exclusion()

    # ------------------------------------------------------------------ Qt events
    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._preview:
            screen = QGuiApplication.primaryScreen()
            if screen is not None:
                geo = screen.geometry()
                if self.geometry() != geo:
                    self.setGeometry(geo)
        self._now = self._clock()
        self._apply_capture_exclusion()
        if not self._capture_timer.isActive():
            self._capture_timer.start()
        self._schedule(self._now)
        self.update()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        self._capture_timer.stop()
        self._clear_hover()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        self._capture_timer.stop()
        self._clear_hover()
        super().closeEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.TextAntialiasing
            | QPainter.RenderHint.SmoothPixmapTransform,
            True,
        )
        self.paint_overlay(p, self._now)
        p.end()

    def paint_overlay(self, painter: QPainter, now: float | None = None) -> None:
        """Paint every drawing, the pointer and the say bubble (also used by previews)."""
        if now is None:
            now = self._now
        sw, sh = float(self.width()), float(self.height())
        if sw <= 0 or sh <= 0:
            return
        p = painter
        p.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.TextAntialiasing
            | QPainter.RenderHint.SmoothPixmapTransform,
            True,
        )
        for it in list(self._items):
            if it.gone(now):
                continue
            dr.paint_item(p, it, now, sw, sh)
        if self._numbers:
            dr.paint_numbers(p, self._numbers, sw, sh)
        if self._pointer is not None and self._pointer_active(now):
            dr.paint_pointer(p, now, self._pointer, sw, sh)
        if self._say is not None and self._say["start"] <= now < self._say["start"] + dr.SAY_HOLD + dr.SAY_FADE_OUT:
            dr.paint_say(
                p,
                now,
                self._say,
                sw,
                sh,
                anchor_rect=self._say.get("anchor"),
            )
        if self._cursor is not None:
            dr.paint_agent_cursor(p, now, self._cursor, sw, sh)
        if self._preview and self._preview_hover_id:
            item = next((it for it in self._items if it.id == self._preview_hover_id), None)
            if item is not None and not item.gone(now) and item.opacity(now) > 0.05:
                lay = dr.item_layout(item, sw, sh)
                pos = dr.close_button_top_left(lay.visual_rect or lay.hit_rect, sw, sh)
                dr.paint_close_button(p, QRectF(pos.x(), pos.y(), dr.CLOSE_SIZE, dr.CLOSE_SIZE), False)


# =============================================================================
# Offscreen preview:  python -m airdrive.overlay   (or python airdrive/overlay.py)
# =============================================================================
ANSWER_MD = """## Next steps

Click **Save** to keep your changes. The file stays in *Documents* and syncs automatically.

- Confirm the **Q3 budget** line
- Keep the hiring plan as is
- Share the summary with finance

1. Open the **File** menu
2. Choose *Save* (or press `Ctrl+S`)
3. Wait for the confirmation toast

```python
budget = 1240 * 1.18
print(f"Q3 total: ${budget:,.0f}")
```"""


def _preview_shadow(p: QPainter, rect: QRectF, radius: float, spread: float = 20.0, dy: float = 8.0,
                    strength: float = 1.0) -> None:
    for grow, a in ((spread, 0.055), (spread * 0.68, 0.07), (spread * 0.36, 0.09), (0.0, 0.12)):
        r = rect.adjusted(-grow, -grow, grow, grow).translated(0.0, dy)
        path = QPainterPath()
        path.addRoundedRect(r, radius + grow, radius + grow)
        p.fillPath(path, QColor(0, 0, 0, int(255 * a * strength)))


def _preview_round(p: QPainter, rect: QRectF, radius: float, fill: QColor | QLinearGradient,
                   border: QColor | None = None, width: float = 1.0) -> None:
    path = QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    p.fillPath(path, QBrush(fill))
    if border is not None:
        pen = QPen(border)
        pen.setWidthF(width)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(pen)
        p.drawPath(path)


def _preview_wallpaper(p: QPainter, w: int, h: int) -> None:
    base = QLinearGradient(0.0, 0.0, float(w), float(h))
    base.setColorAt(0.0, QColor("#0b0e17"))
    base.setColorAt(0.45, QColor("#12131f"))
    base.setColorAt(1.0, QColor("#1c1319"))
    p.fillRect(QRectF(0.0, 0.0, float(w), float(h)), QBrush(base))
    for cx, cy, rad, col in (
        (140.0, 30.0, 560.0, QColor(255, 122, 69, 46)),
        (1180.0, 110.0, 480.0, QColor(139, 124, 255, 30)),
        (1080.0, 780.0, 560.0, QColor(76, 201, 255, 26)),
        (260.0, 780.0, 520.0, QColor(255, 95, 109, 18)),
    ):
        g = QRadialGradient(cx, cy, rad)
        g.setColorAt(0.0, col)
        col2 = QColor(col)
        col2.setAlpha(0)
        g.setColorAt(1.0, col2)
        p.fillRect(QRectF(cx - rad, cy - rad, 2 * rad, 2 * rad), QBrush(g))
    # faint grain-like dots so the glass has something to sit on
    p.setPen(Qt.PenStyle.NoPen)
    for yy in range(24, h, 44):
        for xx in range(24 + ((yy // 44) % 2) * 22, w, 44):
            p.setBrush(QColor(255, 255, 255, 7))
            p.drawEllipse(QPointF(float(xx), float(yy)), 1.1, 1.1)


def _preview_metrics() -> dict[str, Any]:
    fm_p = QFontMetricsF(dr.ui_font(10))
    prefix = "The team recommends "
    phrase = "approving the Q3 budget"
    hl_x = 232.0 + fm_p.horizontalAdvance(prefix) - 4.0
    hl_w = fm_p.horizontalAdvance(phrase) + 8.0
    hl_y = 358.0 - fm_p.ascent() - 3.0
    hl_h = fm_p.height() + 5.0
    fm_n = QFontMetricsF(dr.ui_font(14, QFont.Weight.Bold))
    num = "42%"
    circle_cx = 504.0 + 14.0 + fm_n.horizontalAdvance(num) / 2.0
    circle_cy = 440.0 - (fm_n.ascent() - fm_n.descent()) / 2.0
    return {
        "hl": QRectF(round(hl_x), round(hl_y), round(hl_w), round(hl_h)),
        "circle": (round(circle_cx), round(circle_cy), 27.0),
    }


def _preview_window(p: QPainter, w: int, h: int) -> None:
    m = _preview_metrics()
    win = QRectF(64.0, 208.0, 684.0, 520.0)
    _preview_shadow(p, win, 14.0, spread=26.0, dy=12.0, strength=1.0)
    p.save()
    clip = QPainterPath()
    clip.addRoundedRect(win, 14.0, 14.0)
    p.setClipPath(clip)
    # window body + title bar
    p.fillRect(win, QColor("#f7f8fb"))
    p.fillRect(QRectF(win.left(), win.top(), win.width(), 38.0), QColor("#eceef4"))
    p.fillRect(QRectF(win.left(), win.top() + 38.0, win.width(), 1.0), QColor("#dfe3eb"))
    # window dots + title
    for i, col in enumerate(("#ff5f57", "#febc2e", "#28c840")):
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(col))
        p.drawEllipse(QPointF(86.0 + i * 18.0, 227.0), 5.4, 5.4)
    p.setFont(dr.ui_font(9, QFont.Weight.DemiBold))
    p.setPen(QColor("#646b7c"))
    p.drawText(QPointF(144.0, 231.0), "Quarterly Report — Docs")

    # sidebar
    side = QRectF(win.left(), win.top() + 39.0, 140.0, win.height() - 39.0)
    grad = QLinearGradient(0.0, side.top(), 0.0, side.bottom())
    grad.setColorAt(0.0, QColor("#1b1f2c"))
    grad.setColorAt(1.0, QColor("#141722"))
    p.fillRect(side, QBrush(grad))
    # brand
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(theme.DRAW_DEFAULT))
    p.drawEllipse(QPointF(88.0, 274.0), 6.0, 6.0)
    p.setBrush(QColor(255, 255, 255, 60))
    p.drawEllipse(QPointF(86.5, 272.5), 2.0, 2.0)
    p.setFont(dr.ui_font(9, QFont.Weight.DemiBold))
    p.setPen(QColor("#e8ebf3"))
    p.drawText(QPointF(102.0, 278.0), "Workspace")
    nav = ("Overview", "Reports", "Budget", "Team", "Settings")
    for i, name in enumerate(nav):
        row = QRectF(78.0, 298.0 + i * 32.0, 112.0, 26.0)
        selected = name == "Reports"
        if selected:
            _preview_round(p, row, 7.0, QColor(255, 255, 255, 16))
            _preview_round(p, QRectF(row.left(), row.top() + 5.0, 3.0, 16.0), 1.5, QColor(theme.DRAW_DEFAULT))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 48 if not selected else 150))
        p.drawRoundedRect(QRectF(row.left() + 10.0, row.top() + 8.0, 10.0, 10.0), 3.0, 3.0)
        p.setFont(dr.ui_font(9, QFont.Weight.DemiBold if selected else QFont.Weight.Normal))
        p.setPen(QColor("#f0f2f8" if selected else "#9aa1b5"))
        p.drawText(QPointF(row.left() + 28.0, row.top() + 17.5), name)
    # sidebar footer mini-card
    foot = QRectF(78.0, 640.0, 112.0, 66.0)
    _preview_round(p, foot, 10.0, QColor(255, 255, 255, 12), QColor(255, 255, 255, 26))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(255, 255, 255, 36))
    p.drawRoundedRect(QRectF(foot.left() + 10.0, foot.top() + 12.0, 62.0, 6.0), 3.0, 3.0)
    p.drawRoundedRect(QRectF(foot.left() + 10.0, foot.top() + 24.0, 42.0, 6.0), 3.0, 3.0)
    p.setBrush(QColor(255, 138, 61, 190))
    p.drawRoundedRect(QRectF(foot.left() + 10.0, foot.top() + 42.0, 48.0, 12.0), 6.0, 6.0)

    # main heading and action buttons
    p.setFont(dr.ui_font(15, QFont.Weight.DemiBold))
    p.setPen(QColor("#141824"))
    p.drawText(QPointF(232.0, 288.0), "Quarterly Report")
    p.setFont(dr.ui_font(9))
    p.setPen(QColor("#868da0"))
    p.drawText(QPointF(232.0, 309.0), "Updated just now · Finance team")
    # Share button (ghost) and Save button (blue)
    _preview_round(p, QRectF(486.0, 259.0, 62.0, 26.0), 8.0, QColor("#ffffff"), QColor("#d7dce6"))
    p.setFont(dr.ui_font(9, QFont.Weight.DemiBold))
    p.setPen(QColor("#3c4354"))
    p.drawText(QRectF(486.0, 259.0, 62.0, 26.0), int(Qt.AlignmentFlag.AlignCenter), "Share")
    _preview_shadow(p, QRectF(564.0, 258.0, 76.0, 28.0), 8.0, spread=6.0, dy=3.0, strength=1.0)
    _preview_round(p, QRectF(564.0, 258.0, 76.0, 28.0), 8.0, QColor("#2f6fed"))
    p.setPen(QColor("#ffffff"))
    p.drawText(QRectF(564.0, 258.0, 76.0, 28.0), int(Qt.AlignmentFlag.AlignCenter), "Save")

    # paragraph copy + highlight target
    p.setFont(dr.ui_font(10))
    p.setPen(QColor("#3c4354"))
    p.drawText(QPointF(232.0, 338.0), "Revenue grew 18% this quarter, ahead of plan.")
    p.drawText(QPointF(232.0, 358.0), "The team recommends approving the Q3 budget.")

    # stat tiles
    tiles = (
        ("Revenue", "$1.24M"),
        ("Growth", "18%"),
        ("Completion", "42%"),
    )
    for i, (caption, number) in enumerate(tiles):
        tr = QRectF(232.0 + i * 136.0, 380.0, 120.0, 72.0)
        _preview_shadow(p, tr, 10.0, spread=8.0, dy=3.0, strength=0.55)
        _preview_round(p, tr, 10.0, QColor("#eef1f7"), QColor("#e2e6ef"))
        p.setFont(dr.ui_font(8, QFont.Weight.DemiBold))
        p.setPen(QColor("#7b8496"))
        p.drawText(QPointF(tr.left() + 14.0, tr.top() + 20.0), caption)
        p.setFont(dr.ui_font(14, QFont.Weight.Bold))
        p.setPen(QColor("#141824"))
        p.drawText(QPointF(tr.left() + 14.0, tr.top() + 60.0), number)

    # chart panel
    chart = QRectF(232.0, 480.0, 488.0, 230.0)
    _preview_shadow(p, chart, 10.0, spread=8.0, dy=3.0, strength=0.5)
    _preview_round(p, chart, 10.0, QColor("#eef1f7"), QColor("#e2e6ef"))
    p.setFont(dr.ui_font(8, QFont.Weight.DemiBold))
    p.setPen(QColor("#7b8496"))
    p.drawText(QPointF(chart.left() + 40.0, chart.top() + 22.0), "Weekly active users")
    grid_pen = QPen(QColor("#dfe4ee"))
    grid_pen.setWidthF(1.0)
    p.setPen(grid_pen)
    for gy in (544.0, 584.0, 624.0, 664.0, 694.0):
        p.drawLine(QPointF(250.0, gy), QPointF(702.0, gy))
    pts = [
        QPointF(250.0, 642.0), QPointF(300.0, 654.0), QPointF(350.0, 624.0), QPointF(400.0, 634.0),
        QPointF(450.0, 606.0), QPointF(500.0, 614.0), QPointF(540.0, 586.0), QPointF(580.0, 606.0),
        QPointF(625.0, 572.0), QPointF(670.0, 586.0), QPointF(704.0, 558.0),
    ]
    line = dr.smooth_path(pts)
    area = QPainterPath(line)
    area.lineTo(704.0, 694.0)
    area.lineTo(250.0, 694.0)
    area.closeSubpath()
    ag = QLinearGradient(0.0, 550.0, 0.0, 694.0)
    ag.setColorAt(0.0, QColor(47, 111, 237, 62))
    ag.setColorAt(1.0, QColor(47, 111, 237, 0))
    p.fillPath(area, QBrush(ag))
    lp = QPen(QColor("#2f6fed"))
    lp.setWidthF(2.6)
    lp.setCapStyle(Qt.PenCapStyle.RoundCap)
    lp.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(lp)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(line)
    for q in (pts[0], pts[6], pts[-1]):
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#ffffff"))
        p.drawEllipse(q, 4.2, 4.2)
        p.setBrush(QColor("#2f6fed"))
        p.drawEllipse(q, 2.6, 2.6)

    p.restore()
    # window border on top
    path = QPainterPath()
    path.addRoundedRect(win, 14.0, 14.0)
    pen = QPen(QColor(255, 255, 255, 150))
    pen.setWidthF(1.0)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(pen)
    p.drawPath(path)

    # draft word for the marker swash (right-bottom, on the wallpaper)
    dfont = QFont(dr.ui_font(14, QFont.Weight.DemiBold))
    dfont.setItalic(True)
    p.setFont(dfont)
    p.setPen(QColor(255, 255, 255, 118))
    p.drawText(QPointF(1082.0, 652.0), "Draft")


def _run_preview() -> str:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen" and sys.platform == "win32":
        font_dir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
        if os.path.isdir(font_dir):
            os.environ.setdefault("QT_QPA_FONTDIR", font_dir)
    size = _parse_size(os.environ.get("AIRDRIVE_PREVIEW")) or (1280, 800)
    w, h = size

    app = QApplication.instance() or QApplication(sys.argv[:1])
    from airdrive.core.commands import Command, parse_line

    try:
        from .bridge import Bridge
    except ImportError:  # pragma: no cover
        from airdrive.bridge import Bridge

    bridge = Bridge()
    overlay = AirDriveOverlay(bridge, preview_size=(w, h))
    clock = [99.0]
    overlay._clock = lambda: clock[0]

    def emit(line: str):
        res = parse_line(line, width=w, height=h, elements=None)
        if isinstance(res, Command):
            bridge.draw_cmd.emit(res, w, h)
            return res
        print(f"[preview] skipped: {line!r} -> {res}")
        return None

    m = _preview_metrics()
    hl = m["hl"]
    cx, cy, cr = m["circle"]

    clock[0] = 99.0
    emit(f'box 560 254 84 36 "Click Save" @save')
    emit(f'highlight {int(hl.x())} {int(hl.y())} {int(hl.width())} {int(hl.height())} color=yellow @hl')
    emit('arrow 696 216 645 255 "Press here" color=orange @arrow')
    emit(f'circle {cx} {cy} {int(cr)} "Completion" color=blue @circle')
    emit('ellipse 462 548 156 86 "Q3 peak" color=purple @ellipse')
    emit('step 1 240 500 "Compare with Q2" @step')
    emit('label 664 492 "Q3 forecast" @label')
    emit('stroke 840 722 882 706 915 724 955 688 996 714 1040 696 1080 720 1120 704 1160 718 1204 692 color=green width=4 @stroke')
    emit('text 840 604 "Everything checks out." @text')
    emit('card 420 652 "Tip: press Ctrl+S to save any time." @card')
    bridge.draw_cmd.emit(Command("answer", {"text": ANSWER_MD, "id": "answer"}, "answer", 0), w, h)

    clock[0] = 99.5
    overlay.show_say("Done — key numbers and next steps are marked.")

    clock[0] = 99.92
    emit('marker 1074 646 34 0 34 0 34 0 34 0 34 0 color=yellow speed=slow @marker')

    clock[0] = 99.93
    emit("point 624 272")

    clock[0] = 100.05
    emit('pen 840 646 24 8 22 -16 26 20 28 -12 26 6 28 -8 24 10 color=cyan width=4 @pen')

    now = 100.20
    clock[0] = now
    overlay._preview_hover_id = "save"

    img = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(QColor(0, 0, 0, 0))
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    _preview_wallpaper(p, w, h)
    _preview_window(p, w, h)
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
    overlay.paint_overlay(p, now)
    p.end()

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_preview")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "overlay.png")
    ok = img.save(out_path, "PNG")
    if not ok:
        raise RuntimeError(f"could not save {out_path}")
    print(out_path)
    return out_path


if __name__ == "__main__":
    _run_preview()
