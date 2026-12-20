"""Screenshot pixels <-> global display points. Pure math, unit tested.

The model sees a downscaled screenshot of one display (W x H pixels). CGEvent
wants Quartz global points: origin at the main display's top-left, Y down,
secondary displays offset by their bounds origin (which can be negative).
Retina is handled by mapping to points, never backing pixels. No Y flip is
needed because Quartz global space is already top-left based (AppKit's
NSScreen space is the bottom-left one).

On Windows/Linux the same global space is physical virtual-screen pixels with
``scale == 1``: the mapping uses ``width_pt``/``height_pt`` as physical pixels
and never multiplies by ``scale`` again.

The free functions ``frame_to_screen``/``screen_to_frame`` and their rect
variants are the single source of truth for frame pixel <-> physical screen
coordinates shared by the accessibility resolvers (UIA and AT-SPI). All of
these helpers fail closed (return ``None``) on a missing, degenerate or
non-finite display/frame rather than producing bogus coordinates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..types import DisplayGeometry, Frame


DisplayRect = tuple[float, float, float, float]


def _float_values(values: tuple[Any, ...]) -> tuple[float, ...] | None:
    try:
        out = tuple(float(v) for v in values)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in out):
        return None
    return out


def _frame_size(frame_w: Any, frame_h: Any) -> tuple[float, float] | None:
    vals = _float_values((frame_w, frame_h))
    if vals is None:
        return None
    fw, fh = vals
    if fw <= 0.0 or fh <= 0.0:
        return None
    return fw, fh


def display_bounds(display: Any) -> DisplayRect | None:
    """Return validated ``(left, top, width, height)`` screen geometry.

    Accepts a ``DisplayGeometry``, a 4-tuple/list ``(x, y, w, h)`` or any
    object with ``x/y/width_pt/height_pt`` attributes. Degenerate (non-positive
    size) or non-finite geometry returns ``None``. Negative origins are valid.
    """
    if display is None:
        return None
    raw: Any
    if isinstance(display, DisplayGeometry):
        raw = (display.x, display.y, display.width_pt, display.height_pt)
    elif isinstance(display, (str, bytes, bytearray)):
        return None
    else:
        try:
            seq = tuple(display)
        except TypeError:
            raw = (
                getattr(display, "x", None),
                getattr(display, "y", None),
                getattr(display, "width_pt", None),
                getattr(display, "height_pt", None),
            )
        else:
            raw = seq
    try:
        if len(raw) != 4:
            return None
    except TypeError:
        return None
    vals = _float_values(tuple(raw))
    if vals is None:
        return None
    dx, dy, dw, dh = vals
    if dw <= 0.0 or dh <= 0.0:
        return None
    return dx, dy, dw, dh


def display_contains(display: Any, x: Any, y: Any) -> bool:
    """Half-open display containment shared with ``DisplayGeometry.contains``."""
    bounds = display_bounds(display)
    if bounds is None:
        return False
    point = _float_values((x, y))
    if point is None:
        return False
    px, py = point
    dx, dy, dw, dh = bounds
    return dx <= px < dx + dw and dy <= py < dy + dh


def frame_to_screen(
    x: float,
    y: float,
    display: Any,
    frame_w: float,
    frame_h: float,
) -> tuple[float, float] | None:
    """Continuous frame pixel -> global screen coordinate on ``display``.

    Rectangles/coordinates use frame edges (no pixel-center bias), which is the
    convention used by accessibility control bounds. Negative display origins
    are ordinary offsets. Returns ``None`` for invalid geometry.
    """
    bounds = display_bounds(display)
    size = _frame_size(frame_w, frame_h)
    point = _float_values((x, y))
    if bounds is None or size is None or point is None:
        return None
    dx, dy, dw, dh = bounds
    fw, fh = size
    px, py = point
    return dx + px * dw / fw, dy + py * dh / fh


def screen_to_frame(
    x: float,
    y: float,
    display: Any,
    frame_w: float,
    frame_h: float,
) -> tuple[float, float] | None:
    """Global screen coordinate -> continuous frame pixel coordinate."""
    bounds = display_bounds(display)
    size = _frame_size(frame_w, frame_h)
    point = _float_values((x, y))
    if bounds is None or size is None or point is None:
        return None
    dx, dy, dw, dh = bounds
    fw, fh = size
    sx, sy = point
    return (sx - dx) * fw / dw, (sy - dy) * fh / dh


def _rect_values(rect: Any) -> DisplayRect | None:
    if isinstance(rect, (str, bytes, bytearray)):
        return None
    try:
        values = tuple(rect)
    except TypeError:
        return None
    if len(values) != 4:
        return None
    vals = _float_values(values)
    if vals is None:
        return None
    return vals[0], vals[1], vals[2], vals[3]


def frame_to_screen_rect(
    rect: Any,
    display: Any,
    frame_w: float,
    frame_h: float,
) -> DisplayRect | None:
    """Frame-space ``(x, y, w, h)`` -> global screen rect (edge-based)."""
    bounds = display_bounds(display)
    size = _frame_size(frame_w, frame_h)
    values = _rect_values(rect)
    if bounds is None or size is None or values is None:
        return None
    dx, dy, dw, dh = bounds
    fw, fh = size
    x, y, w, h = values
    sx, sy = dw / fw, dh / fh
    return dx + x * sx, dy + y * sy, w * sx, h * sy


def screen_to_frame_rect(
    rect: Any,
    display: Any,
    frame_w: float,
    frame_h: float,
) -> DisplayRect | None:
    """Global screen rect ``(x, y, w, h)`` -> frame-space rect (edge-based)."""
    bounds = display_bounds(display)
    size = _frame_size(frame_w, frame_h)
    values = _rect_values(rect)
    if bounds is None or size is None or values is None:
        return None
    dx, dy, dw, dh = bounds
    fw, fh = size
    x, y, w, h = values
    sx, sy = fw / dw, fh / dh
    return (x - dx) * sx, (y - dy) * sy, w * sx, h * sy


def _clamp(value: Any, lo: float, hi: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return lo
    if math.isnan(v):
        return lo
    if math.isinf(v):
        return hi if v > 0 else lo
    if v <= lo:
        return lo
    if v >= hi:
        return hi
    return v


@dataclass(frozen=True)
class Mapping:
    shot_w: int
    shot_h: int
    origin_x: float
    origin_y: float
    width_pt: float
    height_pt: float
    display_id: int = 0

    def __post_init__(self) -> None:
        dims = _float_values((self.shot_w, self.shot_h))
        if dims is None or dims[0] < 1.0 or dims[1] < 1.0:
            raise ValueError("mapping needs a positive screenshot size")
        geometry = _float_values((self.origin_x, self.origin_y, self.width_pt, self.height_pt))
        if geometry is None:
            raise ValueError("mapping geometry must be finite")
        width, height = geometry[2], geometry[3]
        if width <= 0.0 or height <= 0.0:
            raise ValueError("mapping needs a positive display size")

    @classmethod
    def for_frame(cls, frame: Frame) -> "Mapping":
        if frame is None:
            raise ValueError("mapping needs a frame")
        size = _float_values((frame.width, frame.height))
        if size is None or size[0] < 1.0 or size[1] < 1.0:
            raise ValueError("frame has a non-positive size")
        d = getattr(frame, "display", None)
        bounds = display_bounds(d)
        if bounds is not None:
            dx, dy, dw, dh = bounds
            try:
                did = int(getattr(d, "display_id", 0) or 0)
            except (TypeError, ValueError):
                did = 0
            return cls(frame.width, frame.height, dx, dy, dw, dh, did)
        # Missing or degenerate display metadata: the frame itself is the full
        # screen at the global origin. This keeps legacy frames with no
        # DisplayGeometry (and zero-sized placeholders) usable without
        # dividing by zero or collapsing every point onto a bogus origin.
        return cls(frame.width, frame.height, 0.0, 0.0, size[0], size[1], 0)

    def to_global(self, x: float, y: float) -> tuple[float, float]:
        max_x = float(self.shot_w) - 1.0
        max_y = float(self.shot_h) - 1.0
        x = _clamp(x, 0.0, max_x)
        y = _clamp(y, 0.0, max_y)
        gx = self.origin_x + (x + 0.5) * self.width_pt / float(self.shot_w)
        gy = self.origin_y + (y + 0.5) * self.height_pt / float(self.shot_h)
        return round(gx, 1), round(gy, 1)

    def to_shot(self, gx: float, gy: float) -> tuple[int, int] | None:
        """Global point -> screenshot pixel, or None if not on this display."""
        point = _float_values((gx, gy))
        if point is None:
            return None
        px, py = point
        lx, ly = px - self.origin_x, py - self.origin_y
        if not (0.0 <= lx < self.width_pt and 0.0 <= ly < self.height_pt):
            return None
        ix = int(lx * float(self.shot_w) / self.width_pt)
        iy = int(ly * float(self.shot_h) / self.height_pt)
        # Floating-point edge protection: a point inside [0, width_pt) must
        # never round out to a pixel one past the screenshot.
        ix = max(0, min(ix, max(0, int(self.shot_w) - 1)))
        iy = max(0, min(iy, max(0, int(self.shot_h) - 1)))
        return ix, iy

    def scale_delta(self, dx: float, dy: float) -> tuple[float, float]:
        def scale(value: float, factor: float) -> float:
            try:
                v = float(value)
            except (TypeError, ValueError):
                return 0.0
            if not math.isfinite(v):
                return 0.0
            return v * factor

        return (
            scale(dx, self.width_pt / float(self.shot_w)),
            scale(dy, self.height_pt / float(self.shot_h)),
        )

    def to_global_rect(self, x: float, y: float, w: float, h: float) -> DisplayRect:
        """Frame-space rect -> global rect, clipped to the screenshot bounds.

        Edges map linearly (no +0.5 pixel-center bias): a full frame maps to
        the full display rectangle ``(origin_x, origin_y, width_pt, height_pt)``.
        Rectangles extending past the frame are clamped to the frame edges.
        Non-finite inputs collapse to an empty rect at the display origin.
        """
        values = _float_values((x, y, w, h))
        if values is None:
            return (self.origin_x, self.origin_y, 0.0, 0.0)
        x, y, w, h = values
        x0, x1 = sorted((x, x + w))
        y0, y1 = sorted((y, y + h))
        x0 = _clamp(x0, 0.0, float(self.shot_w))
        x1 = _clamp(x1, 0.0, float(self.shot_w))
        y0 = _clamp(y0, 0.0, float(self.shot_h))
        y1 = _clamp(y1, 0.0, float(self.shot_h))
        out = frame_to_screen_rect(
            (x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)),
            (self.origin_x, self.origin_y, self.width_pt, self.height_pt),
            self.shot_w,
            self.shot_h,
        )
        return out if out is not None else (self.origin_x, self.origin_y, 0.0, 0.0)

    def to_shot_rect(
        self, gx: float, gy: float, gw: float, gh: float
    ) -> DisplayRect | None:
        """Global rect -> frame-space rect clipped to this display, else None.

        Returns ``None`` when the rectangle does not overlap this display. The
        result is in frame pixels with the same edge convention as
        ``to_global_rect``; partially visible rects are clipped to the screen.
        """
        values = _float_values((gx, gy, gw, gh))
        if values is None:
            return None
        gx, gy, gw, gh = values
        x0, x1 = sorted((gx, gx + gw))
        y0, y1 = sorted((gy, gy + gh))
        dx0, dy0 = self.origin_x, self.origin_y
        dx1, dy1 = dx0 + self.width_pt, dy0 + self.height_pt

        if x1 <= x0:
            if not (dx0 <= x0 < dx1):
                return None
            ix0 = ix1 = x0
        else:
            ix0, ix1 = max(x0, dx0), min(x1, dx1)
            if ix1 <= ix0:
                return None

        if y1 <= y0:
            if not (dy0 <= y0 < dy1):
                return None
            iy0 = iy1 = y0
        else:
            iy0, iy1 = max(y0, dy0), min(y1, dy1)
            if iy1 <= iy0:
                return None

        return screen_to_frame_rect(
            (ix0, iy0, ix1 - ix0, iy1 - iy0),
            (self.origin_x, self.origin_y, self.width_pt, self.height_pt),
            self.shot_w,
            self.shot_h,
        )
