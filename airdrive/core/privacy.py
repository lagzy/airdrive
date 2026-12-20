"""Frame privacy guard for tests and benchmarks against one target app.

In Private mode (`--target-app NAME --capture app`), the client must send only that app's windows at their
screen positions, everything else black. `lit_outside` measures how much of a
frame is lit outside a box around the app, so a run can refuse to continue
when capture is not limited to the target. This is a heuristic check on one
observed frame (a padded box, 2% tolerance), not proof that every frame is
isolated; the enforcement is the client's per-frame window mask.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Mapping
from io import BytesIO
from typing import Any

from PIL import Image, ImageChops, ImageDraw

from .act.mapping import screen_to_frame_rect

LIT = 24  # gray level above which a pixel counts as content
MAX_LIT_OUTSIDE = 0.02


def lit_outside(jpeg: bytes, box: tuple[int, int, int, int]) -> float:
    """Share of lit pixels outside `box` (x0, y0, x1, y1) in frame pixels."""
    with Image.open(BytesIO(jpeg)) as im:
        g = im.convert("L")
    x0, y0, x1, y1 = box
    mask = Image.new("L", g.size, 255)
    ImageDraw.Draw(mask).rectangle((x0, y0, x1, y1), fill=0)
    lit = g.point(lambda v: 255 if v > LIT else 0)
    hist = ImageChops.multiply(lit, mask).histogram()
    # The mask rectangle is inclusive (x0..x1, y0..y1), clipped to the image.
    inside = max(0, min(x1, g.width - 1) - max(x0, 0) + 1) * max(0, min(y1, g.height - 1) - max(y0, 0) + 1)
    return hist[255] / max(1, g.width * g.height - inside)


def box_around(
    points: list[tuple[int, int, int, int]], margin_x: int = 60, margin_y: int = 80
) -> tuple[int, int, int, int]:
    """Box around element rects (x, y, w, h) plus margins for window chrome."""
    return (
        min(p[0] for p in points) - margin_x,
        min(p[1] for p in points) - margin_y,
        max(p[0] + p[2] for p in points) + margin_x,
        max(p[1] + p[3] for p in points) + margin_y,
    )


def lit_outside_rects(jpeg: bytes, rects: list[list[int]], pad: int = 6) -> float:
    """Share of lit pixels outside the union of window rects [x, y, w, h]
    (each grown by `pad` px for JPEG bleed at the mask edge)."""
    with Image.open(BytesIO(jpeg)) as im:
        return _lit_outside_rects(im.convert("L"), rects, pad)


def _lit_outside_rects(g: Image.Image, rects: list[list[int]], pad: int = 6) -> float:
    keep = Image.new("L", g.size, 255)
    draw = ImageDraw.Draw(keep)
    for x, y, w, h in rects:
        draw.rectangle((x - pad, y - pad, x + w + pad, y + h + pad), fill=0)
    outside = keep.histogram()[255]
    lit = g.point(lambda v: 255 if v > LIT else 0)
    return ImageChops.multiply(lit, keep).histogram()[255] / max(1, outside)


def _rects(rects) -> list[list[int]]:
    return [list(map(int, r)) for r in rects if isinstance(r, list) and len(r) == 4 and r[2] > 0 and r[3] > 0]


class FrameGuard:
    """Per-frame check installed on a Session: a frame passes only when it
    shows nothing lit outside the target's window rects, which the client's
    AX answer gives in the pixels of one frame size. The capture crop can
    change size (a region switch), so rects are kept per frame size; a frame
    of a size not learned yet is held back (dropped, `unknown` set so the
    session can ask AX again); held frames for more than `max_held_s` in a
    row trip the guard (also checked by `held_too_long`, since held frames
    may stop arriving). A frame that fails the check against known
    rects trips the guard: it and every later frame are refused, and the
    owner (the bench) stops the whole run. Fails closed: no rects means
    nothing passes."""

    def __init__(self, rects: list[list[int]] | None = None, size: tuple[int, int] | None = None, limit: float = 0.005):
        self.by_size: dict[tuple[int, int], list[list[int]]] = {}
        self.unknown: tuple[int, int] | None = None
        self.any_size = _rects(rects or []) if size is None else []  # rects valid for every size (tests)
        if size is not None:
            self.learn(size, rects or [])
        self.limit = limit
        self.passed = 0
        self.blocked = 0  # failed the check against known rects (trips the guard)
        self.held = 0  # unknown frame size, waiting for rects
        self.held_since: float | None = None  # start of the current run of held frames
        self.max_held_s = 2.0  # held longer than this in a row trips the guard
        self.tripped: str | None = None
        self.worst = 0.0
        self.log: list[tuple[int, int, float, bool]] = []  # (w, h, lit outside, passed), first 64 frames

    def held_too_long(self) -> bool:
        """Trip if the current run of held frames is older than the limit,
        even when no new frame has arrived to notice it."""
        if not self.tripped and self.held_since is not None and time.monotonic() - self.held_since > self.max_held_s:
            self.tripped = f"frames held (unknown size) for over {self.max_held_s:g} s"
        return bool(self.tripped)

    def learn(self, size, rects) -> None:
        r = _rects(rects)
        if r and isinstance(size, (list, tuple)) and len(size) == 2:
            self.by_size[(int(size[0]), int(size[1]))] = r
            if self.unknown == tuple(size):
                self.unknown = None

    def __call__(self, jpeg: bytes) -> bool:
        if self.tripped:
            self.blocked += 1
            return False
        with Image.open(BytesIO(jpeg)) as im:
            size = im.size
            rects = self.by_size.get(size) or self.any_size
            frac = _lit_outside_rects(im.convert("L"), rects) if rects else 1.0
        ok = bool(rects) and frac <= self.limit
        if len(self.log) < 64:
            self.log.append((size[0], size[1], round(frac, 4), ok))
        now = time.monotonic()
        if not rects:
            self.unknown = size
            self.held += 1
            if self.held_since is None:
                self.held_since = now
            elif now - self.held_since > self.max_held_s:
                self.tripped = f"frames held (unknown size {size[0]}x{size[1]}) for over {self.max_held_s:g} s"
            return False
        self.held_since = None
        self.worst = max(self.worst, frac)
        if ok:
            self.passed += 1
        else:
            self.blocked += 1
            self.tripped = f"{size[0]}x{size[1]} frame {frac:.2%} lit outside the target's windows"
        return ok


def check(jpeg: bytes, box: tuple[int, int, int, int], limit: float = MAX_LIT_OUTSIDE) -> None:
    frac = lit_outside(jpeg, box)
    if frac > limit:
        raise RuntimeError(f"frame shows content outside the target app ({frac:.1%} lit); refusing to continue")


# ---------------------------------------------------------------- redaction
def _rect_values(rect: Any) -> tuple[float, float, float, float] | None:
    """Read an ``(x, y, w, h)`` rect from a tuple/list or a row mapping."""
    try:
        if isinstance(rect, Mapping):
            x = rect.get("x")
            y = rect.get("y")
            w = rect.get("w", rect.get("width"))
            h = rect.get("h", rect.get("height"))
        else:
            values = tuple(rect)
            if len(values) != 4:
                return None
            x, y, w, h = values
        out = (float(x), float(y), float(w), float(h))
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in out):
        return None
    if out[2] <= 0.0 or out[3] <= 0.0:
        return None
    return out


def _display_spec(display: Any) -> Any:
    """Accept a display mapping as well as a DisplayGeometry/4-tuple."""
    if isinstance(display, Mapping):
        width = display.get("width_pt", display.get("width", display.get("w")))
        height = display.get("height_pt", display.get("height", display.get("h")))
        return (display.get("x"), display.get("y"), width, height)
    return display


def map_rect_to_frame(
    rect: Any,
    frame_size: tuple[int, int],
    display: Any = None,
) -> tuple[int, int, int, int] | None:
    """Clip a rect into a captured frame as inclusive-exclusive pixels.

    ``rect`` is ``(x, y, w, h)``. With ``display`` (DisplayGeometry, mapping
    or ``(x, y, w, h)`` in global screen coordinates) the rect is first mapped
    into frame pixels; without it the rect is already in frame pixels. The
    returned ``(x0, y0, x1, y1)`` is clipped to the frame and rounded outward
    (floor/ceil) so redaction never leaves a fractional sliver unmasked.
    Returns None when the rect is invalid or lies outside the frame.
    """
    try:
        fw, fh = float(frame_size[0]), float(frame_size[1])
    except (TypeError, ValueError, IndexError):
        return None
    if not (math.isfinite(fw) and math.isfinite(fh)) or fw <= 0.0 or fh <= 0.0:
        return None
    values = _rect_values(rect)
    if values is None:
        return None
    x, y, w, h = values
    if display is not None:
        mapped = screen_to_frame_rect((x, y, w, h), _display_spec(display), fw, fh)
        if mapped is None:
            return None
        x, y, w, h = mapped
    x0f, y0f, x1f, y1f = x, y, x + w, y + h
    if not all(math.isfinite(v) for v in (x0f, y0f, x1f, y1f)):
        return None
    x0 = max(0, min(int(fw), math.floor(x0f)))
    y0 = max(0, min(int(fh), math.floor(y0f)))
    x1 = max(0, min(int(fw), math.ceil(x1f)))
    y1 = max(0, min(int(fh), math.ceil(y1f)))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _frame_dims(frame: Any) -> tuple[int, int] | None:
    if isinstance(frame, Image.Image):
        return int(frame.width), int(frame.height)
    try:
        import numpy as np
    except Exception:
        return None
    if not isinstance(frame, np.ndarray):
        return None
    if frame.ndim == 2:
        h, w = frame.shape
    elif frame.ndim == 3 and frame.shape[2] > 0:
        h, w = frame.shape[0], frame.shape[1]
    else:
        return None
    return int(w), int(h)


def _pil_black(mode: str) -> Any:
    if mode == "RGBA":
        return (0, 0, 0, 255)
    if mode == "LA":
        return (0, 255)
    if mode == "RGB":
        return (0, 0, 0)
    if mode == "CMYK":
        return (0, 0, 0, 255)
    return 0


def redact_frame_regions(
    frame: Any,
    rects: Iterable[Any] | None,
    display: Any = None,
) -> Any:
    """Return ``frame`` with ``rects`` painted black.

    Supports a Pillow ``Image`` (returns a copy of the same mode) and a numpy
    array of any numeric dtype, grayscale or channels-last (returns a copy;
    black is 0). ``rects`` are ``(x, y, w, h)`` tuples/lists or row mappings.
    With ``display`` they are global screen/display rectangles mapped into
    the frame; with ``display=None`` they are already frame pixels. Regions
    are clipped to the frame and rounded outward. The input frame is never
    mutated; when no rectangle intersects the frame the same object is
    returned.
    """
    dims = _frame_dims(frame)
    if dims is None:
        raise TypeError("frame must be a PIL.Image.Image or numpy.ndarray")
    boxes: list[tuple[int, int, int, int]] = []
    for rect in rects or ():
        box = map_rect_to_frame(rect, dims, display)
        if box is not None:
            boxes.append(box)
    if not boxes:
        return frame
    if isinstance(frame, Image.Image):
        out = frame.copy()
        draw = ImageDraw.Draw(out)
        fill = _pil_black(out.mode)
        for x0, y0, x1, y1 in boxes:
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=fill)
        return out
    try:
        import numpy as np
    except Exception as exc:  # pragma: no cover - numpy is a runtime dependency
        raise TypeError("frame must be a PIL.Image.Image or numpy.ndarray") from exc
    if not isinstance(frame, np.ndarray):
        raise TypeError("frame must be a PIL.Image.Image or numpy.ndarray")
    out = frame.copy()
    for x0, y0, x1, y1 in boxes:
        out[y0:y1, x0:x1] = 0
    return out
