"""Shared value types used across providers, deciders, capture and the brain.

Kept dependency-free so every module (and every provider adapter) can import it.
"""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class Message:
    """One chat message. `content` is plain text; images travel separately."""

    role: Literal["system", "user", "assistant"]
    content: str


@dataclass
class DisplayGeometry:
    """Where a captured display sits in global screen space.

    Global screen space has its origin at the main display's top-left and Y
    grows downward. Secondary monitors left of or above the main display have
    negative ``x``/``y`` origins.

    ``width_pt``/``height_pt`` are in the platform's global coordinate unit:
    Quartz points on macOS (backing pixels = ``*_pt * scale``) and physical
    virtual-screen pixels on Windows/Linux (``scale == 1``, so native and point
    sizes coincide and nothing may be multiplied by ``scale`` twice).
    """

    display_id: int
    x: float
    y: float
    width_pt: float
    height_pt: float
    scale: float = 2.0  # backing pixels per point (Retina = 2)
    is_main: bool = True

    @property
    def native_width(self) -> float:
        """Backing/native pixel width: ``width_pt * scale`` when scale is sane."""
        scale = float(self.scale) if isinstance(self.scale, (int, float)) else 1.0
        if not math.isfinite(scale) or scale <= 0:
            scale = 1.0
        return float(self.width_pt) * scale

    @property
    def native_height(self) -> float:
        """Backing/native pixel height: ``height_pt * scale`` when scale is sane."""
        scale = float(self.scale) if isinstance(self.scale, (int, float)) else 1.0
        if not math.isfinite(scale) or scale <= 0:
            scale = 1.0
        return float(self.height_pt) * scale

    @property
    def frame_rect(self) -> tuple[float, float, float, float]:
        """``(x, y, width_pt, height_pt)`` global rectangle."""
        return float(self.x), float(self.y), float(self.width_pt), float(self.height_pt)

    def contains(self, x: float, y: float) -> bool:
        """True when global point ``(x, y)`` lies on this display.

        Bounds are half-open: ``x`` in ``[x, x + width_pt)`` and ``y`` in
        ``[y, y + height_pt)``. Degenerate or non-finite geometry is never
        contained.
        """
        try:
            xf, yf = float(x), float(y)
            dx, dy = float(self.x), float(self.y)
            w, h = float(self.width_pt), float(self.height_pt)
        except (TypeError, ValueError):
            return False
        if not all(math.isfinite(v) for v in (xf, yf, dx, dy, w, h)):
            return False
        if w <= 0.0 or h <= 0.0:
            return False
        return dx <= xf < dx + w and dy <= yf < dy + h


@dataclass
class Frame:
    """One captured, downscaled, JPEG-encoded screen frame."""

    jpeg: bytes
    width: int  # screenshot pixel space the model sees (<= 1280 long edge)
    height: int
    t: float  # session clock seconds at capture
    seq: int = 0
    display: DisplayGeometry | None = None
    changed: bool = True  # passed the change gate
    diff: float = 0.0  # change score vs previous kept frame (0..255)
    label: str = ""  # e.g. "screen 1 of 2 (cursor here)"
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def mime(self) -> str:
        return "image/jpeg"

    def b64(self) -> str:
        return base64.b64encode(self.jpeg).decode("ascii")

    def data_url(self) -> str:
        return f"data:image/jpeg;base64,{self.b64()}"


@dataclass
class ToolSpec:
    """Optional function/tool description. The MVP drives models with the
    line-command grammar, so most adapters ignore tools."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
