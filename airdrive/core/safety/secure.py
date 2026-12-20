"""Secure-field detection, frame redaction and target-integrity guards.

These helpers are pure/offline so the safety gate, capture and tool layers can
share one definition of a secure field and of a changed target:

* ``is_secure_control`` recognises password/secret controls from a UIA row,
  an AT-SPI row, a control reference or a raw control object. It accepts the
  UIA ``password`` flag (``IsPassword``), ``password``/``secure`` roles or
  subroles, and credential labels in several languages.
* ``secure_control_rects`` extracts the visible frame rectangles of secure
  rows, and ``redact_frame_regions`` (re-exported from ``core.privacy``) paints
  those regions black on a PIL image or numpy array.
* ``target_patch_fingerprint`` produces a small noise-tolerant signature of a
  target region; ``target_region_changed`` compares two frames on that region
  and returns ``changed`` plus diff metrics; ``pointer_drifted`` reports when
  the pointer is outside the target's tolerance.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from PIL import Image, ImageChops

from ..privacy import map_rect_to_frame, redact_frame_regions

__all__ = [
    "is_secure_control",
    "secure_control_rects",
    "redact_frame_regions",
    "redact_secure_controls",
    "target_patch_fingerprint",
    "target_region_changed",
    "pointer_drifted",
]

# Role/subrole fragments (lowercase) that always mean a secure field.
_SECURE_ROLE = re.compile(r"(?i)(?:password|passwd|secure)")
# Credential labels a secure field may carry. Substring matching is
# intentional for compounds such as "PasswordField", "Konto-Passwort" or
# "Пароль"; ``pin``/``otp`` are word-bounded so "shipping" does not match.
_SECURE_LABEL = re.compile(
    r"(?i)(?:password|passwd|passcode|passphrase|парол|секрет|secret)"
    r"|(?<![a-z])(?:pin|otp)(?![a-z])"
)

_ROLE_KEYS = (
    "control_type",
    "controlType",
    "controlTypeName",
    "ControlTypeName",
    "role",
    "subrole",
    "sub_role",
)
_LABEL_KEYS = (
    "name",
    "Name",
    "text",
    "label",
    "automation_id",
    "automationId",
    "AutomationId",
    "help",
    "HelpText",
    "description",
    "FullDescription",
    "placeholder",
    "placeholderText",
    "title",
)
_FLAG_KEYS = (
    "password",
    "is_password",
    "isPassword",
    "IsPassword",
    "is_secure",
    "isSecure",
    "secure",
)


def _field(obj: Any, names: Sequence[str]) -> Any:
    """First present attribute/key among ``names`` (callables resolved)."""
    if isinstance(obj, Mapping):
        for name in names:
            if name in obj and obj[name] is not None:
                value = obj[name]
                break
        else:
            return None
    else:
        value = None
        for name in names:
            try:
                candidate = getattr(obj, name)
            except Exception:
                continue
            if candidate is not None:
                value = candidate
                break
    if callable(value):
        try:
            value = value()
        except Exception:
            return None
    return value


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on", "y"}
    return bool(value)


def _is_secure(obj: Any, depth: int) -> bool:
    if obj is None or depth > 2:
        return False
    for key in _FLAG_KEYS:
        if _truthy(_field(obj, (key,))):
            return True
    for key in _ROLE_KEYS:
        value = _field(obj, (key,))
        if isinstance(value, str) and _SECURE_ROLE.search(value):
            return True
    for key in _LABEL_KEYS:
        value = _field(obj, (key,))
        if isinstance(value, str) and value and _SECURE_LABEL.search(value):
            return True
    raw = _field(obj, ("raw",))
    if raw is not None and raw is not obj:
        return _is_secure(raw, depth + 1)
    return False


def is_secure_control(row_or_mapping: Any) -> bool:
    """Whether a control row/ref/object is a password or other secure field.

    Recognises a true ``password``/``IsPassword``/``is_secure`` flag, a
    role or subrole containing ``password`` or ``secure`` (including
    ``AXSecureTextField``), and credential labels such as ``Password``,
    ``Пароль``, ``Passcode`` or ``Client secret``. Fails closed on mapping
    ``raw`` references by inspecting them too.
    """
    return _is_secure(row_or_mapping, 0)


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def secure_control_rects(rows: Any) -> list[tuple[float, float, float, float]]:
    """Visible ``(x, y, w, h)`` frame rects of the secure control rows."""
    out: list[tuple[float, float, float, float]] = []
    if rows is None:
        return out
    if isinstance(rows, Mapping):
        rows = [rows]
    for row in rows:
        if not is_secure_control(row):
            continue
        if _truthy(_field(row, ("offscreen", "is_offscreen", "IsOffscreen"))):
            continue
        x = _number(_field(row, ("x",)))
        y = _number(_field(row, ("y",)))
        w = _number(_field(row, ("w", "width")))
        h = _number(_field(row, ("h", "height")))
        if x is None or y is None or w is None or h is None or w <= 0.0 or h <= 0.0:
            continue
        out.append((x, y, w, h))
    return out


def redact_secure_controls(frame: Any, rows: Any, display: Any = None) -> Any:
    """Redact every secure control row out of ``frame`` (see privacy)."""
    return redact_frame_regions(frame, secure_control_rects(rows), display=display)


# ------------------------------------------------------------ target integrity
DEFAULT_PATCH_SIZE = 16
DEFAULT_CHANGE_THRESHOLD = 2.0
# A high-contrast local change (e.g. one small glyph) can have a low mean
# difference over a large region; catch it with the per-pixel peak as well.
# Minor sensor/compression noise stays below this floor.
PEAK_CHANGE_FLOOR = 8.0


def _frame_size(frame: Any) -> tuple[int, int] | None:
    if isinstance(frame, Image.Image):
        return int(frame.width), int(frame.height)
    try:
        import numpy as np
    except Exception:
        return None
    if not isinstance(frame, np.ndarray):
        return None
    if frame.ndim == 2:
        return int(frame.shape[1]), int(frame.shape[0])
    if frame.ndim == 3 and frame.shape[2] > 0:
        return int(frame.shape[1]), int(frame.shape[0])
    return None


def _gray_patch(frame: Any, rect: Any) -> Image.Image | None:
    """Clipped grayscale crop of ``frame`` at frame-space ``rect``."""
    dims = _frame_size(frame)
    if dims is None:
        return None
    box = map_rect_to_frame(rect, dims)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    if isinstance(frame, Image.Image):
        return frame.crop((x0, y0, x1, y1)).convert("L")
    try:
        import numpy as np
    except Exception:
        return None
    arr = frame[y0:y1, x0:x1]
    if arr.ndim == 2:
        gray = arr.astype(np.float32)
    elif arr.ndim == 3:
        if arr.shape[2] == 1:
            gray = arr[..., 0].astype(np.float32)
        else:
            weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)[: min(3, arr.shape[2])]
            gray = arr[..., : weights.size].astype(np.float32) @ weights
    else:
        return None
    gray = np.clip(gray, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(gray)


def _patch_size(size: Any) -> tuple[int, int]:
    if isinstance(size, (tuple, list)) and len(size) == 2:
        w, h = size
    else:
        w = h = size
    try:
        iw, ih = int(w), int(h)
    except (TypeError, ValueError):
        iw, ih = DEFAULT_PATCH_SIZE, DEFAULT_PATCH_SIZE
    if iw < 1 or ih < 1:
        iw, ih = DEFAULT_PATCH_SIZE, DEFAULT_PATCH_SIZE
    return iw, ih


# 4-bit rounding to the nearest multiple of 16: small noise (a few gray
# levels) on a downsampled patch lands in the same bucket.
_QUANT_TABLE = bytes(min(240, ((value + 8) // 16) * 16) for value in range(256))


def target_patch_fingerprint(frame: Any, rect: Any, size: Any = DEFAULT_PATCH_SIZE) -> bytes:
    """Noise-tolerant signature of a frame region.

    The clipped crop is converted to grayscale, box-downsampled to
    ``size`` (an int or ``(w, h)``) and 4-bit quantised. Identical images
    produce identical bytes and minor noise on a flat/steady area rounds to
    the same signature. Returns ``b""`` for an invalid/off-frame rect.
    """
    patch = _gray_patch(frame, rect)
    if patch is None:
        return b""
    w, h = _patch_size(size)
    small = patch.resize((w, h), Image.Resampling.BOX)
    return small.tobytes().translate(_QUANT_TABLE)


def _changed_result(
    changed: bool,
    diff: float = 0.0,
    max_diff: float = 0.0,
    changed_fraction: float = 0.0,
    threshold: float = DEFAULT_CHANGE_THRESHOLD,
    method: str = "pixels",
) -> dict[str, Any]:
    return {
        "changed": bool(changed),
        "diff": round(float(diff), 3),
        "max_diff": round(float(max_diff), 3),
        "changed_fraction": round(float(changed_fraction), 4),
        "threshold": float(threshold),
        "method": method,
    }


def target_region_changed(
    before: Any,
    after: Any,
    rect: Any,
    threshold: float = DEFAULT_CHANGE_THRESHOLD,
) -> dict[str, Any]:
    """Compare ``before``/``after`` frames on ``rect`` and report change.

    Returns ``{changed, diff, max_diff, changed_fraction, threshold, method}``
    where ``diff`` is the mean absolute grayscale difference (0..255) over
    the clipped region and ``changed_fraction`` is the share of differing
    pixels. ``changed`` is true when the mean reaches ``threshold`` or a
    local peak reaches ``max(8, 4 * threshold)``, so minor noise is ignored
    while a small high-contrast change is caught. Missing/off-frame regions
    and size mismatches fail closed (``changed=True``).
    """
    try:
        t = float(threshold)
    except (TypeError, ValueError):
        t = DEFAULT_CHANGE_THRESHOLD
    if not math.isfinite(t) or t < 0.0:
        t = DEFAULT_CHANGE_THRESHOLD
    before_dims = _frame_size(before)
    after_dims = _frame_size(after)
    if before_dims is None or after_dims is None:
        return _changed_result(True, threshold=t, method="unavailable")
    if before_dims != after_dims:
        return _changed_result(
            True, diff=255.0, max_diff=255.0, changed_fraction=1.0, threshold=t, method="size-mismatch"
        )
    a = _gray_patch(before, rect)
    b = _gray_patch(after, rect)
    if a is None or b is None:
        return _changed_result(True, threshold=t, method="unavailable")
    if a.size != b.size:
        return _changed_result(True, diff=255.0, max_diff=255.0, changed_fraction=1.0, threshold=t, method="size-mismatch")
    diff_img = ImageChops.difference(a, b)
    hist = diff_img.histogram()
    total = sum(hist) or 1
    dark = hist[0] if hist else 0
    diff_sum = sum(i * count for i, count in enumerate(hist))
    mean = diff_sum / total
    max_diff = max((i for i, count in enumerate(hist) if count), default=0)
    changed_fraction = (total - dark) / total
    peak_threshold = max(PEAK_CHANGE_FLOOR, t * 4.0)
    changed = (mean > 0.0 and mean >= t) or max_diff >= peak_threshold
    return _changed_result(
        changed,
        diff=mean,
        max_diff=float(max_diff),
        changed_fraction=changed_fraction,
        threshold=t,
    )


# ------------------------------------------------------------ pointer drift
def _point(value: Any) -> tuple[float, float] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        raw_x, raw_y = value.get("x"), value.get("y")
    elif isinstance(value, (tuple, list)):
        if len(value) < 2:
            return None
        raw_x, raw_y = value[0], value[1]
    else:
        raw_x, raw_y = getattr(value, "x", None), getattr(value, "y", None)
    x, y = _number(raw_x), _number(raw_y)
    if x is None or y is None:
        return None
    return x, y


def pointer_drifted(pointer: Any, target_center: Any, tolerance_px: float = 24) -> bool:
    """True when the pointer is farther than ``tolerance_px`` from the target.

    Accepts ``(x, y)``, mappings or objects with ``x``/``y``. Invalid or
    missing coordinates fail closed (return True).
    """
    p = _point(pointer)
    target = _point(target_center)
    if p is None or target is None:
        return True
    tol = _number(tolerance_px)
    if tol is None:
        return True
    tol = max(0.0, tol)
    return math.hypot(p[0] - target[0], p[1] - target[1]) > tol
