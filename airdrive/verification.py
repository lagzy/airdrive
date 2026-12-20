"""Outcome verification helpers for Pi desktop tools.

Pure/offline-testable: frame comparison uses Pillow when available and falls
back to SHA-256 of the encoded bytes for non-image/undecodable frames. Nothing
here logs user-typed text.
"""
from __future__ import annotations

import hashlib
import io
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

DIFF_THRESHOLD = 1.5
TILE_THRESHOLD = 6.0
TILE_GRID = (12, 10)
THUMB_SIZE = (96, 60)

PATCH_THRESHOLD = 24.0
PATCH_GRID = (16, 16)
# Cap sparse connected-component filtering so a full-page change stays cheap.
_PATCH_COMPONENT_LIMIT = 6000
_PATCH_MIN_CELL_DELTA = 2.5


def _normalize_ws(value: Any) -> str:
    return " ".join(str(value or "").split())


def _frame_bytes(frame: Any) -> bytes:
    if frame is None:
        return b""
    if isinstance(frame, (bytes, bytearray, memoryview)):
        return bytes(frame)
    jpeg = getattr(frame, "jpeg", b"")
    if isinstance(jpeg, (bytes, bytearray, memoryview)):
        return bytes(jpeg)
    return b""


def compare_frames(before_frame: Any, after_frame: Any) -> dict[str, Any]:
    """Compare two frames, returning ``{changed, diff, method}``.

    ``diff`` is the mean absolute grayscale difference (0..255) on downscaled
    thumbnails. Never raises: missing/undecodable frames fall back to a byte
    hash comparison or ``unavailable``.
    """
    try:
        before = _frame_bytes(before_frame)
        after = _frame_bytes(after_frame)
        if not before or not after:
            return {"changed": False, "diff": 0.0, "method": "unavailable"}
        if before == after and before.startswith(b"\xff\xd8"):
            return {"changed": False, "diff": 0.0, "method": "pixels"}
        try:
            from PIL import Image, ImageChops, ImageStat

            with Image.open(io.BytesIO(before)) as img:
                img.load()
                a = img.convert("RGB").resize(THUMB_SIZE, Image.Resampling.BILINEAR).convert("L")
            with Image.open(io.BytesIO(after)) as img:
                img.load()
                b = img.convert("RGB").resize(THUMB_SIZE, Image.Resampling.BILINEAR).convert("L")
            diff_img = ImageChops.difference(a, b)
            score = float(ImageStat.Stat(diff_img).mean[0])
            tiles = diff_img.resize(TILE_GRID, Image.Resampling.BOX)
            peak = float(max(tiles.tobytes() or b"\x00"))
            changed = score >= DIFF_THRESHOLD or peak >= TILE_THRESHOLD
            return {"changed": bool(changed), "diff": round(score, 3), "method": "pixels"}
        except Exception:
            # Non-image or undecodable bytes: fall back to content hash.
            same = hashlib.sha256(before).digest() == hashlib.sha256(after).digest()
            if same:
                return {"changed": False, "diff": 0.0, "method": "hash"}
            return {"changed": True, "diff": 1.0, "method": "hash"}
    except Exception:
        return {"changed": False, "diff": 0.0, "method": "unavailable"}


def _patch_result(
    *,
    changed: bool,
    changed_pixels: int = 0,
    changed_fraction: float = 0.0,
    mean_delta: float = 0.0,
    bbox: list[int] | None = None,
    max_delta: float = 0.0,
    method: str = "pixels",
    **extra: Any,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "changed": bool(changed),
        "changed_pixels": int(changed_pixels),
        "changed_fraction": round(float(changed_fraction or 0.0), 6),
        "mean_delta": round(float(mean_delta or 0.0), 3),
        "bbox": bbox,
        "max_delta": round(float(max_delta or 0.0), 3),
        "method": method,
    }
    out.update(extra)
    return out


def _decode_frame_image(frame: Any) -> Any:
    """Decode a Frame/bytes/PIL image to RGB PIL image, or None."""
    try:
        from PIL import Image

        if isinstance(frame, Image.Image):
            return frame.convert("RGB")
    except Exception:
        pass
    data = _frame_bytes(frame)
    if not data:
        return None
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:
            img.load()
            return img.convert("RGB")
    except Exception:
        return None


def _rect_box(rect: Any, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Resolve a rect to a clipped half-open pixel box (x0, y0, x1, y1).

    AirDrive's rect convention is ``(x, y, w, h)`` (ControlRef/OcrLine) and
    mappings may use either ``{x, y, w, h}`` or ``{left, top, right, bottom}``.
    A 4-sequence whose third/fourth values are clearly right/bottom bounds is
    also accepted. Out-of-bounds coordinates are clipped; an empty result is
    returned as None.
    """
    if rect is None:
        return (0, 0, width, height)
    try:
        if isinstance(rect, Mapping):
            if all(k in rect for k in ("x", "y", "w", "h")):
                x, y, w, h = (float(rect[k]) for k in ("x", "y", "w", "h"))
            elif all(k in rect for k in ("left", "top", "right", "bottom")):
                left, top, right, bottom = (
                    float(rect[k]) for k in ("left", "top", "right", "bottom")
                )
                x, y, w, h = left, top, right - left, bottom - top
            elif all(k in rect for k in ("x0", "y0", "x1", "y1")):
                x0, y0, x1, y1 = (float(rect[k]) for k in ("x0", "y0", "x1", "y1"))
                x, y, w, h = x0, y0, x1 - x0, y1 - y0
            else:
                return None
        elif isinstance(rect, Sequence) and not isinstance(rect, (str, bytes, bytearray)):
            if len(rect) < 4:
                return None
            a, b, c, d = (float(v) for v in rect[:4])
            if c <= a or d <= b:
                # Not a valid (x0, y0, x1, y1); treat as (x, y, w, h).
                x, y, w, h = a, b, c, d
            elif (a + c > width or b + d > height) and c <= width and d <= height:
                # Treat as half-open (x0, y0, x1, y1) when (x, y, w, h)
                # would run past the frame while the bounds still fit.
                x, y, w, h = a, b, c - a, d - b
            else:
                x, y, w, h = a, b, c, d
        else:
            return None
        x0 = int(round(x))
        y0 = int(round(y))
        x1 = int(round(x + w))
        y1 = int(round(y + h))
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        x0 = max(0, min(width, x0))
        y0 = max(0, min(height, y0))
        x1 = max(0, min(width, x1))
        y1 = max(0, min(height, y1))
        if x1 <= x0 or y1 <= y0:
            return None
        return (x0, y0, x1, y1)
    except Exception:
        return None


def _normalize_grid(grid: Any) -> tuple[int, int]:
    try:
        cols, rows = int(grid[0]), int(grid[1])
    except Exception:
        return PATCH_GRID
    if cols < 1 or rows < 1:
        return PATCH_GRID
    return cols, rows


def _normalize_threshold(threshold: Any) -> float:
    try:
        value = float(threshold)
    except Exception:
        return PATCH_THRESHOLD
    return value if value > 0 else PATCH_THRESHOLD


def _caret_component(width: int, height: int, area: int) -> bool:
    # A blinking text caret is a tiny, narrow vertical bar (localdive:
    # width <= 3 and 8..80 tall). Real controls/toggles/text are wider or
    # much larger, so this stays shape/texture safe.
    return area <= 1 or (width <= 3 and 8 <= height <= 80)


def _filter_components(mask: Any, limit: int = _PATCH_COMPONENT_LIMIT) -> Any:
    """Drop isolated single-pixel noise and caret-shaped components."""
    import numpy as np

    ys, xs = np.nonzero(mask)
    count = int(xs.size)
    if count == 0 or count > limit:
        if count > limit:
            return mask
        return np.zeros_like(mask, dtype=bool)
    points = set(zip(xs.tolist(), ys.tolist()))
    offsets = [(dx, dy) for dx in range(-2, 3) for dy in range(-2, 3) if dx or dy]
    kept: set[tuple[int, int]] = set()
    while points:
        start = points.pop()
        piece = [start]
        for px, py in piece:
            for dx, dy in offsets:
                near = (px + dx, py + dy)
                if near in points:
                    points.remove(near)
                    piece.append(near)
        if not piece:
            continue
        piece_x = [p[0] for p in piece]
        piece_y = [p[1] for p in piece]
        w = max(piece_x) - min(piece_x) + 1
        h = max(piece_y) - min(piece_y) + 1
        if _caret_component(w, h, len(piece)):
            continue
        kept.update(piece)
    out = np.zeros_like(mask, dtype=bool)
    if kept:
        ky = np.fromiter((p[1] for p in kept), dtype=np.int64)
        kx = np.fromiter((p[0] for p in kept), dtype=np.int64)
        out[ky, kx] = True
    return out


def _mask_ignore_array(mask: Any, box: tuple[int, int, int, int], full_size: tuple[int, int]) -> Any:
    """Return a bool ignore array for the cropped box, or None."""
    try:
        import numpy as np
        from PIL import Image

        x0, y0, x1, y1 = box
        if hasattr(mask, "convert") and hasattr(mask, "size"):
            img = mask.convert("L")
            if img.size != full_size:
                return None
            arr = np.asarray(img.crop((x0, y0, x1, y1)), dtype=np.uint8)
            return arr > 0
        if isinstance(mask, np.ndarray):
            if mask.shape[:2] != (full_size[1], full_size[0]):
                return None
            crop = mask[y0:y1, x0:x1]
            if crop.ndim == 3:
                crop = crop.max(axis=2)
            return crop > 0
        if isinstance(mask, (list, tuple)):
            out = np.zeros((y1 - y0, x1 - x0), dtype=bool)
            for item in mask:
                sub = _rect_box(item, full_size[0], full_size[1])
                if sub is None:
                    continue
                sx0, sy0, sx1, sy1 = sub
                ix0 = max(0, sx0 - x0)
                iy0 = max(0, sy0 - y0)
                ix1 = max(0, sx1 - x0)
                iy1 = max(0, sy1 - y0)
                if ix1 > ix0 and iy1 > iy0:
                    out[iy0:iy1, ix0:ix1] = True
            return out
    except Exception:
        return None
    return None


def compare_patch(
    before: Any,
    after: Any,
    rect: Any = None,
    threshold: float = PATCH_THRESHOLD,
    grid: tuple[int, int] = PATCH_GRID,
    *,
    mask: Any = None,
    ignore_rects: Any = None,
) -> dict[str, Any]:
    """Compare a full-resolution patch (or the whole frame) for real changes.

    Unlike :func:`compare_frames` (which downscales to a 96x60 thumbnail), this
    works at native resolution, so a small checkbox/toggle cannot be diluted
    away by the rest of the screen. ``rect`` follows AirDrive's ``(x, y, w, h)``
    convention (mappings and clipped bounds are accepted). Brightness deltas
    below ``threshold`` are ignored as compression/antialias noise; tiny
    caret-shaped components and optional ``mask``/``ignore_rects`` static
    regions are filtered out; ``grid`` cells with no meaningful change are
    dropped so scattered single-pixel noise is not a false positive.

    Returns ``{changed, changed_pixels, changed_fraction, mean_delta, bbox,
    max_delta, method}`` where ``bbox`` is a half-open ``[x0, y0, x1, y1]``
    frame-pixel box (or None). Never raises.
    """
    try:
        before_img = _decode_frame_image(before)
        after_img = _decode_frame_image(after)
        if before_img is None or after_img is None:
            before_bytes = _frame_bytes(before)
            after_bytes = _frame_bytes(after)
            if not before_bytes or not after_bytes:
                return _patch_result(changed=False, method="unavailable")
            same = hashlib.sha256(before_bytes).digest() == hashlib.sha256(after_bytes).digest()
            if same:
                return _patch_result(changed=False, method="hash")
            return _patch_result(
                changed=True,
                changed_pixels=1,
                changed_fraction=1.0,
                mean_delta=1.0,
                bbox=None,
                max_delta=1.0,
                method="hash",
            )

        width, height = before_img.size
        if after_img.size != (width, height):
            full_w = max(width, int(after_img.size[0]))
            full_h = max(height, int(after_img.size[1]))
            return _patch_result(
                changed=True,
                changed_pixels=full_w * full_h,
                changed_fraction=1.0,
                mean_delta=255.0,
                bbox=[0, 0, full_w, full_h],
                max_delta=255.0,
                method="shape",
                shape_mismatch=True,
            )

        box = _rect_box(rect, width, height)
        if box is None:
            return _patch_result(changed=False)

        import numpy as np

        x0, y0, x1, y1 = box
        a = np.asarray(before_img.crop(box), dtype=np.int16)
        b = np.asarray(after_img.crop(box), dtype=np.int16)
        diff = np.abs(a - b).max(axis=2)
        if diff.size == 0:
            return _patch_result(changed=False)

        th = _normalize_threshold(threshold)
        if mask is not None:
            ignored = _mask_ignore_array(mask, box, (width, height))
            if ignored is not None:
                diff = diff.copy()
                diff[ignored] = 0
        if ignore_rects:
            ignored_rects = _mask_ignore_array(list(ignore_rects), box, (width, height))
            if ignored_rects is not None:
                diff = diff.copy()
                diff[ignored_rects] = 0

        strong = diff >= th
        if not bool(strong.any()):
            return _patch_result(
                changed=False,
                mean_delta=float(diff.mean()),
                max_delta=float(diff.max()),
            )

        filtered = _filter_components(strong)
        if not bool(filtered.any()):
            return _patch_result(
                changed=False,
                mean_delta=float(diff.mean()),
                max_delta=float(diff.max()),
            )

        # Drop weak grid cells: scattered compression/texture noise should not
        # trip verification, while a compact toggle stays dense inside its cell.
        h, w = diff.shape
        cols, rows = _normalize_grid(grid)
        ec = max(1, min(cols, w))
        er = max(1, min(rows, h))
        cell_floor = min(th, max(_PATCH_MIN_CELL_DELTA, th * 0.1))
        strong_diff = np.where(filtered, diff, 0)
        y_idx = (np.arange(h, dtype=np.int64) * er // h)
        x_idx = (np.arange(w, dtype=np.int64) * ec // w)
        flat_idx = (y_idx[:, None] * ec + x_idx[None, :]).ravel()
        cell_sum = np.bincount(flat_idx, weights=strong_diff.ravel(), minlength=er * ec)
        cell_cnt = np.bincount(flat_idx, minlength=er * ec)
        cell_mean = cell_sum / np.maximum(cell_cnt, 1)
        cell_ok = (cell_mean >= cell_floor).reshape(er, ec)
        accepted = filtered & cell_ok[y_idx[:, None], x_idx[None, :]]
        if not bool(accepted.any()):
            return _patch_result(
                changed=False,
                mean_delta=float(diff.mean()),
                max_delta=float(diff.max()),
            )

        ays, axs = np.nonzero(accepted)
        changed_pixels = int(axs.size)
        bbox = [
            int(x0 + axs.min()),
            int(y0 + ays.min()),
            int(x0 + axs.max() + 1),
            int(y0 + ays.max() + 1),
        ]
        area = int(w * h)
        return _patch_result(
            changed=True,
            changed_pixels=changed_pixels,
            changed_fraction=changed_pixels / area if area else 0.0,
            mean_delta=float(diff.mean()),
            bbox=bbox,
            max_delta=float(diff.max()),
            method="pixels",
        )
    except Exception:
        return _patch_result(changed=False, method="unavailable")


def _line_text(line: Any) -> str:
    if isinstance(line, str):
        return line
    text = getattr(line, "text", None)
    if callable(text):
        try:
            text = text()
        except Exception:
            text = ""
    if text is None:
        return str(line)
    return str(text)


def _ocr_lines(value: Any) -> list[Any]:
    if value is None:
        return []
    lines = getattr(value, "lines", None)
    if lines is not None:
        value = lines
    if isinstance(value, (list, tuple, set)):
        return list(value)
    if isinstance(value, str):
        return [part for part in value.splitlines() if part.strip()]
    return [value]


def _ocr_text_of(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    lines = _ocr_lines(value)
    if lines:
        return "\n".join(_line_text(line) for line in lines)
    text = getattr(value, "text", None)
    if callable(text):
        try:
            text = text()
        except Exception:
            text = None
    return str(text) if text is not None else str(value)


def _extra_first(extra: Mapping[str, Any], *keys: str) -> str:
    for key in keys:
        if key in extra and extra.get(key) is not None:
            value = _ocr_text_of(extra.get(key))
            if value:
                return value
    return ""


def _extra_lines(extra: Mapping[str, Any], *keys: str) -> list[Any]:
    for key in keys:
        if key in extra and extra.get(key) is not None:
            return _ocr_lines(extra.get(key))
    return []


def _contains(haystack: str, needle: str) -> bool:
    if not needle:
        return False
    h = str(haystack or "").casefold()
    n = str(needle or "").casefold()
    if not n:
        return False
    if n in h:
        return True
    return bool(_normalize_ws(n)) and _normalize_ws(n) in _normalize_ws(h)


def _foreground(info: Any) -> tuple[str, str]:
    if not isinstance(info, Mapping):
        return "", ""
    app = info.get("app")
    if app is None:
        app = info.get("active_app")
    title = info.get("title")
    if title is None:
        title = info.get("window_title")
    return _normalize_ws(app).casefold(), _normalize_ws(title).casefold()


def _result(
    status: str,
    method: str,
    changed: bool,
    diff: float,
    hint: str,
) -> dict[str, Any]:
    return {
        "status": status,
        "method": method,
        "changed": bool(changed),
        "diff": round(float(diff or 0.0), 3),
        "hint": hint,
    }


def _find_target_rect(extra: Mapping[str, Any], args: Mapping[str, Any]) -> Any:
    """Find an optional target rect from extra/tool args for local patch checks."""
    for key in (
        "target_rect",
        "local_rect",
        "click_rect",
        "type_rect",
        "focus_rect",
        "patch_rect",
        "target_box",
        "rect",
    ):
        if key in extra and extra.get(key) is not None:
            return extra.get(key)
    target = extra.get("target")
    if isinstance(target, Mapping):
        if target.get("rect") is not None:
            return target.get("rect")
        if all(k in target for k in ("x", "y", "w", "h")):
            return target
    for key in ("target_rect", "local_rect", "patch_rect", "rect", "target_box", "bounds"):
        if key in args and args.get(key) is not None:
            return args.get(key)
    if all(k in args for k in ("x", "y", "w", "h")):
        return {k: args[k] for k in ("x", "y", "w", "h")}
    if all(k in args for k in ("left", "top", "right", "bottom")):
        return {k: args[k] for k in ("left", "top", "right", "bottom")}
    return None


def _unverified_hint(method: str) -> str:
    if method == "unavailable":
        return "screen comparison unavailable — call desktop_verify or desktop_observe before retrying."
    if method == "foreground":
        return "foreground window did not change — call desktop_verify or desktop_observe before retrying."
    if method == "ocr":
        return "expected text was not detected on screen — call desktop_verify or desktop_observe before retrying."
    return "no visible change detected — call desktop_verify or desktop_observe before retrying."


def verify_action(
    tool: str,
    args: Any,
    before_frame: Any,
    after_frame: Any,
    before_info: Any,
    after_info: Any,
    *,
    dry_run: bool = False,
    extra: Any = None,
) -> dict[str, Any]:
    """Verify the visible outcome of one desktop action.

    Returns ``{status, method, changed, diff, hint}`` and never raises.
    ``tool`` is a tool name such as ``desktop_click``; ``args`` is inspected
    only for the typed text in ``desktop_type`` and is never logged.
    """
    try:
        name = str(tool or "").strip().lower()
        if dry_run:
            return _result(
                "unverified",
                "dry-run",
                False,
                0.0,
                "dry-run only — no real input was sent; call desktop_verify or desktop_observe to confirm expected state.",
            )
        args_map = args if isinstance(args, Mapping) else {}
        extra_map = extra if isinstance(extra, Mapping) else {}
        cmp = compare_frames(before_frame, after_frame)
        changed = bool(cmp.get("changed"))
        diff = float(cmp.get("diff") or 0.0)
        frame_method = str(cmp.get("method") or "unavailable")

        # Local patch verification: when the caller knows the target rect, a
        # small toggle/checkbox change counts even if the 96x60 whole-frame
        # thumbnail misses it, and animation outside the rect is ignored.
        # Whole-page navigation keeps the existing foreground/whole-frame
        # decisions unchanged.
        patch: dict[str, Any] | None = None
        patch_used = False
        full_frame_changed = changed
        if name not in ("desktop_open", "desktop_open_app", "desktop_scroll"):
            target_rect = _find_target_rect(extra_map, args_map)
            if target_rect is not None:
                patch = compare_patch(
                    before_frame,
                    after_frame,
                    rect=target_rect,
                    mask=extra_map.get("static_mask") if "static_mask" in extra_map else extra_map.get("mask"),
                    ignore_rects=extra_map.get("static_regions")
                    if "static_regions" in extra_map
                    else extra_map.get("ignore_rects"),
                )
                if patch.get("method") == "pixels":
                    changed = bool(patch.get("changed"))
                    patch_used = True

        def _finish(status: str, method: str, hint: str) -> dict[str, Any]:
            out = _result(status, method, changed, diff, hint)
            if patch_used and patch is not None:
                out["changed_box"] = patch.get("bbox")
                out["changed_pixels"] = patch.get("changed_pixels", 0)
                out["changed_fraction"] = patch.get("changed_fraction", 0.0)
                out["mean_delta"] = patch.get("mean_delta", 0.0)
                out["max_delta"] = patch.get("max_delta", 0.0)
                out["local"] = patch
                out["patch"] = patch
                out["full_frame_changed"] = bool(full_frame_changed)
            return out

        b_app, b_title = _foreground(before_info)
        a_app, a_title = _foreground(after_info)
        fg_changed = bool((a_app and a_app != b_app) or (a_title and a_title != b_title))

        pre_ocr = _extra_first(extra_map, "pre_ocr_text", "pre_ocr", "before_ocr_text", "before_ocr")
        post_ocr = _extra_first(extra_map, "post_ocr_text", "post_ocr", "after_ocr_text", "after_ocr", "ocr_text")
        if not pre_ocr:
            pre_lines = _extra_lines(extra_map, "pre_ocr_lines", "pre_lines")
            if pre_lines:
                pre_ocr = "\n".join(_line_text(line) for line in pre_lines)
        if not post_ocr:
            post_lines = _extra_lines(extra_map, "post_ocr_lines", "post_lines")
            if post_lines:
                post_ocr = "\n".join(_line_text(line) for line in post_lines)

        if name in ("desktop_open", "desktop_open_app"):
            if fg_changed:
                hint = "Foreground window changed."
                if a_app and a_app != b_app:
                    hint = "Foreground app changed."
                elif a_title and a_title != b_title:
                    hint = "Foreground window title changed."
                return _finish("verified", "foreground", hint)
            if changed:
                return _finish("verified", "pixels", "Visible change detected.")
        elif name == "desktop_type":
            typed = args_map.get("text")
            typed_text = str(typed) if isinstance(typed, str) else ""
            # The word must have appeared *after* typing; text already on screen
            # before the action (a heading, window title, "yes") never proves the
            # keystrokes landed.
            if _contains(post_ocr, typed_text) and not _contains(pre_ocr, typed_text):
                return _finish("verified", "ocr", "Typed text appeared in OCR.")
            if changed:
                return _finish("verified", "pixels", "Visible change detected.")
        elif name == "desktop_hover":
            tooltip = _extra_first(extra_map, "tooltip", "new_tooltip", "new_tooltip_text", "tooltip_text")
            if not tooltip:
                pre_set = {_normalize_ws(_line_text(line)).casefold() for line in _extra_lines(extra_map, "pre_ocr_lines", "pre_lines")}
                for line in _extra_lines(extra_map, "post_ocr_lines", "post_lines"):
                    text = _normalize_ws(_line_text(line)).casefold()
                    if text and text not in pre_set:
                        tooltip = text
                        break
            if not tooltip and post_ocr and _normalize_ws(post_ocr).casefold() != _normalize_ws(pre_ocr).casefold():
                tooltip = _normalize_ws(post_ocr)
            if tooltip:
                return _finish("verified", "ocr", "Tooltip or new text appeared.")
            if changed:
                return _finish("verified", "pixels", "Visible change detected.")
        else:
            # click / drag / scroll / keys / any other mutating action.
            if changed:
                return _finish("verified", "pixels", "Visible change detected.")

        if frame_method == "pixels":
            method = "pixels"
        elif name == "desktop_open" and (b_app or a_app or b_title or a_title):
            method = "foreground"
        elif post_ocr:
            method = "ocr"
        else:
            method = "unavailable"
        return _finish("unverified", method, _unverified_hint(method))
    except Exception:
        return _result(
            "unverified",
            "unavailable",
            False,
            0.0,
            "screen comparison unavailable — call desktop_verify or desktop_observe before retrying.",
        )


def normalize_visible_text(
    value: Any,
    *,
    casefold: bool = True,
    collapse_whitespace: bool = True,
) -> str:
    """Normalize visible text for readback comparison (pure, no logging).

    NFKC-folds compatibility forms, strips zero-width/bidi/control/private-use
    characters (invisible screen-spoofing characters), collapses whitespace,
    and optionally case-folds. Never raises.
    """
    try:
        if value is None:
            return ""
        text = unicodedata.normalize("NFKC", str(value))
        out: list[str] = []
        for ch in text:
            cat = unicodedata.category(ch)
            if cat in ("Cf", "Cc", "Cs", "Co", "Cn"):
                if ch in "\t\r\n\v\f":
                    out.append(" ")
                continue
            if ch.isspace():
                out.append(" ")
            else:
                out.append(ch)
        text = "".join(out)
        if collapse_whitespace:
            text = " ".join(text.split())
        else:
            text = text.strip()
        if casefold:
            text = text.casefold()
        return text
    except Exception:
        return ""


class _ReadbackResult(dict):
    """Dict result that is truthy iff the readback matched."""

    def __bool__(self) -> bool:
        return bool(self.get("verified"))


def verify_value_readback(
    expected: Any,
    actual: Any,
    *,
    case_sensitive: bool = False,
    substring: bool = False,
) -> dict[str, Any]:
    """Compare an expected value with an observed readback (pure, never raises).

    Whitespace/case/zero-width differences are normalized away by default.
    Returns a dict ``{verified, status, match, hint}`` that is truthy iff the
    readback matched; values themselves are not echoed (safe for secrets).
    """
    try:
        want = normalize_visible_text(expected, casefold=not case_sensitive)
        got = normalize_visible_text(actual, casefold=not case_sensitive)
        if substring:
            ok = bool(want) and want in got
        else:
            ok = want == got
        return _ReadbackResult(
            verified=bool(ok),
            status="verified" if ok else "failed",
            match=bool(ok),
            hint="value readback matched." if ok else "value readback did not match.",
        )
    except Exception:
        return _ReadbackResult(
            verified=False,
            status="failed",
            match=False,
            hint="value readback did not match.",
        )


def _expectation_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def verify_expectations(
    expect_text: Any = None,
    expect_absent_text: Any = None,
    expect_app: Any = None,
    expect_title: Any = None,
    *,
    ocr_text: Any = None,
    ocr_lines: Any = None,
    active_app: Any = None,
    window_title: Any = None,
    ocr_count: int | None = None,
    ocr: Any = None,
    app: Any = None,
    title: Any = None,
) -> dict[str, Any]:
    """Check explicit expectations against OCR text and foreground info.

    Never raises. Returns ``{verified, status, matches, missing, active_app,
    window_title, ocr_count, hint}`` where ``status`` is ``verified`` or
    ``failed``.
    """
    try:
        if isinstance(expect_text, Mapping):
            spec = expect_text
            expect_text = spec.get("expect_text")
            if expect_absent_text is None:
                expect_absent_text = spec.get("expect_absent_text")
            if expect_app is None:
                expect_app = spec.get("expect_app")
            if expect_title is None:
                expect_title = spec.get("expect_title")
            if ocr_text is None:
                ocr_text = spec.get("ocr_text")
            if active_app is None:
                active_app = spec.get("active_app")
            if window_title is None:
                window_title = spec.get("window_title")
        if ocr_text is None and ocr is not None:
            ocr_text = ocr
        if active_app is None and app is not None:
            active_app = app
        if window_title is None and title is not None:
            window_title = title
        lines = _ocr_lines(ocr_lines)
        if lines:
            lines_text = "\n".join(_line_text(line) for line in lines)
        else:
            lines_text = ""
        text_parts = [part for part in (_ocr_text_of(ocr_text), lines_text) if part]
        combined_text = "\n".join(text_parts)
        if ocr_count is None:
            if lines:
                count = len(lines)
            else:
                count = len([line for line in combined_text.splitlines() if line.strip()])
        else:
            try:
                count = int(ocr_count)
            except (TypeError, ValueError):
                count = len(lines)

        checks: list[tuple[str, bool]] = []
        text_val = _expectation_value(expect_text).strip()
        if text_val:
            checks.append(("expect_text", _contains(combined_text, expect_text)))
        absent_val = _expectation_value(expect_absent_text).strip()
        if absent_val:
            # Absence is only provable when OCR actually read something; an
            # empty/unreadable screen must not report "Error is absent" as a pass.
            checks.append((
                "expect_absent_text",
                bool(combined_text.strip()) and not _contains(combined_text, expect_absent_text),
            ))
        app_val = _expectation_value(expect_app).strip()
        if app_val:
            checks.append(("expect_app", _contains(_expectation_value(active_app), expect_app)))
        title_val = _expectation_value(expect_title).strip()
        if title_val:
            checks.append(("expect_title", _contains(_expectation_value(window_title), expect_title)))

        matches = [name for name, ok in checks if ok]
        missing = [name for name, ok in checks if not ok]
        verified = bool(checks) and not missing
        if not checks:
            hint = "no expectations provided."
        elif verified:
            hint = "all expectations matched."
        else:
            hint = "missing: " + ", ".join(missing) + "."
        return {
            "verified": verified,
            "status": "verified" if verified else "failed",
            "matches": matches,
            "missing": missing,
            "active_app": active_app,
            "window_title": window_title,
            "ocr_count": count,
            "ocr_lines": count,
            "hint": hint,
        }
    except Exception:
        return {
            "verified": False,
            "status": "failed",
            "matches": [],
            "missing": [],
            "active_app": active_app,
            "window_title": window_title,
            "ocr_count": 0,
            "ocr_lines": 0,
            "hint": "verification failed.",
        }
