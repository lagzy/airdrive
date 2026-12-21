"""Generic, app-agnostic vision helpers for controller scripts.

Pure numpy (no filesystem, OS, network, cv2 or scipy access). Frames are
expected to be RGB arrays shaped ``(height, width, 3)``, normally uint8.

Coordinate conventions
----------------------
* Regions and bounding boxes use half-open coordinates ``(x0, y0, x1, y1)``:
  pixel ``(x, y)`` is inside when ``x0 <= x < x1`` and ``y0 <= y < y1``.
  ``width = x1 - x0`` and ``height = y1 - y0``.
* A region passed to a mask helper crops the returned mask to the region.
  ``find_color`` and ``match_template`` always report full-frame coordinates,
  even when ``region`` is set.
* A blob/template ``center`` is the pixel-centroid (x, y).  For a solid
  rectangle spanning ``[x0, x1)`` that is ``((x0 + x1 - 1) / 2, ...)``.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math
import numbers
import threading

import numpy as np

__all__ = [
    "rgb_mask",
    "range_mask",
    "hsv_mask",
    "connected_components",
    "find_color",
    "find_all_color",
    "top_colors",
    "describe_scene",
    "frame_diff",
    "motion_components",
    "estimate_motion",
    "sample_grid",
    "cell_colors",
    "color_fraction_grid",
    "mask_fraction_grid",
    "mask_grid",
    "detect_grid",
    "bfs_path",
    "bfs_distances",
    "nearest",
    "maze_step",
    "match_template",
]


# ---------------------------------------------------------------------------
# Internal geometry helpers
# ---------------------------------------------------------------------------
def _clip_region(shape, region):
    """Clip ``(x0, y0, x1, y1)`` to an image shape; returns ints, may be empty."""
    height = int(shape[0]) if len(shape) >= 1 else 0
    width = int(shape[1]) if len(shape) >= 2 else 0
    if region is None:
        return 0, 0, width, height
    x0, y0, x1, y1 = (int(v) for v in region)
    x0 = max(0, min(width, x0))
    x1 = max(0, min(width, x1))
    y0 = max(0, min(height, y0))
    y1 = max(0, min(height, y1))
    if x1 < x0:
        x1 = x0
    if y1 < y0:
        y1 = y0
    return x0, y0, x1, y1


def _cell_edges(length, cells):
    """Split ``[0, length]`` into ``cells`` contiguous integer spans."""
    cells = int(cells)
    if cells <= 0:
        raise ValueError("grid rows/cols must be positive")
    return (np.arange(cells + 1, dtype=np.int64) * int(length)) // cells


MAX_GRID_CELLS = 512
MAX_GRID_TOTAL = 262_144
MAX_BFS_CELLS = 1_000_000
# New distance/nearest planners stay bounded so a controller cannot overflow
# the JSONL result or spend seconds building huge distance tables.
MAX_BFS_GRID_CELLS = 128 * 128
MAX_BFS_GRID_SIDE = 512
MAX_MAZE_SIDE = 128
MAZE_ESCAPE_DEPTH = 5
MAZE_THREAT_DISTANCE = 8.0
_MAZE_MAX_ETA = 9999.0


def _validate_grid(cols, rows):
    cols = int(cols)
    rows = int(rows)
    if cols <= 0 or rows <= 0:
        raise ValueError("grid rows/cols must be positive")
    if cols > MAX_GRID_CELLS or rows > MAX_GRID_CELLS or cols * rows > MAX_GRID_TOTAL:
        raise ValueError(
            f"grid is too large ({rows}x{cols}); max {MAX_GRID_CELLS} per axis and {MAX_GRID_TOTAL} cells"
        )
    return cols, rows


def _rgb_mask_roi(roi, rgb, tol):
    """Color tolerance mask on an already-cropped RGB array."""
    if roi.ndim != 3 or roi.shape[2] < 3:
        raise ValueError("frame must be an HxWx3 RGB array")
    tol = max(0, int(tol))
    r, g, b = (int(v) for v in rgb)
    is_u8 = roi.dtype == np.uint8
    if is_u8:
        rlo, rhi = max(0, r - tol), min(255, r + tol)
        glo, ghi = max(0, g - tol), min(255, g + tol)
        blo, bhi = max(0, b - tol), min(255, b + tol)
    else:
        rlo, rhi = r - tol, r + tol
        glo, ghi = g - tol, g + tol
        blo, bhi = b - tol, b + tol
    mask = (roi[..., 0] >= rlo) & (roi[..., 0] <= rhi)
    mask &= roi[..., 1] >= glo
    mask &= roi[..., 1] <= ghi
    mask &= roi[..., 2] >= blo
    mask &= roi[..., 2] <= bhi
    return mask


def _integral_bool(mask):
    """Integral image of a 2-D boolean mask (int32, one extra row/column)."""
    height, width = mask.shape
    out = np.zeros((height + 1, width + 1), dtype=np.int32)
    if height == 0 or width == 0:
        return out
    # The zero border row/column lets both cumsums run in place in one buffer
    # instead of allocating and copying two full intermediate images.
    out[1:, 1:] = mask
    np.cumsum(out, axis=0, out=out)
    np.cumsum(out, axis=1, out=out)
    return out


def _mask_fraction_grid_roi(mask, cols, rows):
    """Fraction of True pixels per cell for an already-cropped boolean ROI."""
    cols, rows = _validate_grid(cols, rows)
    height, width = mask.shape
    xs = _cell_edges(width, cols)
    ys = _cell_edges(height, rows)
    out = np.zeros((rows, cols), dtype=np.float32)
    if height == 0 or width == 0:
        return out
    ii = _integral_bool(mask)
    corner = ii[np.ix_(ys, xs)]
    sums = (
        corner[1:, 1:]
        - corner[:-1, 1:]
        - corner[1:, :-1]
        + corner[:-1, :-1]
    )
    areas = np.diff(ys)[:, None] * np.diff(xs)[None, :]
    np.divide(sums, areas, out=out, where=areas > 0, casting="unsafe")
    return out


# ---------------------------------------------------------------------------
# Color masks
# ---------------------------------------------------------------------------
def rgb_mask(frame, rgb, tol=40, region=None):
    """Boolean mask of pixels within inclusive per-channel ``tol`` of ``rgb``.

    When ``region=(x0, y0, x1, y1)`` is given the mask is cropped to the
    clipped region; use the region origin to map coordinates back to the frame.
    """
    frame = np.asarray(frame)
    if frame.ndim < 2:
        raise ValueError("frame must be an HxWx3 RGB array")
    x0, y0, x1, y1 = _clip_region(frame.shape, region)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return np.zeros((y1 - y0, x1 - x0), dtype=bool)
    return _rgb_mask_roi(roi, rgb, tol)


def range_mask(frame, low, high, region=None):
    """Boolean mask of pixels with ``low <= pixel <= high`` per channel."""
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError("frame must be an HxWx3 RGB array")
    x0, y0, x1, y1 = _clip_region(frame.shape, region)
    roi = frame[y0:y1, x0:x1]
    if roi.size == 0:
        return np.zeros((y1 - y0, x1 - x0), dtype=bool)
    if roi.dtype == np.uint8:
        lows = [max(0, min(255, int(v))) for v in low]
        highs = [max(0, min(255, int(v))) for v in high]
    else:
        lows = [int(v) for v in low]
        highs = [int(v) for v in high]
    mask = (roi[..., 0] >= lows[0]) & (roi[..., 0] <= highs[0])
    mask &= roi[..., 1] >= lows[1]
    mask &= roi[..., 1] <= highs[1]
    mask &= roi[..., 2] >= lows[2]
    mask &= roi[..., 2] <= highs[2]
    return mask


def _parse_hsv_triplet(value, name):
    if isinstance(value, (str, bytes, bytearray, dict)):
        raise ValueError(f"{name} must be a 3-number (h, s, v) sequence")
    try:
        if len(value) != 3:
            raise ValueError(f"{name} must have exactly 3 values (h, s, v)")
        vals = [float(v) for v in value]
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a 3-number (h, s, v) sequence") from None
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{name} values must be finite numbers")
    return vals


def _hue_mask_compact(rv, gv, bv, lo_h, hi_h):
    """Evaluate an inclusive (wrap-aware) hue range on compact RGB pixels.

    Float fallback for non-uint8 frames and rare fractional comparisons.
    """
    if np.issubdtype(np.asarray(rv).dtype, np.integer):
        rv = np.asarray(rv).astype(np.int16)
        gv = np.asarray(gv).astype(np.int16)
        bv = np.asarray(bv).astype(np.int16)
    else:
        rv = np.asarray(rv).astype(np.float32)
        gv = np.asarray(gv).astype(np.float32)
        bv = np.asarray(bv).astype(np.float32)
    mx = np.maximum(np.maximum(rv, gv), bv)
    mn = np.minimum(np.minimum(rv, gv), bv)
    is_r = mx == rv
    is_g = (~is_r) & (mx == gv)
    is_b = ~(is_r | is_g)
    x = gv - bv
    np.copyto(x, bv - rv, where=is_g)
    np.copyto(x, rv - gv, where=is_b)
    d = (mx - mn).astype(np.float32)
    d += d == 0.0
    h = x.astype(np.float32)
    np.divide(h, d, out=h)
    h *= 60.0
    h += is_g * 120.0
    h += is_b * 240.0
    h[h < 0.0] += 360.0
    if lo_h <= hi_h:
        return (h >= lo_h) & (h <= hi_h)
    return (h >= lo_h) | (h <= hi_h)


MAX_HSV_SCRATCH_PIXELS = 4_000_000


def _hue_ratio_intervals(lo_h, hi_h, base):
    """Allowed ``60*(mid-low)/delta`` intervals for one max-channel branch.

    Hue for a max-channel branch is ``(base + 60*x/delta) mod 360`` where
    ``x/delta`` is in ``[-1, 1]`` and the branch covers a 120-degree arc.
    Returns a sorted, merged list of inclusive intervals in ``[-60, 60]``
    (degrees) for which that branch's hue lies in ``[lo_h, hi_h]``. Handles
    wrap-around ranges; usually one interval per branch, at most two.
    """
    if lo_h <= hi_h:
        segments = ((lo_h, hi_h),)
    else:
        segments = ((lo_h, 360.0), (0.0, hi_h))
    found = []
    for a, b in segments:
        for shift in (-360.0, 0.0, 360.0):
            lo = max(-60.0, a - base - shift)
            hi = min(60.0, b - base - shift)
            if lo <= hi + 1e-12:
                # Snap near-integer bounds so the common integer-range path
                # can keep all arithmetic in int16.
                lo_r = round(lo)
                hi_r = round(hi)
                if abs(lo - lo_r) < 1e-9:
                    lo = float(lo_r)
                if abs(hi - hi_r) < 1e-9:
                    hi = float(hi_r)
                found.append((lo, hi))
    found.sort()
    merged = []
    for lo, hi in found:
        if merged and lo <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


class _HsvScratch:
    """Reusable thread-local work buffers for the uint8 HSV mask path.

    A 1280x720 mask takes a handful of passes over ~0.9M pixels; reusing
    scratch arrays avoids most per-call allocation/page-fault overhead.
    """

    __slots__ = (
        "height",
        "width",
        "mx",
        "mn",
        "d8",
        "x16",
        "t16",
        "num",
        "u1",
        "u2",
        "t1",
        "cond",
        "iv",
        "ok",
        "br",
        "bg",
        "bb",
        "f",
        "tmpf",
    )

    def __init__(self, height, width):
        self.height = int(height)
        self.width = int(width)
        shape = (self.height, self.width)
        self.mx = np.empty(shape, dtype=np.uint8)
        self.mn = np.empty(shape, dtype=np.uint8)
        self.d8 = np.empty(shape, dtype=np.uint8)
        self.x16 = np.empty(shape, dtype=np.int16)
        self.t16 = np.empty(shape, dtype=np.int16)
        self.num = np.empty(shape, dtype=np.int16)
        self.u1 = np.empty(shape, dtype=np.uint16)
        self.u2 = np.empty(shape, dtype=np.uint16)
        self.t1 = np.empty(shape, dtype=bool)
        self.cond = np.empty(shape, dtype=bool)
        self.iv = np.empty(shape, dtype=bool)
        self.ok = np.empty(shape, dtype=bool)
        self.br = np.empty(shape, dtype=bool)
        self.bg = np.empty(shape, dtype=bool)
        self.bb = np.empty(shape, dtype=bool)
        self.f = None
        self.tmpf = None

    def float_buffers(self):
        if self.f is None:
            shape = (self.height, self.width)
            self.f = np.empty(shape, dtype=np.float32)
            self.tmpf = np.empty(shape, dtype=np.float32)
        return self.f, self.tmpf


_HSV_TLS = threading.local()
_HSV_POOL = None
_HSV_POOL_LOCK = threading.Lock()
_HSV_WORKERS = 4


def _hsv_scratch(height, width):
    size = int(height) * int(width)
    cache = getattr(_HSV_TLS, "scratches", None)
    if cache is None:
        cache = {}
        _HSV_TLS.scratches = cache
    key = (int(height), int(width))
    scratch = cache.get(key)
    if scratch is not None:
        return scratch
    scratch = _HsvScratch(height, width)
    if size <= MAX_HSV_SCRATCH_PIXELS:
        # Keep at most two shapes per thread (bounds worker memory when a
        # non-divisible frame height produces two band sizes).
        cache[key] = scratch
        while len(cache) > 2:
            cache.pop(next(iter(cache)))
    return scratch


def _hsv_pool():
    global _HSV_POOL
    pool = _HSV_POOL
    if pool is not None:
        return pool
    with _HSV_POOL_LOCK:
        if _HSV_POOL is None:
            _HSV_POOL = ThreadPoolExecutor(
                max_workers=_HSV_WORKERS, thread_name_prefix="airdrive-hsv"
            )
        return _HSV_POOL


def _hsv_mask_float(roi, lo_h, hi_h, lo_s, hi_s, lo_v, hi_v):
    """Float fallback for non-uint8 frames / fractional saturation bounds."""
    r = roi[..., 0].astype(np.float32, copy=False)
    g = roi[..., 1].astype(np.float32, copy=False)
    b = roi[..., 2].astype(np.float32, copy=False)
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    delta = maxc - minc
    mask = (maxc >= lo_v) & (maxc <= hi_v)
    if lo_s > 0.0 or hi_s < 255.0:
        sat = delta * 255.0
        np.divide(sat, maxc, out=sat, where=maxc > 0)
        sat[maxc <= 0] = 0.0
        mask &= (sat >= lo_s) & (sat <= hi_s)
    if not mask.any():
        return mask
    if lo_h > 0.0 or hi_h < 360.0:
        idx = np.flatnonzero(mask)
        if idx.size:
            ok = _hue_mask_compact(
                r.reshape(-1)[idx], g.reshape(-1)[idx], b.reshape(-1)[idx], lo_h, hi_h
            )
            mask.reshape(-1)[idx] = ok
    return mask


def _hsv_mask_uint8(roi, lo_h, hi_h, lo_s, hi_s, lo_v, hi_v, out=None):
    """Fast integer/table path for uint8 RGB frames.

    Hue membership is tested per max-channel branch (r>g>b tie order) using
    ratio intervals in ``[-60, 60]`` degrees, so the common integer hue range
    only needs int16 cross-multiplication (no float RGB->HSV pass per pixel).
    """
    height, width = int(roi.shape[0]), int(roi.shape[1])
    scratch = _hsv_scratch(height, width)
    mask = out if out is not None else np.empty((height, width), dtype=np.bool_)
    r = roi[..., 0]
    g = roi[..., 1]
    b = roi[..., 2]
    mx = scratch.mx
    mn = scratch.mn
    d8 = scratch.d8
    np.maximum(r, g, out=mx)
    np.maximum(mx, b, out=mx)
    np.minimum(r, g, out=mn)
    np.minimum(mn, b, out=mn)
    np.subtract(mx, mn, out=d8)
    # Hue ratio denominator: for gray/black pixels (delta == 0) x == 0 too,
    # so using delta_eff = 1 makes the ratio 0 (hue 0) and interval tests
    # correctly include achromatic pixels only when 0 is inside the range.
    np.maximum(d8, 1, out=mn)
    d_eff = mn
    # Value
    if lo_v > 0.0:
        np.greater_equal(mx, lo_v, out=mask)
    else:
        mask[:] = True
    if hi_v < 255.0:
        np.less_equal(mx, hi_v, out=scratch.t1)
        np.logical_and(mask, scratch.t1, out=mask)
    # Saturation
    if lo_s > 0.0 or hi_s < 255.0:
        if float(lo_s).is_integer() and float(hi_s).is_integer():
            # Exact: sat = d*255/max, so compare d*255 against bound*max.
            np.multiply(d8, 255, dtype=np.uint16, out=scratch.u1)
            if lo_s > 0.0:
                np.multiply(mx, int(lo_s), dtype=np.uint16, out=scratch.u2)
                np.greater_equal(scratch.u1, scratch.u2, out=scratch.t1)
                # max == 0 is black with saturation 0; lo_s > 0 excludes it.
                np.not_equal(mx, 0, out=scratch.cond)
                np.logical_and(scratch.t1, scratch.cond, out=scratch.t1)
                np.logical_and(mask, scratch.t1, out=mask)
            if hi_s < 255.0:
                np.multiply(mx, int(hi_s), dtype=np.uint16, out=scratch.u2)
                np.less_equal(scratch.u1, scratch.u2, out=scratch.t1)
                np.logical_and(mask, scratch.t1, out=mask)
        else:
            sat = d8.astype(np.float64)
            sat *= 255.0
            np.divide(sat, mx, out=sat, where=mx > 0)
            sat[mx == 0] = 0.0
            np.greater_equal(sat, lo_s, out=scratch.t1)
            np.logical_and(mask, scratch.t1, out=mask)
            np.less_equal(sat, hi_s, out=scratch.t1)
            np.logical_and(mask, scratch.t1, out=mask)
    if not mask.any():
        return mask
    if lo_h <= 0.0 and hi_h >= 360.0:
        return mask
    specs = []
    for base, key, a_ch, b_ch in (
        (0.0, "br", g, b),
        (120.0, "bg", b, r),
        (240.0, "bb", r, g),
    ):
        intervals = _hue_ratio_intervals(lo_h, hi_h, base)
        if intervals:
            specs.append((key, a_ch, b_ch, intervals))
    if not specs:
        mask[:] = False
        return mask

    keys = {entry[0] for entry in specs}
    branch_masks = {}
    np.equal(mx, r, out=scratch.br)
    if "br" in keys:
        branch_masks["br"] = scratch.br
    if keys & {"bg", "bb"}:
        np.equal(mx, g, out=scratch.bg)
        np.logical_not(scratch.br, out=scratch.t1)
        np.logical_and(scratch.bg, scratch.t1, out=scratch.bg)
        if "bg" in keys:
            branch_masks["bg"] = scratch.bg
    if "bb" in keys:
        np.logical_or(scratch.br, scratch.bg, out=scratch.bb)
        np.logical_not(scratch.bb, out=scratch.bb)
        branch_masks["bb"] = scratch.bb

    # A branch whose whole 120-degree arc is inside the range matches every
    # pixel with that max channel, so it needs no ratio/diff computation.
    ratio_specs = []
    for key, a_ch, b_ch, intervals in specs:
        full_arc = any(lo <= -60.0 and hi >= 60.0 for lo, hi in intervals)
        ratio_specs.append((key, a_ch, b_ch, intervals, full_arc))

    needed = [(key, a_ch, b_ch, ivs) for key, a_ch, b_ch, ivs, full in ratio_specs if not full]
    use_int_path = True
    if needed:
        first = True
        for key, a_ch, b_ch, _ivs in needed:
            if first:
                np.subtract(a_ch, b_ch, dtype=np.int16, out=scratch.x16)
                first = False
            else:
                np.subtract(a_ch, b_ch, dtype=np.int16, out=scratch.t16)
                np.copyto(scratch.x16, scratch.t16, where=branch_masks[key])
        use_int_path = all(
            float(lo).is_integer() and float(hi).is_integer()
            for _key, _a, _b, ivs in needed
            for lo, hi in ivs
        )
        if use_int_path:
            np.multiply(scratch.x16, 60, out=scratch.num)
        else:
            fbuf, _tmpf = scratch.float_buffers()
            np.multiply(scratch.x16, 60.0, out=fbuf)

    ok_set = False
    for key, _a_ch, _b_ch, intervals, full_arc in ratio_specs:
        bm = branch_masks[key]
        if full_arc:
            if not ok_set:
                np.copyto(scratch.ok, bm)
                ok_set = True
            else:
                np.logical_or(scratch.ok, bm, out=scratch.ok)
            continue
        if use_int_path:
            for index, (lo_t, hi_t) in enumerate(intervals):
                np.multiply(d_eff, int(lo_t), dtype=np.int16, out=scratch.t16)
                if index == 0:
                    np.greater_equal(scratch.num, scratch.t16, out=scratch.cond)
                else:
                    np.greater_equal(scratch.num, scratch.t16, out=scratch.iv)
                np.multiply(d_eff, int(hi_t), dtype=np.int16, out=scratch.t16)
                if index == 0:
                    np.less_equal(scratch.num, scratch.t16, out=scratch.t1)
                    np.logical_and(scratch.cond, scratch.t1, out=scratch.cond)
                else:
                    np.less_equal(scratch.num, scratch.t16, out=scratch.t1)
                    np.logical_and(scratch.iv, scratch.t1, out=scratch.iv)
                    np.logical_or(scratch.cond, scratch.iv, out=scratch.cond)
        else:
            fbuf, tmpf = scratch.float_buffers()
            for index, (lo_t, hi_t) in enumerate(intervals):
                np.multiply(d_eff, float(lo_t), dtype=np.float32, out=tmpf)
                if index == 0:
                    np.greater_equal(fbuf, tmpf, out=scratch.cond)
                else:
                    np.greater_equal(fbuf, tmpf, out=scratch.iv)
                np.multiply(d_eff, float(hi_t), dtype=np.float32, out=tmpf)
                if index == 0:
                    np.less_equal(fbuf, tmpf, out=scratch.t1)
                    np.logical_and(scratch.cond, scratch.t1, out=scratch.cond)
                else:
                    np.less_equal(fbuf, tmpf, out=scratch.t1)
                    np.logical_and(scratch.iv, scratch.t1, out=scratch.iv)
                    np.logical_or(scratch.cond, scratch.iv, out=scratch.cond)
        np.logical_and(scratch.cond, bm, out=scratch.cond)
        if not ok_set:
            np.copyto(scratch.ok, scratch.cond)
            ok_set = True
        else:
            np.logical_or(scratch.ok, scratch.cond, out=scratch.ok)
    np.logical_and(mask, scratch.ok, out=mask)
    return mask


def hsv_mask(frame, low_hsv, high_hsv, region=None):
    """Boolean mask of pixels whose HSV is inside ``[low_hsv, high_hsv]``.

    ``frame`` is an HxWx3 uint8 RGB array. Color ranges (inclusive):
    ``h`` in degrees [0, 360) (0/360=red, 60=yellow, 120=green, 180=cyan,
    240=blue, 300=magenta), ``s`` in [0, 255] and ``v`` in [0, 255].
    When ``low_h > high_h`` the hue range wraps across red (for example
    low=(350, 120, 80), high=(15, 255, 255)).  Saturation/value ranges do not
    wrap; if ``low_s > high_s`` or ``low_v > high_v`` the mask is all False.
    Region ``(x0, y0, x1, y1)`` crops the returned mask to that half-open box.

    The uint8 path uses vectorized integer comparisons with reusable scratch
    buffers (typically ~10-20ms for 1280x720); results are pure/read-only w.r.t.
    the input frame.
    """
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("frame must be an HxWx3 RGB array")
    lo = _parse_hsv_triplet(low_hsv, "low_hsv")
    hi = _parse_hsv_triplet(high_hsv, "high_hsv")
    lo_h = min(360.0, max(0.0, lo[0]))
    hi_h = min(360.0, max(0.0, hi[0]))
    lo_s = min(255.0, max(0.0, lo[1]))
    hi_s = min(255.0, max(0.0, hi[1]))
    lo_v = min(255.0, max(0.0, lo[2]))
    hi_v = min(255.0, max(0.0, hi[2]))
    x0, y0, x1, y1 = _clip_region(arr.shape, region)
    height, width = int(y1 - y0), int(x1 - x0)
    if height <= 0 or width <= 0:
        return np.zeros((max(0, height), max(0, width)), dtype=bool)
    if lo_s > hi_s or lo_v > hi_v:
        return np.zeros((height, width), dtype=bool)
    roi = arr[y0:y1, x0:x1, :3]
    if roi.dtype == np.uint8:
        if height * width >= 200_000 and height >= _HSV_WORKERS * 48:
            bands = min(_HSV_WORKERS, height // 48)
            out = np.empty((height, width), dtype=np.bool_)
            base = height // bands
            bounds = []
            start = 0
            for index in range(bands):
                end = height if index == bands - 1 else start + base
                bounds.append((start, end))
                start = end

            def _band(pair):
                band_y0, band_y1 = pair
                _hsv_mask_uint8(
                    roi[band_y0:band_y1],
                    lo_h,
                    hi_h,
                    lo_s,
                    hi_s,
                    lo_v,
                    hi_v,
                    out=out[band_y0:band_y1],
                )

            pool = _hsv_pool()
            futures = [pool.submit(_band, pair) for pair in bounds]
            for future in futures:
                future.result()
            return out
        return _hsv_mask_uint8(roi, lo_h, hi_h, lo_s, hi_s, lo_v, hi_v)
    return _hsv_mask_float(roi, lo_h, hi_h, lo_s, hi_s, lo_v, hi_v)


# ---------------------------------------------------------------------------
# Connected components / blobs
# ---------------------------------------------------------------------------
def connected_components(mask, min_area=4, max_components=64):
    """Find 4-connected components using vectorized run-length union-find.

    Supports bool or 0/1 (any nonzero) 2-D arrays.  Returned dicts have keys
    ``area``, ``center``, ``bbox``, ``width`` and ``height``, sorted by area
    descending.  ``bbox`` is half-open ``(x0, y0, x1, y1)``.
    """
    m = np.asarray(mask)
    if m.ndim != 2:
        raise ValueError("mask must be a 2-D array")
    if max_components is not None and int(max_components) <= 0:
        return []
    if m.dtype != np.bool_:
        m = m != 0
    height, width = m.shape
    if height == 0 or width == 0:
        return []

    # Extract horizontal runs for all rows in one vectorized pass.
    padded = np.zeros((height, width + 2), dtype=np.int8)
    padded[:, 1:-1] = m
    diff = np.diff(padded, axis=1)
    start_y, start_x = np.nonzero(diff == 1)
    _, end_x = np.nonzero(diff == -1)
    n_runs = start_x.size
    if n_runs == 0:
        return []

    # Padded transition columns map directly to half-open x spans:
    # the boundary between padded columns c-1/c is original column c.
    sx = start_x.astype(np.int32, copy=False)
    ex = end_x.astype(np.int32, copy=False)
    sy = start_y.astype(np.int32, copy=False)

    # Build the run-overlap graph between consecutive non-empty rows.
    row_offsets = np.searchsorted(sy, np.arange(height + 1), side="left")
    edge_u = []
    edge_v = []
    counts_per_row = np.diff(row_offsets)
    max_runs_per_row = int(counts_per_row.max()) if counts_per_row.size else 0
    if max_runs_per_row <= 64:
        # Ragged rows are small enough to pad and compare all adjacent row
        # pairs in one vectorized pass.
        row_ids = np.repeat(
            np.arange(height, dtype=np.int32), counts_per_row
        )
        pos_in_row = (
            np.arange(n_runs, dtype=np.int32)
            - row_offsets[row_ids].astype(np.int32)
        )
        p_sx = np.zeros((height, max_runs_per_row), dtype=np.int32)
        p_ex = np.zeros((height, max_runs_per_row), dtype=np.int32)
        p_sx[row_ids, pos_in_row] = sx
        p_ex[row_ids, pos_in_row] = ex
        if height > 1:
            prev_sx = p_sx[:-1, None, :]
            prev_ex = p_ex[:-1, None, :]
            cur_sx = p_sx[1:, :, None]
            cur_ex = p_ex[1:, :, None]
            overlap = (prev_ex > cur_sx) & (cur_ex > prev_sx)
            rows, cur_pos, prev_pos = np.nonzero(overlap)
            if rows.size:
                edge_u.append(row_offsets[rows + 1].astype(np.int32) + cur_pos)
                edge_v.append(row_offsets[rows].astype(np.int32) + prev_pos)
    else:
        for y in range(1, height):
            prev_start = int(row_offsets[y - 1])
            prev_end = int(row_offsets[y])
            cur_start = prev_end
            cur_end = int(row_offsets[y + 1])
            if prev_start == prev_end or cur_start == cur_end:
                continue
            p_sx = sx[prev_start:prev_end]
            p_ex = ex[prev_start:prev_end]
            c_sx = sx[cur_start:cur_end]
            c_ex = ex[cur_start:cur_end]
            # Overlapping previous runs for each current run form a contiguous
            # index range [lo, hi), found with vectorized binary searches.
            lo = np.searchsorted(p_ex, c_sx, side="right")
            hi = np.searchsorted(p_sx, c_ex, side="left")
            counts = hi - lo
            nonempty = counts > 0
            if not nonempty.any():
                continue
            cts = counts[nonempty]
            starts = lo[nonempty]
            current_ids = np.repeat(np.flatnonzero(nonempty), cts)
            offsets = np.repeat(np.cumsum(cts) - cts, cts)
            previous_ids = np.repeat(starts, cts) + np.arange(cts.sum()) - offsets
            edge_u.append(cur_start + current_ids)
            edge_v.append(prev_start + previous_ids)

    # Connected components of the run graph via vectorized hooking plus
    # pointer jumping.  parent[x] is always a root after each jump pass.
    parent = np.arange(n_runs, dtype=np.int32)
    if edge_u:
        u = np.concatenate(edge_u)
        v = np.concatenate(edge_v)
        while True:
            root_u = parent[u]
            root_v = parent[v]
            differs = root_u != root_v
            if not differs.any():
                break
            lower = np.minimum(root_u, root_v)[differs]
            higher = np.maximum(root_u, root_v)[differs]
            np.minimum.at(parent, higher, lower)
            while True:
                jumped = parent[parent]
                if np.array_equal(jumped, parent):
                    break
                parent = jumped

    roots = parent.astype(np.int64, copy=False)
    _, inverse = np.unique(roots, return_inverse=True)
    n_comp = int(inverse.max()) + 1

    lengths = (ex - sx).astype(np.int64)
    areas = np.bincount(inverse, weights=lengths, minlength=n_comp).astype(np.int64)
    sum_x = np.bincount(
        inverse,
        weights=(sx.astype(np.int64) + ex - 1) * lengths / 2.0,
        minlength=n_comp,
    )
    sum_y = np.bincount(inverse, weights=sy.astype(np.int64) * lengths, minlength=n_comp)

    order = np.argsort(inverse, kind="stable")
    sorted_inv = inverse[order]
    first = np.searchsorted(sorted_inv, np.arange(n_comp), side="left")
    sx_sorted = sx[order]
    ex_sorted = ex[order]
    sy_sorted = sy[order]
    min_x = np.minimum.reduceat(sx_sorted, first)
    max_x = np.maximum.reduceat(ex_sorted, first)
    min_y = np.minimum.reduceat(sy_sorted, first)
    max_y = np.maximum.reduceat(sy_sorted, first) + 1

    min_area = int(min_area)
    if max_components is None:
        limit = n_comp
    else:
        limit = min(n_comp, int(max_components))
    keep = np.flatnonzero(areas >= min_area)
    if keep.size == 0:
        return []
    keep = keep[np.argsort(-areas[keep], kind="stable")]
    if keep.size > limit:
        keep = keep[:limit]

    out = []
    for idx in keep:
        idx = int(idx)
        area = int(areas[idx])
        bx0 = int(min_x[idx])
        by0 = int(min_y[idx])
        bx1 = int(max_x[idx])
        by1 = int(max_y[idx])
        cx = float(sum_x[idx] / area)
        cy = float(sum_y[idx] / area)
        out.append(
            {
                "area": area,
                "center": (cx, cy),
                "bbox": (bx0, by0, bx1, by1),
                "width": bx1 - bx0,
                "height": by1 - by0,
            }
        )
    return out


def find_color(frame, rgb, tol=40, min_area=6, region=None):
    """Return the largest blob matching ``rgb`` (full-frame coordinates)."""
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError("frame must be an HxWx3 RGB array")
    x0, y0, x1, y1 = _clip_region(frame.shape, region)
    if x1 <= x0 or y1 <= y0:
        return None
    mask = _rgb_mask_roi(frame[y0:y1, x0:x1], rgb, tol)
    comps = connected_components(mask, min_area=min_area, max_components=1)
    if not comps:
        return None
    comp = comps[0]
    cx, cy = comp["center"]
    bx0, by0, bx1, by1 = comp["bbox"]
    comp["center"] = (cx + x0, cy + y0)
    comp["bbox"] = (bx0 + x0, by0 + y0, bx1 + x0, by1 + y0)
    return comp


def find_all_color(frame, rgb, tol=40, min_area=6, region=None, limit=32):
    """Return every blob matching ``rgb``, largest first (full-frame coords).

    Each blob dict has ``area``, ``center``, ``bbox``, ``width`` and
    ``height`` like :func:`find_color`; results are capped to ``limit``.
    """
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError("frame must be an HxWx3 RGB array")
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        raise ValueError("limit must be a positive integer") from None
    if limit <= 0:
        return []
    x0, y0, x1, y1 = _clip_region(frame.shape, region)
    if x1 <= x0 or y1 <= y0:
        return []
    mask = _rgb_mask_roi(frame[y0:y1, x0:x1], rgb, tol)
    comps = connected_components(mask, min_area=min_area, max_components=limit)
    for comp in comps:
        cx, cy = comp["center"]
        bx0, by0, bx1, by1 = comp["bbox"]
        comp["center"] = (cx + x0, cy + y0)
        comp["bbox"] = (bx0 + x0, by0 + y0, bx1 + x0, by1 + y0)
    return comps


# ---------------------------------------------------------------------------
# Color statistics
# ---------------------------------------------------------------------------
def top_colors(frame, count=8, quantize=16, region=None):
    """Dominant RGB colors and their pixel fractions.

    Colors are grouped into ``quantize``-wide bins; the reported RGB for each
    bin is the mean actual color of its pixels (rounded to ints).
    """
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError("frame must be an HxWx3 RGB array")
    count = int(count)
    if count <= 0:
        return []
    x0, y0, x1, y1 = _clip_region(frame.shape, region)
    if x1 <= x0 or y1 <= y0:
        return []
    pixels = frame[y0:y1, x0:x1, :3].reshape(-1, 3)
    total = int(pixels.shape[0])
    if total == 0:
        return []

    q = max(1, min(256, int(quantize)))
    n_bins_per_channel = 255 // q + 1 if q < 256 else 1
    if (
        pixels.dtype == np.uint8
        and 3 <= q < 256
        and n_bins_per_channel ** 3 <= (1 << 20)
    ):
        # Compact quantized bins allow direct histogramming via bincount,
        # avoiding the full np.unique sort for common quantize values.
        bins = pixels // np.uint8(q)
        nb = n_bins_per_channel
        b0 = bins[:, 0].astype(np.int32)
        b1 = bins[:, 1].astype(np.int32)
        b2 = bins[:, 2].astype(np.int32)
        keys = (b0 * nb + b1) * nb + b2
        counts_all = np.bincount(keys, minlength=nb * nb * nb)
        present = np.flatnonzero(counts_all)
        if present.size == 0:
            return []
        order = np.argsort(-counts_all[present], kind="stable")[:count]
        chosen = present[order]
        counts = counts_all[chosen]
        sums = np.empty((chosen.size, 3), dtype=np.float64)
        for channel in range(3):
            sums[:, channel] = np.bincount(
                keys, weights=pixels[:, channel]
            )[chosen]
        means = np.rint(sums / counts[:, None]).astype(np.int32)
        return [
            (
                (int(means[i, 0]), int(means[i, 1]), int(means[i, 2])),
                float(counts[i] / total),
            )
            for i in range(chosen.size)
        ]
    if q == 1:
        bins = pixels
    elif q < 256:
        bins = pixels // np.uint8(q)
    else:
        bins = np.zeros_like(pixels)
    keys = (
        (bins[:, 0].astype(np.uint32) << 16)
        | (bins[:, 1].astype(np.uint32) << 8)
        | bins[:, 2].astype(np.uint32)
    )
    uniq, inverse, counts = np.unique(
        keys, return_inverse=True, return_counts=True
    )
    n_bins = int(uniq.size)
    sums = np.empty((n_bins, 3), dtype=np.float64)
    for channel in range(3):
        sums[:, channel] = np.bincount(
            inverse, weights=pixels[:, channel], minlength=n_bins
        )
    means = np.rint(sums / counts[:, None]).astype(np.int32)
    order = np.argsort(-counts, kind="stable")[:count]
    return [
        (
            (int(means[i, 0]), int(means[i, 1]), int(means[i, 2])),
            float(counts[i] / total),
        )
        for i in order
    ]


def describe_scene(frame, max_colors=6, max_components=2):
    """Summarize the scene: top colors with their largest connected blobs.

    Uses :func:`top_colors` with ``quantize=16``, then for each of the top
    ``max_colors`` colors builds an :func:`rgb_mask` with ``tol=24`` and finds
    up to ``max_components`` blobs of at least 80 pixels via
    :func:`connected_components`.  Colors without such blobs are omitted.
    Returned entries (in top-color order) have ``rgb``, ``fraction`` and
    ``blobs`` (each with ``area``, ``bbox`` and ``center``).
    """
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("frame must be an HxWx3 RGB array")
    max_colors = int(max_colors)
    max_components = int(max_components)
    if max_colors <= 0 or max_components <= 0 or arr.size == 0:
        return []
    # JPEG noise often splits one solid UI/game color across several 16-wide
    # quantization bins; inspect extra candidates, merge near-identical bins,
    # then keep the largest distinct colors. This also finds small accent
    # colors (e.g. an apple/target) that would otherwise fall below the top-N.
    raw = top_colors(arr, count=max(32, max_colors * 6), quantize=16)
    clusters: list[list[Any]] = []
    for rgb, fraction in raw:
        merged = None
        for cluster in clusters:
            crgb = cluster[0]
            if (
                abs(int(rgb[0]) - int(crgb[0])) <= 32
                and abs(int(rgb[1]) - int(crgb[1])) <= 32
                and abs(int(rgb[2]) - int(crgb[2])) <= 32
            ):
                merged = cluster
                break
        if merged is not None:
            old_w = float(merged[1])
            new_w = old_w + float(fraction)
            if new_w > 0:
                merged[0] = tuple(
                    int(round((int(merged[0][i]) * old_w + int(rgb[i]) * float(fraction)) / new_w))
                    for i in range(3)
                )
            merged[1] = new_w
        else:
            clusters.append([tuple(int(v) for v in rgb), float(fraction)])
    clusters.sort(key=lambda item: -float(item[1]))
    out = []
    for rgb, fraction in clusters[:max_colors]:
        mask = rgb_mask(arr, rgb, tol=24)
        comps = connected_components(
            mask, min_area=80, max_components=max_components
        )
        if not comps:
            continue
        out.append(
            {
                "rgb": (int(rgb[0]), int(rgb[1]), int(rgb[2])),
                "fraction": float(fraction),
                "blobs": [
                    {
                        "area": int(comp["area"]),
                        "bbox": tuple(int(v) for v in comp["bbox"]),
                        "center": (
                            float(comp["center"][0]),
                            float(comp["center"][1]),
                        ),
                    }
                    for comp in comps
                ],
            }
        )
    return out


def frame_diff(prev, cur, threshold=24, region=None):
    """Pixel-change summary between two frames.

    A pixel is changed when its maximum absolute channel delta exceeds
    ``threshold``.  ``mean_delta`` is the mean absolute channel delta over the
    compared region.  Mismatched shapes are treated as a full-frame change.
    """
    p = np.asarray(prev)
    c = np.asarray(cur)
    if p.shape != c.shape:
        if c.ndim >= 2:
            height, width = int(c.shape[0]), int(c.shape[1])
            total = height * width
        else:
            height = width = total = 0
        return {
            "changed_fraction": 1.0 if total else 0.0,
            "changed_pixels": total,
            "bbox": (0, 0, width, height) if total else None,
            "mean_delta": 255.0 if total else 0.0,
        }
    if p.ndim < 2:
        return {
            "changed_fraction": 0.0,
            "changed_pixels": 0,
            "bbox": None,
            "mean_delta": 0.0,
        }
    x0, y0, x1, y1 = _clip_region(p.shape, region)
    if x1 <= x0 or y1 <= y0:
        return {
            "changed_fraction": 0.0,
            "changed_pixels": 0,
            "bbox": None,
            "mean_delta": 0.0,
        }
    ps = p[y0:y1, x0:x1]
    cs = c[y0:y1, x0:x1]
    if ps.dtype == np.uint8 and cs.dtype == np.uint8:
        diff = np.maximum(ps, cs) - np.minimum(ps, cs)
    else:
        diff = np.abs(ps.astype(np.float64) - cs.astype(np.float64))

    if diff.ndim == 2:
        pixel_delta = diff
    elif diff.shape[2] > 0:
        pixel_delta = diff.max(axis=2)
    else:
        pixel_delta = np.zeros(diff.shape[:2], dtype=diff.dtype)

    changed = pixel_delta > threshold
    changed_pixels = int(np.count_nonzero(changed))
    total = int(changed.size)
    mean_delta = float(diff.mean()) if diff.size else 0.0
    if changed_pixels:
        ys = np.flatnonzero(np.any(changed, axis=1))
        xs = np.flatnonzero(np.any(changed, axis=0))
        bbox = (
            x0 + int(xs[0]),
            y0 + int(ys[0]),
            x0 + int(xs[-1]) + 1,
            y0 + int(ys[-1]) + 1,
        )
    else:
        bbox = None
    return {
        "changed_fraction": float(changed_pixels / total) if total else 0.0,
        "changed_pixels": changed_pixels,
        "bbox": bbox,
        "mean_delta": mean_delta,
    }


# ---------------------------------------------------------------------------
# Grid sampling
# ---------------------------------------------------------------------------
def motion_components(
    prev, cur, region=None, threshold=24, min_area=12, max_components=16
):
    """Connected components of pixels that changed between two frames.

    A pixel is changed when its maximum absolute channel delta exceeds
    ``threshold``.  Blob dicts have keys ``area``, ``center``, ``bbox``,
    ``width`` and ``height`` in full-frame coordinates, sorted by area
    descending.  Shape mismatches and empty regions return an empty list.
    """
    p = np.asarray(prev)
    c = np.asarray(cur)
    if p.ndim < 2 or p.shape != c.shape:
        return []
    x0, y0, x1, y1 = _clip_region(p.shape, region)
    if x1 <= x0 or y1 <= y0:
        return []
    ps = p[y0:y1, x0:x1]
    cs = c[y0:y1, x0:x1]
    if ps.dtype == np.uint8 and cs.dtype == np.uint8:
        diff = np.maximum(ps, cs) - np.minimum(ps, cs)
    else:
        diff = np.abs(ps.astype(np.float64) - cs.astype(np.float64))
    if diff.ndim == 2:
        pixel_delta = diff
    elif diff.shape[2] > 0:
        pixel_delta = diff.max(axis=2)
    else:
        pixel_delta = np.zeros(diff.shape[:2], dtype=diff.dtype)
    comps = connected_components(
        pixel_delta > threshold,
        min_area=min_area,
        max_components=max_components,
    )
    for comp in comps:
        cx, cy = comp["center"]
        bx0, by0, bx1, by1 = comp["bbox"]
        comp["center"] = (cx + x0, cy + y0)
        comp["bbox"] = (bx0 + x0, by0 + y0, bx1 + x0, by1 + y0)
    return comps


def estimate_motion(prev, cur, region=None, max_shift=64):
    """Integer content displacement from ``prev`` to ``cur`` via phase correlation.

    Frames may be grayscale ``(H, W)`` or RGB ``(H, W, 3)``.  Returns
    ``{"dx": int, "dy": int, "confidence": float}`` where positive ``dx``
    means content moved right and positive ``dy`` means content moved down, in
    pixels.  ``confidence`` is in ``0..1`` and combines peak strength with how
    clearly the peak beats the next-best correlation outside a 5x5
    neighbourhood.  Shape mismatches / invalid or empty regions return
    ``None``; flat (zero-variance) frames return a zero shift with confidence
    ``0.0``.  Only shifts within ``±max_shift`` on each axis are considered.
    """
    p = np.asarray(prev)
    c = np.asarray(cur)
    if p.ndim not in (2, 3) or c.ndim not in (2, 3):
        return None
    if p.shape != c.shape:
        return None
    if p.ndim == 3 and (p.shape[2] < 3 or c.shape[2] < 3):
        return None
    try:
        max_shift = int(max_shift)
    except (TypeError, ValueError):
        raise ValueError("max_shift must be a positive integer") from None
    if max_shift <= 0:
        raise ValueError("max_shift must be positive")
    x0, y0, x1, y1 = _clip_region(p.shape, region)
    if x1 <= x0 or y1 <= y0:
        return None
    if (y1 - y0) < 2 or (x1 - x0) < 2:
        return None
    try:
        gp = _to_gray(p[y0:y1, x0:x1])
        gc = _to_gray(c[y0:y1, x0:x1])
    except ValueError:
        return None
    gp = gp - float(gp.mean())
    gc = gc - float(gc.mean())
    if float(np.std(gp)) < 1e-9 or float(np.std(gc)) < 1e-9:
        return {"dx": 0, "dy": 0, "confidence": 0.0}

    # Phase correlation: cur * conj(prev) gives a peak at +shift in the
    # content-displacement direction.
    fp = np.fft.fft2(gp)
    fc = np.fft.fft2(gc)
    cross = fc * np.conj(fp)
    mag = np.abs(cross)
    cross = np.where(mag > 1e-12, cross / np.maximum(mag, 1e-12), 0.0)
    corr = np.fft.ifft2(cross).real
    shifted = np.fft.fftshift(corr)
    height, width = shifted.shape
    shift_y = np.arange(height, dtype=np.int64) - height // 2
    shift_x = np.arange(width, dtype=np.int64) - width // 2
    mask = (np.abs(shift_y)[:, None] <= max_shift) & (
        np.abs(shift_x)[None, :] <= max_shift
    )
    if not mask.any():
        return {"dx": 0, "dy": 0, "confidence": 0.0}
    masked = np.where(mask, shifted, -np.inf)
    flat = int(np.argmax(masked))
    py, px = divmod(flat, width)
    dx = int(shift_x[px])
    dy = int(shift_y[py])
    peak = float(shifted[py, px])

    # Second highest correlation outside a 5x5 neighbourhood of the peak.
    other_mask = mask.copy()
    other_mask[
        max(0, py - 2) : min(height, py + 3),
        max(0, px - 2) : min(width, px + 3),
    ] = False
    if other_mask.any():
        second = float(np.max(np.where(other_mask, shifted, -np.inf)))
    else:
        second = 0.0
    peak_strength = float(min(1.0, max(0.0, peak)))
    if peak > 1e-9:
        exclusivity = float(min(1.0, max(0.0, (peak - second) / peak)))
    else:
        exclusivity = 0.0
    confidence = round(peak_strength * exclusivity, 4)
    return {"dx": dx, "dy": dy, "confidence": confidence}


def cell_colors(frame, rect, cols, rows, inset=0.3):
    """Median RGB per cell over ``rect=(x0, y0, x1, y1)``.

    Returns a float64 array shaped ``(rows, cols, 3)``.  Each cell is split
    into an equal grid like :func:`sample_grid`, then ``inset`` of the cell
    width and height is trimmed from every side (``inset=0.3`` keeps the
    central 40% band) before taking the per-channel median.  This avoids cell
    borders and glyph strokes dominating the reading.  Empty cells are 0.
    """
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError("frame must be an HxWx3 RGB array")
    cols, rows = _validate_grid(cols, rows)
    try:
        inset_f = float(inset)
    except (TypeError, ValueError):
        raise ValueError("inset must be a number between 0 and 0.5") from None
    if not math.isfinite(inset_f) or inset_f < 0.0 or inset_f > 0.5:
        raise ValueError("inset must be between 0 and 0.5")
    out = np.zeros((rows, cols, 3), dtype=np.float64)
    frame_h, frame_w = frame.shape[:2]
    x0, y0, x1, y1 = _clip_region((frame_h, frame_w), rect)
    if x1 <= x0 or y1 <= y0:
        return out
    roi = frame[y0:y1, x0:x1, :3]
    height, width = roi.shape[:2]
    xs = _cell_edges(width, cols)
    ys = _cell_edges(height, rows)
    for r in range(rows):
        cy0 = int(ys[r])
        cy1 = int(ys[r + 1])
        ch = cy1 - cy0
        if ch <= 0:
            continue
        pady = int(ch * inset_f)
        iy0 = cy0 + pady
        iy1 = cy1 - pady
        if iy1 <= iy0:
            iy0 = cy0 + (ch - 1) // 2
            iy1 = iy0 + 1
        for c in range(cols):
            cx0 = int(xs[c])
            cx1 = int(xs[c + 1])
            cw = cx1 - cx0
            if cw <= 0:
                continue
            padx = int(cw * inset_f)
            ix0 = cx0 + padx
            ix1 = cx1 - padx
            if ix1 <= ix0:
                ix0 = cx0 + (cw - 1) // 2
                ix1 = ix0 + 1
            patch = roi[iy0:iy1, ix0:ix1, :3]
            if patch.size:
                out[r, c] = np.median(patch.reshape(-1, 3), axis=0)
    return out


def sample_grid(frame, rect, cols, rows):
    """Mean RGB per cell over ``rect=(x0, y0, x1, y1)``.

    Returns a float32 array shaped ``(rows, cols, 3)``.  Empty cells are 0.
    Uses a summed-area table over the clipped ROI so all cells are computed
    in one vectorized pass.
    """
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError("frame must be an HxWx3 RGB array")
    cols, rows = _validate_grid(cols, rows)
    frame_h, frame_w = frame.shape[:2]
    x0, y0, x1, y1 = _clip_region((frame_h, frame_w), rect)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((rows, cols, 3), dtype=np.float32)
    roi = frame[y0:y1, x0:x1, :3]
    height, width = roi.shape[:2]
    xs = _cell_edges(width, cols)
    ys = _cell_edges(height, rows)
    # Integer images use int64 cumulative sums so the summed-area table is
    # exact and cannot overflow (uint8 included); other dtypes use float64.
    if np.issubdtype(roi.dtype, np.integer):
        work = roi.astype(np.int64)
        table_dtype = np.int64
    else:
        work = roi.astype(np.float64, copy=False)
        table_dtype = np.float64
    ii = np.zeros((height + 1, width + 1, 3), dtype=table_dtype)
    ii[1:, 1:, :] = work
    np.cumsum(ii, axis=0, out=ii)
    np.cumsum(ii, axis=1, out=ii)
    corner = ii[np.ix_(ys, xs)]
    sums = (
        corner[1:, 1:]
        - corner[:-1, 1:]
        - corner[1:, :-1]
        + corner[:-1, :-1]
    )
    areas = np.diff(ys)[:, None] * np.diff(xs)[None, :]
    means = np.zeros((rows, cols, 3), dtype=np.float64)
    np.divide(sums, areas[..., None], out=means, where=(areas > 0)[..., None])
    return means.astype(np.float32)


def mask_fraction_grid(mask, rect, cols, rows):
    """Fraction of nonzero pixels per cell over ``rect``; shape ``(rows, cols)``."""
    m = np.asarray(mask)
    if m.ndim != 2:
        raise ValueError("mask must be a 2-D array")
    if m.dtype != np.bool_:
        m = m != 0
    cols, rows = _validate_grid(cols, rows)
    out = np.zeros((rows, cols), dtype=np.float32)
    x0, y0, x1, y1 = _clip_region(m.shape, rect)
    if x1 <= x0 or y1 <= y0:
        return out
    return _mask_fraction_grid_roi(m[y0:y1, x0:x1], cols, rows)


def color_fraction_grid(frame, rect, cols, rows, rgb, tol=40):
    """Per-cell fraction of pixels matching ``rgb``; shape ``(rows, cols)``.

    Uses an integral image over the clipped ROI, so it is vectorized and fast.
    """
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError("frame must be an HxWx3 RGB array")
    cols, rows = _validate_grid(cols, rows)
    out = np.zeros((rows, cols), dtype=np.float32)
    frame_h, frame_w = frame.shape[:2]
    x0, y0, x1, y1 = _clip_region((frame_h, frame_w), rect)
    if x1 <= x0 or y1 <= y0:
        return out
    mask = _rgb_mask_roi(frame[y0:y1, x0:x1], rgb, tol)
    return _mask_fraction_grid_roi(mask, cols, rows)


def mask_grid(mask, rect, cols, rows, threshold=0.0):
    """JSON-safe cell occupancy grid from a 2-D boolean mask.

    ``rect=(x0, y0, x1, y1)`` selects the half-open area (``None`` = full
    mask), split into ``rows`` x ``cols`` cells. Returns nested Python lists
    shaped ``[rows][cols]``. With ``threshold <= 0`` each cell is its fraction
    of nonzero pixels in ``[0.0, 1.0]``; with ``0 < threshold <= 1`` each cell
    is a bool that is True when that fraction is ``>= threshold``. The input
    mask is never modified.
    """
    m = np.asarray(mask)
    if m.ndim != 2:
        raise ValueError("mask must be a 2-D array")
    try:
        th = float(threshold)
    except (TypeError, ValueError):
        raise ValueError("threshold must be a number between 0 and 1") from None
    if not math.isfinite(th) or th < 0.0 or th > 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if rect is None:
        rect = (0, 0, int(m.shape[1]), int(m.shape[0]))
    frac = mask_fraction_grid(m, rect, cols, rows)
    if th > 0.0:
        return (frac >= th).tolist()
    return frac.tolist()


# ---------------------------------------------------------------------------
# Grid detection
# ---------------------------------------------------------------------------
def _autocorrelation(profile):
    """Normalized autocorrelation of a 1-D profile for lags ``0..n//2``."""
    n = int(profile.size)
    max_lag = n // 2
    out = np.zeros(max_lag + 1, dtype=np.float64)
    if n < 2 or max_lag < 1:
        return out
    centered = profile.astype(np.float64) - float(profile.mean())
    if float(np.dot(centered, centered)) <= 1e-12:
        return out
    raw = np.correlate(centered, centered, "full")[n - 1 : n + max_lag]
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(centered * centered, out=csum[1:])
    lags = np.arange(1, max_lag + 1)
    denom = np.sqrt(
        np.maximum(csum[n - lags] * (csum[n] - csum[lags]), 0.0)
    )
    valid = denom > 1e-12
    out[1:] = np.where(valid, raw[1:] / np.maximum(denom, 1e-12), 0.0)
    return out


def _ac_at(ac, lag):
    """Peak autocorrelation near a (possibly fractional) lag."""
    max_lag = int(ac.size) - 1
    center = int(round(lag))
    lo = max(1, center - 1)
    hi = min(max_lag, center + 1)
    if lo > hi:
        return 0.0
    return float(ac[lo : hi + 1].max())


def _fold_variance_ratio(profile, length, cols):
    """Variance retained when folding the profile into cell-phase bins."""
    n = int(profile.size)
    variance = float(profile.var())
    if n < 2 or variance <= 1e-12 or cols < 2:
        return 0.0
    bins = min(16, max(4, int(length / cols)))
    coords = np.arange(1, n + 1, dtype=np.float64)
    phase = (coords * cols) % length
    idx = np.minimum((phase / length * bins).astype(np.int64), bins - 1)
    weights = np.bincount(idx, weights=profile, minlength=bins)
    counts = np.bincount(idx, minlength=bins).astype(np.float64)
    populated = counts > 0
    means = weights[populated] / counts[populated]
    between = float(
        np.sum(counts[populated] * (means - profile.mean()) ** 2) / n
    )
    return float(min(1.0, between / variance))


def _detect_axis(profile, length, min_cell, max_cells):
    """Detect the cell count along one axis; returns ``(cells, quality)``."""
    n = int(profile.size)
    if n < 2 or length < 2 * min_cell:
        return None
    total = float(profile.sum())
    if total <= 1e-9:
        return None
    max_candidate = min(int(max_cells), int(length // min_cell))
    if max_candidate < 2:
        return None
    ac = _autocorrelation(profile)
    max_lag = int(ac.size) - 1
    if max_lag < 1:
        return None

    # Boundary window; width <= min_cell keeps adjacent windows disjoint.
    if min_cell >= 6:
        radius = 2
    elif min_cell >= 3:
        radius = 1
    else:
        radius = 0
    width = 2 * radius + 1
    if radius > 0:
        padded = np.pad(profile, (radius, radius), mode="constant")
        windows = np.lib.stride_tricks.sliding_window_view(padded, width)
        win_max = windows.max(axis=1).astype(np.float64)
        win_sum = windows.sum(axis=1).astype(np.float64)
    else:
        win_max = profile.astype(np.float64)
        win_sum = win_max

    best_boundary = None
    for cols in range(2, max_candidate + 1):
        cell = length / cols
        centers = np.rint(np.arange(1, cols) * cell).astype(np.int64) - 1
        centers = np.clip(centers, 0, n - 1)
        peaks = win_max[centers]
        captured = float(win_sum[centers].sum())
        bmean = captured / ((cols - 1) * width)
        interior_count = n - (cols - 1) * width
        if interior_count <= 0:
            continue
        imean = max(0.0, (total - captured) / interior_count)
        contrast = bmean / (imean + 1e-9)
        recall = captured / total
        med_peak = float(np.median(peaks))
        if med_peak <= 0.0:
            support = 0.0
        else:
            threshold = max(1.5 * imean, 0.25 * med_peak)
            support = float((peaks >= threshold).mean())
        edge_norm = min(1.0, max(0.0, (contrast - 1.2) / 2.5))
        recall_norm = min(1.0, recall / 0.35)
        if support < 0.8 or edge_norm <= 0.0 or recall_norm <= 0.0:
            continue
        period_ac = max(0.0, _ac_at(ac, cell))
        if period_ac < 0.12:
            continue
        # Reject harmonics: a candidate is not fundamental if a smaller
        # sub-period carries comparable autocorrelation.  Check below min_cell
        # (down to 8px) so coarse aliases of grids below min_cell are rejected
        # too, while 1-3px line-width correlation cannot trigger it.
        max_sub = 0.0
        divisor = 2
        sub_floor = min(min_cell, 8.0)
        while cell / divisor >= sub_floor:
            sub_period = cell / divisor
            # Only periods that could themselves be a grid under the same
            # max_cells bound are candidate harmonics.  At native resolutions
            # (e.g. 1920x1080, 44px cells), a 5x sub-period (8.8px) would need
            # 75 columns, beyond max_cols, yet its residual autocorrelation
            # otherwise falsely vetoes the real 17x15 grid.
            sub = max(0.0, _ac_at(ac, sub_period))
            # A sub-period beyond max_cells normally cannot be the detected
            # grid, so weak residual correlation there must not veto a real
            # coarse grid (native 44px cells -> 8.8px noise, 75 > max_cols).
            # Keep rejecting it when correlation is strong, though: that is
            # a real finer checkerboard aliased by a coarse candidate (e.g.
            # 6-cell board capped to max_cols=4 must return None, not 3).
            sub_cols = length / sub_period
            if sub_cols <= max_cells + 0.5 or sub >= 0.75 * period_ac:
                if sub > max_sub:
                    max_sub = sub
            divisor += 1
        fundamental = 1.0
        if period_ac > 0.2 and max_sub > 0.5 * period_ac:
            ratio = max_sub / period_ac
            fundamental = min(1.0, max(0.0, (0.85 - ratio) / 0.35))
        if fundamental <= 0.0:
            continue
        ac_factor = min(1.0, max(0.0, (period_ac - 0.15) / 0.55))
        quality = (
            support
            * edge_norm
            * recall_norm
            * fundamental
            * (0.7 + 0.3 * ac_factor)
        )
        if quality > 0.0 and (
            best_boundary is None or quality > best_boundary[1]
        ):
            best_boundary = (cols, float(quality))

    if best_boundary is not None and best_boundary[1] >= 0.45:
        return best_boundary

    # Fallback for repeated cell textures whose transitions sit inside cells
    # rather than on cell borders.  Requires strong autocorrelation and
    # meaningful gradient magnitude so flat/photo-like regions are rejected.
    fallback = None
    # Search from a low lag so a smaller true period below min_cell is found
    # and rejected instead of being aliased to a coarser multiple.
    start_lag = max(1, min(int(math.floor(min_cell)) - 1, 7))
    if (
        profile.size
        and float(profile.max()) >= 1.5
        and start_lag <= max_lag
    ):
        max_ac = float(ac[start_lag:].max())
        if max_ac >= 0.5:
            threshold = max(0.5, 0.85 * max_ac)
            period_lag = None
            for lag in range(start_lag, max_lag + 1):
                if ac[lag] >= threshold:
                    period_lag = lag
                    break
            if period_lag is not None:
                cols = int(round(length / period_lag))
                if 2 <= cols <= max_candidate:
                    cell = length / cols
                    if (
                        cell >= min_cell - 1e-9
                        and abs(cell - period_lag)
                        <= max(1.0, 0.08 * period_lag)
                    ):
                        ac_cell = max(0.0, _ac_at(ac, cell))
                        if ac_cell >= 0.75 * max_ac:
                            fold = _fold_variance_ratio(
                                profile, length, cols
                            )
                            if fold >= 0.08:
                                ac_factor = min(
                                    1.0,
                                    max(0.0, (ac_cell - 0.3) / 0.5),
                                )
                                fold_factor = min(1.0, fold / 0.25)
                                quality = ac_factor * (
                                    0.5 + 0.5 * fold_factor
                                )
                                if quality >= 0.45:
                                    fallback = (cols, float(quality))
    return fallback


def detect_grid(frame, rect, min_cell=8.0, max_cols=64, max_rows=64):
    """Infer a regular grid inside ``rect=(x0, y0, x1, y1)`` from pixels.

    Works for checkerboards, alternating tiles, grid-line boards and tiled
    cell textures.  Adjacent-row/column color-difference profiles are scored
    for boundary alignment and periodicity (autocorrelation, with a phase
    folding fallback for textured cells).  Returns ``None`` when no reliable
    periodic grid exists or when the clipped ROI is too small for at least
    two cells of ``min_cell`` pixels per axis.

    On success returns ``cols``, ``rows``, ``cell_w``, ``cell_h``,
    ``confidence`` in ``0..1``, and the clipped rect bounds ``x0, y0, x1,
    y1``.  Cell sizes are exactly ``(x1 - x0) / cols`` and
    ``(y1 - y0) / rows``.
    """
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("frame must be an HxWx3 RGB array")
    if arr.size == 0:
        return None
    height, width = int(arr.shape[0]), int(arr.shape[1])
    min_cell = float(min_cell)
    max_cols = int(max_cols)
    max_rows = int(max_rows)
    if (
        not math.isfinite(min_cell)
        or min_cell < 1.0
        or max_cols < 2
        or max_rows < 2
    ):
        return None
    x0, y0, x1, y1 = _clip_region((height, width), rect)
    roi_w = x1 - x0
    roi_h = y1 - y0
    if roi_w < 2 * min_cell or roi_h < 2 * min_cell:
        return None

    roi = arr[y0:y1, x0:x1].astype(np.float32)
    dx = np.abs(np.diff(roi, axis=1)).mean(axis=(0, 2))
    dy = np.abs(np.diff(roi, axis=0)).mean(axis=(1, 2))
    x_result = _detect_axis(dx, roi_w, min_cell, max_cols)
    if x_result is None:
        return None
    y_result = _detect_axis(dy, roi_h, min_cell, max_rows)
    if y_result is None:
        return None
    cols, qx = x_result
    rows, qy = y_result
    confidence = float(
        min(1.0, max(0.0, math.sqrt(max(0.0, qx * qy))))
    )
    return {
        "cols": int(cols),
        "rows": int(rows),
        "cell_w": float(roi_w / cols),
        "cell_h": float(roi_h / rows),
        "confidence": confidence,
        "x0": int(x0),
        "y0": int(y0),
        "x1": int(x1),
        "y1": int(y1),
    }


# ---------------------------------------------------------------------------
# Grid pathfinding
# ---------------------------------------------------------------------------
def _normalize_bfs_grid(blocked, width, height, max_cells, max_side):
    if width is None and height is None:
        if callable(blocked):
            raise ValueError("pass width and height when blocked is callable")
        arr = np.asarray(blocked)
        if arr.ndim != 2:
            raise ValueError("blocked must be a 2D [y][x] array")
        w, h = int(arr.shape[1]), int(arr.shape[0])
    elif width is None or height is None:
        raise ValueError("pass both width and height (or neither)")
    else:
        if isinstance(width, bool) or isinstance(height, bool):
            raise ValueError("width and height must be positive integers")
        try:
            w, h = int(width), int(height)
        except (TypeError, ValueError):
            raise ValueError("width and height must be positive integers") from None
        if w != float(width) or h != float(height):
            raise ValueError("width and height must be positive integers")
        arr = None
    if w <= 0 or h <= 0:
        raise ValueError(f"grid dimensions must be positive, got {h}x{w}")
    if w > max_side or h > max_side or w * h > max_cells:
        raise ValueError(
            f"path grid is too large ({h}x{w}); max {max_side} per axis and {max_cells} cells"
        )
    if callable(blocked):
        flat = np.fromiter(
            (bool(blocked(y, x)) for y in range(h) for x in range(w)),
            dtype=bool,
            count=w * h,
        )
        return flat.reshape(h, w), w, h
    if arr is None:
        arr = np.asarray(blocked)
    if arr.ndim != 2 or arr.shape != (h, w):
        raise ValueError(
            f"blocked must be a 2D [y][x] array with shape ({h}, {w})"
        )
    return arr != 0, w, h


def _normalize_point_list(points, width, height, label):
    def coord(value):
        if isinstance(value, bool):
            raise ValueError(f"{label} coordinates must be integers")
        if isinstance(value, numbers.Integral):
            return int(value)
        if isinstance(value, numbers.Real):
            f = float(value)
            if math.isfinite(f) and f.is_integer():
                return int(f)
        raise ValueError(f"{label} coordinates must be integers, got {value!r}")

    def pair(point):
        if isinstance(point, (str, bytes, bytearray, dict)):
            raise ValueError(f"{label} must be an (x, y) pair")
        try:
            if len(point) != 2:
                raise ValueError(f"{label} must be an (x, y) pair")
        except TypeError:
            raise ValueError(f"{label} must be an (x, y) pair") from None
        x = coord(point[0])
        y = coord(point[1])
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"{label} ({x}, {y}) is outside grid {width}x{height}")
        return (x, y)

    if points is None:
        return []
    if isinstance(points, (str, bytes, bytearray, dict)):
        raise ValueError(f"{label} must be an (x, y) pair or a list of pairs")
    try:
        plen = len(points)
    except TypeError:
        raise ValueError(f"{label} must be an (x, y) pair or a list of pairs") from None
    if (
        plen == 2
        and isinstance(points[0], numbers.Real)
        and isinstance(points[1], numbers.Real)
    ):
        return [pair(points)]
    try:
        items = list(points)
    except TypeError:
        raise ValueError(f"{label} must be an (x, y) pair or a list of pairs") from None
    return [pair(p) for p in items]


def _distances_on_grid(starts_xy, grid, width, height, max_dist):
    flat = np.ascontiguousarray(grid, dtype=np.bool_).reshape(-1).tobytes()
    total = width * height
    dist = [-1] * total
    queue = deque()
    popleft = queue.popleft
    append = queue.append
    for sx, sy in starts_xy:
        idx = sy * width + sx
        if not flat[idx] and dist[idx] == -1:
            dist[idx] = 0
            append(idx)
    while queue:
        idx = popleft()
        d = dist[idx]
        if max_dist and d >= max_dist:
            continue
        nd = d + 1
        x = idx % width
        if idx >= width:
            ni = idx - width
            if dist[ni] == -1 and not flat[ni]:
                dist[ni] = nd
                append(ni)
        if idx + width < total:
            ni = idx + width
            if dist[ni] == -1 and not flat[ni]:
                dist[ni] = nd
                append(ni)
        if x > 0:
            ni = idx - 1
            if dist[ni] == -1 and not flat[ni]:
                dist[ni] = nd
                append(ni)
        if x + 1 < width:
            ni = idx + 1
            if dist[ni] == -1 and not flat[ni]:
                dist[ni] = nd
                append(ni)
    return dist


def bfs_distances(starts, blocked, width=None, height=None, max_dist=0):
    """4-neighbor BFS distances from one or more starts on a boolean grid.

    ``blocked`` is indexed ``[y][x]`` (bool or nonzero; never mutated) or a
    callable ``blocked(y, x)`` with explicit ``width`` and ``height``.
    ``starts`` is one ``(x, y)`` pair or a sequence of pairs; duplicate and
    blocked starts are ignored. Returns a flat row-major list of ints of
    length ``width * height`` (index ``y * width + x``): 0 at free starts,
    shortest step distance, or -1 when blocked/unreachable. ``max_dist=0``
    means unlimited; a positive limit leaves cells farther away as -1.
    Grids are bounded to ``MAX_BFS_GRID_SIDE`` per axis and
    ``MAX_BFS_GRID_CELLS`` cells; invalid input raises ``ValueError``.
    """
    grid, w, h = _normalize_bfs_grid(
        blocked, width, height, MAX_BFS_GRID_CELLS, MAX_BFS_GRID_SIDE
    )
    starts_xy = _normalize_point_list(starts, w, h, "start")
    if isinstance(max_dist, bool):
        raise ValueError("max_dist must be a non-negative integer")
    try:
        md = int(max_dist)
    except (TypeError, ValueError):
        raise ValueError("max_dist must be a non-negative integer") from None
    if md != float(max_dist) or md < 0:
        raise ValueError("max_dist must be a non-negative integer")
    return _distances_on_grid(starts_xy, grid, w, h, md)


def nearest(start, targets, blocked, width=None, height=None):
    """Nearest reachable target from ``start`` (4-neighbor BFS).

    Returns ``{"target": (x, y), "distance": int}`` or ``None`` when no target
    is reachable. ``blocked`` is ``[y][x]`` like :func:`bfs_path`; inputs are
    never mutated. ``targets`` is a sequence of ``(x, y)`` pairs (ties pick
    the earliest target in the list).
    """
    grid, w, h = _normalize_bfs_grid(
        blocked, width, height, MAX_BFS_GRID_CELLS, MAX_BFS_GRID_SIDE
    )
    start_xy = _normalize_point_list(start, w, h, "start")
    targets_xy = _normalize_point_list(targets, w, h, "target")
    if not start_xy or not targets_xy:
        return None
    dist = _distances_on_grid(start_xy, grid, w, h, 0)
    best = None
    best_d = None
    for tx, ty in targets_xy:
        d = dist[ty * w + tx]
        if d >= 0 and (best_d is None or d < best_d):
            best = [tx, ty]
            best_d = d
    if best is None:
        return None
    return {"target": (best[0], best[1]), "distance": int(best_d)}


def _maze_nonneg_number(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite number >= 0")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0")
    return result


def _maze_grid(blocked, max_cells):
    if blocked is None:
        raise ValueError("blocked must be a 2D [y][x] array")
    if isinstance(max_cells, bool) or not isinstance(max_cells, numbers.Integral):
        raise ValueError("max_cells must be a positive integer")
    limit = int(max_cells)
    if limit <= 0:
        raise ValueError("max_cells must be a positive integer")
    limit = min(limit, MAX_BFS_GRID_CELLS)
    try:
        grid = np.asarray(blocked)
    except (TypeError, ValueError):
        raise ValueError("blocked must be a rectangular 2D [y][x] array") from None
    if grid.ndim != 2:
        raise ValueError("blocked must be a 2D [y][x] array")
    height, width = int(grid.shape[0]), int(grid.shape[1])
    if height <= 0 or width <= 0:
        raise ValueError("blocked grid must be non-empty")
    if width > MAX_MAZE_SIDE or height > MAX_MAZE_SIDE or width * height > limit:
        raise ValueError(
            f"maze grid is too large ({height}x{width}); max {MAX_MAZE_SIDE}x{MAX_MAZE_SIDE} "
            f"and {limit} cells"
        )
    free = np.ascontiguousarray(grid == 0, dtype=np.bool_)
    return free.reshape(-1).tobytes(), width, height


def _maze_single_point(value, width, height, label):
    points = _normalize_point_list(value, width, height, label)
    if len(points) != 1:
        raise ValueError(f"{label} must be an (x, y) pair")
    return points[0]


def _maze_points(value, width, height, label):
    if value is None:
        return []
    return _normalize_point_list(value, width, height, label)


def _maze_enemies(value, width, height, default_speed):
    if value is None:
        return []
    if isinstance(value, dict):
        entries = [value]
    elif isinstance(value, (str, bytes, bytearray)):
        raise ValueError("enemies must be a list of cells or dicts")
    else:
        try:
            plen = len(value)
        except TypeError:
            raise ValueError("enemies must be a list of cells or dicts") from None
        if (
            plen == 2
            and isinstance(value[0], numbers.Real)
            and isinstance(value[1], numbers.Real)
        ):
            entries = [value]
        else:
            entries = list(value)
    active = []
    for index, entry in enumerate(entries):
        if isinstance(entry, dict):
            if "pos" not in entry:
                raise ValueError(f"enemy[{index}].pos must be an (x, y) pair")
            pos = _maze_single_point(entry.get("pos"), width, height, f"enemy[{index}].pos")
            frightened = entry.get("frightened", False)
            if isinstance(frightened, np.bool_):
                frightened = bool(frightened)
            if not isinstance(frightened, bool):
                raise ValueError(f"enemy[{index}].frightened must be a bool")
            if "speed" in entry and entry.get("speed") is not None:
                speed = _maze_nonneg_number(entry.get("speed"), f"enemy[{index}].speed")
            else:
                speed = default_speed
            if not frightened:
                active.append((pos, speed))
        else:
            pos = _maze_single_point(entry, width, height, f"enemy[{index}]")
            active.append((pos, default_speed))
    return active


def _maze_bfs_tree(start, free, width, height):
    total = width * height
    dist = [-1] * total
    parent = [-1] * total
    first = [-1] * total
    dist[start] = 0
    parent[start] = start
    first[start] = start
    order = [start]
    queue = deque([start])
    popleft = queue.popleft
    append = queue.append
    while queue:
        idx = popleft()
        nd = dist[idx] + 1
        x = idx % width
        if idx >= width:
            ni = idx - width
            if dist[ni] == -1 and free[ni]:
                dist[ni] = nd
                parent[ni] = idx
                first[ni] = ni if idx == start else first[idx]
                append(ni)
                order.append(ni)
        if idx + width < total:
            ni = idx + width
            if dist[ni] == -1 and free[ni]:
                dist[ni] = nd
                parent[ni] = idx
                first[ni] = ni if idx == start else first[idx]
                append(ni)
                order.append(ni)
        if x > 0:
            ni = idx - 1
            if dist[ni] == -1 and free[ni]:
                dist[ni] = nd
                parent[ni] = idx
                first[ni] = ni if idx == start else first[idx]
                append(ni)
                order.append(ni)
        if x + 1 < width:
            ni = idx + 1
            if dist[ni] == -1 and free[ni]:
                dist[ni] = nd
                parent[ni] = idx
                first[ni] = ni if idx == start else first[idx]
                append(ni)
                order.append(ni)
    return dist, parent, first, order


def _maze_bfs_dist(start, free, width, height):
    total = width * height
    dist = [-1] * total
    dist[start] = 0
    queue = deque([start])
    popleft = queue.popleft
    append = queue.append
    while queue:
        idx = popleft()
        nd = dist[idx] + 1
        x = idx % width
        if idx >= width:
            ni = idx - width
            if dist[ni] == -1 and free[ni]:
                dist[ni] = nd
                append(ni)
        if idx + width < total:
            ni = idx + width
            if dist[ni] == -1 and free[ni]:
                dist[ni] = nd
                append(ni)
        if x > 0:
            ni = idx - 1
            if dist[ni] == -1 and free[ni]:
                dist[ni] = nd
                append(ni)
        if x + 1 < width:
            ni = idx + 1
            if dist[ni] == -1 and free[ni]:
                dist[ni] = nd
                append(ni)
    return dist


def _maze_escape_ok(start, free, width, height):
    """Simple 5-tile escape check: at least two exits and 5 reachable tiles."""
    if not free[start]:
        return False
    x = start % width
    neighbors = []
    if start >= width and free[start - width]:
        neighbors.append(start - width)
    if start + width < width * height and free[start + width]:
        neighbors.append(start + width)
    if x > 0 and free[start - 1]:
        neighbors.append(start - 1)
    if x + 1 < width and free[start + 1]:
        neighbors.append(start + 1)
    if len(neighbors) < 2:
        return False
    seen = {start}
    queue = deque((n, 1) for n in neighbors)
    seen.update(neighbors)
    count = len(neighbors)
    if count >= MAZE_ESCAPE_DEPTH:
        return True
    while queue:
        idx, depth = queue.popleft()
        if depth >= MAZE_ESCAPE_DEPTH:
            continue
        x = idx % width
        nxt = []
        if idx >= width and free[idx - width]:
            nxt.append(idx - width)
        if idx + width < width * height and free[idx + width]:
            nxt.append(idx + width)
        if x > 0 and free[idx - 1]:
            nxt.append(idx - 1)
        if x + 1 < width and free[idx + 1]:
            nxt.append(idx + 1)
        for ni in nxt:
            if ni not in seen:
                seen.add(ni)
                count += 1
                if count >= MAZE_ESCAPE_DEPTH:
                    return True
                queue.append((ni, depth + 1))
    return False


def maze_step(
    player,
    targets,
    enemies,
    blocked,
    power=None,
    speed_ratio=0.95,
    margin=1.0,
    max_cells=16384,
):
    """Generic grid pursuit/escape planner (collect, chase, or flee).

    ``blocked`` is a 2D ``[y][x]`` grid (bool/int; nonzero = wall).
    ``player``, ``targets``, ``power`` and enemy positions are integer
    ``(x, y)`` frame cells. ``enemies`` items are cells or dicts
    ``{"pos": (x, y), "frightened": bool, "speed": float >= 0}``; frightened
    enemies are ignored as threats, and ``speed`` overrides ``speed_ratio``
    (enemy speed relative to our one-cell-per-step speed).

    Candidate collectibles/power cells must be reachable free cells and safe
    along the shortest route: at every route cell our arrival step plus
    ``margin`` must be <= the earliest enemy arrival time (enemy distance /
    speed). A simple 5-tile escape check prefers non-dead-end targets. When
    enemies are within ``MAZE_THREAT_DISTANCE`` cells and a safe power cell is
    reachable, a power cell is preferred; otherwise the nearest safe target is
    chosen. With no safe objective, it flees toward the reachable cell
    maximizing ``min_enemy_eta - our_distance``. Ties prefer the safest first
    neighbor, then deterministic coordinates. Grids are bounded to 128x128 and
    ``max_cells`` (at most 16384). Returns a JSON-safe dict with keys ``step``
    (``[x, y]`` or None), ``target`` (``[x, y]`` or None), ``kind``
    (``target|power|flee|none``), ``safe`` (bool), ``dist`` (int), ``danger``
    (finite float) and ``reason`` (short str). Inputs are never mutated.
    """
    free, width, height = _maze_grid(blocked, max_cells)
    total = width * height
    ratio = _maze_nonneg_number(speed_ratio, "speed_ratio")
    safety_margin = _maze_nonneg_number(margin, "margin")
    player_xy = _maze_single_point(player, width, height, "player")
    target_points = _maze_points(targets, width, height, "target")
    power_points = _maze_points(power, width, height, "power")
    active_enemies = _maze_enemies(enemies, width, height, ratio)

    px, py = player_xy
    pstart = py * width + px
    pdist, parent, first_step, order = _maze_bfs_tree(pstart, free, width, height)

    eta = None
    route_safe = None
    threatened = False
    if active_enemies:
        eta_np = np.full(total, np.inf, dtype=np.float64)
        grouped = {}
        for (ex, ey), speed in active_enemies:
            eidx = ey * width + ex
            prev = grouped.get(eidx)
            if prev is None or speed > prev:
                grouped[eidx] = speed
        for eidx, speed in grouped.items():
            edist = _maze_bfs_dist(eidx, free, width, height)
            darr = np.asarray(edist, dtype=np.float64)
            if speed <= 0.0:
                field = np.where(darr == 0.0, 0.0, np.inf)
            else:
                field = np.where(darr < 0.0, np.inf, darr / speed)
            np.minimum(eta_np, field, out=eta_np)
        eta = eta_np.tolist()
        route_safe = bytearray(total)
        route_safe[pstart] = 1 if (pdist[pstart] + safety_margin <= eta[pstart]) else 0
        for cell in order[1:]:
            if pdist[cell] + safety_margin <= eta[cell] and route_safe[parent[cell]]:
                route_safe[cell] = 1
        min_enemy_steps = None
        for eidx in grouped:
            ex, ey = eidx % width, eidx // width
            step_dist = pdist[eidx]
            if step_dist < 0:
                step_dist = abs(ex - px) + abs(ey - py)
            if min_enemy_steps is None or step_dist < min_enemy_steps:
                min_enemy_steps = step_dist
        threatened = (
            min_enemy_steps is not None
            and float(min_enemy_steps) <= MAZE_THREAT_DISTANCE
        )

    def _eta_at(cell):
        if eta is None:
            return math.inf
        return eta[cell]

    def _danger_at(cell):
        if eta is None:
            return 0.0
        value = eta[cell]
        if not math.isfinite(value):
            return _MAZE_MAX_ETA
        return float(value)

    def _pick_objective(points):
        if not points:
            return None
        candidates = []
        seen = set()
        for tx, ty in points:
            cell = ty * width + tx
            if cell in seen:
                continue
            seen.add(cell)
            if not free[cell]:
                continue
            dist = pdist[cell]
            if dist < 0:
                continue
            if route_safe is not None and not route_safe[cell]:
                continue
            candidates.append((dist, cell))
        if not candidates:
            return None
        candidates.sort()
        best = None
        best_key = None
        best_score = float("inf")
        for dist, cell in candidates:
            if best_key is not None and dist > best_score + 1e-9:
                break
            escape = _maze_escape_ok(cell, free, width, height)
            score = float(dist) + (0.0 if escape else 2.0)
            first = first_step[cell]
            feta = _eta_at(first) if first >= 0 else math.inf
            feta = feta if math.isfinite(feta) else _MAZE_MAX_ETA
            teta = _eta_at(cell)
            teta_key = teta if math.isfinite(teta) else _MAZE_MAX_ETA
            key = (score, -feta, -teta_key, cell)
            if best_key is None or key < best_key:
                best_key = key
                best_score = score
                best = (cell, dist, escape)
        return best

    def _pick_result(pick, kind, reason):
        cell, dist, _escape = pick
        tx, ty = cell % width, cell // width
        if cell == pstart:
            step = None
        else:
            step_cell = first_step[cell]
            step = [int(step_cell % width), int(step_cell // width)]
        return {
            "step": step,
            "target": [int(tx), int(ty)],
            "kind": kind,
            "safe": True,
            "dist": int(dist),
            "danger": float(_danger_at(cell)),
            "reason": reason,
        }

    safe_power = None
    if threatened and power_points:
        safe_power = _pick_objective(power_points)
        if safe_power is not None:
            return _pick_result(safe_power, "power", "safe power-up; enemy nearby")
    safe_target = _pick_objective(target_points) if target_points else None
    if safe_target is not None:
        return _pick_result(safe_target, "target", "nearest safe target")
    if power_points:
        if safe_power is None:
            safe_power = _pick_objective(power_points)
        if safe_power is not None:
            return _pick_result(safe_power, "power", "safe power-up")

    if len(order) <= 1:
        return {
            "step": None,
            "target": None,
            "kind": "none",
            "safe": False,
            "dist": 0,
            "danger": float(_danger_at(pstart)),
            "reason": "no reachable moves",
        }
    if eta is None:
        return {
            "step": None,
            "target": None,
            "kind": "none",
            "safe": False,
            "dist": 0,
            "danger": 0.0,
            "reason": "no reachable safe target",
        }

    best_cell = None
    best_key = None
    for cell in order:
        eta_cell = eta[cell]
        score = (eta_cell if math.isfinite(eta_cell) else _MAZE_MAX_ETA) - pdist[cell]
        first = first_step[cell]
        feta = eta[first] if first >= 0 else math.inf
        feta = feta if math.isfinite(feta) else _MAZE_MAX_ETA
        key = (score, feta, -pdist[cell], -cell)
        if best_key is None or key > best_key:
            best_key = key
            best_cell = cell
    fx, fy = best_cell % width, best_cell // width
    if best_cell == pstart:
        step = None
    else:
        step_cell = first_step[best_cell]
        step = [int(step_cell % width), int(step_cell // width)]
    return {
        "step": step,
        "target": [int(fx), int(fy)],
        "kind": "flee",
        "safe": False,
        "dist": int(pdist[best_cell]),
        "danger": float(_danger_at(best_cell)),
        "reason": "flee to maximize enemy ETA minus our distance",
    }


def bfs_path(start, goal, blocked, width, height):
    """4-neighbor shortest path from ``start`` to ``goal`` on a boolean grid.

    ``blocked`` is indexed ``[y][x]`` and may be bool or 0/1 (any nonzero is
    blocked).  Coordinates are ``(x, y)`` ints.  Returns the list of cells
    including both endpoints, or ``[]`` if unreachable / invalid.  Inputs are
    never mutated.
    """
    width = int(width)
    height = int(height)
    if width <= 0 or height <= 0:
        return []
    if width * height > MAX_BFS_CELLS:
        raise ValueError(
            f"path grid is too large ({height}x{width}); max {MAX_BFS_CELLS} cells"
        )
    grid = np.asarray(blocked)
    if grid.ndim != 2 or grid.shape != (height, width):
        return []
    try:
        sx, sy = int(start[0]), int(start[1])
        gx, gy = int(goal[0]), int(goal[1])
    except (TypeError, IndexError, ValueError):
        return []
    if not (0 <= sx < width and 0 <= sy < height):
        return []
    if not (0 <= gx < width and 0 <= gy < height):
        return []

    flat = np.ascontiguousarray(grid != 0, dtype=np.bool_).reshape(-1).tobytes()
    start_idx = sy * width + sx
    goal_idx = gy * width + gx
    if flat[start_idx] or flat[goal_idx]:
        return []
    if start_idx == goal_idx:
        return [(sx, sy)]

    total = width * height
    parent = [-1] * total
    parent[start_idx] = start_idx
    queue = deque([start_idx])
    popleft = queue.popleft
    append = queue.append
    found = False
    while queue:
        idx = popleft()
        x = idx % width
        y = idx // width
        # Neighbor order: up, down, left, right (deterministic).
        if y > 0:
            ni = idx - width
            if parent[ni] == -1 and not flat[ni]:
                parent[ni] = idx
                if ni == goal_idx:
                    found = True
                    break
                append(ni)
        if y + 1 < height:
            ni = idx + width
            if parent[ni] == -1 and not flat[ni]:
                parent[ni] = idx
                if ni == goal_idx:
                    found = True
                    break
                append(ni)
        if x > 0:
            ni = idx - 1
            if parent[ni] == -1 and not flat[ni]:
                parent[ni] = idx
                if ni == goal_idx:
                    found = True
                    break
                append(ni)
        if x + 1 < width:
            ni = idx + 1
            if parent[ni] == -1 and not flat[ni]:
                parent[ni] = idx
                if ni == goal_idx:
                    found = True
                    break
                append(ni)
    if not found:
        return []

    path = []
    idx = goal_idx
    while idx != start_idx:
        path.append((idx % width, idx // width))
        idx = parent[idx]
    path.append((sx, sy))
    path.reverse()
    return path


# ---------------------------------------------------------------------------
# Template matching
# ---------------------------------------------------------------------------
def _to_gray(image):
    arr = np.asarray(image)
    if arr.ndim == 2:
        return arr.astype(np.float64, copy=False)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        gray = (
            0.299 * arr[..., 0].astype(np.float64)
            + 0.587 * arr[..., 1].astype(np.float64)
            + 0.114 * arr[..., 2].astype(np.float64)
        )
        return gray
    raise ValueError("image/template must be HxW or HxWx3")


def match_template(frame, template, threshold=0.85, region=None):
    """Normalized cross-correlation template match on grayscale.

    Exact FFT-based NCC over the (clipped) search region, returning
    ``{"center": (x, y), "bbox": (x0, y0, x1, y1), "score": float}`` in
    full-frame coordinates for the best match, or ``None`` if no position
    reaches ``threshold`` (or the template is constant / larger than the
    region).
    """
    frame = np.asarray(frame)
    template = np.asarray(template)
    if frame.ndim not in (2, 3):
        raise ValueError("frame must be HxW or HxWx3")
    if template.ndim not in (2, 3):
        raise ValueError("template must be HxW or HxWx3")
    x0, y0, x1, y1 = _clip_region(frame.shape, region)
    if x1 <= x0 or y1 <= y0:
        return None
    roi = frame[y0:y1, x0:x1]
    height, width = roi.shape[:2]
    t_height, t_width = template.shape[:2]
    if t_height < 1 or t_width < 1 or t_height > height or t_width > width:
        return None

    image = _to_gray(roi)
    templ = _to_gray(template)
    templ = templ - templ.mean()
    t_energy = float(np.sum(templ * templ))
    if t_energy <= 1e-12:
        return None

    out_h = height - t_height + 1
    out_w = width - t_width + 1

    # Numerator: cross-correlation sum I[y+u, x+v] * T_zm[u, v].
    # Zero-padding T to the image size makes circular correlation exact for
    # all valid top-left positions (no wrap-around reaches them).
    t_pad = np.zeros((height, width), dtype=np.float64)
    t_pad[:t_height, :t_width] = templ
    spectrum = np.fft.rfft2(image) * np.conj(np.fft.rfft2(t_pad))
    corr = np.fft.irfft2(spectrum, s=(height, width))
    numerator = corr[:out_h, :out_w]

    # Window sums and sums-of-squares via integral images.
    ii = np.zeros((height + 1, width + 1), dtype=np.float64)
    ii[1:, 1:] = image.cumsum(axis=0).cumsum(axis=1)
    ii2 = np.zeros((height + 1, width + 1), dtype=np.float64)
    ii2[1:, 1:] = (image * image).cumsum(axis=0).cumsum(axis=1)
    window_sum = (
        ii[t_height:, t_width:]
        - ii[:-t_height, t_width:]
        - ii[t_height:, :-t_width]
        + ii[:-t_height, :-t_width]
    )
    window_sum2 = (
        ii2[t_height:, t_width:]
        - ii2[:-t_height, t_width:]
        - ii2[t_height:, :-t_width]
        + ii2[:-t_height, :-t_width]
    )
    n = float(t_height * t_width)
    variance = window_sum2 - (window_sum * window_sum) / n
    np.maximum(variance, 0.0, out=variance)
    denom = np.sqrt(variance * t_energy)

    scores = np.zeros_like(numerator)
    np.divide(numerator, denom, out=scores, where=denom > 1e-9)
    np.clip(scores, -1.0, 1.0, out=scores)

    flat_index = int(np.argmax(scores))
    best = float(scores.flat[flat_index])
    if not math.isfinite(best) or best < float(threshold):
        return None
    by, bx = divmod(flat_index, out_w)
    bbox = (x0 + bx, y0 + by, x0 + bx + t_width, y0 + by + t_height)
    center = (
        x0 + bx + (t_width - 1) / 2.0,
        y0 + by + (t_height - 1) / 2.0,
    )
    return {"center": center, "bbox": bbox, "score": best}
