"""Local screen-game autopilot for AirDrive's controller runtime.

Pure numpy helpers plus :func:`autoplay`, which drives the public
``ControllerAPI`` surface from live frames:

* Grid snake (Google Snake's blue snake / red apple / green checkerboard and
  generic grid snakes): dynamically detect the board rectangle, infer the cell
  grid from grid/checker transitions or feature-cell edge alignment (falling
  back to 17x15 mapped over the detected board), detect snake occupancy, head
  and apple, plan with tail-safe BFS plus a flood-fill fallback, turn only near
  cell centers without 180-degree reversals, track apples for score and
  detect/click Play or restart overlays.
* Pong / Breakout: detect paddle and ball blobs, predict and track with held
  left/right keys, and fall back to motion-centroid reaction / a gentle sweep
  when the objects are not recognized.
* ``start_only=True``: find and click the menu/Play button and return promptly.

No TTS, network, filesystem or external process access is used here; all
vision is numpy (via :mod:`airdrive.vision_kit` helpers and local math).
"""
from __future__ import annotations

import math
import time
from collections import deque

import numpy as np

from . import vision_kit

__all__ = [
    "DEFAULT_COLS",
    "DEFAULT_ROWS",
    "autoplay",
    "bfs_grid",
    "cell_center",
    "cell_rect",
    "classify_rgb",
    "detect_apple",
    "detect_ball",
    "detect_board",
    "detect_game",
    "detect_paddle",
    "detect_play_button",
    "detect_snake",
    "extract_theme",
    "flood_reachable",
    "infer_grid",
    "is_centered",
    "motion_centroid",
    "pixel_to_cell",
    "plan_snake_move",
]

DEFAULT_COLS = 17
DEFAULT_ROWS = 15

_DIR_KEY = {
    (1, 0): "right",
    (-1, 0): "left",
    (0, -1): "up",
    (0, 1): "down",
}
_STEPS = ((1, 0), (-1, 0), (0, -1), (0, 1))
_CENTER_TOL = 0.38


# ---------------------------------------------------------------------------
# Small generic helpers
# ---------------------------------------------------------------------------
def _frame(frame) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("frame must be an HxWx3 RGB array")
    return arr


def _clip_rect(shape, rect):
    h, w = int(shape[0]), int(shape[1])
    if rect is None:
        return (0, 0, w, h)
    x0, y0, x1, y1 = (float(v) for v in rect)
    x0 = max(0, min(w, int(round(x0))))
    y0 = max(0, min(h, int(round(y0))))
    x1 = max(0, min(w, int(round(x1))))
    y1 = max(0, min(h, int(round(y1))))
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return (x0, y0, x1, y1)


def _border_color(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    strips = [
        arr[0:min(2, h), :, :3].reshape(-1, 3),
        arr[max(0, h - 2):h, :, :3].reshape(-1, 3),
        arr[:, 0:min(2, w), :3].reshape(-1, 3),
        arr[:, max(0, w - 2):w, :3].reshape(-1, 3),
    ]
    border = np.concatenate([s for s in strips if s.size], axis=0)
    if border.size == 0:
        return np.zeros(3, dtype=np.int16)
    if border.shape[0] > 6000:
        step = max(1, border.shape[0] // 6000)
        border = border[::step]
    return np.rint(np.median(border, axis=0)).astype(np.int16)


def _dist_mask(roi: np.ndarray, rgb, tol: int = 40) -> np.ndarray:
    c = np.asarray(rgb, dtype=np.int16)
    diff = np.abs(roi[..., :3].astype(np.int16) - c)
    return np.max(diff, axis=2) <= int(tol)


def _bg_mask(roi: np.ndarray, bg, tol: int = 22) -> np.ndarray:
    b = np.asarray(bg, dtype=np.int16)
    diff = np.abs(roi[..., :3].astype(np.int16) - b)
    return np.max(diff, axis=2) > int(tol)


def _blue_mask(roi: np.ndarray) -> np.ndarray:
    # uint8 arithmetic with guarded subtractions avoids int16 copies of the
    # full frame (large win at 1280x720).
    r = roi[..., 0]
    g = roi[..., 1]
    b = roi[..., 2]
    return (
        (b >= 105)
        & (b >= r)
        & ((b - r) >= 45)
        & (b >= g)
        & ((b - g) >= 22)
    )


def _red_mask(roi: np.ndarray) -> np.ndarray:
    r = roi[..., 0]
    g = roi[..., 1]
    b = roi[..., 2]
    return (
        (r >= 125)
        & (r >= g)
        & ((r - g) >= 50)
        & (r >= b)
        & ((r - b) >= 50)
    )


def _green_mask(roi: np.ndarray) -> np.ndarray:
    r = roi[..., 0]
    g = roi[..., 1]
    b = roi[..., 2]
    return (
        (g >= 75)
        & (g >= b)
        & ((g - b) >= 28)
        & ((g >= r) | ((r - g) <= 25))
    )


def classify_rgb(rgb) -> str:
    """Coarse color class: ``apple``, ``snake``, ``board``, ``neutral``/``other``."""
    try:
        r, g, b = (float(rgb[0]), float(rgb[1]), float(rgb[2]))
    except (TypeError, ValueError, IndexError):
        return "neutral"
    mx, mn = max(r, g, b), min(r, g, b)
    if mx < 55 or mx - mn < 32:
        return "neutral"
    if r == mx and r >= g * 1.35 and r >= b * 1.35:
        return "apple"
    if b == mx and b >= r * 1.20 and b >= g * 1.02:
        return "snake"
    if g == mx and g >= b * 1.10 and g >= r * 0.85:
        return "board"
    return "other"


# ---------------------------------------------------------------------------
# Grid geometry
# ---------------------------------------------------------------------------
def cell_rect(rect, cols: int, rows: int, cx: int, cy: int):
    """Pixel half-open rectangle of grid cell ``(cx, cy)`` inside ``rect``."""
    x0, y0, x1, y1 = (float(v) for v in rect)
    cw = (x1 - x0) / float(cols)
    ch = (y1 - y0) / float(rows)
    return (x0 + cx * cw, y0 + cy * ch, x0 + (cx + 1) * cw, y0 + (cy + 1) * ch)


def cell_center(rect, cols: int, rows: int, cx: int, cy: int):
    """Pixel center ``(x, y)`` of grid cell ``(cx, cy)``."""
    x0, y0, x1, y1 = cell_rect(rect, cols, rows, cx, cy)
    return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)


def pixel_to_cell(rect, cols: int, rows: int, x: float, y: float):
    """Grid cell containing pixel ``(x, y)`` (clamped to the grid)."""
    x0, y0, x1, y1 = (float(v) for v in rect)
    cw = max(1e-9, (x1 - x0) / float(cols))
    ch = max(1e-9, (y1 - y0) / float(rows))
    cx = int(math.floor((float(x) - x0) / cw))
    cy = int(math.floor((float(y) - y0) / ch))
    cx = max(0, min(int(cols) - 1, cx))
    cy = max(0, min(int(rows) - 1, cy))
    return (cx, cy)


def is_centered(frac_x: float, frac_y: float, tol: float = _CENTER_TOL) -> bool:
    """True when a head position lies near the center of its cell."""
    return abs(float(frac_x) - 0.5) <= float(tol) and abs(float(frac_y) - 0.5) <= float(tol)


# ---------------------------------------------------------------------------
# Board / theme / grid detection
# ---------------------------------------------------------------------------
def detect_board(frame, region=None):
    """Find the largest board-like rectangular colored region.

    Returns ``{"rect": (x0, y0, x1, y1), "area": int, ...}`` or ``None``.
    Green-ish regions (snake checkerboards / lawns) are preferred, but a large
    high-fill rectangle of any board color is accepted.
    """
    arr = _frame(frame)
    h, w = arr.shape[:2]
    rx0, ry0, rx1, ry1 = _clip_rect(arr.shape, region)
    if rx1 - rx0 < 8 or ry1 - ry0 < 8:
        return None
    roi = arr[ry0:ry1, rx0:rx1, :3]
    if roi.size == 0:
        return None
    rw = rx1 - rx0
    rh = ry1 - ry0
    bg = _border_color(roi)

    def _accept(c, fill, gf):
        bx0, by0, bx1, by1 = c["bbox"]
        cw = bx1 - bx0
        ch = by1 - by0
        if cw < 0.12 * rw or ch < 0.12 * rh:
            return None
        aspect = cw / max(1.0, float(ch))
        if aspect < 0.35 or aspect > 3.2:
            return None
        rect_area = float(cw * ch)
        if rect_area <= 0:
            return None
        fill = float(c["area"]) / rect_area
        if fill < 0.40:
            return None
        # A huge low-green region is usually the page/canvas background rather
        # than the board itself.
        if rect_area > 0.45 * rw * rh and gf < 0.35:
            return None
        return (c, fill, gf)

    # 0) Fast green board masks. The bright checkerboard pass runs first so a
    #    dark page/header/background (Google Snake header/border) is not merged
    #    into the board rectangle; the broader pass handles dark boards.
    r_ch = roi[..., 0]
    g_ch = roi[..., 1]
    b_ch = roi[..., 2]
    fast_masks = (
        (
            (g_ch >= 160)
            & (r_ch >= 120)
            & ((g_ch - r_ch) >= 15)
            & ((g_ch - b_ch) >= 70)
            & (b_ch < 135)
        ),
        (g_ch >= 135) & (g_ch >= r_ch) & ((g_ch - b_ch) >= 45),
    )
    for bmask_fast in fast_masks:
      if bmask_fast.any():
        fcomps = vision_kit.connected_components(
            bmask_fast,
            min_area=max(48, int(0.008 * roi.shape[0] * roi.shape[1])),
            max_components=8,
        )
        best = None
        best_score = 0.0
        for c in fcomps:
            bx0, by0, bx1, by1 = c["bbox"]
            sub = roi[by0:by1:4, bx0:bx1:4]
            gf = float(np.mean(_green_mask(sub))) if sub.size else 0.0
            if gf < 0.55:
                continue
            got = _accept(c, 0.0, gf)
            if got is None:
                continue
            cc, fill, gf = got
            score = float(cc["area"]) * (0.5 + fill) * (1.0 + 4.0 * gf)
            if score > best_score:
                best_score = score
                best = (cc, fill, gf)
        if best is not None:
            c, fill, gf = best
            bx0, by0, bx1, by1 = c["bbox"]
            rect = (rx0 + bx0, ry0 + by0, rx0 + bx1, ry0 + by1)
            return {
                "rect": rect,
                "bbox": rect,
                "area": int(c["area"]),
                "fill": round(float(fill), 3),
                "green_fraction": round(float(gf), 3),
                "bg": tuple(int(v) for v in bg),
            }

    # 1) Bright green board-color mask: independent of page/browser chrome and
    #    works for Google Snake's checkerboard and generic green grid boards.
    colors = vision_kit.top_colors(roi, count=10, quantize=16)
    bright_cols = []
    for rgb, frac in colors:
        if frac < 0.004:
            continue
        if classify_rgb(rgb) != "board":
            continue
        if max(rgb) >= 135 and rgb[1] >= 125:
            bright_cols.append(rgb)
            if len(bright_cols) >= 3:
                break
    if bright_cols:
        bmask = np.zeros(roi.shape[:2], dtype=bool)
        for rgb in bright_cols:
            bmask |= _dist_mask(roi, rgb, 34)
        if bmask.any():
            bcomps = vision_kit.connected_components(
                bmask, min_area=max(48, int(0.008 * bmask.size)), max_components=8
            )
            best = None
            best_score = 0.0
            for c in bcomps:
                bx0, by0, bx1, by1 = c["bbox"]
                sub = roi[by0:by1:4, bx0:bx1:4]
                gf = float(np.mean(_green_mask(sub))) if sub.size else 0.0
                if gf < 0.55:
                    continue
                got = _accept(c, 0.0, gf)
                if got is None:
                    continue
                cc, fill, gf = got
                score = float(cc["area"]) * (0.5 + fill) * (1.0 + 4.0 * gf)
                if score > best_score:
                    best_score = score
                    best = (cc, fill, gf)
            if best is not None:
                c, fill, gf = best
                bx0, by0, bx1, by1 = c["bbox"]
                rect = (rx0 + bx0, ry0 + by0, rx0 + bx1, ry0 + by1)
                return {
                    "rect": rect,
                    "bbox": rect,
                    "area": int(c["area"]),
                    "fill": round(float(fill), 3),
                    "green_fraction": round(float(gf), 3),
                    "bg": tuple(int(v) for v in bg),
                }

    # 2) Non-background component (works for non-green / custom board themes).
    mask = _bg_mask(roi, bg, 22)
    found = None
    if mask.any():
        min_area = max(48, int(0.002 * mask.size))
        comps = vision_kit.connected_components(mask, min_area=min_area, max_components=12)
        best = None
        best_score = 0.0
        for c in comps:
            bx0, by0, bx1, by1 = c["bbox"]
            sub = roi[by0:by1:4, bx0:bx1:4]
            gf = float(np.mean(_green_mask(sub))) if sub.size else 0.0
            got = _accept(c, 0.0, gf)
            if got is None:
                continue
            cc, fill, gf = got
            score = float(cc["area"]) * (0.5 + fill) * (1.0 + 4.0 * gf)
            if score > best_score:
                best_score = score
                best = (cc, fill, gf)
        found = best

    # 3) Dominant-color background (handles a mixed chrome/page border where
    #    the border median is not the page background).
    if found is None and colors:
        for rgb, frac in colors[:3]:
            if frac < 0.10:
                continue
            dbg = np.asarray(rgb, dtype=np.int16)
            dmask = _bg_mask(roi, dbg, 22)
            if not dmask.any():
                continue
            comps = vision_kit.connected_components(
                dmask, min_area=max(48, int(0.002 * dmask.size)), max_components=10
            )
            best = None
            best_score = 0.0
            for c in comps:
                bx0, by0, bx1, by1 = c["bbox"]
                sub = roi[by0:by1:4, bx0:bx1:4]
                gf = float(np.mean(_green_mask(sub))) if sub.size else 0.0
                got = _accept(c, 0.0, gf)
                if got is None:
                    continue
                cc, fill, gf = got
                score = float(cc["area"]) * (0.5 + fill) * (1.0 + 4.0 * gf)
                if score > best_score:
                    best_score = score
                    best = (cc, fill, gf)
            if best is not None:
                found = best
                break

    if found is None:
        gmask = _green_mask(roi)
        if gmask.any():
            gcomps = vision_kit.connected_components(
                gmask, min_area=max(48, int(0.01 * gmask.size)), max_components=6
            )
            best = None
            best_score = 0.0
            for c in gcomps:
                bx0, by0, bx1, by1 = c["bbox"]
                sub = roi[by0:by1:4, bx0:bx1:4]
                gf = float(np.mean(_green_mask(sub))) if sub.size else 0.0
                got = _accept(c, 0.0, gf)
                if got is None:
                    continue
                cc, fill, gf = got
                score = float(cc["area"]) * (0.5 + fill) * (1.0 + 4.0 * gf)
                if score > best_score:
                    best_score = score
                    best = (cc, fill, gf)
            found = best
    if found is None:
        return None
    c, fill, gf = found
    bx0, by0, bx1, by1 = c["bbox"]
    rect = (rx0 + bx0, ry0 + by0, rx0 + bx1, ry0 + by1)
    return {
        "rect": rect,
        "bbox": rect,
        "area": int(c["area"]),
        "fill": round(float(fill), 3),
        "green_fraction": round(float(gf), 3),
        "bg": tuple(int(v) for v in bg),
    }


def extract_theme(frame, rect):
    """Infer board base/shades and snake/apple colors inside ``rect``."""
    arr = _frame(frame)
    x0, y0, x1, y1 = _clip_rect(arr.shape, rect)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return {
            "board_base": (0, 0, 0),
            "board_colors": [],
            "snake_colors": [],
            "snake_color": None,
            "apple_color": None,
            "colors": [],
        }
    roi = arr[y0:y1, x0:x1, :3]
    colors = vision_kit.top_colors(roi, count=10, quantize=16)
    board_base = tuple(int(v) for v in colors[0][0]) if colors else (0, 0, 0)
    board_colors: list[tuple[int, int, int]] = []
    snake_colors: list[tuple[int, int, int]] = []
    apple_colors: list[tuple[int, int, int]] = []
    for rgb, frac in colors:
        rgb_t = tuple(int(v) for v in rgb)
        cls = classify_rgb(rgb_t)
        if cls == "snake" and frac >= 0.0002:
            snake_colors.append(rgb_t)
        elif cls == "apple" and frac >= 0.00008:
            apple_colors.append(rgb_t)
        elif cls == "board" and frac >= 0.03:
            board_colors.append(rgb_t)
    if not board_colors and colors:
        board_colors.append(board_base)
        if len(colors) > 1 and colors[1][1] >= 0.10:
            c0 = np.asarray(colors[0][0], dtype=np.int16)
            c1 = np.asarray(colors[1][0], dtype=np.int16)
            if int(np.max(np.abs(c0 - c1))) <= 64:
                board_colors.append(tuple(int(v) for v in colors[1][0]))
    if not snake_colors:
        # Generic fallback: first saturated non-apple feature color.  A
        # classic green snake on a dark board is allowed even though the same
        # green class also describes green board themes; a second checkerboard
        # shade close to the green board base is still skipped.
        base_cls = classify_rgb(board_base)
        base_arr = np.asarray(board_base, dtype=np.int16)
        for rgb, frac in colors[1:]:
            rgb_t = tuple(int(v) for v in rgb)
            if frac < 0.00015 or frac > 0.45:
                continue
            cls = classify_rgb(rgb_t)
            if cls == "apple":
                continue
            if max(rgb_t) - min(rgb_t) < 28:
                continue
            if cls == "board":
                close_to_base = int(
                    np.max(np.abs(np.asarray(rgb_t, dtype=np.int16) - base_arr))
                ) <= 70
                if base_cls == "board" and close_to_base:
                    continue
            snake_colors.append(rgb_t)
            break
    return {
        "board_base": board_base,
        "board_colors": board_colors,
        "snake_colors": snake_colors,
        "snake_color": snake_colors[0] if snake_colors else None,
        "apple_color": apple_colors[0] if apple_colors else None,
        "colors": colors,
    }


def _estimate_axis(centers, center_w, edges, edge_w, length: float,
                   min_cells: int, max_cells: int):
    """Estimate cell count along one axis from feature centers + bbox edges.

    Feature blob centers on a real grid sit near cell centers (half-integer
    multiples of the cell size), while contiguous feature edges sit near cell
    boundaries (integer multiples).  A small per-cell complexity cost stops
    fine grids from winning by aliasing dense boundaries.
    """
    if not edges and not centers:
        return None
    total_cw = float(sum(center_w))
    total_ew = float(sum(edge_w))
    best_n = None
    best_score = 1e9
    best_resid = 1e9
    for n in range(int(min_cells), int(max_cells) + 1):
        cell = length / float(n)
        if cell < 4.0:
            break
        c_acc = 0.0
        if total_cw > 0.0:
            for e, wt in zip(centers, center_w):
                u = float(e) / cell
                err = abs(u - 0.5 - round(u - 0.5))
                c_acc += wt * err
            c_err = c_acc / total_cw
        else:
            c_err = 0.0
        e_acc = 0.0
        if total_ew > 0.0:
            for e, wt in zip(edges, edge_w):
                nearest = round(float(e) / cell) * cell
                e_acc += wt * abs(float(e) - nearest) / cell
            e_err = e_acc / total_ew
        else:
            e_err = 0.0
        if total_cw > 0.0 and total_ew > 0.0:
            resid = 0.62 * c_err + 0.38 * e_err
        else:
            resid = c_err if total_cw > 0.0 else e_err
        score = resid + 0.005 * n
        if score < best_score:
            best_score = score
            best_n = n
            best_resid = resid
    if best_n is None or best_resid > 0.28:
        return None
    return int(best_n)


def infer_grid(frame, rect, min_cols: int = 3, max_cols: int = 48,
               min_rows: int = 3, max_rows: int = 48):
    """Infer ``cols``/``rows`` for the board ``rect``.

    Tries a regular grid/checker transition detector first, then aligns the
    pixel edges of board features (snake/apple blobs) to candidate cell
    boundaries, and finally falls back to 17x15 mapped over ``rect``.
    """
    arr = _frame(frame)
    x0, y0, x1, y1 = _clip_rect(arr.shape, rect)
    W = x1 - x0
    H = y1 - y0
    if W < 6 or H < 6:
        return {
            "cols": DEFAULT_COLS,
            "rows": DEFAULT_ROWS,
            "cell_w": max(1.0, W / DEFAULT_COLS),
            "cell_h": max(1.0, H / DEFAULT_ROWS),
            "source": "fallback",
            "confidence": 0.0,
        }
    roi = arr[y0:y1, x0:x1, :3]
    theme = extract_theme(arr, (x0, y0, x1, y1))
    base = np.asarray(theme["board_base"], dtype=np.int16)
    diff = np.max(np.abs(roi.astype(np.int16) - base), axis=2)
    feat = diff > 38
    for bc in theme.get("board_colors", []):
        if tuple(bc) != tuple(theme["board_base"]):
            feat &= ~_dist_mask(roi, bc, 30)
    fcols = frows = None
    if feat.any():
        fcomps = vision_kit.connected_components(
            feat,
            min_area=max(8, int(0.00005 * W * H)),
            max_components=32,
        )
        if fcomps:
            cx_l, cx_w, cy_l, cy_w = [], [], [], []
            ex, wx, ey, wy = [], [], [], []
            for c in fcomps:
                bx0, by0, bx1, by1 = c["bbox"]
                if bx1 - bx0 < 2 or by1 - by0 < 2:
                    continue
                area = float(max(1, c["area"]))
                wt = math.sqrt(area)
                # Center votes: smaller compact blobs (single cells/apple)
                # are reliable cell-center markers; long snakes count less.
                cwt = 1.0 / math.sqrt(area)
                cx_l.append((bx0 + bx1) / 2.0)
                cx_w.append(cwt)
                cy_l.append((by0 + by1) / 2.0)
                cy_w.append(cwt)
                ex.extend((bx0, bx1))
                wx.extend((wt, wt))
                ey.extend((by0, by1))
                wy.extend((wt, wt))
            fcols = _estimate_axis(
                cx_l, cx_w, ex, wx, float(W), min_cols, max_cols
            )
            frows = _estimate_axis(
                cy_l, cy_w, ey, wy, float(H), min_rows, max_rows
            )
            if fcols and frows:
                cw = W / float(fcols)
                ch = H / float(frows)
                if 0.62 <= cw / max(1e-9, ch) <= 1.60:
                    return {
                        "cols": int(fcols),
                        "rows": int(frows),
                        "cell_w": cw,
                        "cell_h": ch,
                        "source": "blob_edges",
                        "confidence": 0.5,
                    }
                # Implausible cell aspect (e.g. one long snake blob dominating
                # rows) - discard and use checker/grid or the 17x15 fallback.
                fcols = frows = None

    # Regular grid / checker transitions (useful when features are sparse or
    # absent); used only for axes the feature alignment could not estimate.
    dcols = drows = None
    dconf = 0.0
    try:
        dg = vision_kit.detect_grid(
            arr, (x0, y0, x1, y1), min_cell=6.0, max_cols=max_cols, max_rows=max_rows
        )
    except Exception:
        dg = None
    if dg is not None:
        dcols = int(dg.get("cols") or 0) or None
        drows = int(dg.get("rows") or 0) or None
        dconf = float(dg.get("confidence") or 0.0)
        if not (min_cols <= (dcols or 0) <= max_cols and dconf >= 0.10):
            dcols = None
        if not (min_rows <= (drows or 0) <= max_rows):
            drows = None
        if dcols and drows:
            cw = W / float(dcols)
            ch = H / float(drows)
            if not (0.55 <= cw / max(1e-9, ch) <= 1.8):
                dcols = drows = None

    cols = fcols or dcols or DEFAULT_COLS
    rows = frows or drows or DEFAULT_ROWS
    if fcols and frows:
        source = "blob_edges"
        conf = 0.5
    elif (fcols or frows) or (dcols or drows):
        source = "mixed" if ((fcols and not frows) or (frows and not fcols)) else "grid"
        conf = max(0.35 if (fcols or frows) else 0.0, dconf)
    else:
        source = "fallback"
        conf = 0.0
    return {
        "cols": int(cols),
        "rows": int(rows),
        "cell_w": W / float(cols),
        "cell_h": H / float(rows),
        "source": source,
        "confidence": conf,
    }


# ---------------------------------------------------------------------------
# Snake detection
# ---------------------------------------------------------------------------
def _snake_mask(roi: np.ndarray, theme) -> np.ndarray:
    mask = _blue_mask(roi)
    if theme:
        for color in theme.get("snake_colors", []) or []:
            # Blue snake colors are already covered by the fast blue mask;
            # only generic non-blue themes need the per-color distance mask.
            if classify_rgb(color) == "snake":
                continue
            mask |= _dist_mask(roi, color, 42)
    return mask


def _grid_components(occupied: np.ndarray):
    h, w = occupied.shape
    seen = np.zeros_like(occupied, dtype=bool)
    out = []
    ys, xs = np.nonzero(occupied)
    for y, x in zip(ys.tolist(), xs.tolist()):
        if seen[y, x]:
            continue
        stack = [(x, y)]
        seen[y, x] = True
        cells = []
        while stack:
            cx, cy = stack.pop()
            cells.append((cx, cy))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h and occupied[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((nx, ny))
        out.append(cells)
    return out


def detect_apple(frame, rect, cols: int, rows: int, theme=None):
    """Locate the red apple inside the board; returns cell/center/bbox or None."""
    arr = _frame(frame)
    x0, y0, x1, y1 = _clip_rect(arr.shape, rect)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    roi = arr[y0:y1, x0:x1, :3]
    mask = _red_mask(roi)
    if not mask.any() and theme and theme.get("apple_color") is not None:
        mask = _dist_mask(roi, theme["apple_color"], 42)
    if not mask.any():
        return None
    cell_area = ((x1 - x0) / float(cols)) * ((y1 - y0) / float(rows))
    min_area = max(3, int(cell_area * 0.015))
    ys, xs = np.nonzero(mask)
    if ys.size < min_area:
        return None
    cx = float(xs.mean())
    cy = float(ys.mean())
    gx, gy = pixel_to_cell((x0, y0, x1, y1), cols, rows, x0 + cx, y0 + cy)
    return {
        "cell": (int(gx), int(gy)),
        "center": (float(x0 + cx), float(y0 + cy)),
        "area": int(ys.size),
        "bbox": (
            x0 + int(xs.min()),
            y0 + int(ys.min()),
            x0 + int(xs.max()) + 1,
            y0 + int(ys.max()) + 1,
        ),
    }


def detect_snake(frame, rect, cols: int, rows: int, theme=None,
                 prev_head=None, prev_heading=None):
    """Detect snake cells, head, tail and heading from connected occupancy.

    Head selection uses a distinct head color/variant when present, otherwise
    endpoint geometry plus eye contrast and temporal continuity (``prev_head``),
    never a fixed initial direction.
    """
    arr = _frame(frame)
    x0, y0, x1, y1 = _clip_rect(arr.shape, rect)
    W = x1 - x0
    H = y1 - y0
    if W < 4 or H < 4:
        return None
    roi = arr[y0:y1, x0:x1, :3]
    if theme is None:
        theme = extract_theme(arr, (x0, y0, x1, y1))
    mask = _snake_mask(roi, theme)
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    cw = W / float(cols)
    ch = H / float(rows)
    cell_area = max(1e-9, cw * ch)
    gx_all = np.minimum(cols - 1, (xs / cw).astype(np.int32))
    gy_all = np.minimum(rows - 1, (ys / ch).astype(np.int32))
    flat_all = gy_all * cols + gx_all
    counts = np.bincount(flat_all, minlength=cols * rows).reshape(rows, cols)
    frac = counts.astype(np.float32) / np.float32(cell_area)
    occupied = frac >= 0.28
    if not occupied.any():
        occupied = frac >= 0.15
        if not occupied.any():
            return None
    comps = _grid_components(occupied)
    if not comps:
        return None
    comp = max(comps, key=len)
    cell_set = set(comp)

    # Distinct head shade/variant within the snake mask.
    head_color_cell = None
    if ys.size:
        pix = roi[ys, xs]
        step = max(1, pix.shape[0] // 4000)
        dom = np.rint(np.median(pix[::step].astype(np.int16), axis=0)).astype(np.int16)
        is_variant = np.max(
            np.abs(pix.astype(np.int16) - dom.astype(np.int16)), axis=1
        ) > 36
        if is_variant.any():
            vcounts = np.bincount(
                flat_all[is_variant], minlength=cols * rows
            ).reshape(rows, cols)
            vfrac = vcounts.astype(np.float32) / np.float32(cell_area)
            high = np.argwhere(vfrac >= 0.30)
            if 1 <= int(high.shape[0]) <= 2:
                iy, ix = np.unravel_index(int(np.argmax(vfrac)), vfrac.shape)
                if vfrac[iy, ix] >= 0.30 and (int(ix), int(iy)) in cell_set:
                    head_color_cell = (int(ix), int(iy))

    degrees = {}
    for c in comp:
        cx, cy = c
        degrees[c] = sum(
            1
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
            if (cx + dx, cy + dy) in cell_set
        )
    endpoints = [c for c in comp if degrees[c] <= 1]
    head = None
    if len(comp) == 1:
        head = comp[0]
    elif head_color_cell is not None:
        head = head_color_cell
    else:
        eps = endpoints if endpoints else list(comp)
        if prev_head is not None:
            px = int(prev_head[0])
            py = int(prev_head[1])
            ph = (px, py)
            if ph in eps:
                # The old head is still an endpoint.  Normally the snake has
                # not moved yet; for a 2-cell snake the body has two adjacent
                # endpoints, so use the known heading to tell whether the head
                # advanced into the other cell since the previous observation.
                head = ph
                if len(eps) == 2 and prev_heading is not None:
                    other = eps[0] if eps[1] == ph else eps[1]
                    want = (int(prev_heading[0]), int(prev_heading[1]))
                    if (other[0] - px, other[1] - py) == want:
                        head = other
            elif ph in cell_set:
                adj = [
                    c for c in eps
                    if abs(c[0] - px) + abs(c[1] - py) == 1
                ]
                if adj:
                    if prev_heading is not None:
                        want = (int(prev_heading[0]), int(prev_heading[1]))
                        aligned = [
                            c for c in adj
                            if (c[0] - px, c[1] - py) == want
                        ]
                        if aligned:
                            adj = aligned
                    head = adj[0]
                else:
                    head = min(
                        eps,
                        key=lambda c: (abs(c[0] - px) + abs(c[1] - py), c[1], c[0]),
                    )
            else:
                # Old head cell is gone (e.g., length-1 move or a turn that
                # removed it): pick the endpoint adjacent/closest to it.
                adj = [
                    c for c in eps
                    if abs(c[0] - px) + abs(c[1] - py) == 1
                ]
                if adj:
                    if prev_heading is not None:
                        want = (int(prev_heading[0]), int(prev_heading[1]))
                        aligned = [
                            c for c in adj
                            if (c[0] - px, c[1] - py) == want
                        ]
                        if aligned:
                            adj = aligned
                    head = adj[0]
                else:
                    head = min(
                        eps,
                        key=lambda c: (abs(c[0] - px) + abs(c[1] - py), c[1], c[0]),
                    )
        elif len(eps) == 1:
            head = eps[0]
        else:
            cw = W / float(cols)
            ch = H / float(rows)

            def _eye(c):
                gx, gy = c
                px0 = int(round(gx * cw))
                py0 = int(round(gy * ch))
                px1 = int(round((gx + 1) * cw))
                py1 = int(round((gy + 1) * ch))
                sub = roi[py0:py1, px0:px1]
                if sub.size == 0:
                    return 0
                white = sub.min(axis=2) >= 180
                black = sub.max(axis=2) <= 62
                return int(np.sum(white | black))

            head = max(eps, key=lambda c: (_eye(c), c[1], c[0]))
    if head is None:
        return None

    # Heading: prefer measured head motion, then the head's neck neighbor.
    heading = None
    if prev_head is not None:
        ph = (int(prev_head[0]), int(prev_head[1]))
        if ph != head and abs(head[0] - ph[0]) + abs(head[1] - ph[1]) == 1:
            heading = (head[0] - ph[0], head[1] - ph[1])
    if heading is None:
        neck = [
            c for c in comp
            if c != head and abs(c[0] - head[0]) + abs(c[1] - head[1]) == 1
        ]
        if neck:
            if prev_heading is not None and len(neck) > 1:
                want = (int(prev_heading[0]), int(prev_heading[1]))
                aligned = [
                    c for c in neck
                    if (head[0] - c[0], head[1] - c[1]) == want
                ]
                if aligned:
                    neck = aligned
            n = neck[0]
            heading = (head[0] - n[0], head[1] - n[1])

    # Tail for tail-safe planning only when the body is a clean path
    # (exactly head + one other endpoint).
    tail = None
    if len(comp) > 1 and endpoints and head in endpoints and len(endpoints) == 2:
        other = endpoints[0] if endpoints[1] == head else endpoints[1]
        if other != head:
            tail = other

    # Head pixel position and fractional offset inside its cell.
    gx, gy = head
    in_head = (gx_all == gx) & (gy_all == gy)
    if in_head.any():
        hx = float(xs[in_head].mean()) + 0.5
        hy = float(ys[in_head].mean()) + 0.5
    else:
        hx = (gx + 0.5) * cw
        hy = (gy + 0.5) * ch
    fx = (hx - gx * cw) / max(1e-9, cw)
    fy = (hy - gy * ch) / max(1e-9, ch)

    return {
        "cells": comp,
        "cell_set": cell_set,
        "head": head,
        "tail": tail,
        "heading": heading,
        "endpoints": endpoints,
        "head_center": (x0 + hx, y0 + hy),
        "head_frac": (fx, fy),
        "length": len(comp),
    }


# ---------------------------------------------------------------------------
# Snake planning
# ---------------------------------------------------------------------------
def bfs_grid(start, goal, blocked, width: int, height: int):
    """BFS path (including both endpoints) over ``blocked[y][x]``; ``[]`` if none."""
    width = int(width)
    height = int(height)
    b = np.asarray(blocked, dtype=bool)
    if b.shape != (height, width):
        return []
    sx, sy = int(start[0]), int(start[1])
    gx, gy = int(goal[0]), int(goal[1])
    if not (0 <= sx < width and 0 <= sy < height and 0 <= gx < width and 0 <= gy < height):
        return []
    if b[sy, sx] or b[gy, gx]:
        return []
    if (sx, sy) == (gx, gy):
        return [(sx, sy)]
    parent = np.full((height, width), -1, dtype=np.int32)
    parent[sy, sx] = sy * width + sx
    q = deque([(sx, sy)])
    while q:
        x, y = q.popleft()
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            if b[ny, nx] or parent[ny, nx] != -1:
                continue
            parent[ny, nx] = y * width + x
            if (nx, ny) == (gx, gy):
                path = [(nx, ny)]
                cx, cy = x, y
                while (cx, cy) != (sx, sy):
                    path.append((cx, cy))
                    idx = int(parent[cy, cx])
                    cx, cy = idx % width, idx // width
                path.append((sx, sy))
                path.reverse()
                return path
            q.append((nx, ny))
    return []


def flood_reachable(start, blocked, width: int, height: int) -> int:
    """Number of free cells reachable from ``start`` (inclusive)."""
    width = int(width)
    height = int(height)
    b = np.asarray(blocked, dtype=bool)
    if b.shape != (height, width):
        return 0
    sx, sy = int(start[0]), int(start[1])
    if not (0 <= sx < width and 0 <= sy < height) or b[sy, sx]:
        return 0
    seen = np.zeros_like(b, dtype=bool)
    seen[sy, sx] = True
    q = deque([(sx, sy)])
    count = 0
    while q:
        x, y = q.popleft()
        count += 1
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and not b[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                q.append((nx, ny))
    return count


def plan_snake_move(head, body_cells, apple, prev_dir, width: int, height: int, tail=None):
    """Choose the next direction ``(dx, dy)`` for a grid snake.

    Uses tail-safe BFS toward the apple, falls back to tail-blocked BFS and
    then to a flood-fill reachability comparison.  Never reverses into the
    neck, never enters a wall, and keeps a safe flood area whenever possible.
    """
    try:
        head = (int(head[0]), int(head[1]))
    except (TypeError, IndexError, ValueError):
        return None
    if not (0 <= head[0] < int(width) and 0 <= head[1] < int(height)):
        return None
    body = set()
    for c in body_cells or ():
        try:
            cx, cy = int(c[0]), int(c[1])
        except (TypeError, IndexError, ValueError):
            continue
        if 0 <= cx < width and 0 <= cy < height:
            body.add((cx, cy))
    body.add(head)
    tail_cell = None
    if tail is not None:
        try:
            tc = (int(tail[0]), int(tail[1]))
            if tc != head and tc in body:
                tail_cell = tc
        except (TypeError, IndexError, ValueError):
            tail_cell = None
    apple_cell = None
    if apple is not None:
        try:
            ax, ay = int(apple[0]), int(apple[1])
            if 0 <= ax < width and 0 <= ay < height:
                apple_cell = (ax, ay)
        except (TypeError, IndexError, ValueError):
            apple_cell = None
    reverse = None
    if prev_dir is not None:
        try:
            reverse = (-int(prev_dir[0]), -int(prev_dir[1]))
        except (TypeError, IndexError, ValueError):
            reverse = None

    def _blocked_grid(tail_free: bool):
        grid = np.zeros((height, width), dtype=bool)
        for x, y in body:
            if (x, y) == head:
                continue
            if tail_free and tail_cell is not None and (x, y) == tail_cell:
                continue
            grid[y, x] = True
        return grid

    def _legal(nxt):
        x, y = nxt
        if not (0 <= x < width and 0 <= y < height):
            return False
        if reverse is not None and (x, y) == (head[0] + reverse[0], head[1] + reverse[1]):
            return False
        if (x, y) == apple_cell:
            return (x, y) not in body
        if (x, y) in body:
            if tail_cell is None or (x, y) != tail_cell:
                return False
        return True

    def _simulate(nxt):
        eating = apple_cell is not None and nxt == apple_cell
        new_body = set(body)
        if not eating and tail_cell is not None:
            new_body.discard(tail_cell)
        new_body.add(nxt)
        grid = np.zeros((height, width), dtype=bool)
        for x, y in new_body:
            if 0 <= x < width and 0 <= y < height:
                grid[y, x] = True
        grid[nxt[1], nxt[0]] = False
        free = flood_reachable(nxt, grid, width, height)
        return free

    # 1) Tail-safe BFS toward the apple.
    bfs_next = None
    if apple_cell is not None and apple_cell != head:
        for tail_free in (True, False):
            if tail_free and tail_cell is None:
                continue
            blocked = _blocked_grid(tail_free)
            path = bfs_grid(head, apple_cell, blocked, width, height)
            if len(path) >= 2:
                cand = path[1]
                if _legal(cand):
                    bfs_next = cand
                    break

    legal = []
    for dx, dy in _STEPS:
        nxt = (head[0] + dx, head[1] + dy)
        if not _legal(nxt):
            continue
        free = _simulate(nxt)
        dist = (
            abs(nxt[0] - apple_cell[0]) + abs(nxt[1] - apple_cell[1])
            if apple_cell is not None
            else 0
        )
        legal.append(
            {
                "dir": (dx, dy),
                "nxt": nxt,
                "free": free,
                "len": len(body) + (1 if apple_cell is not None and nxt == apple_cell else 0),
                "dist": dist,
            }
        )
    if not legal:
        return None
    if bfs_next is not None:
        for item in legal:
            if item["nxt"] == bfs_next and item["free"] >= min(item["len"], 3):
                return item["dir"]
    # Prefer moves that keep at least the snake's body length reachable.
    safe = [it for it in legal if it["free"] >= it["len"]]
    pool = safe if safe else legal
    if bfs_next is not None:
        for it in pool:
            if it["nxt"] == bfs_next:
                return it["dir"]
    if safe:
        # Survive first: maximize guaranteed room, then close distance.
        pool.sort(key=lambda it: (-it["free"], it["dist"]))
    else:
        pool.sort(key=lambda it: (-it["free"], it["dist"]))
    return pool[0]["dir"]


# ---------------------------------------------------------------------------
# Play button / menu detection
# ---------------------------------------------------------------------------
def detect_play_button(frame, exclude=None, fast: bool = False):
    """Find a compact button-shaped colored blob (Play/Start/Play again).

    Color-cluster blobs are tried first so a page/browser background with a
    mixed border cannot swallow the button; a non-background component pass
    remains as a fallback for neutral/white buttons on a uniform background.
    Large frames are sampled 2x for speed; returned coordinates are always in
    the original frame space.  ``label`` is the fraction of bright/white icon
    or label pixels inside the button.
    """
    arr0 = _frame(frame)
    h0, w0 = arr0.shape[:2]
    if fast and h0 * w0 > 350_000:
        factor = 3
    elif fast and h0 * w0 > 140_000:
        factor = 2
    elif h0 * w0 > 420_000:
        factor = 2
    else:
        factor = 1
    arr = arr0[::factor, ::factor] if factor > 1 else arr0
    h, w = arr.shape[:2]
    min_area = max(24, int(0.00008 * h * w))
    ex = None
    if exclude is not None:
        ex0, ey0, ex1, ey1 = _clip_rect((h0, w0), exclude)
        if ex1 > ex0 and ey1 > ey0:
            ex = (ex0 // factor, ey0 // factor, ex1 // factor, ey1 // factor)
    best = None
    best_score = 0.0
    candidates: list[dict[str, Any]] = []

    def _consider(c):
        nonlocal best, best_score
        bx0, by0, bx1, by1 = c["bbox"]
        cw = bx1 - bx0
        ch = by1 - by0
        if cw <= 0 or ch <= 0:
            return
        if ex is not None:
            cx0 = (bx0 + bx1) / 2.0
            cy0 = (by0 + by1) / 2.0
            if ex[0] <= cx0 <= ex[2] and ex[1] <= cy0 <= ex[3]:
                return
        aspect = cw / float(ch)
        if not (1.35 <= aspect <= 8.5):
            return
        if cw < max(18.0, 0.025 * w) or cw > 0.42 * w:
            return
        if ch < max(10.0, 0.018 * h) or ch > 0.16 * h:
            return
        fill = float(c["area"]) / float(cw * ch)
        if fill < 0.45:
            return
        sub = arr[by0:by1, bx0:bx1, :3]
        if sub.size == 0:
            return
        subj = sub.reshape(-1, 3)
        mn = np.min(subj, axis=1)
        mx = np.max(subj, axis=1)
        sat = float(np.mean(mx - mn))
        bright = float(np.mean(mx))
        if sat < 24 and bright < 150:
            return
        label = float(np.mean(mn >= 170))
        cx = (bx0 + bx1) / 2.0
        cy = (by0 + by1) / 2.0
        dx = (cx - w / 2.0) / max(1.0, w / 2.0)
        dy = (cy - h / 2.0) / max(1.0, h / 2.0)
        central = 1.0 - min(1.0, math.sqrt(dx * dx * 0.5 + dy * dy * 0.5))
        # A real button carries a white label/icon; board stripes and colored
        # panels do not. Prioritize labeled buttons strongly, then shape/fill.
        label_boost = 0.0 if label < 0.008 else 3.0 + 5.0 * min(1.0, label / 0.05)
        score = float(c["area"]) * (0.5 + fill) * (0.5 + central) * (
            1.0 + min(1.0, sat / 120.0) + label_boost
        )
        ox = (factor - 1) * 0.5
        candidate = {
            "center": (cx * factor + ox, cy * factor + ox),
            "bbox": (
                bx0 * factor,
                by0 * factor,
                bx1 * factor,
                by1 * factor,
            ),
            "area": int(c["area"] * factor * factor),
            "fill": fill,
            "label": label,
            "score": score,
            "_cx": cx,
            "_cy": cy,
            "_sat": sat,
            "_fill": fill,
            "_aspect": aspect,
        }
        candidates.append(candidate)
        if score > best_score:
            best_score = score
            best = candidate

    # 1) Per-color clusters (blue Play buttons, colored Start buttons, ...).
    try:
        colors = vision_kit.top_colors(arr, count=16 if fast else 20, quantize=16)
    except Exception:
        colors = []
    tried = []
    max_tried = 10 if fast else 14
    for rgb, frac in colors:
        if frac < 0.0002 or frac > 0.25:
            continue
        sat = max(rgb) - min(rgb)
        if sat < 30:
            continue  # neutral/white buttons are handled by the fallback pass
        if any(max(abs(int(rgb[i]) - int(t[i])) for i in range(3)) <= 24 for t in tried):
            continue
        tried.append(rgb)
        if len(tried) > max_tried:
            break
        mask = _dist_mask(arr, rgb, 40)
        if ex is not None:
            mask[ex[1]:ex[3], ex[0]:ex[2]] = False
        if not mask.any():
            continue
        comps = vision_kit.connected_components(
            mask, min_area=min_area, max_components=8
        )
        for c in comps:
            _consider(c)

    # 2) Non-background components (white/gray buttons on a uniform screen).
    if best is None:
        bg = _border_color(arr)
        mask = _bg_mask(arr, bg, 26)
        if ex is not None:
            mask[ex[1]:ex[3], ex[0]:ex[2]] = False
        if mask.any():
            comps = vision_kit.connected_components(
                mask, min_area=min_area, max_components=28
            )
            for c in comps:
                _consider(c)
    # Prefer a labeled *topmost* central button (Play/Start comes above
    # Settings/Daily/Options on game menus). Google Snake's green checkerboard
    # and unlabeled colored panels can otherwise outscore the real Play button.
    labeled = [
        c
        for c in candidates
        if c.get("label", 0.0) >= 0.02
        and 0.75 <= c.get("_fill", 0.0)
        and 1.8 <= c.get("_aspect", 0.0) <= 8.5
        and c.get("_sat", 0.0) >= 30
        and abs(c["_cx"] - w / 2.0) <= 0.32 * w
        and c["_cy"] >= 0.20 * h
    ]
    if labeled:
        labeled.sort(key=lambda c: (c["_cy"], -c["score"]))
        best = labeled[0]
    if isinstance(best, dict):
        best = {k: v for k, v in best.items() if not str(k).startswith("_")}
    return best


def _has_menu_card(frame) -> bool:
    """Detect a large bright sky-blue menu/overlay card (Google Snake menu)."""
    arr = _frame(frame)
    h0, w0 = arr.shape[:2]
    factor = 3 if h0 * w0 > 300_000 else 1
    small = arr[::factor, ::factor, :3] if factor > 1 else arr[:, :, :3]
    h, w = small.shape[:2]
    r = small[..., 0]
    g = small[..., 1]
    b = small[..., 2]
    mask = (
        (b >= 165)
        & (g >= 135)
        & (r <= 210)
        & (b >= r)
        & ((b - r) >= 30)
        & (g >= r)
        & ((g - r) >= 18)
    )
    if not mask.any():
        return False
    comps = vision_kit.connected_components(
        mask, min_area=max(24, int(0.015 * h * w)), max_components=6
    )
    for c in comps:
        bx0, by0, bx1, by1 = c["bbox"]
        cw = bx1 - bx0
        ch = by1 - by0
        if cw < 0.08 * w or ch < 0.08 * h:
            continue
        aspect = cw / float(max(1, ch))
        if not (0.45 <= aspect <= 2.4):
            continue
        rect_area = float(cw * ch)
        if float(c["area"]) / rect_area >= 0.48:
            return True
    return False


def _menu_overlay_present(frame) -> bool:
    """Confident menu/Play-again screen: labeled Play button or blue card."""
    btn = detect_play_button(frame, fast=True)
    if btn is not None and float(btn.get("label", 0.0)) >= 0.03:
        return True
    return _has_menu_card(frame)


# ---------------------------------------------------------------------------
# Pong / Breakout helpers
# ---------------------------------------------------------------------------
def detect_paddle(frame, region=None):
    """Find the lower elongated paddle bar; returns blob dict or None."""
    arr = _frame(frame)
    h, w = arr.shape[:2]
    rx0, ry0, rx1, ry1 = _clip_rect(arr.shape, region)
    if rx1 - rx0 < 8 or ry1 - ry0 < 8:
        return None
    roi = arr[ry0:ry1, rx0:rx1, :3]
    bg = _border_color(roi)
    mask = _bg_mask(roi, bg, 26)
    if not mask.any():
        return None
    comps = vision_kit.connected_components(
        mask, min_area=max(12, int(0.00004 * mask.size)), max_components=28
    )
    best = None
    best_score = 0.0
    for c in comps:
        bx0, by0, bx1, by1 = c["bbox"]
        cw = bx1 - bx0
        ch = by1 - by0
        if cw <= 0 or ch <= 0:
            continue
        aspect = cw / float(ch)
        if aspect < 2.2:
            continue
        if cw < max(12.0, 0.03 * w) or cw > 0.75 * w:
            continue
        if ch < 2 or ch > 0.25 * h:
            continue
        fill = float(c["area"]) / float(cw * ch)
        if fill < 0.45:
            continue
        cx = rx0 + (bx0 + bx1) / 2.0
        cy = ry0 + (by0 + by1) / 2.0
        if cy < 0.35 * h:
            continue
        score = float(c["area"]) * (0.5 + fill) * (0.5 + 0.5 * cy / h)
        if score > best_score:
            best_score = score
            best = {
                "center": (cx, cy),
                "bbox": (rx0 + bx0, ry0 + by0, rx0 + bx1, ry0 + by1),
                "area": int(c["area"]),
                "width": int(cw),
                "height": int(ch),
            }
    return best


def detect_ball(frame, region=None, paddle=None, prev_center=None):
    """Find the compact moving ball blob; returns blob dict or None."""
    arr = _frame(frame)
    h, w = arr.shape[:2]
    rx0, ry0, rx1, ry1 = _clip_rect(arr.shape, region)
    if rx1 - rx0 < 8 or ry1 - ry0 < 8:
        return None
    roi = arr[ry0:ry1, rx0:rx1, :3]
    bg = _border_color(roi)
    mask = _bg_mask(roi, bg, 26)
    if not mask.any():
        return None
    comps = vision_kit.connected_components(
        mask, min_area=max(4, int(0.000006 * mask.size)), max_components=32
    )
    if not comps:
        return None
    pbox = paddle.get("bbox") if isinstance(paddle, dict) else None
    best = None
    best_score = 0.0
    for c in comps:
        bx0, by0, bx1, by1 = c["bbox"]
        cw = bx1 - bx0
        ch = by1 - by0
        if cw <= 0 or ch <= 0:
            continue
        aspect = cw / float(ch)
        if aspect < 0.45 or aspect > 2.2:
            continue
        if max(cw, ch) > max(6.0, 0.08 * w) or max(cw, ch) > 0.20 * h:
            continue
        if max(cw, ch) < 3:
            continue
        fill = float(c["area"]) / float(cw * ch)
        if fill < 0.35:
            continue
        ax0, ay0, ax1, ay1 = rx0 + bx0, ry0 + by0, rx0 + bx1, ry0 + by1
        if pbox is not None:
            px0, py0, px1, py1 = pbox
            inside_x = ax0 >= px0 - 2 and ax1 <= px1 + 2
            inside_y = ay0 >= py0 - 2 and ay1 <= py1 + 2
            if inside_x and inside_y:
                continue
            cx0 = (ax0 + ax1) / 2.0
            cy0 = (ay0 + ay1) / 2.0
            if inside_x and cy0 > (py0 + py1) / 2.0 + 2:
                continue
        cx = (ax0 + ax1) / 2.0
        cy = (ay0 + ay1) / 2.0
        squareness = 1.0 - abs(cw - ch) / float(max(cw, ch))
        score = float(c["area"]) * fill * squareness
        if cy < 0.06 * h:
            score *= 0.25
        if prev_center is not None:
            d = math.hypot(cx - prev_center[0], cy - prev_center[1])
            score /= 1.0 + d / max(1.0, 0.18 * w)
        if score > best_score:
            best_score = score
            best = {
                "center": (cx, cy),
                "bbox": (ax0, ay0, ax1, ay1),
                "area": int(c["area"]),
                "width": int(cw),
                "height": int(ch),
            }
    return best


def motion_centroid(prev, cur, threshold: int = 24):
    """Centroid/area of pixels that changed between two frames, or None."""
    try:
        a = np.asarray(prev)[:, :, :3]
        b = np.asarray(cur)[:, :, :3]
    except Exception:
        return None
    if a.shape != b.shape or a.size == 0:
        return None
    mask = np.max(np.abs(a.astype(np.int16) - b.astype(np.int16)), axis=2) > int(threshold)
    area = int(np.count_nonzero(mask))
    if area < 8:
        return None
    ys, xs = np.nonzero(mask)
    return {
        "center": (float(xs.mean()), float(ys.mean())),
        "area": area,
    }


# ---------------------------------------------------------------------------
# Game classification
# ---------------------------------------------------------------------------
def detect_game(frame) -> str:
    """Classify the current frame as ``'snake'``, ``'pong'`` or ``''``."""
    arr = _frame(frame)
    board = detect_board(arr)
    if board is not None:
        rect = board["rect"]
        x0, y0, x1, y1 = _clip_rect(arr.shape, rect)
        roi = arr[y0:y1, x0:x1, :3]
        if roi.size:
            green_f = float(np.mean(_green_mask(roi)))
            blue_f = float(np.mean(_blue_mask(roi)))
            red_f = float(np.mean(_red_mask(roi)))
            if green_f >= 0.20 and blue_f >= 0.0005 and red_f >= 0.00005:
                return "snake"
            if blue_f >= 0.01 and red_f < 0.00002 and green_f < 0.20:
                # Menu card / blue overlay: default game family is snake.
                return "snake"
        paddle = detect_paddle(arr)
        if paddle is not None and detect_ball(arr, paddle=paddle) is not None:
            return "pong"
        if roi.size and float(np.mean(_green_mask(roi))) >= 0.20:
            return "snake"
    paddle = detect_paddle(arr)
    if paddle is not None and detect_ball(arr, paddle=paddle) is not None:
        return "pong"
    return ""


# ---------------------------------------------------------------------------
# Controller API adapters
# ---------------------------------------------------------------------------
def _api_now(api) -> float:
    try:
        return float(api.elapsed_s)
    except Exception:
        return time.monotonic()


class _Budget:
    def __init__(self, api, seconds):
        self.api = api
        try:
            secs = float(seconds) if seconds is not None else 30.0
        except (TypeError, ValueError):
            secs = 30.0
        if not math.isfinite(secs) or secs < 0:
            secs = 30.0
        self.seconds = secs
        self.start = _api_now(api)

    def elapsed(self) -> float:
        return max(0.0, _api_now(self.api) - self.start)

    def expired(self) -> bool:
        return self.seconds > 0 and self.elapsed() >= self.seconds


def _grab(api):
    frame = api.grab()
    return np.asarray(frame)


def _sleep(api, ms: float) -> None:
    try:
        api.sleep(float(ms))
    except Exception:
        try:
            time.sleep(max(0.0, float(ms) / 1000.0))
        except Exception:
            pass


def _log(api, text: str) -> None:
    fn = getattr(api, "log", None)
    if callable(fn):
        try:
            fn(text)
        except Exception:
            pass


def _click(api, x: float, y: float) -> bool:
    fn = getattr(api, "click", None)
    if not callable(fn):
        return False
    try:
        fn(x, y, button="left")
        return True
    except TypeError:
        try:
            fn(x, y)
            return True
        except Exception:
            return False
    except Exception:
        return False


def _emit_key(api, key: str, hold_ms: float = 9.0, force: bool = False) -> bool:
    pe = getattr(api, "press_edge", None)
    if not force and callable(pe):
        try:
            pe(key, hold_ms=hold_ms)
            return True
        except TypeError:
            try:
                pe(key)
                return True
            except Exception:
                pass
        except Exception:
            pass
    fn = getattr(api, "press", None)
    if callable(fn):
        try:
            fn(key, hold_ms=hold_ms)
            return True
        except TypeError:
            try:
                fn(key)
                return True
            except Exception:
                return False
        except Exception:
            return False
    return False


def _stop_requested(api) -> bool:
    try:
        return bool(api.stop_requested)
    except Exception:
        return False


def _snake_active_now(frame) -> bool:
    arr = _frame(frame)
    # A confident Play/Start/menu overlay takes precedence over decorative
    # snake/apple illustrations on the menu screen.
    if _menu_overlay_present(arr):
        return False
    board = detect_board(arr)
    if board is None:
        return False
    rect = board["rect"]
    x0, y0, x1, y1 = _clip_rect(arr.shape, rect)
    roi = arr[y0:y1, x0:x1, :3]
    if roi.size == 0:
        return False
    grid = infer_grid(arr, rect)
    theme = extract_theme(arr, rect)
    green_frac = float(np.mean(_green_mask(roi)))
    if green_frac < 0.25 and classify_rgb(theme.get("board_base", (0, 0, 0))) not in ("other", "neutral"):
        return False
    cols = int(grid["cols"])
    rows = int(grid["rows"])
    apple = detect_apple(arr, rect, cols, rows, theme)
    if apple is None:
        return False
    snake = detect_snake(arr, rect, cols, rows, theme)
    if snake is None or snake.get("head") is None:
        return False
    cell_area = ((x1 - x0) / float(cols)) * ((y1 - y0) / float(rows))
    if apple["area"] > cell_area * 3.0:
        return False
    if len(snake["cells"]) > max(4, int(cols * rows * 0.5)):
        return False
    return True


# ---------------------------------------------------------------------------
# Autopilot profiles
# ---------------------------------------------------------------------------
def _click_button(api, frame) -> bool:
    btn = detect_play_button(frame)
    if btn is None:
        return False
    cx, cy = btn["center"]
    clicked = _click(api, cx, cy)
    _log(api, f"play button at ({cx:.0f},{cy:.0f})")
    return clicked


def _start_only(api, game: str) -> str:
    frame = _grab(api)
    btn = detect_play_button(frame)
    menu_card = _has_menu_card(frame)
    confident_menu = (
        menu_card
        or (btn is not None and float(btn.get("label", 0.0)) >= 0.035)
    )
    # A confident Play/Start button wins before active-game detection: Google
    # Snake's menu shows large snake/apple illustrations that otherwise look
    # like a live game.
    if confident_menu and btn is not None:
        cx, cy = btn["center"]
        if _click(api, cx, cy):
            _log(api, f"play button at ({cx:.0f},{cy:.0f})")
            _sleep(api, 80)
            return "clicked play"
    key = str(game or "").lower()
    paddle = detect_paddle(frame)
    ball = detect_ball(frame, paddle=paddle) if paddle is not None else None
    if "pong" in key or "breakout" in key or "brick" in key or "ping" in key:
        active = paddle is not None and ball is not None
    else:
        active = _snake_active_now(frame)
        if not active and paddle is not None and ball is not None:
            active = True
    if active:
        return "already playing"
    if btn is not None:
        cx, cy = btn["center"]
        if _click(api, cx, cy):
            _log(api, f"play button at ({cx:.0f},{cy:.0f})")
            _sleep(api, 80)
            return "clicked play"
    _log(api, "no play/start button detected")
    return "no play button"


def _autoplay_snake(api, seconds: float, target_score) -> str:
    budget = _Budget(api, seconds)
    rect = None
    grid_info = None
    theme = None
    prev_head = None
    prev_heading = None
    last_apple = None
    last_pressed = None
    last_press_head = None
    last_heading = None
    snake_prev_len = 0
    board_green_ok = False
    menu_checked = False
    last_menu_check_t = -1e9
    total_eaten = 0
    state_sig = None
    # After a menu click or crash restart, the controller API may still hold
    # the previous round's last edge-pressed direction. Force the first key of
    # the new round through ``press`` or an idle fresh snake never starts.
    force_next_key = True
    last_state_change = _api_now(api)
    last_click_t = -1e9
    last_key_fallback_t = -1e9
    inactive_since = None
    frames_since_board = 999
    force_board = True
    last_frame = None

    while True:
        if budget.expired() or _stop_requested(api):
            break
        try:
            frame = _grab(api)
        except Exception:
            if _stop_requested(api):
                break
            raise
        now = _api_now(api)

        board = None
        if rect is not None and not force_board and frames_since_board < 100000:
            board = {"rect": rect}
        else:
            board = detect_board(frame)
            frames_since_board = 0
            force_board = False
            if board is None:
                rect = None
                grid_info = None
                theme = None
            else:
                new_rect = board["rect"]
                if rect is None or max(abs(a - b) for a, b in zip(new_rect, rect)) > 4:
                    rect = new_rect
                    grid_info = infer_grid(frame, rect)
                    theme = extract_theme(frame, rect)
                    rx0, ry0, rx1, ry1 = rect
                    broi = frame[ry0:ry1, rx0:rx1, :3]
                    board_green_ok = bool(
                        broi.size > 0
                        and (
                            float(np.mean(_green_mask(broi))) >= 0.25
                            or classify_rgb(theme.get("board_base", (0, 0, 0)))
                            in ("other", "neutral")
                        )
                    )
                    prev_head = None
                    prev_heading = None
                    last_apple = None
                    last_pressed = None
                    last_press_head = None
                    last_heading = None
                    snake_prev_len = 0
                    state_sig = None
                    menu_checked = False
                    last_menu_check_t = -1e9
                    force_next_key = True
                else:
                    rect = new_rect
        frames_since_board += 1

        active = False
        apple = None
        snake = None
        if board is not None and rect is not None:
            if grid_info is None or theme is None:
                grid_info = infer_grid(frame, rect)
                theme = extract_theme(frame, rect)
                rx0, ry0, rx1, ry1 = rect
                broi = frame[ry0:ry1, rx0:rx1, :3]
                board_green_ok = bool(
                    broi.size > 0
                    and (
                        float(np.mean(_green_mask(broi))) >= 0.25
                        or classify_rgb(theme.get("board_base", (0, 0, 0)))
                        in ("other", "neutral")
                    )
                )
            cols = int(grid_info["cols"])
            rows = int(grid_info["rows"])
            apple = None
            snake = None
            if board_green_ok:
                apple = detect_apple(frame, rect, cols, rows, theme)
                snake = detect_snake(
                    frame, rect, cols, rows, theme,
                    prev_head=prev_head, prev_heading=prev_heading,
                )
                if (
                    apple is not None
                    and snake is not None
                    and snake.get("head") is not None
                ):
                    cell_area = (
                        ((rect[2] - rect[0]) / float(cols))
                        * ((rect[3] - rect[1]) / float(rows))
                    )
                    if (
                        apple["area"] <= cell_area * 3.0
                        and len(snake["cells"]) <= max(4, int(cols * rows * 0.5))
                    ):
                        active = True

        if active:
            # Confident menu / Play-again overlays beat illustration-based
            # active detection (checked immediately on a new board and then
            # periodically so we never burn seconds on a menu screen).
            if (not menu_checked) or (now - last_menu_check_t >= 1.2):
                menu_checked = True
                last_menu_check_t = now
                if _menu_overlay_present(frame):
                    active = False
        if active:
            inactive_since = None
            head = snake["head"]
            head_cell_set = snake["cell_set"]

            # Teleport/crash reset detection (auto-restart without a menu).
            restarted = False
            if prev_head is not None:
                ph = (int(prev_head[0]), int(prev_head[1]))
                if abs(head[0] - ph[0]) + abs(head[1] - ph[1]) > 2:
                    restarted = True
                elif len(snake["cells"]) + 1 < snake_prev_len:
                    restarted = True
            if restarted:
                _log(api, "snake restarted")
                prev_head = None
                prev_heading = None
                last_pressed = None
                last_press_head = None
                last_heading = None
                state_sig = None
                force_next_key = True

            apple_cell = apple["cell"]
            if last_apple is not None and apple_cell != last_apple:
                total_eaten += 1
                _log(api, f"ate apple {total_eaten}")
                if target_score is not None and total_eaten >= target_score:
                    return f"snake: reached target score {target_score} ({total_eaten} apples)"
            last_apple = apple_cell
            snake_prev_len = len(snake["cells"])

            sig = (tuple(sorted(snake["cells"])), apple_cell)
            if sig != state_sig:
                state_sig = sig
                last_state_change = now
            elif now - last_state_change > 1.8:
                # Unchanged board for too long: paused / overlay not otherwise
                # visible to feature detection.  Fall through to menu handling.
                active = False

            if active:
                heading = snake.get("heading") or last_heading
                fx, fy = snake["head_frac"]
                if is_centered(fx, fy):
                    move = plan_snake_move(
                        head,
                        snake["cells"],
                        apple_cell,
                        heading,
                        int(grid_info["cols"]),
                        int(grid_info["rows"]),
                        tail=snake.get("tail"),
                    )
                    if move is not None:
                        key = _DIR_KEY.get(move)
                        if key is not None:
                            # Retry a turn if the head has since moved into a
                            # new cell but motion still did not change (e.g. a
                            # missed/ignored keypress), without spamming while
                            # the snake has not ticked yet.
                            retry = (
                                key == last_pressed
                                and last_press_head is not None
                                and head != last_press_head
                                and heading is not None
                                and move != heading
                            )
                            if key != last_pressed or retry:
                                if _emit_key(api, key, force=force_next_key):
                                    last_pressed = key
                                    last_press_head = head
                                    last_heading = move
                                    force_next_key = False
                prev_head = head
                prev_heading = heading
                last_frame = frame
                _sleep(api, 2)
                continue

        # ---- inactive: menu, overlay, transition or game over ----
        force_board = True
        if inactive_since is None:
            inactive_since = now
        btn = None
        if (now - inactive_since) >= 0.10 and (now - last_click_t) >= 0.45:
            btn = detect_play_button(frame)
        if btn is not None:
            cx, cy = btn["center"]
            if _click(api, cx, cy):
                _log(api, f"clicked Play at ({cx:.0f},{cy:.0f})")
                last_click_t = now
                inactive_since = None
                prev_head = None
                prev_heading = None
                last_apple = None
                last_pressed = None
                last_press_head = None
                last_heading = None
                snake_prev_len = 0
                state_sig = None
                menu_checked = False
                last_menu_check_t = -1e9
                force_next_key = True
                rect = None
                grid_info = None
                theme = None
                frames_since_board = 999
                force_board = True
                _sleep(api, 60)
                continue
        if btn is None and (now - inactive_since) >= 1.0 and (now - last_key_fallback_t) >= 1.5:
            _emit_key(api, "enter")
            last_key_fallback_t = now
        last_frame = frame
        _sleep(api, 35)

    if _stop_requested(api):
        return f"snake: stopped after {total_eaten} apples"
    return f"snake: time limit, ate {total_eaten} apples"


def _pong_hold(api, desired, held: set, last_sent):
    """Track a paddle with held left/right keys when possible, else taps."""
    kd = getattr(api, "key_down", None)
    ku = getattr(api, "key_up", None)
    if callable(kd) and callable(ku):
        for k in list(held):
            if k != desired:
                try:
                    ku(k)
                except Exception:
                    pass
                held.discard(k)
        if desired and desired not in held:
            try:
                kd(desired)
                held.add(desired)
            except Exception:
                pass
        return desired
    if desired and desired != last_sent:
        _emit_key(api, desired)
        return desired
    return last_sent


def _release_held(api, held: set) -> None:
    ku = getattr(api, "key_up", None)
    if callable(ku):
        for k in list(held):
            try:
                ku(k)
            except Exception:
                pass
            held.discard(k)
    elif held:
        rel = getattr(api, "release_keys", None)
        if callable(rel):
            try:
                rel()
            except Exception:
                pass
        held.clear()


def _autoplay_pong(api, seconds: float, target_score) -> str:
    budget = _Budget(api, seconds)
    prev_frame = None
    prev_ball = None
    last_paddle_center = None
    held: set = set()
    last_sent = None
    last_click_t = -1e9
    last_key_fallback_t = -1e9
    no_objects_since = None
    sweep_dir = -1
    sweep_flip = _api_now(api)
    hits = 0
    try:
        while True:
            if budget.expired() or _stop_requested(api):
                break
            try:
                frame = _grab(api)
            except Exception:
                if _stop_requested(api):
                    break
                raise
            now = _api_now(api)
            W = int(frame.shape[1]) if np.asarray(frame).ndim >= 2 else 0
            paddle = detect_paddle(frame)
            ball = detect_ball(frame, paddle=paddle, prev_center=prev_ball["center"] if prev_ball else None)
            desired = None
            if paddle is not None:
                px, py = paddle["center"]
                pw = float(paddle.get("width") or 20)
                last_paddle_center = (px, py)
            else:
                px = last_paddle_center[0] if last_paddle_center else None
                pw = 20.0
            if ball is not None:
                bx, by = ball["center"]
                bw = float(ball.get("width") or 6)
                if prev_ball is not None and prev_frame is not None:
                    vx = bx - prev_ball["center"][0]
                    vy = by - prev_ball["center"][1]
                else:
                    vx = vy = 0.0
                if px is not None:
                    target_x = bx
                    if vy > 0.4 and py is not None:
                        dy = py - by
                        if dy > 0:
                            t_go = dy / vy
                            land = bx + vx * t_go
                            span = max(1.0, float(W))
                            land = abs(land)
                            period = 2.0 * span
                            land = land % period
                            if land > span:
                                land = period - land
                            target_x = land
                    dead = max(3.0, pw * 0.14 + bw * 0.25)
                    if target_x < px - dead:
                        desired = "left"
                    elif target_x > px + dead:
                        desired = "right"
                prev_ball = ball
            else:
                prev_ball = None
            if desired is None and px is not None:
                # Generic reaction fallback: chase a moving blob centroid.
                mc = motion_centroid(prev_frame, frame) if prev_frame is not None else None
                if mc is not None:
                    mx = mc["center"][0]
                    if mx < px - max(6.0, pw * 0.2):
                        desired = "left"
                    elif mx > px + max(6.0, pw * 0.2):
                        desired = "right"
                if desired is None and ball is None and paddle is None:
                    if now - sweep_flip > 0.6:
                        sweep_dir = -sweep_dir
                        sweep_flip = now
                    desired = "left" if sweep_dir < 0 else "right"
            last_sent = _pong_hold(api, desired, held, last_sent)

            # Menu / game-over restart (only when nothing game-like is visible).
            if paddle is None and ball is None:
                if no_objects_since is None:
                    no_objects_since = now
                elif now - no_objects_since > 0.15:
                    btn = detect_play_button(frame)
                    if btn is not None and (now - last_click_t) >= 0.45:
                        cx, cy = btn["center"]
                        if _click(api, cx, cy):
                            _log(api, f"clicked Play at ({cx:.0f},{cy:.0f})")
                            last_click_t = now
                            no_objects_since = None
                            _sleep(api, 100)
                    elif (now - no_objects_since) > 1.0 and (now - last_key_fallback_t) > 1.5:
                        _emit_key(api, "enter")
                        last_key_fallback_t = now
                        no_objects_since = None
            else:
                no_objects_since = None
            if paddle is not None and ball is not None:
                hits += 1  # observable tracking frames; kept for result summary
            prev_frame = frame
            _sleep(api, 5)
    finally:
        _release_held(api, held)
    if _stop_requested(api):
        return "pong: stopped"
    return f"pong: played {budget.elapsed():.1f}s"


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def autoplay(api, *, game: str = "", target_score: int | None = None,
             seconds: float = 30.0, start_only: bool = False) -> str:
    """Play the current local screen game with the visual autopilot.

    ``api`` is a ControllerAPI-compatible object (grab/click/press/press_edge/
    sleep/elapsed_s/stop_requested/log).  Returns a short result string.
    """
    if api is None:
        raise ValueError("api is required")
    key = str(game or "").strip().lower()
    try:
        target = int(target_score) if target_score is not None else None
    except (TypeError, ValueError):
        target = None
    if target is not None and target <= 0:
        target = None
    if start_only:
        return _start_only(api, key)
    try:
        frame = _grab(api)
    except Exception:
        if _stop_requested(api):
            return "stopped"
        raise
    if not key or key in ("auto", "any", "game", "play"):
        key = detect_game(frame) or "snake"
    elif "snake" not in key and "pong" not in key and "breakout" not in key and "brick" not in key and "ping" not in key:
        detected = detect_game(frame)
        key = detected or key
    try:
        secs = float(seconds) if seconds is not None else 30.0
    except (TypeError, ValueError):
        secs = 30.0
    if "pong" in key or "breakout" in key or "brick" in key or "ping" in key:
        return _autoplay_pong(api, secs, target)
    return _autoplay_snake(api, secs, target)
