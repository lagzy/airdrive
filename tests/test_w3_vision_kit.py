"""Tests for airdrive.vision_kit: generic numpy vision helpers."""
from __future__ import annotations

from pathlib import Path
import tempfile
import time

import numpy as np
import pytest

from airdrive import vision_kit
from airdrive.vision_kit import (
    bfs_path,
    cell_colors,
    color_fraction_grid,
    connected_components,
    describe_scene,
    detect_grid,
    estimate_motion,
    find_all_color,
    find_color,
    frame_diff,
    mask_fraction_grid,
    match_template,
    motion_components,
    range_mask,
    rgb_mask,
    sample_grid,
    top_colors,
)


# ------------------------------------------------------------------ color masks
def test_rgb_mask_inclusive_tolerance_and_region_clip():
    frame = np.zeros((40, 60, 3), dtype=np.uint8)
    frame[5:15, 10:30] = (100, 150, 200)
    frame[20:25, 40:50] = (120, 150, 200)  # high edge inclusive
    frame[0, 0] = (80, 150, 200)  # low edge inclusive
    frame[39, 59] = (79, 150, 200)  # just outside low edge

    mask = rgb_mask(frame, (100, 150, 200), tol=20)
    assert mask.dtype == np.bool_
    assert mask.shape == frame.shape[:2]
    assert int(mask.sum()) == 10 * 20 + 5 * 10 + 1
    assert mask[5:15, 10:30].all()
    assert mask[20:25, 40:50].all()
    assert bool(mask[0, 0]) is True
    assert bool(mask[39, 59]) is False

    # Region returns a cropped mask; rows/cols are relative to the region.
    cropped = rgb_mask(frame, (100, 150, 200), tol=20, region=(5, 5, 35, 25))
    assert cropped.shape == (20, 30)
    assert cropped[0:10, 5:25].all()  # original rows 5:15, cols 10:30
    assert int(cropped.sum()) == 10 * 20

    # Out-of-bounds regions clip safely to the frame.
    clipped = rgb_mask(frame, (100, 150, 200), tol=20, region=(-5, -5, 10, 10))
    assert clipped.shape == (10, 10)
    assert bool(clipped[0, 0]) is True
    assert int(clipped.sum()) == 1


def test_range_mask_inclusive_and_region():
    frame = np.zeros((20, 30, 3), dtype=np.uint8)
    frame[2:6, 4:10] = (10, 20, 30)
    frame[10:15, 15:20] = (100, 150, 200)
    frame[0, 0] = (9, 20, 30)  # below low on R
    frame[0, 1] = (10, 20, 29)  # below low on B

    mask = range_mask(frame, (10, 20, 30), (100, 150, 200))
    assert mask.shape == (20, 30)
    assert mask.dtype == np.bool_
    assert int(mask.sum()) == 4 * 6 + 5 * 5
    assert mask[2:6, 4:10].all()
    assert mask[10:15, 15:20].all()
    assert not mask[0, 1]
    # low/high are inclusive per channel
    assert bool(range_mask(frame, (10, 20, 30), (10, 20, 30))[2, 4])
    assert bool(range_mask(frame, (100, 150, 200), (100, 150, 200))[10, 15])

    cropped = range_mask(
        frame, (10, 20, 30), (100, 150, 200), region=(4, 2, 20, 15)
    )
    assert cropped.shape == (13, 16)
    assert cropped[0:4, 0:6].all()
    assert cropped[8:13, 11:16].all()
    assert int(cropped.sum()) == 4 * 6 + 5 * 5


# ----------------------------------------------------------- connected components
def test_connected_components_blobs_order_and_geometry():
    mask = np.zeros((50, 70), dtype=bool)
    mask[5:15, 10:20] = True  # area 100, 10x10
    mask[30:36, 40:50] = True  # area 60, 6x10
    mask[2:5, 55:58] = True  # area 9, 3x3
    mask[48, 69] = True  # area 1

    comps = connected_components(mask, min_area=1, max_components=10)
    assert [c["area"] for c in comps] == [100, 60, 9, 1]
    top = comps[0]
    assert top == {
        "area": 100,
        "center": (14.5, 9.5),
        "bbox": (10, 5, 20, 15),
        "width": 10,
        "height": 10,
    }
    assert comps[1] == {
        "area": 60,
        "center": (44.5, 32.5),
        "bbox": (40, 30, 50, 36),
        "width": 10,
        "height": 6,
    }
    assert comps[2]["bbox"] == (55, 2, 58, 5)

    filtered = connected_components(mask, min_area=10)
    assert [c["area"] for c in filtered] == [100, 60]
    limited = connected_components(mask, min_area=1, max_components=2)
    assert [c["area"] for c in limited] == [100, 60]


def test_connected_components_pixel_centroid_l_shape_and_dtypes():
    mask = np.zeros((4, 3), dtype=bool)
    mask[0:2, 0:3] = True
    mask[2:4, 0:1] = True
    comp = connected_components(mask, min_area=1)[0]
    assert comp["area"] == 8
    assert comp["bbox"] == (0, 0, 3, 4)
    assert comp["width"] == 3 and comp["height"] == 4
    assert comp["center"] == pytest.approx((0.75, 1.0))

    # bool, 0/1 uint8, and arbitrary nonzero uint8 arrays behave identically.
    as_bool = connected_components(mask)
    as_u8 = connected_components(mask.astype(np.uint8))
    as_weights = connected_components(mask.astype(np.uint8) * 255)
    assert as_bool == as_u8 == as_weights

    # 4-connectivity: diagonal pixels are separate components.
    diagonal = np.eye(4, dtype=bool)
    diag_comps = connected_components(diagonal, min_area=1)
    assert len(diag_comps) == 4
    assert all(c["area"] == 1 for c in diag_comps)

    # All-true and all-false masks.
    full = connected_components(np.ones((7, 9), dtype=bool), min_area=1)
    assert len(full) == 1 and full[0]["area"] == 63
    assert full[0]["bbox"] == (0, 0, 9, 7)
    assert full[0]["center"] == pytest.approx((4.0, 3.0))
    assert connected_components(np.zeros((7, 9), dtype=bool)) == []


def test_connected_components_matches_pixel_count_on_noise():
    rng = np.random.default_rng(123)
    mask = rng.random((90, 120)) < 0.18
    comps = connected_components(mask, min_area=1, max_components=100000)
    assert sum(c["area"] for c in comps) == int(mask.sum())
    areas = [c["area"] for c in comps]
    assert areas == sorted(areas, reverse=True)


# -------------------------------------------------------------------- find_color
def test_find_color_largest_blob_and_region_full_frame_coords():
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    frame[10:20, 30:50] = (220, 30, 40)  # area 200
    frame[60:80, 70:90] = (221, 30, 40)  # area 400, nearest to target
    frame[0:5, 0:5] = (0, 0, 255)

    result = find_color(frame, (220, 30, 40), tol=2, min_area=6)
    assert result is not None
    assert result["area"] == 400
    assert result["bbox"] == (70, 60, 90, 80)
    assert result["center"] == pytest.approx((79.5, 69.5))
    assert result["width"] == 20 and result["height"] == 20

    # Region around the smaller blob still reports full-frame coordinates.
    regional = find_color(
        frame, (220, 30, 40), tol=2, min_area=6, region=(25, 5, 55, 25)
    )
    assert regional is not None
    assert regional["area"] == 200
    assert regional["bbox"] == (30, 10, 50, 20)
    assert regional["center"] == pytest.approx((39.5, 14.5))

    # A region that cuts through the blob clips it but keeps frame coords.
    clipped = find_color(
        frame, (220, 30, 40), tol=2, min_area=6, region=(20, 5, 40, 25)
    )
    assert clipped is not None
    assert clipped["area"] == 100
    assert clipped["bbox"] == (30, 10, 40, 20)
    assert clipped["center"] == pytest.approx((34.5, 14.5))

    assert find_color(frame, (1, 2, 3), tol=0, min_area=6) is None


def test_find_color_with_noise_ignores_small_specks():
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, (80, 100, 3), dtype=np.uint8)
    blob = np.array([120, 200, 40], dtype=np.int16)
    noisy = blob + rng.integers(-8, 9, (20, 30, 3))
    frame[28:52, 38:72] = 0  # isolate blob from random background specks
    frame[30:50, 40:70] = np.clip(noisy, 0, 255).astype(np.uint8)
    # A few isolated pixels matching the color should not beat/merge the blob.
    frame[5, 5] = (120, 200, 40)
    frame[5, 9] = (120, 200, 40)

    result = find_color(frame, (120, 200, 40), tol=12, min_area=100)
    assert result is not None
    assert result["area"] == 20 * 30
    assert result["bbox"] == (40, 30, 70, 50)

    # With a huge min_area the speck alone is rejected.
    only_speck = np.zeros((10, 10, 3), dtype=np.uint8)
    only_speck[2, 2] = (10, 20, 30)
    assert find_color(only_speck, (10, 20, 30), tol=0, min_area=6) is None


# -------------------------------------------------------------------- top_colors
def test_top_colors_fractions_order_and_region():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[0:50] = (255, 0, 0)  # 50%
    frame[50:80] = (0, 255, 0)  # 30%
    frame[80:100] = (0, 0, 255)  # 20%

    colors = top_colors(frame, count=8, quantize=16)
    assert len(colors) == 3
    assert colors[0][0] == (255, 0, 0)
    assert colors[0][1] == pytest.approx(0.5)
    assert colors[1][0] == (0, 255, 0)
    assert colors[1][1] == pytest.approx(0.3)
    assert colors[2][0] == (0, 0, 255)
    assert colors[2][1] == pytest.approx(0.2)
    assert sum(fraction for _, fraction in colors) == pytest.approx(1.0)

    assert len(top_colors(frame, count=2, quantize=16)) == 2
    assert top_colors(frame, count=0) == []

    regional = top_colors(frame, count=4, quantize=16, region=(0, 0, 100, 50))
    assert len(regional) == 1
    assert regional[0][0] == (255, 0, 0)
    assert regional[0][1] == pytest.approx(1.0)

    exact = top_colors(frame, count=3, quantize=1)
    assert [c[0] for c in exact] == [(255, 0, 0), (0, 255, 0), (0, 0, 255)]


def test_top_colors_quantization_groups_nearby_colors():
    rng = np.random.default_rng(5)
    frame = np.empty((60, 80, 3), dtype=np.uint8)
    frame[:40] = (100, 100, 100)
    frame[40:] = (110, 100, 100)
    frame[40:, ::2] = (255, 255, 255)  # salt noise
    frame = np.clip(
        frame.astype(np.int16) + rng.integers(-2, 3, frame.shape), 0, 255
    ).astype(np.uint8)

    colors = top_colors(frame, count=8, quantize=16)
    total = sum(fraction for _, fraction in colors)
    assert total == pytest.approx(1.0)
    assert len(colors) <= 8
    # The two near-grays plus white noise dominate the top entries.
    assert colors[0][1] >= 0.25


# ------------------------------------------------------------------ describe_scene
def test_describe_scene_synthetic_board_and_objects():
    total = 240 * 320
    frame = np.empty((240, 320, 3), dtype=np.uint8)
    frame[:] = (30, 30, 30)
    frame[40:160, 60:220] = (20, 140, 60)  # board, 19200 px
    frame[20:50, 20:60] = (220, 40, 40)  # red object, 1200 px
    frame[180:210, 260:300] = (30, 60, 220)  # blue object, 1200 px
    frame[0:5, 0:5] = (250, 250, 10)  # speck below min_area

    scene = describe_scene(frame)
    expected_order = [
        rgb
        for rgb, _ in top_colors(frame, count=6, quantize=16)
        if rgb != (250, 250, 10)
    ]
    assert [entry["rgb"] for entry in scene] == expected_order

    by_rgb = {entry["rgb"]: entry for entry in scene}
    assert set(by_rgb) == {
        (30, 30, 30),
        (20, 140, 60),
        (220, 40, 40),
        (30, 60, 220),
    }

    board = by_rgb[(20, 140, 60)]
    assert board["fraction"] == pytest.approx(19200 / total)
    assert len(board["blobs"]) == 1
    blob = board["blobs"][0]
    assert blob["area"] == 19200
    assert blob["bbox"] == (60, 40, 220, 160)
    assert blob["center"] == pytest.approx((139.5, 99.5))

    red = by_rgb[(220, 40, 40)]
    assert red["fraction"] == pytest.approx(1200 / total)
    assert len(red["blobs"]) == 1
    assert red["blobs"][0]["area"] == 1200
    assert red["blobs"][0]["bbox"] == (20, 20, 60, 50)
    assert red["blobs"][0]["center"] == pytest.approx((39.5, 34.5))

    blue = by_rgb[(30, 60, 220)]
    assert blue["fraction"] == pytest.approx(1200 / total)
    assert blue["blobs"][0]["bbox"] == (260, 180, 300, 210)
    assert blue["blobs"][0]["center"] == pytest.approx((279.5, 194.5))

    background = by_rgb[(30, 30, 30)]
    assert background["blobs"][0]["area"] == total - 19200 - 1200 - 1200 - 25
    assert background["blobs"][0]["bbox"] == (0, 0, 320, 240)


def test_describe_scene_component_limit_and_order():
    frame = np.empty((120, 200, 3), dtype=np.uint8)
    frame[:] = (20, 200, 40)
    frame[:, 90:100] = (5, 5, 5)  # splits green into two blobs

    one = describe_scene(frame, max_colors=1, max_components=1)
    assert len(one) == 1
    assert one[0]["rgb"] == (20, 200, 40)
    assert len(one[0]["blobs"]) == 1
    assert one[0]["blobs"][0]["area"] == 12000
    assert one[0]["blobs"][0]["bbox"] == (100, 0, 200, 120)

    two = describe_scene(frame, max_colors=1, max_components=2)
    blobs = two[0]["blobs"]
    assert [blob["area"] for blob in blobs] == [12000, 10800]
    assert [blob["bbox"] for blob in blobs] == [
        (100, 0, 200, 120),
        (0, 0, 90, 120),
    ]


def test_describe_scene_empty_and_black_frames():
    assert describe_scene(np.zeros((0, 40, 3), dtype=np.uint8)) == []
    assert describe_scene(np.zeros((40, 0, 3), dtype=np.uint8)) == []

    black = np.zeros((20, 40, 3), dtype=np.uint8)
    assert describe_scene(black) == [
        {
            "rgb": (0, 0, 0),
            "fraction": 1.0,
            "blobs": [{"area": 800, "bbox": (0, 0, 40, 20), "center": (19.5, 9.5)}],
        }
    ]

    # Entire frame smaller than min_area=80 -> color has no blobs and is omitted.
    assert describe_scene(np.zeros((5, 5, 3), dtype=np.uint8)) == []
    assert describe_scene(black, max_colors=0) == []
    assert describe_scene(black, max_components=0) == []


def test_describe_scene_shape_errors():
    with pytest.raises(ValueError):
        describe_scene(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ValueError):
        describe_scene(np.zeros((10, 10, 2), dtype=np.uint8))
    with pytest.raises(ValueError):
        describe_scene(np.zeros((10, 10, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        describe_scene(np.zeros((10,), dtype=np.uint8))


def test_describe_scene_runtime_sanity():
    frame = np.empty((720, 1280, 3), dtype=np.uint8)
    frame[:] = (220, 220, 220)
    frame[120:520, 200:1000] = (40, 110, 160)
    frame[80:180, 50:150] = (220, 40, 40)
    frame[560:660, 1100:1200] = (30, 60, 220)
    describe_scene(np.zeros((10, 10, 3), dtype=np.uint8))  # warm up

    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        scene = describe_scene(frame)
        best = min(best, time.perf_counter() - start)
        assert len(scene) == 4
    assert best < 1.0


# -------------------------------------------------------------------- frame_diff
def test_frame_diff_box_fraction_mean_delta_and_threshold():
    prev = np.zeros((80, 100, 3), dtype=np.uint8)
    cur = prev.copy()
    cur[20:30, 40:60] = 100  # 10x20 = 200 pixels, delta 100 on 3 channels

    diff = frame_diff(prev, cur)
    assert diff["changed_pixels"] == 200
    assert diff["changed_fraction"] == pytest.approx(200 / 8000)
    assert diff["bbox"] == (40, 20, 60, 30)
    assert diff["mean_delta"] == pytest.approx(100 * 200 / 8000)

    intensity = np.zeros((10, 10, 3), dtype=np.uint8)
    step = intensity.copy()
    step[:] = 24
    assert frame_diff(intensity, step, threshold=24)["changed_pixels"] == 0
    step[:] = 25
    assert frame_diff(intensity, step, threshold=24)["changed_pixels"] == 100

    unchanged = frame_diff(prev, prev)
    assert unchanged == {
        "changed_fraction": 0.0,
        "changed_pixels": 0,
        "bbox": None,
        "mean_delta": 0.0,
    }


def test_frame_diff_region_uses_full_frame_bbox_and_shape_mismatch():
    prev = np.zeros((50, 60, 3), dtype=np.uint8)
    cur = prev.copy()
    cur[10:20, 30:40] = 255

    # Region includes the changed box.
    diff = frame_diff(prev, cur, region=(25, 5, 55, 25))
    assert diff["changed_pixels"] == 100
    assert diff["changed_fraction"] == pytest.approx(100 / (30 * 20))
    assert diff["bbox"] == (30, 10, 40, 20)
    assert diff["mean_delta"] == pytest.approx(100 * 255 / (30 * 20))

    # Region excludes the changed box.
    outside = frame_diff(prev, cur, region=(0, 0, 20, 20))
    assert outside["changed_pixels"] == 0
    assert outside["changed_fraction"] == 0.0
    assert outside["bbox"] is None

    # Shape mismatch is handled without raising and reports a full change.
    other = np.zeros((20, 25, 3), dtype=np.uint8)
    mismatch = frame_diff(prev, other)
    assert set(mismatch) == {"changed_fraction", "changed_pixels", "bbox", "mean_delta"}
    assert mismatch["changed_fraction"] == 1.0
    assert mismatch["bbox"] == (0, 0, 25, 20)


# ------------------------------------------------------------- grid sampling
def test_sample_grid_exact_cells_partial_rect_and_clipping():
    frame = np.zeros((40, 60, 3), dtype=np.uint8)
    palette = [
        (10, 20, 30),
        (40, 50, 60),
        (70, 80, 90),
        (100, 110, 120),
        (130, 140, 150),
        (160, 170, 180),
    ]
    index = 0
    for r in range(2):
        for c in range(3):
            frame[r * 20 : (r + 1) * 20, c * 20 : (c + 1) * 20] = palette[index]
            index += 1

    grid = sample_grid(frame, (0, 0, 60, 40), cols=3, rows=2)
    assert grid.shape == (2, 3, 3)
    expected = np.array(palette, dtype=np.float32).reshape(2, 3, 3)
    np.testing.assert_allclose(grid, expected)

    # Partial rect inside a flat cell and rect clipped to frame bounds.
    flat = np.full((20, 30, 3), (7, 8, 9), dtype=np.uint8)
    sub = sample_grid(flat, (5, 5, 25, 15), cols=2, rows=1)
    assert sub.shape == (1, 2, 3)
    np.testing.assert_allclose(sub, np.full((1, 2, 3), (7, 8, 9), dtype=np.float32))
    clipped = sample_grid(flat, (-10, -10, 100, 100), cols=1, rows=1)
    np.testing.assert_allclose(clipped, np.full((1, 1, 3), (7, 8, 9), dtype=np.float32))

    # Non-divisible cells cover the entire rect without dropping pixels.
    ramp = np.zeros((1, 5, 3), dtype=np.uint8)
    ramp[0, :, 0] = [0, 10, 20, 30, 40]
    cells = sample_grid(ramp, (0, 0, 5, 1), cols=2, rows=1)
    # Edges are [0, 2, 5]: first cell mean 5, second cell mean 30.
    assert cells[0, 0, 0] == pytest.approx(5.0)
    assert cells[0, 1, 0] == pytest.approx(30.0)


def test_cell_colors_median_and_inset_ignores_borders_and_glyphs():
    frame = np.full((20, 40, 3), (250, 250, 250), dtype=np.uint8)
    bases = [(10, 20, 30), (200, 100, 50)]
    glyphs = [(250, 0, 0), (0, 0, 255)]
    for i, (base, glyph) in enumerate(zip(bases, glyphs)):
        x = i * 20
        frame[6:14, x + 6 : x + 14] = base
        # 16 "glyph" pixels out of 64: the median must stay the base color.
        frame[6:10, x + 6 : x + 10] = glyph

    grid = cell_colors(frame, (0, 0, 40, 20), cols=2, rows=1, inset=0.3)
    assert grid.shape == (1, 2, 3)
    assert grid.dtype == np.float64
    np.testing.assert_allclose(grid[0, 0], bases[0])
    np.testing.assert_allclose(grid[0, 1], bases[1])

    # Without inset, the 336 border pixels dominate the 64 inner pixels.
    raw = cell_colors(frame, (0, 0, 40, 20), cols=2, rows=1, inset=0.0)
    np.testing.assert_allclose(raw[0, 0], (250, 250, 250))
    np.testing.assert_allclose(raw[0, 1], (250, 250, 250))

    # Rect clipping and empty rects behave like sample_grid.
    clipped = cell_colors(frame, (-5, -5, 45, 25), cols=2, rows=1, inset=0.3)
    np.testing.assert_allclose(clipped, grid)
    empty = cell_colors(frame, (5, 5, 5, 10), cols=2, rows=1)
    assert empty.shape == (1, 2, 3)
    assert not empty.any()
    outside = cell_colors(frame, (-10, -10, -5, -5), cols=2, rows=1)
    assert not outside.any()

    # Even-sized sample median averages the two middle values.
    strip = np.zeros((1, 4, 3), dtype=np.uint8)
    strip[0, :, 0] = [0, 0, 10, 100]
    one = cell_colors(strip, (0, 0, 4, 1), cols=1, rows=1, inset=0)
    assert one[0, 0, 0] == pytest.approx(5.0)


def test_cell_colors_validation_errors():
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        cell_colors(np.zeros((10, 10), dtype=np.uint8), (0, 0, 10, 10), 1, 1)
    with pytest.raises(ValueError):
        cell_colors(frame, (0, 0, 10, 10), 0, 1)
    with pytest.raises(ValueError):
        cell_colors(frame, (0, 0, 10, 10), 1, 1, inset=-0.1)
    with pytest.raises(ValueError):
        cell_colors(frame, (0, 0, 10, 10), 1, 1, inset=0.6)
    with pytest.raises(ValueError, match="too large"):
        cell_colors(frame, (0, 0, 10, 10), 10**6, 10**6)


def test_sample_grid_matches_naive_small_grid_clipping_and_empty_rects():
    def naive_cells(roi, cols, rows):
        h, w = roi.shape[:2]
        xs = (np.arange(cols + 1, dtype=np.int64) * w) // cols
        ys = (np.arange(rows + 1, dtype=np.int64) * h) // rows
        out = np.zeros((rows, cols, 3), dtype=np.float32)
        for r in range(rows):
            ya, yb = int(ys[r]), int(ys[r + 1])
            if yb <= ya:
                continue
            for c in range(cols):
                xa, xb = int(xs[c]), int(xs[c + 1])
                if xb <= xa:
                    continue
                out[r, c] = roi[ya:yb, xa:xb].mean(axis=(0, 1))
        return out

    rng = np.random.default_rng(31)
    frame = rng.integers(0, 256, size=(13, 17, 3), dtype=np.uint8)
    rect = (2, 3, 16, 12)
    cols, rows = 4, 5
    grid = sample_grid(frame, rect, cols=cols, rows=rows)
    expected = naive_cells(frame[3:12, 2:16], cols, rows)
    assert grid.shape == (rows, cols, 3)
    assert grid.dtype == np.float32
    np.testing.assert_array_equal(grid, expected)

    # Clipping an oversized rect is identical to sampling the frame bounds.
    clipped = sample_grid(frame, (-5, -4, 99, 99), cols=cols, rows=rows)
    np.testing.assert_array_equal(clipped, naive_cells(frame, cols, rows))

    # Degenerate or fully outside rects return zero-filled grids.
    empty_rect = sample_grid(frame, (5, 5, 5, 10), cols=cols, rows=rows)
    np.testing.assert_array_equal(
        empty_rect, np.zeros((rows, cols, 3), dtype=np.float32)
    )
    outside = sample_grid(frame, (-10, -10, -5, -5), cols=cols, rows=rows)
    np.testing.assert_array_equal(
        outside, np.zeros((rows, cols, 3), dtype=np.float32)
    )


def test_sample_grid_more_cells_than_pixels_yields_zero_empty_cells():
    frame = np.zeros((2, 3, 3), dtype=np.uint8)
    frame[:, :, 0] = [[10, 20, 30], [40, 50, 60]]
    frame[:, :, 1] = [[1, 2, 3], [4, 5, 6]]
    frame[:, :, 2] = 7
    grid = sample_grid(frame, (0, 0, 3, 2), cols=5, rows=4)
    assert grid.shape == (4, 5, 3)
    # Edge spans are xs=[0,0,1,1,2,3], ys=[0,0,1,1,2], so rows 0 and 2 and
    # columns 0 and 2 contain no pixels and stay zero.
    np.testing.assert_array_equal(grid[0], np.zeros((5, 3), dtype=np.float32))
    np.testing.assert_array_equal(grid[2], np.zeros((5, 3), dtype=np.float32))
    np.testing.assert_array_equal(
        grid[1, 0], np.zeros((3,), dtype=np.float32)
    )
    np.testing.assert_array_equal(
        grid[1, 2], np.zeros((3,), dtype=np.float32)
    )
    np.testing.assert_allclose(grid[1, 1], (10.0, 1.0, 7.0))
    np.testing.assert_allclose(grid[1, 3], (20.0, 2.0, 7.0))
    np.testing.assert_allclose(grid[1, 4], (30.0, 3.0, 7.0))
    np.testing.assert_allclose(grid[3, 1], (40.0, 4.0, 7.0))
    np.testing.assert_allclose(grid[3, 3], (50.0, 5.0, 7.0))
    np.testing.assert_allclose(grid[3, 4], (60.0, 6.0, 7.0))


def test_motion_components_moving_blob_and_uint8_threshold():
    prev = np.full((60, 80, 3), 10, dtype=np.uint8)
    cur = prev.copy()
    cur[12:22, 30:44] = 200  # 10x14 = 140 changed pixels
    comps = motion_components(prev, cur, threshold=24, min_area=12)
    assert len(comps) == 1
    comp = comps[0]
    assert comp["area"] == 140
    assert comp["bbox"] == (30, 12, 44, 22)
    assert comp["width"] == 14
    assert comp["height"] == 10
    assert comp["center"] == pytest.approx((36.5, 16.5))

    # Exactly at the threshold is unchanged; one above is changed.
    near = np.full((60, 80, 3), 34, dtype=np.uint8)  # delta 24 from 10
    assert motion_components(prev, near, threshold=24) == []
    above = prev.copy()
    above[5:10, 5:10] = 35  # delta 25
    assert motion_components(prev, above, threshold=24)[0]["area"] == 25

    # uint8-safe deltas across the 0..255 range (no wraparound).
    low = np.zeros((10, 10, 3), dtype=np.uint8)
    high = np.full((10, 10, 3), 250, dtype=np.uint8)
    assert motion_components(high, low, threshold=24)[0]["area"] == 100
    assert motion_components(low, high, threshold=24)[0]["area"] == 100
    mixed_prev = np.full((6, 6, 3), (10, 250, 20), dtype=np.uint8)
    mixed_cur = np.full((6, 6, 3), (250, 10, 20), dtype=np.uint8)
    assert motion_components(mixed_prev, mixed_cur, threshold=240) == []
    assert motion_components(mixed_prev, mixed_cur, threshold=239)[0]["area"] == 36


def test_motion_components_static_region_and_max_components():
    prev = np.zeros((100, 120, 3), dtype=np.uint8)
    assert motion_components(prev, prev.copy()) == []

    cur = prev.copy()
    cur[10:20, 10:20] = 100  # area 100 inside region
    cur[50:80, 80:110] = 100  # area 900 outside region

    inside = motion_components(prev, cur, region=(0, 0, 40, 40))
    assert [c["area"] for c in inside] == [100]
    assert inside[0]["bbox"] == (10, 10, 20, 20)
    assert inside[0]["center"] == pytest.approx((14.5, 14.5))
    outside = motion_components(prev, cur, region=(60, 40, 120, 100))
    assert [c["area"] for c in outside] == [900]
    assert outside[0]["bbox"] == (80, 50, 110, 80)
    assert motion_components(prev, cur, region=(40, 0, 60, 40)) == []

    # Three blobs of distinct sizes: sorted by area desc with max limit.
    three = np.zeros((100, 100, 3), dtype=np.uint8)
    three[0:2, 0:2] = 255  # area 4
    three[0:4, 10:20] = 255  # area 40
    three[10:20, 10:30] = 255  # area 200
    blank = np.zeros_like(three)
    comps = motion_components(blank, three, min_area=4, max_components=2)
    assert [c["area"] for c in comps] == [200, 40]
    all_comps = motion_components(blank, three, min_area=4, max_components=16)
    assert [c["area"] for c in all_comps] == [200, 40, 4]


def test_motion_components_handles_mismatch_and_empty_gracefully():
    frame = np.zeros((10, 12, 3), dtype=np.uint8)
    assert motion_components(frame, np.zeros((10, 13, 3), dtype=np.uint8)) == []
    zero = np.zeros((0, 0, 3), dtype=np.uint8)
    assert motion_components(zero, zero) == []
    flat = np.zeros((5,), dtype=np.uint8)
    assert motion_components(flat, flat) == []
    assert motion_components(frame, frame, region=(100, 100, 200, 200)) == []
    changed = frame.copy()
    changed[0, 0] = 255
    assert motion_components(frame, changed, min_area=1, max_components=0) == []
    # 2-D (grayscale) and zero-channel inputs are accepted too.
    gray_prev = np.zeros((8, 8), dtype=np.uint8)
    gray_cur = gray_prev.copy()
    gray_cur[2:4, 2:5] = 200
    assert motion_components(gray_prev, gray_cur, min_area=1)[0]["area"] == 6
    empty_ch = np.zeros((8, 8, 0), dtype=np.uint8)
    assert motion_components(empty_ch, empty_ch, min_area=1) == []


def test_color_fraction_grid_and_mask_fraction_grid():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    red = np.array((255, 0, 0), dtype=np.uint8)
    blue = np.array((0, 0, 255), dtype=np.uint8)
    frame[:, :] = blue
    frame[0:50, 0:50] = red  # TL: 1.0
    frame[0:50, 50:75] = red  # TR: half red
    frame[50:75, 0:25] = red  # BL: quarter red
    # BR: no red

    fractions = color_fraction_grid(
        frame, (0, 0, 100, 100), cols=2, rows=2, rgb=(255, 0, 0), tol=10
    )
    assert fractions.shape == (2, 2)
    assert fractions.dtype == np.float32
    np.testing.assert_allclose(
        fractions, np.array([[1.0, 0.5], [0.25, 0.0]], dtype=np.float32), atol=1e-6
    )

    regional = color_fraction_grid(
        frame, (50, 0, 100, 50), cols=2, rows=1, rgb=(255, 0, 0), tol=10
    )
    assert regional.shape == (1, 2)
    np.testing.assert_allclose(regional, np.array([[1.0, 0.0]], dtype=np.float32))

    # Clipping rect (-20,-20,70,70) selects the top-left 70x70 of the frame.
    # Cell edges are [0, 35, 70]. Rows 0..35 are fully red. In rows 35..70,
    # rows 35..50 are fully red and rows 50..70 are red only in columns 0..25.
    clipped = color_fraction_grid(
        frame, (-20, -20, 70, 70), cols=2, rows=2, rgb=(255, 0, 0), tol=10
    )
    expected = np.array(
        [[1.0, 1.0], [(15 * 35 + 20 * 25) / (35 * 35), 15 / 35]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(clipped, expected, atol=1e-6)

    mask = fractions > 0
    from_mask = mask_fraction_grid(mask, (0, 0, 2, 2), cols=2, rows=2)
    assert from_mask.dtype == np.float32
    np.testing.assert_allclose(
        from_mask, np.array([[1.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    )

    empty = color_fraction_grid(
        frame, (500, 500, 600, 600), cols=2, rows=2, rgb=(255, 0, 0), tol=10
    )
    assert empty.shape == (2, 2)
    assert not empty.any()


# --------------------------------------------------------------------- bfs_path
def test_bfs_path_open_grid_shortest_and_does_not_mutate():
    blocked = np.zeros((5, 5), dtype=np.uint8)
    before = blocked.copy()
    start, goal = (0, 0), (4, 4)
    path = bfs_path(start, goal, blocked, width=5, height=5)

    assert path[0] == start and path[-1] == goal
    assert len(path) == 9  # Manhattan 8 moves + start cell
    assert len(set(path)) == len(path)
    for (ax, ay), (bx, by) in zip(path, path[1:]):
        assert abs(ax - bx) + abs(ay - by) == 1
        assert 0 <= bx < 5 and 0 <= by < 5
        assert not blocked[by, bx]
    np.testing.assert_array_equal(blocked, before)

    # Start == goal on a free cell is a single-cell path.
    assert bfs_path((2, 3), (2, 3), blocked, width=5, height=5) == [(2, 3)]


def test_bfs_path_detour_around_wall_and_unreachable():
    blocked = np.zeros((7, 10), dtype=bool)
    blocked[0:5, 5] = True  # wall; gap only at y >= 5
    path = bfs_path((0, 0), (9, 0), blocked, width=10, height=7)
    assert path[0] == (0, 0) and path[-1] == (9, 0)
    # Must go down 5, across 9, back up 5 => 19 moves => 20 cells.
    assert len(path) == 20
    for x, y in path:
        assert not blocked[y, x]
        assert 0 <= x < 10 and 0 <= y < 7
    for (ax, ay), (bx, by) in zip(path, path[1:]):
        assert abs(ax - bx) + abs(ay - by) == 1

    # Fully sealed wall.
    wall = np.zeros((6, 8), dtype=bool)
    wall[:, 4] = True
    assert bfs_path((0, 0), (7, 5), wall, width=8, height=6) == []

    # 0/1 weighted grid is treated as blocked where nonzero.
    weighted = blocked.astype(np.uint8) * 255
    assert bfs_path((0, 0), (9, 0), weighted, width=10, height=7) == path


def test_bfs_path_invalid_inputs():
    blocked = np.zeros((5, 5), dtype=bool)
    blocked[2, 2] = True
    assert bfs_path((0, 0), (4, 4), blocked, width=5, height=5) != []
    assert bfs_path((-1, 0), (4, 4), blocked, width=5, height=5) == []
    assert bfs_path((0, 0), (5, 4), blocked, width=5, height=5) == []
    assert bfs_path((2, 2), (4, 4), blocked, width=5, height=5) == []
    assert bfs_path((0, 0), (2, 2), blocked, width=5, height=5) == []
    assert bfs_path((2, 2), (2, 2), blocked, width=5, height=5) == []
    assert bfs_path((0, 0), (4, 4), blocked[:3], width=5, height=5) == []
    assert bfs_path((0, 0), (4, 4), blocked, width=0, height=5) == []


# --------------------------------------------------------------- match_template
def test_match_template_known_offset_and_region():
    rng = np.random.default_rng(11)
    frame = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
    template = rng.integers(0, 256, (24, 32, 3), dtype=np.uint8)
    tx, ty = 140, 90
    frame[ty : ty + 24, tx : tx + 32] = template

    result = match_template(frame, template, threshold=0.9)
    assert result is not None
    assert result["bbox"] == (tx, ty, tx + 32, ty + 24)
    assert result["center"] == pytest.approx((tx + 15.5, ty + 11.5))
    assert result["score"] >= 0.999

    # With a search region, returned coordinates remain full-frame.
    regional = match_template(
        frame, template, threshold=0.9, region=(100, 50, 260, 180)
    )
    assert regional is not None
    assert regional["bbox"] == (tx, ty, tx + 32, ty + 24)
    assert regional["center"] == pytest.approx((tx + 15.5, ty + 11.5))
    assert regional["score"] >= 0.999

    # Region that excludes the pasted patch cannot match it.
    outside = match_template(
        frame, template, threshold=0.9, region=(0, 0, 80, 80)
    )
    assert outside is None


def test_match_template_no_match_and_edge_cases():
    rng = np.random.default_rng(21)
    frame = rng.integers(0, 256, (160, 200, 3), dtype=np.uint8)
    template = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)

    # A random template has no 0.999 correlation anywhere in random noise.
    assert match_template(frame, template, threshold=0.999) is None

    # Constant template has zero variance -> undefined NCC -> None.
    flat = np.zeros((20, 20, 3), dtype=np.uint8)
    assert match_template(frame, flat, threshold=0.0) is None

    # Template larger than frame / region.
    too_big = np.zeros((300, 300, 3), dtype=np.uint8)
    assert match_template(frame, too_big, threshold=0.0) is None
    big_patch = frame[0:80, 0:100].copy()
    assert match_template(frame, big_patch, threshold=0.0, region=(0, 0, 50, 50)) is None

    # Empty region.
    assert match_template(frame, template, region=(50, 50, 50, 80)) is None


def test_match_template_1280x720_64x64_speed_and_accuracy():
    rng = np.random.default_rng(99)
    frame = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    template = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    tx, ty = 500, 300
    frame[ty : ty + 64, tx : tx + 64] = template

    start = time.perf_counter()
    result = match_template(frame, template, threshold=0.9)
    elapsed = time.perf_counter() - start
    assert result is not None
    assert result["bbox"] == (tx, ty, tx + 64, ty + 64)
    assert result["score"] >= 0.999
    assert elapsed < 1.5


# -------------------------------------------------------------- grid detection
def _checker_frame(cols, rows, cell, dark=(30, 30, 30), light=(210, 210, 210)):
    height = rows * cell
    width = cols * cell
    ys, xs = np.mgrid[0:height, 0:width]
    light_mask = (((xs // cell) + (ys // cell)) % 2) == 0
    frame = np.empty((height, width, 3), dtype=np.uint8)
    frame[...] = dark
    frame[light_mask] = light
    return frame


def _grid_line_frame(
    cols, rows, cell_w, cell_h, bg=(220, 220, 220), line=(20, 20, 20)
):
    width = cols * cell_w
    height = rows * cell_h
    frame = np.full((height, width, 3), bg, dtype=np.uint8)
    for c in range(cols + 1):
        x = min(width - 1, c * cell_w)
        frame[:, x : min(width, x + 2)] = line
    for r in range(rows + 1):
        y = min(height - 1, r * cell_h)
        frame[y : min(height, y + 2), :] = line
    return frame


def _optional_temp_image(name):
    try:
        from PIL import Image
    except Exception:
        pytest.skip("Pillow is not available")
    candidates = [
        Path(tempfile.gettempdir()) / name,
        Path("C:/Users/Lenovo/AppData/Local/Temp") / name,
    ]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        pytest.skip(f"{name} not available")
    return np.asarray(Image.open(path).convert("RGB"))


def test_detect_grid_checkerboard_exact_contract():
    frame = _checker_frame(6, 6, 60)
    result = detect_grid(frame, (0, 0, 360, 360))
    assert result is not None
    assert set(result) == {
        "cols",
        "rows",
        "cell_w",
        "cell_h",
        "confidence",
        "x0",
        "y0",
        "x1",
        "y1",
    }
    assert type(result["cols"]) is int and result["cols"] == 6
    assert type(result["rows"]) is int and result["rows"] == 6
    assert result["cell_w"] == pytest.approx(60.0)
    assert result["cell_h"] == pytest.approx(60.0)
    assert result["cell_w"] == pytest.approx(
        (result["x1"] - result["x0"]) / result["cols"]
    )
    assert result["cell_h"] == pytest.approx(
        (result["y1"] - result["y0"]) / result["rows"]
    )
    assert (result["x0"], result["y0"], result["x1"], result["y1"]) == (
        0,
        0,
        360,
        360,
    )
    assert 0.8 <= result["confidence"] <= 1.0

    # Same board with a margin, and a tight max-cols cap that cannot fit it.
    framed = np.full((500, 600, 3), 90, dtype=np.uint8)
    framed[70:430, 120:480] = frame
    assert detect_grid(framed, (120, 70, 480, 430))["cols"] == 6
    assert detect_grid(frame, (0, 0, 360, 360), max_cols=4) is None


def test_detect_grid_grid_lines_and_colored_alternating_tiles():
    lines = _grid_line_frame(8, 5, 80, 80)
    detected = detect_grid(lines, (0, 0, 640, 400))
    assert detected is not None
    assert (detected["cols"], detected["rows"]) == (8, 5)
    assert detected["cell_w"] == pytest.approx(80.0)
    assert detected["cell_h"] == pytest.approx(80.0)
    assert detected["confidence"] >= 0.8

    # Equal-luminance red/green tiles: a luminance-only detector would fail.
    colored = _checker_frame(
        6, 6, 60, dark=(0, 102, 0), light=(200, 0, 0)
    )
    detected_color = detect_grid(colored, (0, 0, 360, 360))
    assert detected_color is not None
    assert (detected_color["cols"], detected_color["rows"]) == (6, 6)
    assert detected_color["confidence"] >= 0.7


def test_detect_grid_repeated_cell_textures():
    # Each cell contains the same centered icon; cell borders have no edge.
    frame = np.full((360, 480, 3), 200, dtype=np.uint8)
    for r in range(6):
        for c in range(8):
            y, x = r * 60, c * 60
            frame[y + 20 : y + 40, x + 20 : x + 40] = 40
    detected = detect_grid(frame, (0, 0, 480, 360))
    assert detected is not None
    assert (detected["cols"], detected["rows"]) == (8, 6)
    assert detected["confidence"] >= 0.5

    # Identical random textures tiled per cell.
    rng = np.random.default_rng(4)
    tile = rng.integers(0, 256, (60, 60, 3), dtype=np.uint8)
    tiled = np.tile(tile, (6, 8, 1))
    detected_tiles = detect_grid(tiled, (0, 0, 480, 360))
    assert detected_tiles is not None
    assert (detected_tiles["cols"], detected_tiles["rows"]) == (8, 6)


def test_detect_grid_rejects_non_grid_content():
    rng = np.random.default_rng(123)
    noise = rng.integers(0, 256, (360, 480, 3), dtype=np.uint8)
    assert detect_grid(noise, (0, 0, 480, 360)) is None

    # Photo-like smooth content (blurred noise).
    Image = pytest.importorskip("PIL.Image")
    ImageFilter = pytest.importorskip("PIL.ImageFilter")
    blurred_image = Image.fromarray(noise).filter(ImageFilter.GaussianBlur(4))
    blurred = np.asarray(blurred_image).astype(np.uint8)
    assert detect_grid(blurred, (0, 0, 480, 360)) is None

    # A smooth lighting gradient has no periodic cells.
    gradient = np.zeros((360, 480, 3), dtype=np.uint8)
    gradient[:, :, 0] = np.linspace(0, 255, 480, dtype=np.uint8)[None, :]
    gradient[:, :, 1] = np.linspace(0, 255, 360, dtype=np.uint8)[:, None]
    assert detect_grid(gradient, (0, 0, 480, 360)) is None

    # Flat image and single step edge are not periodic grids.
    assert detect_grid(
        np.full((120, 160, 3), 128, dtype=np.uint8), (0, 0, 160, 120)
    ) is None
    step = np.full((200, 300, 3), 200, dtype=np.uint8)
    step[:, 150:] = 30
    assert detect_grid(step, (0, 0, 300, 200)) is None


def test_detect_grid_tiny_empty_rect_and_clipping():
    frame = _checker_frame(6, 6, 60)
    assert detect_grid(frame, (5, 5, 5, 5)) is None
    assert detect_grid(frame, (10, 10, 5, 5)) is None
    assert detect_grid(frame, (0, 0, 10, 10)) is None
    # True cells (60px) below min_cell must not be aliased to coarser cells.
    assert detect_grid(frame, (0, 0, 360, 360), min_cell=70) is None
    assert detect_grid(frame, (0, 0, 360, 360), min_cell=200) is None

    clipped = detect_grid(frame, (-25, -15, 410, 390))
    assert clipped is not None
    assert (clipped["cols"], clipped["rows"]) == (6, 6)
    assert (clipped["x0"], clipped["y0"], clipped["x1"], clipped["y1"]) == (
        0,
        0,
        360,
        360,
    )

    # Board near the top-left of a larger frame with rect extending outside.
    big = np.full((520, 640, 3), 90, dtype=np.uint8)
    big[:360, :360] = frame
    clipped_big = detect_grid(big, (-40, -30, 360, 360))
    assert clipped_big is not None
    assert (clipped_big["cols"], clipped_big["rows"]) == (6, 6)
    assert (
        clipped_big["x0"],
        clipped_big["y0"],
        clipped_big["x1"],
        clipped_big["y1"],
    ) == (0, 0, 360, 360)

    empty = np.zeros((0, 0, 3), dtype=np.uint8)
    assert detect_grid(empty, (0, 0, 10, 10)) is None


def test_detect_grid_real_snake_screenshot():
    frame = _optional_temp_image("real_snake_screen.jpg")
    if frame.shape[:2] != (720, 1280):
        pytest.skip("unexpected real_snake_screen.jpg dimensions")
    result = detect_grid(frame, (357, 167, 912, 657))
    assert result is not None
    assert (result["cols"], result["rows"]) == (17, 15)
    assert (result["x0"], result["y0"], result["x1"], result["y1"]) == (
        357,
        167,
        912,
        657,
    )
    assert result["cell_w"] == pytest.approx(555 / 17)
    assert result["cell_h"] == pytest.approx(490 / 15)
    assert result["confidence"] >= 0.5


def test_detect_grid_native_resolution_snake_board_44px_cells():
    """Native 1920x1080 board: 44px cells with center splash overlay.

    Regression: a sub-period at cell/5 (8.8px) implied 75 columns, beyond
    max_cols=64, but still vetoed the real 17x15 grid as a "harmonic" when
    detection ran at full native resolution instead of the 1280px preview.
    """
    from PIL import Image

    path = Path(__file__).resolve().parent / "assets" / "snake_board_native_17x15.png"
    frame = np.asarray(Image.open(path).convert("RGB"))
    assert frame.shape[:2] == (660, 749)
    result = detect_grid(frame, (0, 0, 749, 660))
    assert result is not None
    assert (result["cols"], result["rows"]) == (17, 15)
    assert result["cell_w"] == pytest.approx(749 / 17, abs=0.01)
    assert result["cell_h"] == pytest.approx(660 / 15, abs=0.01)
    assert result["confidence"] >= 0.5


def test_detect_grid_survives_bilinear_downscale_not_nearest():
    """Controller shared frames downscale 1920->1280; bilinear keeps the grid."""
    from PIL import Image

    from airdrive.core.capture.gate import downscale

    path = Path(__file__).resolve().parent / "assets" / "snake_board_native_17x15.png"
    image = Image.open(path).convert("RGB")
    nearest = np.asarray(image.resize((499, 440), Image.Resampling.NEAREST))
    assert detect_grid(nearest, (0, 0, 499, 440)) is None
    bilinear = np.asarray(downscale(image, 499))
    result = detect_grid(bilinear, (0, 0, 499, 440))
    assert result is not None
    assert (result["cols"], result["rows"]) == (17, 15)
    assert result["confidence"] >= 0.5


def test_detect_grid_real_grid_game_screenshot():
    frame = _optional_temp_image("grid_game_screen.jpg")
    if frame.shape[:2] != (720, 1280):
        pytest.skip("unexpected grid_game_screen.jpg dimensions")
    result = detect_grid(frame, (407, 248, 776, 617))
    assert result is not None
    assert (result["cols"], result["rows"]) == (6, 6)
    assert result["cell_w"] == pytest.approx(369 / 6)
    assert result["cell_h"] == pytest.approx(369 / 6)
    assert result["confidence"] >= 0.5


def test_detect_grid_runtime_sanity():
    frame = _grid_line_frame(8, 5, 80, 80)
    detect_grid(_checker_frame(2, 2, 20), (0, 0, 40, 40))  # warm-up
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        result = detect_grid(frame, (0, 0, 640, 400))
        best = min(best, time.perf_counter() - start)
        assert result is not None
        assert (result["cols"], result["rows"]) == (8, 5)
    assert best < 0.5


# -------------------------------------------------------------- performance
def test_find_all_color_sorted_bounded_and_region_coords():
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    frame[10:20, 10:20] = (200, 30, 40)  # area 100
    frame[30:50, 30:60] = (200, 30, 40)  # area 600
    frame[80:81, 80:81] = (200, 30, 40)  # area 1 speck
    blobs = find_all_color(frame, (200, 30, 40), tol=2, min_area=6)
    assert [b["area"] for b in blobs] == [600, 100]
    assert blobs[0]["bbox"] == (30, 30, 60, 50)
    assert blobs[1]["bbox"] == (10, 10, 20, 20)
    regional = find_all_color(
        frame, (200, 30, 40), tol=2, min_area=6, region=(5, 5, 25, 25)
    )
    assert len(regional) == 1 and regional[0]["bbox"] == (10, 10, 20, 20)
    assert [b["area"] for b in find_all_color(frame, (200, 30, 40), tol=2, limit=1)] == [600]
    assert find_all_color(frame, (200, 30, 40), tol=2, limit=0) == []
    assert find_all_color(frame, (1, 2, 3), tol=0) == []
    assert find_all_color(frame, (200, 30, 40), tol=2, region=(110, 60, 120, 100)) == []


def _shifted(prev, dx, dy):
    out = np.zeros_like(prev)
    height, width = prev.shape[:2]
    y0, y1 = max(0, dy), min(height, height + dy)
    x0, x1 = max(0, dx), min(width, width + dx)
    out[y0:y1, x0:x1] = prev[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
    return out


def test_estimate_motion_synthetic_integer_shifts_and_region():
    rng = np.random.default_rng(7)
    prev = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    for dx, dy in ((5, -4), (-6, 7), (0, 0)):
        cur = _shifted(prev, dx, dy)
        out = estimate_motion(prev, cur, max_shift=24)
        assert out is not None
        assert (out["dx"], out["dy"]) == (dx, dy)
        assert isinstance(out["dx"], int) and isinstance(out["dy"], int)
        assert 0.0 < out["confidence"] <= 1.0
        assert out["confidence"] > 0.5
    # Region is clipped and uses the same content-displacement sign.
    cur = _shifted(prev, 3, 2)
    regional = estimate_motion(prev, cur, region=(20, 10, 140, 110), max_shift=16)
    assert regional is not None
    assert (regional["dx"], regional["dy"]) == (3, 2)
    assert regional["confidence"] > 0.3
    # Grayscale input also works.
    gray = prev[..., 0]
    gray_out = estimate_motion(gray, _shifted(gray, -2, 4), max_shift=16)
    assert gray_out is not None and (gray_out["dx"], gray_out["dy"]) == (-2, 4)


def test_estimate_motion_flat_and_invalid_inputs():
    flat = np.full((40, 60, 3), 120, dtype=np.uint8)
    out = estimate_motion(flat, flat.copy())
    assert out == {"dx": 0, "dy": 0, "confidence": 0.0}
    moved = flat.copy()
    moved[5:10, 5:10] = 200
    assert estimate_motion(flat, moved) == {"dx": 0, "dy": 0, "confidence": 0.0}
    frame = np.zeros((40, 60, 3), dtype=np.uint8)
    assert estimate_motion(frame, frame[:20]) is None
    assert estimate_motion(frame, frame[:, :, 0]) is None
    assert estimate_motion(frame, frame, region=(70, 30, 80, 40)) is None
    assert estimate_motion(frame, frame, region=(10, 10, 10, 10)) is None
    with pytest.raises(ValueError):
        estimate_motion(frame, frame, max_shift=0)


def test_connected_components_300x300_performance():
    rng = np.random.default_rng(2024)
    mask = rng.random((300, 300)) < 0.5
    # Warm up one tiny call so timings reflect the algorithm, not imports.
    connected_components(np.eye(4, dtype=bool))

    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        comps = connected_components(mask, min_area=4, max_components=64)
        best = min(best, time.perf_counter() - start)
        assert len(comps) <= 64
    assert best < 0.05
