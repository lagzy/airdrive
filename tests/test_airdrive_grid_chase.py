"""Deterministic unit tests for grid-chase perception and safety helpers."""

import numpy as np

from airdrive.grid_chase import _head_from_eyes_ex, _plan_move


class _FakeAPI:
    def __init__(self, comps):
        self._comps = comps

    def components(self, mask, min_area=2, max_components=30):
        return list(self._comps)


def test_eye_pair_is_trusted_inside_folded_body_not_only_core_endpoint():
    cols = rows = 5
    cw = ch = 20
    roi = np.zeros((rows * ch, cols * cw, 3), dtype=np.uint8)
    blue = np.ones((rows * ch, cols * cw), dtype=bool)
    fill = np.zeros((rows, cols), dtype=float)
    # T-shaped core: (2, 2) has degree 3 and is NOT a core endpoint.
    body = {(1, 2), (2, 2), (3, 2), (2, 1)}
    for x, y in body:
        fill[y][x] = 0.6
    # Eyes side by side in global cell (2, 2); sub-origin is y=(miny-1)*ch=0.
    comps = [
        {"bbox": (42, 43, 47, 48), "center": (44.5, 45.5), "area": 30.0},
        {"bbox": (52, 43, 57, 48), "center": (54.5, 45.5), "area": 30.0},
    ]
    cell, axis, n_eyes = _head_from_eyes_ex(
        roi, blue, body, _FakeAPI(comps), cols, rows, cw, ch,
        hint=(2, 2), fill=fill,
    )
    assert (cell, axis, n_eyes) == ((2, 2), "v", 2)


def test_plan_move_does_not_enter_one_cell_self_collision_pocket():
    # Approaching the top wall leftward with the body two rows below: turning
    # down enters a one-cell pocket (the next cell is body).  Moving along the
    # wall is the only survivable option.
    key, _ = _plan_move(
        (12, 0), (-1, 0), {(12, 2)}, None, 17, 15, tail=(12, 2)
    )
    assert key == "left"
