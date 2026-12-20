"""The `underline` draw verb end to end and the overlay's live drawing count."""
from __future__ import annotations

import math
import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.environ.get("QT_QPA_PLATFORM") == "offscreen" and sys.platform == "win32":
    font_dir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    if os.path.isdir(font_dir):
        os.environ.setdefault("QT_QPA_FONTDIR", font_dir)

from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor, QImage, QPainter

from airdrive import draw_render as dr
from airdrive import theme
from airdrive.core.commands import NORM1000, Command, Rejected, parse_all, parse_line

WIDTH, HEIGHT = 800, 600


class Elements(dict):
    table = "t1"


def test_underline_parses_coordinates_options_and_round_trips():
    cmd = parse_line('underline 40 80 240 80 "Total" color=red width=5 @u1', width=WIDTH, height=HEIGHT)
    assert isinstance(cmd, Command)
    assert cmd.verb == "underline"
    assert cmd.args == {
        "x1": 40, "y1": 80, "x2": 240, "y2": 80,
        "label": "Total", "id": "u1", "color": "red", "width": 5,
    }
    assert cmd.raw == 'underline 40 80 240 80 "Total" @u1 color=red width=5'
    again = parse_line(cmd.raw, width=WIDTH, height=HEIGHT)
    assert isinstance(again, Command) and again.verb == "underline" and again.args == cmd.args


def test_underline_parses_element_reference():
    els = Elements({3: {"id": "row-1", "x": 10, "y": 20, "w": 120, "h": 30}})
    cmd = parse_line('underline #3 "Row" color=blue width=4 keep', width=WIDTH, height=HEIGHT, elements=els)
    assert isinstance(cmd, Command)
    assert cmd.verb == "el_underline"
    assert cmd.args["el"] == 3
    assert cmd.args["element"] == els[3]
    assert cmd.args["label"] == "Row"
    assert cmd.args["color"] == "blue" and cmd.args["width"] == 4 and cmd.args["keep"] is True
    assert cmd.raw == 'underline #3 "Row" color=blue width=4 keep'


def test_underline_rejects_bad_geometry_and_options():
    assert isinstance(parse_line("underline 40 80", width=WIDTH, height=HEIGHT), Rejected)
    assert isinstance(parse_line("underline 40 80 40 80", width=WIDTH, height=HEIGHT), Rejected)
    assert isinstance(parse_line("underline -5 80 200 80", width=WIDTH, height=HEIGHT), Rejected)
    assert isinstance(parse_line("underline 40 80 900 80", width=WIDTH, height=HEIGHT), Rejected)
    assert isinstance(parse_line("underline 40 80 200 80 width=99", width=WIDTH, height=HEIGHT), Rejected)
    assert isinstance(parse_line("underline 40 80 200 80 width=0", width=WIDTH, height=HEIGHT), Rejected)
    no_elements = parse_line("underline #1", width=WIDTH, height=HEIGHT)
    assert no_elements is None or isinstance(no_elements, Rejected)


def test_underline_converts_from_norm1000_grid():
    parsed = parse_all("underline 100 500 800 500", width=1000, height=500, space=NORM1000)
    assert len(parsed) == 1
    cmd = parsed[0]
    assert isinstance(cmd, Command) and cmd.verb == "underline"
    assert (cmd.args["x1"], cmd.args["y1"], cmd.args["x2"], cmd.args["y2"]) == (100, 250, 800, 250)
    # A grid line whose endpoints collapse to one pixel is rejected.
    tiny = parse_all("underline 100 500 105 500", width=10, height=10, space=NORM1000)
    assert len(tiny) == 1 and isinstance(tiny[0], Rejected)


# ---- overlay ----------------------------------------------------------------
@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def overlay(qapp):
    from airdrive.bridge import Bridge
    from airdrive.overlay import AirDriveOverlay

    bridge = Bridge()
    ov = AirDriveOverlay(bridge, preview_size=(WIDTH, HEIGHT))
    yield bridge, ov
    ov._timer.stop()
    ov.clear_all(by_user=False)


def test_underline_item_geometry_layout_and_count(overlay):
    bridge, ov = overlay
    counts: list[int] = []
    bridge.drawings_changed.connect(counts.append)

    cmd = parse_line('underline 100 200 300 200 "Total" color=red width=5 @u1', width=WIDTH, height=HEIGHT)
    ov.apply_command(cmd, WIDTH, HEIGHT)
    assert ov.drawing_count() == 1
    assert counts == [1]

    it = ov.items()[0]
    assert it.verb == "underline"
    assert it.id == "u1"
    assert it.width == 5.0
    assert it.text == "Total"
    assert it.keep is False
    assert it.color == theme.resolve_draw_color("red")
    assert it.a == QPointF(100, 200) and it.b == QPointF(300, 200)

    lay = dr.item_layout(it, float(WIDTH), float(HEIGHT))
    assert lay.hit_rect.contains(it.a) and lay.hit_rect.contains(it.b)
    assert lay.pill_rect is not None
    assert lay.visual_rect is not None and lay.visual_rect.contains(lay.pill_rect)
    # The underline is lightly hand-drawn: its path bows off the straight line
    # while keeping the given endpoints.
    path = it.path()
    assert path.pointAtPercent(0.0) == it.a
    assert path.pointAtPercent(1.0) == it.b
    assert path.boundingRect().height() > 0.5


def test_underline_default_width_and_element_bottom_edge(overlay):
    _, ov = overlay
    cmd = parse_line("underline 100 200 300 200", width=WIDTH, height=HEIGHT)
    ov.apply_command(cmd, WIDTH, HEIGHT)
    it = ov.items()[0]
    assert it.width == 3.0 and it.text == ""
    assert dr.item_layout(it, float(WIDTH), float(HEIGHT)).pill_rect is None

    ov.clear_all(by_user=False)
    el_cmd = Command(
        "el_underline",
        {"el": 4, "element": {"x": 20, "y": 30, "w": 120, "h": 30}, "label": "Row", "color": "blue"},
        "underline #4",
        0,
    )
    ov.apply_command(el_cmd, WIDTH, HEIGHT)
    it = ov.items()[0]
    assert it.verb == "underline"
    assert it.a == QPointF(20, 62) and it.b == QPointF(140, 62)
    assert it.text == "Row"


def test_count_signal_on_replace_dismiss_erase_clear_and_expiry(overlay):
    bridge, ov = overlay
    counts: list[int] = []
    bridge.drawings_changed.connect(counts.append)

    ov.apply_command(parse_line("underline 100 200 300 200 @a", width=WIDTH, height=HEIGHT), WIDTH, HEIGHT)
    assert counts == [1]
    # Replacing an existing id keeps the count unchanged (no duplicate signal).
    ov.apply_command(parse_line("underline 120 220 340 220 @a", width=WIDTH, height=HEIGHT), WIDTH, HEIGHT)
    assert counts == [1] and len(ov.items()) == 1
    assert ov.items()[0].a == QPointF(120, 220)

    ov.apply_command(parse_line("underline 400 300 600 300 @b", width=WIDTH, height=HEIGHT), WIDTH, HEIGHT)
    assert counts == [1, 2]
    assert ov.dismiss("missing", by_user=False) is False
    assert counts == [1, 2]
    assert ov.dismiss("b", by_user=False) is True
    assert counts == [1, 2, 1]

    # Region erase removes the remaining item.
    ov.apply_command(parse_line("erase 0 0 700 500", width=WIDTH, height=HEIGHT), WIDTH, HEIGHT)
    assert ov.items() == [] and counts == [1, 2, 1, 0]

    # TTL expiry removes a fading item and publishes the new count.
    ov.apply_command(parse_line("underline 100 200 300 200 @c", width=WIDTH, height=HEIGHT), WIDTH, HEIGHT)
    it = ov.items()[0]
    ov._tick(it.until + dr.FADE_OUT + 0.5)
    assert ov.items() == [] and counts == [1, 2, 1, 0, 1, 0]

    # A kept item survives and does not publish a spurious count.
    ov.apply_command(parse_line("underline 100 200 300 200 keep @d", width=WIDTH, height=HEIGHT), WIDTH, HEIGHT)
    ov._tick(it.until + 100.0)
    assert len(ov.items()) == 1 and counts == [1, 2, 1, 0, 1, 0, 1]

    ov.clear_all(by_user=False)
    assert counts[-1] == 0 and counts == [1, 2, 1, 0, 1, 0, 1, 0]
    ov.clear_all(by_user=False)
    assert counts == [1, 2, 1, 0, 1, 0, 1, 0]


def test_drag_cursor_follows_path_and_finishes_with_action(qapp):
    from airdrive.bridge import Bridge
    from airdrive.overlay import (
        CURSOR_DRAG_LEAD_S,
        CURSOR_DRAG_TOTAL_S,
        AirDriveOverlay,
    )

    bridge = Bridge()
    ov = AirDriveOverlay(bridge, preview_size=(800, 600))
    clock = [10.0]
    ov._clock = lambda: clock[0]
    try:
        bridge.agent_drag.emit("Drag", 100, 100, 500, 300, 800, 600)
        cur = ov._cursor
        assert cur is not None and cur.get("legs")
        lead_t = 10.0 + CURSOR_DRAG_LEAD_S
        end_t = 10.0 + CURSOR_DRAG_TOTAL_S
        # The cursor reaches the press point just before drag movement starts.
        assert dr.agent_cursor_pos(cur, lead_t) == (100.0, 100.0)
        # Then it traverses the drag path and is at the endpoint before mouse-up.
        mid = dr.agent_cursor_pos(cur, lead_t + (end_t - lead_t) / 2.0)
        assert 100.0 < mid[0] < 500.0 and 100.0 < mid[1] < 300.0
        assert dr.agent_cursor_pos(cur, end_t) == (500.0, 300.0)
        # It is stationary after the action finishes (no delayed drift).
        assert dr.agent_cursor_pos(cur, end_t + 0.3) == (500.0, 300.0)

        # A subsequent normal action clears the drag legs and retargets.
        clock[0] = lead_t
        bridge.agent_action.emit("Click", 200, 150, 800, 600)
        assert "legs" not in ov._cursor
        assert dr.agent_cursor_pos(ov._cursor, lead_t + 0.3) == (200.0, 150.0)
        assert ov._cursor["glide"] <= 0.16
    finally:
        ov._timer.stop()
        ov.close()


def test_underline_paints_partially_then_fully_with_label(qapp):
    item = dr.DrawItem(
        id="u",
        verb="underline",
        color=QColor("#ff8a3d"),
        width=4.0,
        text="Total",
        a=QPointF(60, 100),
        b=QPointF(260, 100),
        start=0.0,
        draw_time=1.0,
        until=math.inf,
    )

    def render(now: float) -> QImage:
        img = QImage(400, 200, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(QColor(0, 0, 0, 0))
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        dr.paint_item(p, item, now, 400.0, 200.0)
        p.end()
        return img

    partial = render(0.05)
    assert partial.pixelColor(65, 100).alpha() > 0
    assert partial.pixelColor(255, 100).alpha() == 0

    full = render(10.0)
    assert full.pixelColor(255, 100).alpha() > 0
    # The label pill is rendered beneath the underline.
    lay = dr.item_layout(item, 400.0, 200.0)
    assert lay.pill_rect is not None
    c = lay.pill_rect.center()
    assert full.pixelColor(int(c.x()), int(c.y())).alpha() > 0
