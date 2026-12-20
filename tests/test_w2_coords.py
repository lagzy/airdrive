"""W2 coordinate mapping hardening tests: multi-monitor, negative origins, DPI."""

from __future__ import annotations

import ctypes
import sys
import types

import pytest

from airdrive import linux_atspi, uia
from airdrive.core.act import windows as win_act
from airdrive.core.act.mapping import (
    Mapping,
    display_bounds,
    display_contains,
    frame_to_screen,
    frame_to_screen_rect,
    screen_to_frame,
    screen_to_frame_rect,
)
from airdrive.core.capture import displays
from airdrive.core.types import DisplayGeometry, Frame


def _frame(width: int = 1280, height: int = 720, display: DisplayGeometry | None = None) -> Frame:
    return Frame(jpeg=b"", width=width, height=height, t=0.0, display=display)


def _secondary(
    x: float = -1920,
    y: float = -200,
    width: float = 2560,
    height: float = 1440,
    *,
    display_id: int = 2,
    scale: float = 1.0,
) -> DisplayGeometry:
    return DisplayGeometry(
        display_id=display_id,
        x=x,
        y=y,
        width_pt=width,
        height_pt=height,
        scale=scale,
        is_main=False,
    )


# ------------------------------------------------------------------ DisplayGeometry
def test_display_geometry_native_size_rect_and_half_open_contains():
    d = _secondary()
    assert d.native_width == 2560.0 and d.native_height == 1440.0
    assert d.frame_rect == (-1920.0, -200.0, 2560.0, 1440.0)
    assert d.contains(-1920, -200)
    assert d.contains(639.9, 1239.9)
    assert not d.contains(640, 0)  # right edge is exclusive
    assert not d.contains(0, 1240)
    assert not d.contains(-1920.01, -200)
    assert not d.contains(float("nan"), 0)
    assert not d.contains(0, float("inf"))

    # Retina: width_pt is Quartz points; backing pixels = points * scale.
    retina = DisplayGeometry(1, 0, 0, 1710, 1112, scale=2.0)
    assert retina.native_width == 3420.0
    assert retina.native_height == 2224.0

    # Windows physical pixels use scale=1; no double scaling.
    win = DisplayGeometry(1, 0, 0, 2400, 1350, scale=1.0)
    assert win.native_width == 2400.0 and win.native_height == 1350.0

    # Degenerate/odd scale never makes native size explode or collapse.
    odd = DisplayGeometry(1, 0, 0, 100, 50, scale=float("nan"))
    assert odd.native_width == 100.0 and odd.native_height == 50.0
    zero = DisplayGeometry(1, 0, 0, 0, 0, scale=1.0)
    assert not zero.contains(0, 0)


# ------------------------------------------------------------------ Mapping
def test_mapping_roundtrip_negative_origin_and_downscaled_1280_frame():
    display = _secondary()
    mapping = Mapping.for_frame(_frame(1280, 720, display))
    assert (mapping.origin_x, mapping.origin_y) == (-1920.0, -200.0)
    assert (mapping.width_pt, mapping.height_pt) == (2560.0, 1440.0)
    assert mapping.display_id == 2

    for x, y in [(0, 0), (1, 0), (0, 1), (639, 359), (1278, 718), (1279, 719)]:
        gx, gy = mapping.to_global(x, y)
        assert mapping.to_shot(gx, gy) == (x, y)

    # Global origin maps to pixel 0; exclusive right/bottom edges are outside.
    assert mapping.to_shot(-1920, -200) == (0, 0)
    assert mapping.to_shot(640, -200) is None
    assert mapping.to_shot(-1920, 1240) is None
    assert mapping.to_shot(-1920.01, -200) is None
    assert mapping.to_shot(float("nan"), 0) is None

    # Edge clamping in to_global matches the existing executor contract.
    assert mapping.to_global(-50, -50) == mapping.to_global(0, 0)
    assert mapping.to_global(99999, 99999) == mapping.to_global(1279, 719)
    assert mapping.to_global(0, 0) == (-1919.0, -199.0)
    assert mapping.to_global(1279, 719) == (639.0, 1239.0)

    # Non-integer downscale ratio (1366x768 -> 1280x720) also round-trips.
    display2 = _secondary(-1366, -768, 1366, 768, display_id=3)
    mapping2 = Mapping.for_frame(_frame(1280, 720, display2))
    for x in range(0, 1280, 127):
        for y in range(0, 720, 71):
            gx, gy = mapping2.to_global(x, y)
            assert mapping2.to_shot(gx, gy) == (x, y)


def test_mapping_rect_conversion_clamps_and_clips():
    display = _secondary()
    mapping = Mapping.for_frame(_frame(1280, 720, display))

    # Full frame maps to the full display rect (edges, not pixel centers).
    assert mapping.to_global_rect(0, 0, 1280, 720) == (-1920.0, -200.0, 2560.0, 1440.0)
    # Oversized/negative-coordinate frame rects clamp to the frame bounds.
    assert mapping.to_global_rect(-100, -100, 5000, 5000) == (-1920.0, -200.0, 2560.0, 1440.0)
    assert mapping.to_global_rect(100, 50, 200, 100) == (-1720.0, -100.0, 400.0, 200.0)
    # Negative width/height are normalized into a valid box.
    assert mapping.to_global_rect(300, 150, -200, -100) == (-1720.0, -100.0, 400.0, 200.0)
    assert mapping.to_global_rect(float("nan"), 0, 10, 10) == (-1920.0, -200.0, 0.0, 0.0)

    # Full display rect maps to the full frame.
    assert mapping.to_shot_rect(-1920, -200, 2560, 1440) == (0.0, 0.0, 1280.0, 720.0)
    # Rect completely outside this display -> None.
    assert mapping.to_shot_rect(640, 0, 100, 100) is None
    assert mapping.to_shot_rect(-5000, 0, 100, 100) is None
    # Partially visible rects clip to the display edge.
    assert mapping.to_shot_rect(-2920, -200, 1280, 1440) == (0.0, 0.0, 140.0, 720.0)
    assert mapping.to_shot_rect(600, -200, 100, 1440) == (1260.0, 0.0, 20.0, 720.0)
    # Zero-size point rects are valid only strictly inside the half-open bounds.
    assert mapping.to_shot_rect(-1920, -200, 0, 0) == (0.0, 0.0, 0.0, 0.0)
    assert mapping.to_shot_rect(640, -200, 0, 0) is None
    assert mapping.to_shot_rect(float("nan"), 0, 10, 10) is None

    assert mapping.scale_delta(10, 5) == (20.0, 10.0)
    assert mapping.scale_delta(-10, 5) == (-20.0, 10.0)
    assert mapping.scale_delta(float("nan"), float("inf")) == (0.0, 0.0)


def test_mapping_simulated_windows_dpi_scaling_uses_physical_pixels():
    # 125/150/200% Windows scaling expands 1920x1080 logical to physical px.
    for percent, (phys_w, phys_h) in (
        (125, (2400, 1350)),
        (150, (2880, 1620)),
        (200, (3840, 2160)),
    ):
        display = DisplayGeometry(1, 0, 0, float(phys_w), float(phys_h), scale=1.0)
        assert display.native_width == float(phys_w), percent
        assert display.native_height == float(phys_h), percent
        mapping = Mapping.for_frame(_frame(1280, 720, display))
        assert mapping.width_pt == float(phys_w)
        assert mapping.height_pt == float(phys_h)
        assert mapping.to_global(0, 0) == (round(0.5 * phys_w / 1280, 1), round(0.5 * phys_h / 720, 1))
        gx, gy = mapping.to_global(1279, 719)
        assert mapping.to_shot(gx, gy) == (1279, 719)
        assert mapping.to_global_rect(0, 0, 1280, 720) == (0.0, 0.0, float(phys_w), float(phys_h))

    # Retina points are never multiplied by scale inside Mapping.
    retina = DisplayGeometry(1, 0, 0, 1710.0, 1112.0, scale=2.0)
    mapping = Mapping.for_frame(_frame(1280, 720, retina))
    assert mapping.width_pt == 1710.0
    assert mapping.to_global(0, 0)[0] == round(0.5 * 1710.0 / 1280, 1)


def test_mapping_invalid_geometry_and_missing_display_fallback():
    with pytest.raises(ValueError):
        Mapping(0, 720, 0, 0, 1920, 1080)
    with pytest.raises(ValueError):
        Mapping(1280, 0, 0, 0, 1920, 1080)
    with pytest.raises(ValueError):
        Mapping(1280, 720, 0, 0, 0, 1080)
    with pytest.raises(ValueError):
        Mapping(1280, 720, 0, 0, 1920, -1)
    with pytest.raises(ValueError):
        Mapping(1280, 720, float("nan"), 0, 1920, 1080)

    with pytest.raises(ValueError):
        Mapping.for_frame(_frame(0, 720))
    with pytest.raises(ValueError):
        Mapping.for_frame(_frame(1280, 0))

    # Missing display: frame covers the global origin 1:1.
    missing = Mapping.for_frame(_frame(1280, 720, None))
    assert (missing.origin_x, missing.origin_y, missing.width_pt, missing.height_pt) == (0, 0, 1280, 720)
    assert missing.display_id == 0
    assert missing.to_global(0, 0) == (0.5, 0.5)
    assert missing.to_shot(0, 0) == (0, 0)
    assert missing.to_global_rect(0, 0, 1280, 720) == (0.0, 0.0, 1280.0, 720.0)

    # Zero-sized display metadata falls back instead of collapsing every point.
    placeholder = DisplayGeometry(7, -500, -500, 0, 0, scale=1.0)
    fallback = Mapping.for_frame(_frame(1280, 720, placeholder))
    assert (fallback.origin_x, fallback.origin_y, fallback.width_pt, fallback.height_pt) == (0, 0, 1280, 720)
    assert fallback.display_id == 0
    assert fallback.to_global_rect(0, 0, 1280, 720) == (0.0, 0.0, 1280.0, 720.0)


def test_shared_conversion_helpers_validate_and_handle_negative_origins():
    display = (-1920.0, -300.0, 1920.0, 1080.0)
    assert display_bounds(display) == display
    assert display_bounds(DisplayGeometry(5, -1920, -300, 1920, 1080, scale=1.0)) == display
    assert display_bounds(None) is None
    assert display_bounds((0, 0, 0, 100)) is None
    assert display_bounds((0, 0, 100, -1)) is None
    assert display_bounds((0, 0, float("nan"), 100)) is None
    assert display_bounds((0, 0, 100)) is None

    assert display_contains(display, -1920, -300)
    assert display_contains(display, -1, 779)
    assert not display_contains(display, 0, 0)  # exclusive right edge
    assert not display_contains(display, -1920, 780)
    assert not display_contains((0, 0, 0, 0), 0, 0)
    assert not display_contains(display, float("nan"), 0)

    assert frame_to_screen(60, 50, display, 1280, 720) == (-1830.0, -225.0)
    assert screen_to_frame(-1830.0, -225.0, display, 1280, 720) == (60.0, 50.0)
    assert frame_to_screen_rect((60, 50, 100, 40), display, 1280, 720) == (-1830.0, -225.0, 150.0, 60.0)
    assert screen_to_frame_rect((-1830.0, -225.0, 150.0, 60.0), display, 1280, 720) == (60.0, 50.0, 100.0, 40.0)

    # Invalid frame/display geometry fails closed with None.
    assert frame_to_screen(1, 1, display, 0, 720) is None
    assert frame_to_screen(1, 1, (0, 0, 0, 0), 1280, 720) is None
    assert screen_to_frame(1, 1, None, 1280, 720) is None
    assert frame_to_screen_rect((1, 2, 3), display, 1280, 720) is None
    assert screen_to_frame_rect((1, 2, 3, 4), display, -1, 720) is None


# ------------------------------------------------------------------ UIA
class _Rect:
    def __init__(self, x: float, y: float, w: float, h: float):
        self.left = x
        self.top = y
        self._w = w
        self._h = h

    def width(self):
        return self._w

    def height(self):
        return self._h


class _Ctrl:
    def __init__(self, name, ctype, rect, *, aid="", children=None):
        self.Name = name
        self.ControlTypeName = ctype
        self.AutomationId = aid
        self.BoundingRectangle = _Rect(*rect)
        self.IsOffscreen = False
        self.IsEnabled = True
        self.HasKeyboardFocus = False
        self.HelpText = ""
        self.FullDescription = ""
        self._children = list(children or [])
        self.set_focus_calls = 0

    def GetChildren(self):
        return list(self._children)

    def SetFocus(self):
        self.set_focus_calls += 1
        self.HasKeyboardFocus = True


class _Root:
    def __init__(self, children):
        self._children = list(children)

    def Control(self, **_kwargs):
        return None

    def GetChildren(self):
        return list(self._children)


def test_uia_rank_controls_secondary_negative_origin_and_display_filter():
    display = (-2560.0, -300.0, 2560.0, 1440.0)
    controls = [
        # On the selected secondary monitor: center (-2400, -160).
        {"name": "Save", "automation_id": "save", "control_type": "ButtonControl",
         "x": -2500, "y": -200, "w": 200, "h": 80},
        # On the primary monitor: excluded even though it shares the target name.
        {"name": "Save", "automation_id": "primary", "control_type": "ButtonControl",
         "x": 100, "y": 100, "w": 80, "h": 40},
        # Left of the secondary monitor.
        {"name": "Save", "automation_id": "left-out", "control_type": "ButtonControl",
         "x": -2620, "y": -200, "w": 100, "h": 40},
        # Center exactly on the exclusive right edge x == 0.
        {"name": "Save", "automation_id": "edge-out", "control_type": "ButtonControl",
         "x": -50, "y": -200, "w": 100, "h": 40},
        # Center exactly on the exclusive bottom edge y == 1140.
        {"name": "Save", "automation_id": "bottom-out", "control_type": "ButtonControl",
         "x": -2000, "y": 1060, "w": 80, "h": 160},
        # Smaller matching control also inside: ranking keeps both but coords map.
        {"name": "Save", "automation_id": "save-2", "control_type": "ButtonControl",
         "x": -1000, "y": 500, "w": 100, "h": 40},
    ]
    ranked = uia.rank_controls(controls, "Save", display=display, frame_w=1280, frame_h=720)
    by_aid = {t.automation_id: t for _s, t in ranked}
    assert set(by_aid) == {"save", "save-2"}
    save = by_aid["save"]
    assert (save.x, save.y, save.w, save.h) == (30.0, 50.0, 100.0, 40.0)
    assert (save.screen_x, save.screen_y, save.screen_w, save.screen_h) == (-2500.0, -200.0, 200.0, 80.0)
    save2 = by_aid["save-2"]
    assert (save2.x, save2.y, save2.w, save2.h) == (780.0, 400.0, 50.0, 20.0)
    # Duplicate identical controls still collapse and unique match works.
    unique = uia.match_controls([controls[0], controls[1]], "Save", display=display, frame_w=1280, frame_h=720)
    assert unique is not None and unique.automation_id == "save"
    assert uia.match_controls([controls[0], controls[5]], "Save", display=display, frame_w=1280, frame_h=720) is None


def test_uia_helpers_negative_origin_fallback_and_focus_on_secondary(monkeypatch):
    monkeypatch.setattr(uia, "_FOCUS_VERIFY_WAIT_S", 0.01)
    monkeypatch.setattr(uia, "_FOCUS_POLL_S", 0.001)
    display = (-2560.0, -300.0, 2560.0, 1440.0)
    frame_w, frame_h = 1280, 720

    assert uia._point_candidates({"has_rect": True, "x": 30, "y": 50}, display, frame_w, frame_h) == [
        (-2500.0, -200.0)
    ]
    assert uia._rect_to_screen(
        {"has_rect": True, "x": 30, "y": 50, "w": 100, "h": 40}, display, frame_w, frame_h
    ) == (-2500.0, -200.0, 200.0, 80.0)
    assert uia._rect_to_screen(
        {"has_rect": True, "x": 30, "y": 50, "w": 100, "h": 40}, (0, 0, 0, 0), frame_w, frame_h
    ) == (30.0, 50.0, 100.0, 40.0)
    assert uia._point_candidates({"has_rect": True, "x": 30, "y": 50}, (0, 0, 0, 0), frame_w, frame_h) == [
        (30.0, 50.0)
    ]
    assert uia.rank_controls(
        [{"name": "Save", "x": 10, "y": 10, "w": 50, "h": 20}],
        "Save",
        display=(0, 0, 0, 0),
        frame_w=frame_w,
        frame_h=frame_h,
    ) == []

    # Focus on a control that lives at negative virtual-screen coordinates.
    button = _Ctrl("Save", "ButtonControl", (-2500, -200, 200, 80), aid="save")
    window = _Ctrl("App", "WindowControl", (-2560, -300, 2560, 1440), children=[button])
    root = _Root([window])
    auto = types.SimpleNamespace(GetForegroundControl=lambda: window)
    resolver = uia.UiaResolver()

    named = {
        "automation_id": "save",
        "text": "Save",
        "control_type": "ButtonControl",
        "x": 30.0,
        "y": 50.0,
        "w": 100.0,
        "h": 40.0,
    }
    assert resolver._focus_sync(auto, root, named, display, frame_w, frame_h) is True
    assert button.set_focus_calls == 1

    button.HasKeyboardFocus = False
    button.set_focus_calls = 0
    coords = {"source": "coords", "x": 80.0, "y": 70.0, "w": 1.0, "h": 1.0}
    assert resolver._focus_sync(auto, root, coords, display, frame_w, frame_h) is True
    assert button.set_focus_calls == 1


def test_uia_worker_calls_ensure_dpi_aware_before_enumerating(monkeypatch):
    order: list[str] = []

    class _FakeAuto:
        @staticmethod
        def GetRootControl():
            order.append("GetRootControl")
            return object()

    fake_auto = types.ModuleType("uiautomation")
    fake_auto.GetRootControl = _FakeAuto.GetRootControl
    fake_com = types.ModuleType("comtypes")
    fake_com.CoInitialize = lambda: None
    monkeypatch.setitem(sys.modules, "uiautomation", fake_auto)
    monkeypatch.setitem(sys.modules, "comtypes", fake_com)
    monkeypatch.setattr(uia, "ensure_dpi_aware", lambda: order.append("ensure_dpi_aware"))

    resolver = uia.UiaResolver()
    resolver.start(timeout=2.0)
    try:
        assert order == ["ensure_dpi_aware", "GetRootControl"]
        assert resolver.error is None
    finally:
        resolver.close()


# ------------------------------------------------------------------ Linux AT-SPI
class _State:
    def __init__(self, flags):
        self._flags = set(flags)

    def contains(self, const):
        return const in self._flags


class _AtspiPyatspi:
    STATE_SHOWING = 1
    STATE_ENABLED = 2
    STATE_FOCUSED = 3
    STATE_ACTIVE = 4
    DESKTOP_COORDS = 0
    SCROLL_TYPE_ANYWHERE = 6


class _AtspiNode:
    def __init__(self, pyatspi, name, role, rect, *, children=None, showing=True, focused=False):
        self._pyatspi = pyatspi
        self.name = name
        self._role = role
        self._rect = tuple(rect)
        self._children = list(children or [])
        self.childCount = len(self._children)
        self._showing = showing
        self._focused = focused
        self.grab_calls = 0

    def getRoleName(self):
        return self._role

    def getState(self):
        flags = {self._pyatspi.STATE_ENABLED}
        if self._showing:
            flags.add(self._pyatspi.STATE_SHOWING)
        if self._focused:
            flags.add(self._pyatspi.STATE_FOCUSED)
        return _State(flags)

    def getChildAtIndex(self, i):
        return self._children[i] if 0 <= i < len(self._children) else None

    def getAttributes(self):
        return {}

    def queryComponent(self):
        return self

    def getExtents(self, _coords):
        x, y, w, h = self._rect
        return types.SimpleNamespace(x=x, y=y, width=w, height=h)

    def grabFocus(self):
        self.grab_calls += 1
        self._focused = True


def test_linux_atspi_conversions_negative_origin_fallback_and_focus(monkeypatch):
    monkeypatch.setattr(linux_atspi, "_FOCUS_VERIFY_WAIT_S", 0.01)
    monkeypatch.setattr(linux_atspi, "_FOCUS_POLL_S", 0.001)
    display = (-1920.0, -300.0, 1920.0, 1080.0)
    frame_w, frame_h = 1280, 720

    data = {"has_rect": True, "x": 60, "y": 50, "w": 100, "h": 40}
    assert linux_atspi._point_candidates(data, display, frame_w, frame_h) == [(-1830.0, -225.0)]
    assert linux_atspi._ref_to_screen(data, display, frame_w, frame_h) == (-1830.0, -225.0, 150.0, 60.0)
    # Invalid/zero display metadata keeps the legacy raw fallback.
    assert linux_atspi._point_candidates(data, (0, 0, 0, 0), frame_w, frame_h) == [(60.0, 50.0)]
    assert linux_atspi._ref_to_screen(data, (0, 0, 0, 0), frame_w, frame_h) == (60.0, 50.0, 100.0, 40.0)
    assert linux_atspi._ref_to_screen(data, display, 0, 0) == (60.0, 50.0, 100.0, 40.0)

    p = _AtspiPyatspi()
    save = _AtspiNode(p, "Save", "push button", (-1830, -225, 150, 60))
    window = _AtspiNode(p, "Window", "frame", (-1920, -300, 1920, 1080), children=[save])

    ref = {
        "automation_id": "saveBtn",
        "text": "Save",
        "control_type": "push button",
        "x": 60.0,
        "y": 50.0,
        "w": 100.0,
        "h": 40.0,
    }
    assert linux_atspi._focus_ref(p, [window], ref, display=display, frame_w=frame_w, frame_h=frame_h) is True
    assert save.grab_calls == 1

    save._focused = False
    save.grab_calls = 0
    point = {"source": "coords", "x": 100.0, "y": 70.0, "w": 1.0, "h": 1.0}
    assert linux_atspi._focus_ref(p, [window], point, display=display, frame_w=frame_w, frame_h=frame_h) is True
    assert save.grab_calls == 1

    # Outside every control still fails closed.
    save.grab_calls = 0
    outside = {"source": "coords", "x": 5.0, "y": 5.0, "w": 1.0, "h": 1.0}
    assert linux_atspi._focus_ref(p, [window], outside, display=display, frame_w=frame_w, frame_h=frame_h) is False
    assert save.grab_calls == 0


# ------------------------------------------------------------------ displays
def test_display_at_boundaries_gaps_negative_origins_and_pick_display(monkeypatch):
    left = DisplayGeometry(2, -2560, -200, 2560, 1440, scale=1.0, is_main=False)
    main = DisplayGeometry(1, 0, 0, 1920, 1080, scale=1.0, is_main=True)
    right = DisplayGeometry(3, 2200, 0, 1280, 1024, scale=1.0, is_main=False)
    degenerate = DisplayGeometry(4, 0, 0, 0, 0, scale=1.0, is_main=False)
    ds = [degenerate, main, left, right]

    assert displays.display_at(-2560, -200, ds) is left
    assert displays.display_at(-0.1, 1239.9, ds) is left
    assert displays.display_at(0, -0.1, ds) is None  # left right edge exclusive, main y<0
    assert displays.display_at(0, 0, ds) is main
    assert displays.display_at(1919.9, 1079.9, ds) is main
    assert displays.display_at(1920, 0, ds) is None  # right edge exclusive / gap
    assert displays.display_at(2000, 500, ds) is None  # gap between monitors
    assert displays.display_at(2199.9, 500, ds) is None
    assert displays.display_at(2200, 0, ds) is right
    assert displays.display_at(0, 1080, ds) is None
    assert displays.display_at(float("nan"), 0, ds) is None
    assert displays.display_at(0, 0, [degenerate]) is None

    # None enumerates live displays; an explicit empty list never enumerates.
    monkeypatch.setattr(displays, "list_displays", lambda: ds)
    assert displays.display_at(0, 0) is main

    def _boom():
        raise AssertionError("list_displays should not be called")

    monkeypatch.setattr(displays, "list_displays", _boom)
    assert displays.display_at(0, 0, []) is None

    # pick_display behavior unchanged: cursor display, indexed display, clamp.
    monkeypatch.setattr(displays, "list_displays", lambda: [main, left, right])
    monkeypatch.setattr(displays, "cursor_position", lambda: (-100.0, 50.0))
    assert displays.pick_display(0) is left
    assert displays.pick_display(1) is main
    assert displays.pick_display(99) is right
    monkeypatch.setattr(displays, "cursor_position", lambda: (2000.0, 500.0))
    assert displays.pick_display(0) is main  # cursor in gap -> first sorted display
    monkeypatch.setattr(displays, "list_displays", lambda: [])
    with pytest.raises(RuntimeError):
        displays.pick_display(0)


def test_displays_linux_filters_degenerate_monitors(monkeypatch):
    from airdrive.core.capture import displays_linux

    class _FakeMss:
        monitors = [
            {"left": -1920, "top": 0, "width": 3840, "height": 1080},  # virtual box, skipped
            {"left": -1920, "top": 0, "width": 1920, "height": 1080},
            {"left": 0, "top": 0, "width": 0, "height": 1080},
            {"left": 0, "top": 0, "width": 1920, "height": 1080},
        ]

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    fake = types.ModuleType("mss")
    fake.MSS = lambda: _FakeMss()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mss", fake)
    monkeypatch.delenv("XDG_SESSION_TYPE", raising=False)

    out = displays_linux.list_displays()
    assert [(d.display_id, d.x, d.width_pt, d.is_main, d.scale) for d in out] == [
        (1, -1920.0, 1920.0, True, 1.0),
        (3, 0.0, 1920.0, False, 1.0),
    ]


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 monitor enumeration")
def test_displays_win_filters_degenerate_monitors(monkeypatch):
    from airdrive.core.capture import displays_win

    class _FakeUser32:
        def __init__(self):
            self.current = None

        def EnumDisplayMonitors(self, _hdc, _rect, callback, _lparam):
            specs = [
                {
                    "left": -1920, "top": -200, "right": 0, "bottom": 880,
                    "primary": False, "device": r"\\.\DISPLAY2",
                },
                {
                    "left": 0, "top": 0, "right": 0, "bottom": 1080,
                    "primary": True, "device": r"\\.\DISPLAY1",
                },
                {
                    "left": 0, "top": 0, "right": 1920, "bottom": 1080,
                    "primary": True, "device": r"\\.\DISPLAY1",
                },
            ]
            for spec in specs:
                self.current = spec
                callback(ctypes.c_void_p(1), None, None, 0)
            return 1

        def GetMonitorInfoW(self, _hmonitor, ptr):
            spec = self.current
            info = ptr._obj
            info.rcMonitor.left = spec["left"]
            info.rcMonitor.top = spec["top"]
            info.rcMonitor.right = spec["right"]
            info.rcMonitor.bottom = spec["bottom"]
            info.dwFlags = displays_win.MONITORINFOF_PRIMARY if spec["primary"] else 0
            info.szDevice = spec["device"]
            return 1

    monkeypatch.setattr(displays_win, "user32", _FakeUser32())
    monkeypatch.setattr(displays_win, "ensure_dpi_aware", lambda: None)
    out = displays_win.list_displays()
    assert [
        (d.display_id, d.x, d.y, d.width_pt, d.height_pt, d.scale, d.is_main) for d in out
    ] == [
        (1, 0.0, 0.0, 1920.0, 1080.0, 1.0, True),
        (2, -1920.0, -200.0, 1920.0, 1080.0, 1.0, False),
    ]


# ------------------------------------------------------------------ Windows absolute input
def test_normalize_absolute_identity_edges_clamping_and_multi_monitor_spans():
    assert win_act.normalize_absolute(0, 0, 0, 0, 1920, 1080) == (0, 0)
    assert win_act.normalize_absolute(1919, 1079, 0, 0, 1920, 1080) == (65535, 65535)

    # Negative-origin virtual desktop spanning left monitor (-1920..0) and
    # primary (0..1920): total width 3840, height 1280 starting at (-1920,-200).
    left, top, width, height = -1920, -200, 3840, 1280
    assert win_act.normalize_absolute(left, top, left, top, width, height) == (0, 0)
    assert win_act.normalize_absolute(left + width - 1, top + height - 1, left, top, width, height) == (65535, 65535)
    assert win_act.normalize_absolute(left - 5000, top - 5000, left, top, width, height) == (0, 0)
    assert win_act.normalize_absolute(1_000_000, 1_000_000, left, top, width, height) == (65535, 65535)

    # Mid virtual desktop is monotonically between the endpoints.
    mid = win_act.normalize_absolute(0, 0, left, top, width, height)
    assert 0 < mid[0] < 65535 and 0 < mid[1] < 65535
    left_monitor_mid = win_act.normalize_absolute(-960, 400, left, top, width, height)
    assert 0 < left_monitor_mid[0] < mid[0]
    assert left_monitor_mid == win_act.normalize_absolute(-960, 400, left, top, width, height)

    # Two-pixel span maps only its endpoints; single-pixel/degenerate spans 0.
    assert win_act.normalize_absolute(10, 20, 10, 20, 2, 2) == (0, 0)
    assert win_act.normalize_absolute(11, 21, 10, 20, 2, 2) == (65535, 65535)
    assert win_act.normalize_absolute(5, 5, 0, 0, 1, 1) == (0, 0)
    assert win_act.normalize_absolute(5, 5, 0, 0, 0, 0) == (0, 0)
    assert win_act.normalize_absolute(5, 5, 0, 0, -10, -10) == (0, 0)

    # Non-finite inputs fail closed instead of raising.
    assert win_act.normalize_absolute(float("nan"), float("nan"), 0, 0, 1920, 1080) == (0, 0)
    assert win_act.normalize_absolute(float("-inf"), float("inf"), 0, 0, 1920, 1080) == (0, 65535)


def test_windows_move_inputs_virtual_desktop_negative_origin_flags_and_coords():
    backend = object.__new__(win_act.WindowsBackend)
    metrics = {
        win_act.SM_XVIRTUALSCREEN: -1920,
        win_act.SM_YVIRTUALSCREEN: -200,
        win_act.SM_CXVIRTUALSCREEN: 3840,
        win_act.SM_CYVIRTUALSCREEN: 1280,
    }

    class _User32:
        def GetSystemMetrics(self, index):
            return metrics[index]

    backend._user32 = _User32()

    inputs = backend._move_inputs(-1920, -200)
    assert len(inputs) == 1
    inp = inputs[0]
    flags = win_act.MOUSEEVENTF_MOVE | win_act.MOUSEEVENTF_ABSOLUTE | win_act.MOUSEEVENTF_VIRTUALDESK
    assert inp.type == win_act.INPUT_MOUSE
    assert inp.mi.dwFlags & flags == flags
    assert (inp.mi.dx, inp.mi.dy) == (0, 0)

    far = backend._move_inputs(1919, 1079)
    assert (far[0].mi.dx, far[0].mi.dy) == (65535, 65535)
    assert (far[0].mi.dwFlags & flags) == flags

    mid = backend._move_inputs(0, 0)
    expected = win_act.normalize_absolute(0, 0, -1920, -200, 3840, 1280)
    assert (mid[0].mi.dx, mid[0].mi.dy) == expected
