"""Tests for W1 ActGround: broadened accessibility search and focus targeting."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from airdrive import linux_atspi, uia
from airdrive.core.act import linux as linux_act
from airdrive.core.act import windows as win_act
from airdrive.core.act.events import HeldState, OSEvent, plan_events
from airdrive.core.act.mapping import Mapping
from airdrive.core.commands import Command


# ------------------------------------------------------------------ UIA fakes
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


class _ScrollPattern:
    def __init__(self, ctrl):
        self.ctrl = ctrl
        self.calls = 0

    def ScrollIntoView(self):
        self.calls += 1
        if self.ctrl.scroll_to is not None:
            self.ctrl.rect = _Rect(*self.ctrl.scroll_to)
            self.ctrl.IsOffscreen = False


class _Ctrl:
    def __init__(
        self,
        name: str,
        ctype: str = "ButtonControl",
        rect: tuple[float, float, float, float] = (0, 0, 80, 30),
        *,
        aid: str = "",
        children: list | None = None,
        offscreen: bool = False,
        enabled: bool = True,
        focused: bool = False,
        help_text: str = "",
        description: str = "",
        scroll_to: tuple[float, float, float, float] | None = None,
        focus_ok: bool = True,
        focus_property: bool = True,
        class_name: str = "",
    ):
        self.Name = name
        self.ClassName = class_name
        self.ControlTypeName = ctype
        self.AutomationId = aid
        self.rect = _Rect(*rect)
        self._children = list(children or [])
        self.IsOffscreen = offscreen
        self.IsEnabled = enabled
        self.HasKeyboardFocus = focused
        self.HelpText = help_text
        self.FullDescription = description
        self.scroll_to = scroll_to
        self.scroll_pattern = _ScrollPattern(self)
        self.focus_ok = focus_ok
        self.focus_property = focus_property
        self.set_focus_calls = 0
        self._focused = focused

    @property
    def BoundingRectangle(self):
        return self.rect

    def GetChildren(self):
        return list(self._children)

    def GetScrollItemPattern(self):
        return self.scroll_pattern

    def SetFocus(self):
        self.set_focus_calls += 1
        if self.focus_ok:
            self._focused = True
            if self.focus_property:
                self.HasKeyboardFocus = True

    def grabFocus(self):
        self.SetFocus()


class _Root:
    def __init__(self, *, children=None, tray=None, popups=None):
        self._children = list(children or [])
        self._tray = tray
        self._popups = dict(popups or {})
        if tray is not None and all(tray is not child for child in self._children):
            self._children.insert(0, tray)
        self.control_calls = 0

    def Control(self, **kwargs):
        self.control_calls += 1
        cls = kwargs.get("ClassName")
        if cls == "Shell_TrayWnd":
            return self._tray
        return self._popups.get(cls)

    def GetChildren(self):
        return list(self._children)


class _Auto:
    def __init__(self, fg=None, focused=None):
        self._fg = fg
        self._focused = focused

    def GetForegroundControl(self):
        return self._fg

    def GetFocusedControl(self):
        return self._focused


# ------------------------------------------------------------------ UIA search
def test_uia_walk_many_is_breadth_first_round_robin_and_accepts_more_types():
    ag = _Ctrl("A-grandchild", "DataItemControl", (0, 0, 10, 10))
    bg = _Ctrl("B-grandchild", "CustomControl", (0, 0, 10, 10))
    a1 = _Ctrl("A1", "ComboBoxControl", (0, 0, 10, 10), children=[ag])
    a2 = _Ctrl("A2", "EditControl", (0, 0, 10, 10))
    b1 = _Ctrl("B1", "ImageControl", (0, 0, 10, 10), children=[bg])
    b2 = _Ctrl("B2", "SliderControl", (0, 0, 10, 10))
    win_a = _Ctrl("WinA", "GroupControl", (0, 0, 100, 100), children=[a1, a2])
    win_b = _Ctrl("WinB", "GroupControl", (100, 0, 100, 100), children=[b1, b2])

    rows = uia.UiaResolver._walk_many([win_a, win_b], max_depth=3, limit=20, budget_s=1.0)
    names = [r["name"] for r in rows]
    # Round-robin across windows, breadth-first within each window.
    assert names == ["A1", "B1", "A2", "B2", "A-grandchild", "B-grandchild"]
    assert {r["control_type"] for r in rows} == {
        "ComboBoxControl",
        "EditControl",
        "ImageControl",
        "SliderControl",
        "DataItemControl",
        "CustomControl",
    }


def test_uia_walk_scrolls_offscreen_into_view_and_keeps_metadata():
    button = _Ctrl(
        "Save",
        "ButtonControl",
        (0, 0, 0, 0),
        offscreen=True,
        enabled=True,
        focused=True,
        help_text="Save the file",
        description="Save changes to disk",
        scroll_to=(400, 300, 90, 32),
    )
    wrapper = _Ctrl("Panel", "GroupControl", (0, 0, 600, 600), children=[button])

    rows = uia.UiaResolver._walk(wrapper, 3, 50, 1.0)
    assert button.scroll_pattern.calls >= 1
    assert len(rows) == 1
    row = rows[0]
    assert row["name"] == "Save"
    assert row["offscreen"] is False
    assert (row["x"], row["y"], row["w"], row["h"]) == (400.0, 300.0, 90.0, 32.0)
    assert row["enabled"] is True
    assert row["focused"] is True
    assert row["help"] == "Save the file"
    assert row["description"] == "Save changes to disk"

    ranked = uia.rank_controls(rows, "Save", display=(0, 0, 1920, 1080), frame_w=1280, frame_h=720)
    assert ranked and ranked[0][1].help == "Save the file"
    assert ranked[0][1].description == "Save changes to disk"


def test_uia_find_searches_all_showing_windows_trays_and_popups():
    tray_button = _Ctrl("Chrome", "ButtonControl", (10, 1040, 40, 40), aid="Appid: Chrome")
    popup_item = _Ctrl("Quit VPN", "MenuItemControl", (900, 700, 140, 32))
    popup = _Ctrl(
        "Overflow",
        "WindowControl",
        (880, 660, 200, 200),
        children=[popup_item],
        class_name="NotifyIconOverflowWindow",
    )
    other_button = _Ctrl("Cancel", "ButtonControl", (500, 300, 80, 30))
    other_window = _Ctrl("Other Window", "WindowControl", (450, 250, 300, 200), children=[other_button])
    hidden_button = _Ctrl("Hidden Target", "ButtonControl", (100, 100, 80, 30))
    hidden_window = _Ctrl("Hidden Window", "WindowControl", (0, 0, 300, 300), children=[hidden_button], offscreen=True)
    fg_button = _Ctrl("Save", "ButtonControl", (700, 400, 80, 30))

    root = _Root(
        children=[popup, other_window, hidden_window],
        tray=_Ctrl(
            "Tray",
            "GroupControl",
            (0, 1020, 1920, 60),
            children=[tray_button],
            class_name="Shell_TrayWnd",
        ),
    )
    auto = _Auto(fg=_Ctrl("Foreground", "WindowControl", (0, 0, 1920, 1000), children=[fg_button]))
    resolver = uia.UiaResolver()
    display = (0.0, 0.0, 1920.0, 1080.0)

    hit = resolver._find_sync(auto, root, "Quit VPN", display=display, frame_w=1280, frame_h=720)
    assert hit is not None and hit.text == "Quit VPN"
    hit_other = resolver._find_sync(auto, root, "Cancel", display=display, frame_w=1280, frame_h=720)
    assert hit_other is not None and hit_other.text == "Cancel"
    assert resolver._find_sync(auto, root, "Hidden Target", display=display, frame_w=1280, frame_h=720) is None

    cands = resolver._candidates_sync(auto, root, "Save", display=display, frame_w=1280, frame_h=720)
    assert any(c.text == "Save" for c in cands)
    # Never use root.Control(ClassName=...) for optional tray classes: missing
    # classes block uiautomation for its 10 s search timeout.
    assert root.control_calls == 0


def test_uia_desktop_icons_found_without_missing_class_searches():
    """Desktop icon names resolve via Progman -> SHELLDLL_DefView -> list items."""
    viber = _Ctrl("Viber", "ListItemControl", (380, 493, 94, 87))
    blender = _Ctrl("Blender 5.3", "ListItemControl", (380, 737, 94, 87))
    listview = _Ctrl("Desktop", "ListControl", (0, 0, 1920, 1080), children=[viber, blender])
    defview = _Ctrl("SHELLDLL_DefView", "PaneControl", (0, 0, 1920, 1080), children=[listview])
    desktop = _Ctrl(
        "Program Manager",
        "PaneControl",
        (0, 0, 1920, 1080),
        children=[defview],
        class_name="Progman",
    )
    other_button = _Ctrl("Save", "ButtonControl", (500, 300, 80, 30))
    other_window = _Ctrl("Other Window", "WindowControl", (450, 250, 300, 200), children=[other_button])
    tray = _Ctrl("Tray", "GroupControl", (0, 1020, 1920, 60), class_name="Shell_TrayWnd")
    root = _Root(children=[other_window, desktop], tray=tray)
    auto = _Auto(fg=other_window)
    resolver = uia.UiaResolver()
    display = (0.0, 0.0, 1920.0, 1080.0)

    cands = resolver._candidates_sync(auto, root, "Viber", display=display, frame_w=1280, frame_h=720)
    assert len(cands) == 1
    assert cands[0].text == "Viber" and cands[0].control_type == "ListItemControl"
    # Screen rect (380,493,94,87) -> frame center on a 1920x1080 display in 1280x720.
    cx, cy = cands[0].center
    assert abs(cx - 284.6667) < 0.01 and abs(cy - 357.6667) < 0.01

    hit = resolver._find_sync(auto, root, "Blender", display=display, frame_w=1280, frame_h=720)
    assert hit is not None and hit.text == "Blender 5.3"
    assert abs(hit.center[0] - 284.6667) < 0.01 and abs(hit.center[1] - 520.3333) < 0.01
    assert root.control_calls == 0


def test_uia_ranking_skips_disabled_and_uses_help_description_and_focus():
    controls = [
        {"name": "Save", "automation_id": "disabled", "control_type": "ButtonControl",
         "x": 100, "y": 100, "w": 60, "h": 30, "enabled": False},
        {"name": "", "automation_id": "", "control_type": "ButtonControl",
         "x": 300, "y": 100, "w": 60, "h": 30, "help": "Save document"},
        {"name": "Save", "automation_id": "a", "control_type": "ButtonControl",
         "x": 500, "y": 100, "w": 60, "h": 30, "focused": False},
        {"name": "Save", "automation_id": "b", "control_type": "ButtonControl",
         "x": 700, "y": 100, "w": 60, "h": 30, "focused": True},
    ]
    display = (0.0, 0.0, 1920.0, 1080.0)
    ranked = uia.rank_controls(controls, "Save", display=display, frame_w=1280, frame_h=720)
    assert all(t.automation_id != "disabled" for _s, t in ranked)
    assert ranked[0][1].automation_id == "b" and ranked[0][1].focused is True
    # Help text finds an icon-only button when no named match exists.
    help_only = [controls[1]]
    hit = uia.match_controls(help_only, "Save", display=display, frame_w=1280, frame_h=720)
    assert hit is not None and hit.help == "Save document"


# ------------------------------------------------------------------ UIA focus
def _focus_fixture(*, button: _Ctrl | None = None):
    button = button or _Ctrl("Save", "ButtonControl", (300, 150, 100, 40), aid="saveBtn")
    window = _Ctrl("App", "WindowControl", (100, 100, 800, 600), children=[button])
    root = _Root()
    auto = _Auto(fg=window)
    resolver = uia.UiaResolver()
    # Frame-space rect for the screen-space button on a 1920x1080 display in 1280x720.
    ref = {
        "automation_id": "saveBtn",
        "text": "Save",
        "control_type": "ButtonControl",
        "x": 200.0,
        "y": 100.0,
        "w": 100.0 * 1280 / 1920,
        "h": 40.0 * 720 / 1080,
    }
    return resolver, auto, root, button, ref


def test_uia_focus_target_sets_focus_and_verifies_property(monkeypatch):
    monkeypatch.setattr(uia, "_FOCUS_VERIFY_WAIT_S", 0.01)
    monkeypatch.setattr(uia, "_FOCUS_POLL_S", 0.001)
    resolver, auto, root, button, ref = _focus_fixture()
    display = (0.0, 0.0, 1920.0, 1080.0)
    assert resolver._focus_sync(auto, root, ref, display, 1280, 720) is True
    assert button.set_focus_calls == 1
    assert button.HasKeyboardFocus is True

    # Object-style ref (attrs) also works.
    button.set_focus_calls = 0
    button.HasKeyboardFocus = False
    obj = SimpleNamespace(
        automation_id="saveBtn",
        text="Save",
        control_type="ButtonControl",
        x=ref["x"],
        y=ref["y"],
        w=ref["w"],
        h=ref["h"],
    )
    assert resolver._focus_sync(auto, root, obj, display, 1280, 720) is True
    assert button.set_focus_calls == 1


def test_uia_focus_verifies_via_focused_control_and_fails_closed(monkeypatch):
    monkeypatch.setattr(uia, "_FOCUS_VERIFY_WAIT_S", 0.01)
    monkeypatch.setattr(uia, "_FOCUS_POLL_S", 0.001)
    display = (0.0, 0.0, 1920.0, 1080.0)

    # SetFocus does not set HasKeyboardFocus, but GetFocusedControl reports it.
    button = _Ctrl("Save", "ButtonControl", (300, 150, 100, 40), aid="saveBtn", focus_property=False)
    window = _Ctrl("App", "WindowControl", (100, 100, 800, 600), children=[button])
    auto = _Auto(fg=window)
    auto._focused = button  # type: ignore[assignment]
    resolver, _auto, root, _button, ref = _focus_fixture(button=button)
    assert resolver._focus_sync(auto, root, ref, display, 1280, 720) is True
    assert button.set_focus_calls == 1

    # SetFocus runs but nothing is verified focused.
    button2 = _Ctrl("Save", "ButtonControl", (300, 150, 100, 40), aid="saveBtn", focus_ok=False)
    window2 = _Ctrl("App", "WindowControl", (100, 100, 800, 600), children=[button2])
    resolver2, _auto2, root2, _b2, ref2 = _focus_fixture(button=button2)
    assert resolver2._focus_sync(_Auto(fg=window2), root2, ref2, display, 1280, 720) is False

    # Ambiguous duplicate controls: never guess.
    dup_a = _Ctrl("Save", "ButtonControl", (300, 150, 100, 40), aid="")
    dup_b = _Ctrl("Save", "ButtonControl", (700, 150, 100, 40), aid="")
    win3 = _Ctrl("App", "WindowControl", (100, 100, 800, 600), children=[dup_a, dup_b])
    resolver3 = uia.UiaResolver()
    ref3 = {"text": "Save", "control_type": "ButtonControl"}
    assert resolver3._focus_sync(_Auto(fg=win3), _Root(), ref3, display, 1280, 720) is False
    assert dup_a.set_focus_calls == 0 and dup_b.set_focus_calls == 0


def test_uia_focus_coords_focuses_control_containing_point(monkeypatch):
    monkeypatch.setattr(uia, "_FOCUS_VERIFY_WAIT_S", 0.01)
    monkeypatch.setattr(uia, "_FOCUS_POLL_S", 0.001)
    display = (0.0, 0.0, 1920.0, 1080.0)
    button = _Ctrl("Save", "ButtonControl", (300, 150, 100, 40), aid="saveBtn")
    window = _Ctrl("App", "WindowControl", (100, 100, 800, 600), children=[button])
    resolver = uia.UiaResolver()
    auto = _Auto(fg=window)
    root = _Root()

    # x/y is the frame-space point (233, 113) -> screen (349.5, 169.5).
    coords_ref = {
        "automation_id": "",
        "text": "",
        "control_type": "",
        "source": "coords",
        "x": 233,
        "y": 113,
        "w": 1.0,
        "h": 1.0,
    }
    assert resolver._focus_sync(auto, root, coords_ref, display, 1280, 720) is True
    assert button.set_focus_calls == 1

    # "(x,y)" text without source still identifies a coordinate ref.
    button.HasKeyboardFocus = False
    button.set_focus_calls = 0
    ref_text = {"text": "(233, 113)", "x": 233, "y": 113, "w": 1.0, "h": 1.0}
    assert resolver._focus_sync(auto, root, ref_text, display, 1280, 720) is True
    assert button.set_focus_calls == 1

    # Object-style ControlRef(source="coords") works too.
    button.HasKeyboardFocus = False
    button.set_focus_calls = 0
    obj = SimpleNamespace(text="(233,113)", source="coords", x=233, y=113, w=1.0, h=1.0)
    assert resolver._focus_sync(auto, root, obj, display, 1280, 720) is True
    assert button.set_focus_calls == 1

    # Point outside every control fails closed.
    button.set_focus_calls = 0
    outside = {"x": 20, "y": 20, "w": 1.0, "h": 1.0}
    assert resolver._focus_sync(auto, root, outside, display, 1280, 720) is False
    assert button.set_focus_calls == 0


def test_uia_focus_coords_ambiguous_and_verification(monkeypatch):
    monkeypatch.setattr(uia, "_FOCUS_VERIFY_WAIT_S", 0.01)
    monkeypatch.setattr(uia, "_FOCUS_POLL_S", 0.001)
    display = (0.0, 0.0, 1920.0, 1080.0)
    point = {"source": "coords", "x": 233, "y": 113, "w": 1.0, "h": 1.0}

    # Two equal-size controls containing the point: never guess.
    a = _Ctrl("A", "ButtonControl", (300, 150, 100, 40))
    b = _Ctrl("B", "ButtonControl", (320, 160, 100, 40))
    win = _Ctrl("App", "WindowControl", (100, 100, 800, 600), children=[a, b])
    resolver = uia.UiaResolver()
    assert resolver._focus_sync(_Auto(fg=win), _Root(), point, display, 1280, 720) is False
    assert a.set_focus_calls == 0 and b.set_focus_calls == 0

    # Focused control verified by its rect containing the point.
    button = _Ctrl("Save", "ButtonControl", (300, 150, 100, 40), aid="saveBtn", focus_property=False)
    win2 = _Ctrl("App", "WindowControl", (100, 100, 800, 600), children=[button])
    auto2 = _Auto(fg=win2)
    auto2._focused = SimpleNamespace(BoundingRectangle=_Rect(300, 150, 100, 40))  # type: ignore[assignment]
    assert resolver._focus_sync(auto2, _Root(), point, display, 1280, 720) is True

    # Focused control sits outside the point -> fail closed.
    button2 = _Ctrl("Save", "ButtonControl", (300, 150, 100, 40), aid="saveBtn", focus_property=False)
    win3 = _Ctrl("App", "WindowControl", (100, 100, 800, 600), children=[button2])
    auto3 = _Auto(fg=win3)
    auto3._focused = SimpleNamespace(
        AutomationId="saveBtn",
        Name="Save",
        ControlTypeName="ButtonControl",
        BoundingRectangle=_Rect(900, 900, 20, 20),
    )  # type: ignore[assignment]
    assert resolver._focus_sync(auto3, _Root(), point, display, 1280, 720) is False


# ------------------------------------------------------------------ Linux AT-SPI
class _FakeState:
    def __init__(self, pyatspi, flags):
        self._pyatspi = pyatspi
        self._flags = set(flags)

    def contains(self, const):
        return const in self._flags


class _FakeNode:
    def __init__(
        self,
        pyatspi,
        name: str,
        role: str,
        rect=(0, 0, 80, 30),
        *,
        children=None,
        showing=True,
        active=False,
        enabled=True,
        focused=False,
        description="",
        help_text="",
        aid="",
        scroll_to=None,
        focus_ok=True,
        scrollable=True,
    ):
        self._pyatspi = pyatspi
        self.name = name
        self._role = role
        self._rect = tuple(rect)
        self._children = list(children or [])
        self.childCount = len(self._children)
        self._showing = showing
        self._active = active
        self._enabled = enabled
        self._focused = focused
        self.description = description
        self.help = help_text
        self._aid = aid
        self._scroll_to = scroll_to
        self.focus_ok = focus_ok
        self.scroll_calls = 0
        self.grab_calls = 0
        self._scrollable = scrollable

    def getRoleName(self):
        return self._role

    def getState(self):
        p = self._pyatspi
        flags = set()
        if self._showing:
            flags.add(p.STATE_SHOWING)
        if self._enabled:
            flags.add(p.STATE_ENABLED)
        if self._focused:
            flags.add(p.STATE_FOCUSED)
        if self._active:
            flags.add(p.STATE_ACTIVE)
        return _FakeState(p, flags)

    def getChildAtIndex(self, i):
        return self._children[i] if 0 <= i < len(self._children) else None

    def getAttributes(self):
        return {"id": self._aid} if self._aid else {}

    def queryComponent(self):
        return self

    def getExtents(self, coords):
        x, y, w, h = self._rect
        return SimpleNamespace(x=x, y=y, width=w, height=h)

    def scrollTo(self, where):
        self.scroll_calls += 1
        if self._scrollable:
            if self._scroll_to is not None:
                self._rect = tuple(self._scroll_to)
            self._showing = True

    def grabFocus(self):
        self.grab_calls += 1
        if self.focus_ok:
            self._focused = True


class _FakeApp:
    def __init__(self, name, windows):
        self.name = name
        self._windows = list(windows)
        self.childCount = len(self._windows)

    def getChildAtIndex(self, i):
        return self._windows[i] if 0 <= i < len(self._windows) else None


class _FakeDesktop:
    def __init__(self, apps):
        self._apps = list(apps)
        self.childCount = len(self._apps)

    def getChildAtIndex(self, i):
        return self._apps[i] if 0 <= i < len(self._apps) else None


class _FakePyatspi:
    STATE_SHOWING = 1
    STATE_ENABLED = 2
    STATE_FOCUSED = 3
    STATE_ACTIVE = 4
    DESKTOP_COORDS = 0
    SCROLL_TYPE_ANYWHERE = 6


def _atspi_tree():
    p = _FakePyatspi()
    save = _FakeNode(
        p,
        "Save",
        "push button",
        (300, 150, 100, 40),
        focused=False,
        description="Save the document",
        help_text="Save changes",
        aid="saveBtn",
    )
    cancel = _FakeNode(p, "Cancel", "push button", (500, 150, 100, 40))
    popup_item = _FakeNode(p, "Copy link", "menu item", (40, 20, 120, 28))
    popup = _FakeNode(p, "Popup", "window", (200, 200, 240, 120), children=[popup_item], showing=True)
    win_a = _FakeNode(p, "Dialog", "frame", (100, 100, 600, 400), children=[save, cancel, popup], active=True)
    win_b_child = _FakeNode(p, "Edit note", "entry", (50, 50, 200, 30))
    # A non-active showing window that also contributes controls.
    win_b = _FakeNode(p, "Other", "frame", (0, 0, 800, 600), children=[win_b_child])
    hidden_child = _FakeNode(p, "Hidden Target", "push button", (10, 10, 80, 30), showing=False)
    win_c = _FakeNode(p, "Hidden", "frame", (0, 0, 300, 300), children=[hidden_child], showing=False)
    app_a = _FakeApp("demo", [win_a])
    app_b = _FakeApp("other", [win_b, win_c])
    return p, _FakeDesktop([app_a, app_b]), win_a, win_b, save, cancel, popup_item


def test_atspi_find_windows_and_collect_all_showing_with_metadata():
    p, desktop, win_a, win_b, save, cancel, popup_item = _atspi_tree()
    windows = linux_atspi._find_windows(p, desktop)
    assert [w.name for _app, w in windows] == ["Dialog", "Other"]
    rows = linux_atspi._collect_windows(p, [w for _app, w in windows], limit=50, timeout_s=1.0)
    names = [r["name"] for r in rows]
    assert "Save" in names and "Cancel" in names and "Copy link" in names and "Edit note" in names
    assert "Hidden Target" not in names
    save_row = next(r for r in rows if r["name"] == "Save")
    assert save_row["description"] == "Save the document"
    assert save_row["help"] == "Save changes"
    assert save_row["enabled"] is True and save_row["focused"] is False
    assert save_row["automation_id"] == "saveBtn"

    target = uia.match_controls(
        uia.LinuxAtspiResolver._rows(rows),
        "Save",
        display=(0, 0, 1920, 1080),
        frame_w=1280,
        frame_h=720,
    )
    assert target is not None and target.text == "Save"
    assert target.help == "Save changes" and target.description == "Save the document"


def test_atspi_scroll_into_view_brings_offscreen_button_into_results():
    p = _FakePyatspi()
    hidden = _FakeNode(p, "Download", "push button", (0, 0, 0, 0), showing=False, scroll_to=(400, 500, 90, 30))
    frame = _FakeNode(p, "Window", "frame", (0, 0, 900, 700), children=[hidden], showing=True)
    rows = linux_atspi._collect(p, frame, limit=20, timeout_s=1.0)
    assert hidden.scroll_calls >= 1
    assert any(r["name"] == "Download" and r["w"] == 90.0 for r in rows)


def test_atspi_focus_ref_grabs_focus_and_verifies(monkeypatch):
    monkeypatch.setattr(linux_atspi, "_FOCUS_VERIFY_WAIT_S", 0.01)
    monkeypatch.setattr(linux_atspi, "_FOCUS_POLL_S", 0.001)
    p, desktop, _win_a, _win_b, save, cancel, _popup_item = _atspi_tree()
    windows = [w for _app, w in linux_atspi._find_windows(p, desktop)]
    ref = {
        "automation_id": "saveBtn",
        "text": "Save",
        "control_type": "push button",
        "x": 200.0,
        "y": 100.0,
        "w": 100.0 * 1280 / 1920,
        "h": 40.0 * 720 / 1080,
    }
    assert linux_atspi._focus_ref(p, windows, ref, display=(0, 0, 1920, 1080), frame_w=1280, frame_h=720) is True
    assert save.grab_calls == 1 and save._focused is True
    assert cancel.grab_calls == 0

    # No verified focus -> fail closed.
    save._focused = False
    save.focus_ok = False
    assert linux_atspi._focus_ref(p, windows, ref, display=(0, 0, 1920, 1080), frame_w=1280, frame_h=720) is False

    # Ambiguous text target -> fail closed.
    dup1 = _FakeNode(p, "Share", "push button", (100, 100, 60, 30))
    dup2 = _FakeNode(p, "Share", "push button", (300, 100, 60, 30))
    frame = _FakeNode(p, "Window", "frame", (0, 0, 900, 700), children=[dup1, dup2], showing=True)
    assert linux_atspi._focus_ref(p, [frame], {"text": "Share", "control_type": "push button"}) is False
    assert dup1.grab_calls == 0 and dup2.grab_calls == 0


def test_atspi_focus_verifies_with_statetype_constants(monkeypatch):
    """Modern pyatspi exposes StateType.FOCUSED (no STATE_FOCUSED alias)."""
    monkeypatch.setattr(linux_atspi, "_FOCUS_VERIFY_WAIT_S", 0.01)
    monkeypatch.setattr(linux_atspi, "_FOCUS_POLL_S", 0.001)

    class _StateType:
        SHOWING = 101
        ENABLED = 102
        FOCUSED = 103
        ACTIVE = 104

    class _ModernPyatspi:
        StateType = _StateType
        DESKTOP_COORDS = 0
        SCROLL_TYPE_ANYWHERE = 6

    p = _ModernPyatspi()
    # Use a node whose state.contains understands only StateType constants.
    node = _FakeNode(p, "Save", "push button", (300, 150, 90, 30), focus_ok=True)
    node._pyatspi = p

    class _ModernState:
        def __init__(self, flags):
            self._flags = set(flags)

        def contains(self, const):
            return const in self._flags

    node.getState = lambda: _ModernState({_StateType.SHOWING, _StateType.ENABLED, _StateType.FOCUSED})
    frame = _FakeNode(p, "Window", "frame", (0, 0, 800, 600), children=[node], showing=True)
    frame._pyatspi = p
    frame.getState = lambda: _ModernState({_StateType.SHOWING, _StateType.ENABLED})
    ref = {"text": "Save", "control_type": "push button"}
    assert linux_atspi._focus_ref(p, [frame], ref) is True
    assert node.grab_calls == 1


def test_atspi_focus_coords_focuses_control_containing_point(monkeypatch):
    monkeypatch.setattr(linux_atspi, "_FOCUS_VERIFY_WAIT_S", 0.01)
    monkeypatch.setattr(linux_atspi, "_FOCUS_POLL_S", 0.001)
    p, desktop, _win_a, _win_b, save, cancel, _popup_item = _atspi_tree()
    windows = [w for _app, w in linux_atspi._find_windows(p, desktop)]
    coords_ref = {
        "automation_id": "",
        "text": "",
        "control_type": "",
        "source": "coords",
        "x": 233,
        "y": 113,
        "w": 1.0,
        "h": 1.0,
    }
    display = (0, 0, 1920, 1080)
    assert linux_atspi._focus_ref(p, windows, coords_ref, display=display, frame_w=1280, frame_h=720) is True
    assert save.grab_calls == 1 and save._focused is True
    assert cancel.grab_calls == 0

    # "(x,y)" text without source also works.
    save._focused = False
    save.grab_calls = 0
    ref_text = {"text": "(233, 113)", "x": 233, "y": 113, "w": 1.0, "h": 1.0}
    assert linux_atspi._focus_ref(p, windows, ref_text, display=display, frame_w=1280, frame_h=720) is True
    assert save.grab_calls == 1

    # Outside every control -> fail closed.
    save.grab_calls = 0
    outside = {"x": 20, "y": 20, "w": 1.0, "h": 1.0}
    assert linux_atspi._focus_ref(p, windows, outside, display=display, frame_w=1280, frame_h=720) is False
    assert save.grab_calls == 0


def test_atspi_focus_coords_ambiguous_and_rect_verification(monkeypatch):
    monkeypatch.setattr(linux_atspi, "_FOCUS_VERIFY_WAIT_S", 0.01)
    monkeypatch.setattr(linux_atspi, "_FOCUS_POLL_S", 0.001)
    p = _FakePyatspi()
    point = {"source": "coords", "x": 233, "y": 113, "w": 1.0, "h": 1.0}
    display = (0, 0, 1920, 1080)

    # Two equal-size buttons containing the point: never guess.
    a = _FakeNode(p, "A", "push button", (300, 150, 100, 40))
    b = _FakeNode(p, "B", "push button", (320, 160, 100, 40))
    frame = _FakeNode(p, "Window", "frame", (0, 0, 900, 700), children=[a, b], showing=True)
    assert linux_atspi._focus_ref(p, [frame], point, display=display, frame_w=1280, frame_h=720) is False
    assert a.grab_calls == 0 and b.grab_calls == 0

    # grabFocus reports FOCUSED but the control moved off the target point.
    save = _FakeNode(p, "Save", "push button", (300, 150, 100, 40), focus_ok=True)

    def grab_and_move():
        save.grab_calls += 1
        save._focused = True
        save._rect = (900, 900, 20, 20)

    save.grabFocus = grab_and_move  # type: ignore[method-assign]
    frame2 = _FakeNode(p, "Window", "frame", (0, 0, 900, 700), children=[save], showing=True)
    assert linux_atspi._focus_ref(p, [frame2], point, display=display, frame_w=1280, frame_h=720) is False


def test_linux_resolver_focus_target_sends_payload_and_parses_result(monkeypatch):
    resolver = uia.LinuxAtspiResolver()
    resolver._probed = True
    resolver._available = True
    resolver._python = "python3"
    resolver._helper = Path(__file__)
    sent: list[bytes] = []

    class _Proc:
        returncode = 0

        async def communicate(self, data=None):
            sent.append(data or b"")
            return b'{"ok": true}', b""

        async def wait(self):
            return 0

        def kill(self):
            pass

    async def fake_exec(*args, **kwargs):
        return _Proc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    ref = {
        "automation_id": "saveBtn",
        "text": "Save",
        "control_type": "push button",
        "x": 200.0,
        "y": 100.0,
        "w": 66.6,
        "h": 26.6,
    }
    ok = asyncio.run(
        resolver.focus_target(ref, display=(0, 0, 1920, 1080), frame_w=1280, frame_h=720)
    )
    assert ok is True
    payload = json.loads(sent[0].decode("utf-8"))
    assert payload["ref"]["automation_id"] == "saveBtn"
    assert payload["frame_w"] == 1280 and payload["display"] == [0.0, 0.0, 1920.0, 1080.0]
    assert "source" in payload["ref"]

    class _FailProc(_Proc):
        returncode = 3

        async def communicate(self, data=None):
            return b'{"ok": false}', b""

    async def fake_exec_fail(*args, **kwargs):
        return _FailProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec_fail)
    assert asyncio.run(
        resolver.focus_target(ref, display=(0, 0, 1920, 1080), frame_w=1280, frame_h=720)
    ) is False


# ------------------------------------------------------------------ input backends
def test_events_and_linux_type_crlf_is_one_return(monkeypatch):
    # CRLF at a chunk boundary is still one newline, never two Returns.
    cmd = Command("type", {"text": "x" * 19 + "\r\ny"}, "type")
    events = plan_events(cmd, None, HeldState())
    text = "".join(e.text or "" for e in events if e.kind == "unicode")
    assert "\r" not in text
    assert text.count("\n") == 1

    backend = object.__new__(linux_act.LinuxBackend)
    backend._closed = False
    backend._keycodes = {}
    backend._keysyms = {}
    backend._mapping_cache = {}
    backend._spare_keycode = None
    backend._spare_original = None
    backend._shift_keycode = None
    backend._keymap_at = time.monotonic()
    keymap = {0xFF0D: 36, ord("x"): 53, ord("y"): 29}
    mapping = {36: (0xFF0D,), 53: (ord("x"), ord("X")), 29: (ord("y"), ord("Y"))}
    pressed: list[tuple[int, int]] = []

    class _Display:
        def sync(self):
            pass

        def keysym_to_keycode(self, sym):
            return keymap.get(sym, 0)

        def get_keyboard_mapping(self, code, n):
            return [mapping.get(code, ())]

        def change_keyboard_mapping(self, code, rows):
            mapping[code] = tuple(rows[0])

        def close(self):
            pass

    names = {"Return": 0xFF0D, "Tab": 0xFF09, "Shift_L": 0xFFE1, "BackSpace": 0xFF08}

    class _XK:
        @staticmethod
        def string_to_keysym(name):
            return names.get(name, 0)

    class _Xtest:
        @staticmethod
        def fake_input(display, event_type, detail=None, **kwargs):
            pressed.append((event_type, int(detail or 0)))

    backend._X = SimpleNamespace(KeyPress=2, KeyRelease=3)
    backend._XK = _XK
    backend._xtest = _Xtest
    backend.display = _Display()
    backend.root = None
    monkeypatch.setattr(linux_act.time, "sleep", lambda _s: None)
    backend.post(OSEvent("unicode", text="x\r\ny"))
    return_presses = [code for ev, code in pressed if ev == 2 and code == 36]
    assert len(return_presses) == 1
    assert [code for ev, code in pressed if ev == 2] == [53, 36, 29]


def test_linux_keymap_cache_ttl_and_invalidation(monkeypatch):
    backend = object.__new__(linux_act.LinuxBackend)
    mappings = {38: (0x61, 0x41)}
    keysym_map = {0x61: 38}

    class _Display:
        def get_keyboard_mapping(self, code, n):
            return [mappings.get(code, ())]

        def keysym_to_keycode(self, sym):
            return keysym_map.get(sym, 0)

    backend.display = _Display()
    backend._keycodes = {}
    backend._mapping_cache = {}
    backend._spare_keycode = None
    backend._spare_original = None
    backend._shift_keycode = None
    backend._keymap_at = time.monotonic()

    assert backend._mapping(38) == (0x61, 0x41)
    mappings[38] = (0xE9, 0xC9)
    # Still within the TTL: cached row is used.
    assert backend._mapping(38) == (0x61, 0x41)
    # Expire the TTL: the changed layout is read again.
    backend._keymap_at -= backend._KEYMAP_TTL_S + 0.1
    assert backend._mapping(38) == (0xE9, 0xC9)

    # Explicit invalidation drops cached keycodes too.
    backend._keycode_for_name("a")
    assert backend._keycodes.get("a") == 38
    keysym_map[0x61] = 40
    backend.invalidate_keymap()
    assert backend._keycodes == {} and backend._mapping_cache == {}
    assert backend._keycode_for_name("a") == 40


def test_windows_mouse_down_splits_move_and_press_with_settle(monkeypatch):
    backend = object.__new__(win_act.WindowsBackend)
    calls: list[list[int]] = []
    sleeps: list[float] = []

    class _User32:
        def GetSystemMetrics(self, index):
            return {win_act.SM_XVIRTUALSCREEN: 0, win_act.SM_YVIRTUALSCREEN: 0,
                    win_act.SM_CXVIRTUALSCREEN: 1920, win_act.SM_CYVIRTUALSCREEN: 1080}[index]

        def SendInput(self, count, array, size):
            flags = [int(array[i].mi.dwFlags) for i in range(count)]
            calls.append(flags)
            return count

    backend._user32 = _User32()
    monkeypatch.setattr(win_act.time, "sleep", lambda s: sleeps.append(s))
    backend.post(OSEvent("mouse_down", x=100.0, y=200.0, button="left"))
    assert len(calls) == 2
    assert calls[0] == [win_act.MOUSEEVENTF_MOVE | win_act.MOUSEEVENTF_ABSOLUTE | win_act.MOUSEEVENTF_VIRTUALDESK]
    assert calls[1] == [win_act.MOUSEEVENTF_LEFTDOWN]
    assert win_act.MOUSE_SETTLE_S in sleeps
    assert sleeps and max(sleeps) >= win_act.MOUSE_SETTLE_S

    # A coordinate-less mouse down still dispatches one button call.
    calls.clear()
    backend.post(OSEvent("mouse_down", button="right"))
    assert calls == [[win_act.MOUSEEVENTF_RIGHTDOWN]]
