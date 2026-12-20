"""Wave 1 Fastpath tests: natural label clicks and fail-closed system commands."""
from __future__ import annotations

import pytest

from airdrive import fastpath, system_actions as sa


# ------------------------------------------------------------ clicklabel parse
@pytest.mark.parametrize(
    ("text", "action", "label"),
    [
        ("click the Save button", "click", "Save button"),
        ("click Save", "click", "Save"),
        ("click on the Save button", "click", "Save button"),
        ("click in the search box", "click", "search box"),
        ("click the blue button", "click", "blue button"),
        ("click the Save button.", "click", "Save button"),
        ("hey airdrive, click the Save button please", "click", "Save button"),
        ("double-click X", "double", "X"),
        ("double click the file", "double", "file"),
        ("right-click the image", "right", "image"),
        ("right-click on the Close button", "right", "Close button"),
    ],
)
def test_clicklabel_natural_label_clicks(text, action, label):
    parsed = fastpath.parse_local(text, platform="windows", app="chrome")
    assert parsed is not None
    assert parsed.kind == "clicklabel"
    assert parsed.action == action
    assert parsed.text == label
    assert parsed.raw == fastpath.clean_spoken(text)


def test_clicklabel_excludes_bare_numeric_and_coordinate_clicks():
    # Bare clicks remain pointer clicks; numbered selections remain numbers.
    bare = fastpath.parse_local("click", platform="windows")
    assert bare is not None and bare.kind == "instant" and bare.intent.kind == "click"
    assert fastpath.parse_local("double click", platform="windows").intent.kind == "click"
    assert fastpath.parse_local("right click", platform="windows").intent.kind == "click"
    assert fastpath.parse_local("click here", platform="windows").intent.kind == "click"

    numbered = fastpath.parse_local("click 2", platform="windows")
    assert numbered is not None and numbered.kind == "numbers" and numbered.number == 2
    words = fastpath.parse_local("click number two", platform="windows")
    assert words is not None and words.kind == "numbers" and words.number == 2
    out_of_range = fastpath.parse_local("click 99", platform="windows")
    assert out_of_range is not None and out_of_range.kind == "numbers" and out_of_range.number == 0

    numbered_word = fastpath.parse_local("click number 3", platform="windows")
    assert numbered_word is not None and numbered_word.kind == "numbers" and numbered_word.number == 3

    for text in (
        "click at 100 200",
        "click 100 200",
        "click 100, 200",
        "click at the center",
        "click the 2nd item",
        "click the third button",
        "click save and close",
        "click the save, then close",
    ):
        parsed = fastpath.parse_local(text, platform="windows", app="chrome")
        assert parsed is None, (text, parsed)


# ------------------------------------------------------------- system commands
@pytest.mark.parametrize(
    ("text", "action", "target"),
    [
        ("volume up", "volume_up", ""),
        ("turn the volume up", "volume_up", ""),
        ("turn up the volume", "volume_up", ""),
        ("increase the volume", "volume_up", ""),
        ("volume up by 5", "volume_up", "5"),
        ("volume down", "volume_down", ""),
        ("turn down the sound", "volume_down", ""),
        ("lower volume 3", "volume_down", "3"),
        ("mute", "mute", ""),
        ("mute the sound", "mute", ""),
        ("lock", "lock", ""),
        ("lock screen", "lock", ""),
        ("lock my computer", "lock", ""),
        ("battery", "battery", ""),
        ("battery status", "battery", ""),
        ("what's the battery level", "battery", ""),
        ("how much battery is left", "battery", ""),
        ("minimize", "minimize", ""),
        ("minimize the window", "minimize", ""),
        ("minimize chrome window", "minimize", "chrome"),
        ("maximize the app window", "maximize", ""),
        ("maximize notepad window", "maximize", "notepad"),
        ("restore window", "restore", ""),
        ("switch window", "switch_window", "next"),
        ("switch to next window", "switch_window", "next"),
        ("switch to the other window", "switch_window", "next"),
        ("switch to the previous window", "switch_window", "previous"),
        ("next window", "switch_window", "next"),
        ("previous window", "switch_window", "previous"),
        ("move the window to the left monitor", "move_to_monitor", "left"),
        ("move the window to the right monitor", "move_to_monitor", "right"),
        ("move window to monitor 2", "move_to_monitor", "2"),
        ("move the window to the second monitor", "move_to_monitor", "2"),
        ("move the window to the primary monitor", "move_to_monitor", "primary"),
        ("move the window to the next monitor", "move_to_monitor", "next"),
        ("move the window left", "move_window", "left"),
        ("snap window right", "move_window", "right"),
        ("move window to the left half", "move_window", "left"),
    ],
)
def test_system_commands_parse(text, action, target):
    parsed = fastpath.parse_local(text, platform="windows", app="chrome")
    assert parsed is not None, text
    assert parsed.kind == "system"
    assert parsed.action == action
    assert parsed.text == target
    assert parsed.raw == fastpath.clean_spoken(text)


@pytest.mark.parametrize(
    "text",
    [
        "open volume settings",
        "scroll down",
        "switch to chrome",
        "restore the file",
        "minimize distractions",
        "open the lock screen settings and change the timeout",
        "move the file to the left folder",
        "move the window next monitor",
        "volume up 99",
        "lock the door",
        "maximize profits for this quarter",
    ],
)
def test_system_commands_do_not_capture_other_requests(text):
    parsed = fastpath.parse_local(text, platform="windows", app="chrome")
    if text == "open volume settings":
        assert parsed is not None and parsed.kind == "instant" and parsed.intent.kind == "open"
    elif text == "scroll down":
        assert parsed is not None and parsed.kind == "instant" and parsed.intent.kind == "scroll"
    else:
        assert parsed is None, (text, parsed)


def test_switch_apps_shortcut_is_not_stolen_by_system_parser():
    parsed = fastpath.parse_local("switch apps", platform="windows")
    assert parsed is not None and parsed.kind == "instant" and parsed.intent.kind == "press"
    assert list(parsed.intent.keys) == ["option", "tab"]


# ------------------------------------------------------------- system actions
class _FakeBackend:
    def __init__(self):
        self.events = []

    def post(self, ev):
        self.events.append(ev)


def _fake_keys(monkeypatch):
    backend = _FakeBackend()
    monkeypatch.setattr(sa, "_live_backend", lambda: backend)
    return backend


def test_key_events_build_press_pairs_and_chords():
    events = sa._key_events(("volumeup",))
    assert [(e.kind, e.key, e.keycode) for e in events] == [
        ("key_down", "volumeup", 72),
        ("key_up", "volumeup", 72),
    ]
    combo = sa._key_events("alt+tab")
    assert [(e.kind, e.key) for e in combo] == [
        ("key_down", "option"),
        ("key_down", "tab"),
        ("key_up", "tab"),
        ("key_up", "option"),
    ]
    assert all(e.flags == 0x00080000 for e in combo[:3])
    with pytest.raises(RuntimeError):
        sa._key_events(("not-a-key",))


def test_volume_and_mute_post_backend_key_events(monkeypatch):
    backend = _fake_keys(monkeypatch)
    assert sa.perform("volume_up") == "Volume up"
    assert sa.perform("volume_up", "2") == "Volume up by 2 steps"
    assert sa.perform("volume_down") == "Volume down"
    assert sa.perform("mute") == "Muted"
    pairs = [(e.kind, e.key) for e in backend.events]
    assert pairs == [
        ("key_down", "volumeup"),
        ("key_up", "volumeup"),
        ("key_down", "volumeup"),
        ("key_up", "volumeup"),
        ("key_down", "volumeup"),
        ("key_up", "volumeup"),
        ("key_down", "volumedown"),
        ("key_up", "volumedown"),
        ("key_down", "mute"),
        ("key_up", "mute"),
    ]
    for bad in (("volume_up", "0"), ("volume_up", "51"), ("volume_up", "loud"), ("mute", "on")):
        with pytest.raises(RuntimeError):
            sa.perform(*bad)


def test_switch_window_posts_platform_chord(monkeypatch):
    backend = _fake_keys(monkeypatch)
    monkeypatch.setattr(sa, "_platform", lambda: "win32")
    assert sa.perform("switch_window", "next") == "Switched to the next window"
    assert [(e.kind, e.key) for e in backend.events] == [
        ("key_down", "option"),
        ("key_down", "tab"),
        ("key_up", "tab"),
        ("key_up", "option"),
    ]
    backend.events.clear()
    assert sa.perform("switch_window", "previous") == "Switched to the previous window"
    assert [(e.kind, e.key) for e in backend.events] == [
        ("key_down", "option"),
        ("key_down", "shift"),
        ("key_down", "tab"),
        ("key_up", "tab"),
        ("key_up", "shift"),
        ("key_up", "option"),
    ]
    backend.events.clear()
    monkeypatch.setattr(sa, "_platform", lambda: "darwin")
    sa.perform("switch_window", "next")
    assert [e.key for e in backend.events if e.kind == "key_down"] == ["cmd", "tab"]
    with pytest.raises(RuntimeError):
        sa.perform("switch_window", "sideways")


def test_lock_dispatch_is_fail_closed(monkeypatch):
    called = []
    monkeypatch.setattr(sa, "_platform", lambda: "win32")
    monkeypatch.setattr(sa, "_windows_lock", lambda: called.append("win"))
    assert sa.perform("lock") == "Screen locked"
    assert called == ["win"]

    cmds = []

    def fake_run(args, **_kwargs):
        cmds.append(list(args))
        return args[:2] == ["xdg-screensaver", "lock"]

    monkeypatch.setattr(sa, "_platform", lambda: "linux")
    monkeypatch.setattr(sa, "_run_command", fake_run)
    assert sa.perform("lock") == "Screen locked"
    assert cmds == [["loginctl", "lock-session"], ["xdg-screensaver", "lock"]]

    monkeypatch.setattr(sa, "_run_command", lambda args, **_kw: False)
    with pytest.raises(RuntimeError):
        sa.perform("lock")

    monkeypatch.setattr(sa, "_platform", lambda: "darwin")
    with pytest.raises(RuntimeError):
        sa.perform("lock")
    with pytest.raises(RuntimeError):
        sa.perform("lock", "screen")


def test_battery_format_and_linux_sysfs(tmp_path, monkeypatch):
    assert sa._format_battery(percent=82, ac=False) == "Battery 82%, on battery"
    assert sa._format_battery(percent=82, ac=True, charging=True) == "Battery 82%, charging"
    assert sa._format_battery(percent=100, ac=True, full=True) == "Battery 100%, fully charged"
    assert sa._format_battery(percent=None, ac=None) == "Battery level unknown"
    assert sa._format_battery(percent=None, ac=True, no_battery=True) == "No battery detected"

    root = tmp_path / "power_supply"
    bat = root / "BAT0"
    bat.mkdir(parents=True)
    (bat / "type").write_text("Battery\n")
    (bat / "capacity").write_text("73\n")
    (bat / "status").write_text("Discharging\n")
    assert sa._linux_battery_status(root) == "Battery 73%, on battery"

    (bat / "capacity").write_text("50\n")
    (bat / "status").write_text("Charging\n")
    ac = root / "AC"
    ac.mkdir()
    (ac / "type").write_text("Mains\n")
    (ac / "online").write_text("1\n")
    assert sa._linux_battery_status(root) == "Battery 50%, charging"

    (bat / "capacity").write_text("100\n")
    (bat / "status").write_text("Full\n")
    assert sa._linux_battery_status(root) == "Battery 100%, fully charged"

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(RuntimeError):
        sa._linux_battery_status(empty)

    sole_ac = tmp_path / "sole_ac"
    ac2 = sole_ac / "AC0"
    ac2.mkdir(parents=True)
    (ac2 / "type").write_text("Mains\n")
    (ac2 / "online").write_text("1\n")
    assert sa._linux_battery_status(sole_ac) == "On AC power; no battery detected"

    monkeypatch.setattr(sa, "_platform", lambda: "win32")
    monkeypatch.setattr(sa, "_windows_battery_status", lambda: "Battery 90%, plugged in")
    assert sa.perform("battery") == "Battery 90%, plugged in"
    monkeypatch.setattr(sa, "_platform", lambda: "linux")
    monkeypatch.setattr(sa, "_linux_battery_status", lambda: "Battery 10%, on battery")
    assert sa.perform("battery") == "Battery 10%, on battery"
    monkeypatch.setattr(sa, "_platform", lambda: "darwin")
    with pytest.raises(RuntimeError):
        sa.perform("battery")


def test_linux_monitors_parse_xrandr_output(monkeypatch):
    sample = (
        "Monitors: 2\n"
        " 0: +*eDP-1 1920/344x1080/194+0+0  eDP-1\n"
        " 1: +HDMI-1 2560/597x1440/336+1920+0  HDMI-1\n"
    )
    monkeypatch.setattr(sa, "_run_capture", lambda args, **_kw: sample)
    assert sa._linux_monitors() == [
        (0, 0, 1920, 1080, True),
        (1920, 0, 2560, 1440, False),
    ]


class _FakeWindowEnv:
    def __init__(self, *, active=10, windows=None, rect=(100, 50, 400, 300), monitors=None):
        self.active = active
        self.windows = list(windows or [])
        self.rect = rect
        self.monitors = list(
            monitors
            or [(0, 0, 1920, 1080, True), (1920, 0, 1280, 1024, False)]
        )
        self.shown = []
        self.moved = []
        self._rects = {}

    def install(self, monkeypatch):
        monkeypatch.setattr(sa, "_active_window", lambda: self.active)
        monkeypatch.setattr(sa, "_list_windows", lambda: list(self.windows))
        monkeypatch.setattr(sa, "_show_window", self._show)
        monkeypatch.setattr(sa, "_window_rect", lambda h: self._rects.get(h, self.rect))
        monkeypatch.setattr(sa, "_monitors", lambda: list(self.monitors))
        monkeypatch.setattr(sa, "_move_window_to", self._move)

    def _show(self, handle, action):
        self.shown.append((handle, action))

    def _move(self, handle, x, y, w, h):
        self.moved.append((handle, x, y, w, h))


def test_window_minimize_maximize_restore_and_named_resolution(monkeypatch):
    env = _FakeWindowEnv(
        active=10,
        windows=[(1, "Untitled - Notepad"), (2, "Chrome"), (3, "Chrome Settings")],
    )
    env.install(monkeypatch)

    assert sa.perform("minimize") == "Window minimized"
    assert sa.perform("maximize", "") == "Window maximized"
    assert sa.perform("restore") == "Window restored"
    assert env.shown == [(10, "minimize"), (10, "maximize"), (10, "restore")]

    env.shown.clear()
    assert sa.perform("minimize", "notepad") == "Window minimized"
    assert env.shown == [(1, "minimize")]

    with pytest.raises(RuntimeError):
        sa.perform("minimize", "chrome")  # two windows match
    with pytest.raises(RuntimeError):
        sa.perform("minimize", "no such window")

    env.active = None
    with pytest.raises(RuntimeError):
        sa.perform("minimize")


def test_window_error_from_platform_is_wrapped(monkeypatch):
    env = _FakeWindowEnv(active=10)
    env.install(monkeypatch)

    def boom(handle, action):
        raise OSError("window is gone")

    monkeypatch.setattr(sa, "_show_window", boom)
    with pytest.raises(RuntimeError):
        sa.perform("maximize")


def test_move_window_snaps_active_window_to_monitor_half(monkeypatch):
    env = _FakeWindowEnv(active=10, rect=(100, 50, 400, 300))
    env.install(monkeypatch)

    assert sa.perform("move_window", "left") == "Window moved to the left half of the screen"
    assert sa.perform("move_window", "right") == "Window moved to the right half of the screen"
    assert sa.perform("move_window", "top") == "Window moved to the top half of the screen"
    assert sa.perform("move_window", "bottom") == "Window moved to the bottom half of the screen"
    assert env.moved == [
        (10, 0, 0, 960, 1080),
        (10, 960, 0, 960, 1080),
        (10, 0, 0, 1920, 540),
        (10, 0, 540, 1920, 540),
    ]
    with pytest.raises(RuntimeError):
        sa.perform("move_window", "sideways")


@pytest.mark.parametrize(
    ("rect", "target", "expected"),
    [
        ((100, 100, 800, 600), "2", (2160, 212, 800, 600)),
        ((100, 100, 800, 600), "second", (2160, 212, 800, 600)),
        ((100, 100, 800, 600), "right", (2160, 212, 800, 600)),
        ((100, 100, 800, 600), "next", (2160, 212, 800, 600)),
        ((2000, 100, 800, 600), "previous", (560, 240, 800, 600)),
        ((2000, 100, 800, 600), "left", (560, 240, 800, 600)),
        ((2000, 100, 800, 600), "main", (560, 240, 800, 600)),
    ],
)
def test_move_to_monitor_targets(monkeypatch, rect, target, expected):
    monitors = [(0, 0, 1920, 1080, True), (1920, 0, 1280, 1024, False)]
    env = _FakeWindowEnv(active=10, rect=rect, monitors=monitors)
    env.install(monkeypatch)
    assert sa.perform("move_to_monitor", target).startswith("Window moved to")
    assert env.moved == [(10, *expected)]


def test_move_to_monitor_fail_closed_cases(monkeypatch):
    two = [(0, 0, 1920, 1080, True), (1920, 0, 1280, 1024, False)]
    env = _FakeWindowEnv(active=10, rect=(100, 100, 800, 600), monitors=two)
    env.install(monkeypatch)
    with pytest.raises(RuntimeError):
        sa.perform("move_to_monitor", "3")
    with pytest.raises(RuntimeError):
        sa.perform("move_to_monitor", "hallway")

    one = [(0, 0, 1920, 1080, True)]
    env.monitors = one
    with pytest.raises(RuntimeError):
        sa.perform("move_to_monitor", "next")
    with pytest.raises(RuntimeError):
        sa.perform("move_to_monitor", "left")

    no_primary = [(0, 0, 1920, 1080, False), (1920, 0, 1280, 1024, False)]
    env.monitors = no_primary
    with pytest.raises(RuntimeError):
        sa.perform("move_to_monitor", "primary")

    env.active = None
    with pytest.raises(RuntimeError):
        sa.perform("move_to_monitor", "2")


def test_unsupported_platform_and_action_are_rejected(monkeypatch):
    monkeypatch.setattr(sa, "_platform", lambda: "darwin")
    for action in ("minimize", "move_window", "move_to_monitor"):
        with pytest.raises(RuntimeError):
            sa.perform(action, "left" if action == "move_window" else ("2" if action == "move_to_monitor" else ""))
    with pytest.raises(RuntimeError):
        sa.perform("teleport")
    with pytest.raises(RuntimeError):
        sa.perform("")
    assert "volume_up" in sa.ACTIONS and "move_to_monitor" in sa.ACTIONS
