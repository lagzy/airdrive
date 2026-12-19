"""Real Linux X11/Tesseract integration tests (run under Xvfb in Debian CI)."""
from __future__ import annotations

import asyncio
import io
import os
import shutil
import subprocess
import sys
import time

import pytest

needs_x11 = pytest.mark.skipif(
    sys.platform != "linux" or not os.environ.get("DISPLAY"),
    reason="requires Linux with an X11 DISPLAY",
)
needs_qt_x11 = pytest.mark.skipif(
    sys.platform != "linux"
    or not os.environ.get("DISPLAY")
    or os.environ.get("QT_QPA_PLATFORM", "xcb") in {"offscreen", "minimal"},
    reason="requires Linux Qt on X11 (not offscreen)",
)


def _qt_app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _pump(app, seconds: float = 0.1) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def _x11_focus(win_id: int) -> None:
    from Xlib import X, display as xdisplay

    disp = xdisplay.Display()
    try:
        win = disp.create_resource_object("window", int(win_id))
        win.set_input_focus(X.RevertToParent, X.CurrentTime)
        try:
            win.raise_window()
        except Exception:
            pass
        disp.sync()
    finally:
        disp.close()


def _text_window(app):
    from PySide6.QtWidgets import QLineEdit, QWidget

    win = QWidget()
    win.setWindowTitle("AirDrive X11 integration")
    win.setGeometry(120, 120, 420, 100)
    line = QLineEdit(win)
    line.setGeometry(20, 26, 380, 44)
    win.show()
    line.setFocus()
    _pump(app, 0.25)
    return win, line


@pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("tesseract") is None,
    reason="requires Linux with Tesseract installed",
)
def test_tesseract_reads_rendered_text_on_linux():
    from PIL import Image, ImageDraw, ImageFont

    from airdrive import ocr

    img = Image.new("RGB", (800, 220), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=72)
    except TypeError:
        font = ImageFont.load_default()
    draw.text((40, 60), "Save Cancel", font=font, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    result = asyncio.run(ocr.LinuxOcr(timeout=15.0).read(buf.getvalue(), img.width, img.height))
    text = " ".join(line.text for line in result.lines).lower()
    assert "save" in text
    assert "cancel" in text


@needs_x11
def test_x11_display_capture_cursor_and_qt_input():
    from airdrive.core.act.events import OSEvent
    from airdrive.core.act.linux import LinuxBackend
    from airdrive.core.capture.backends import make_backend
    from airdrive.core.capture.displays import cursor_position, list_displays

    displays = list_displays()
    assert displays and displays[0].width_pt > 0 and displays[0].height_pt > 0
    backend = make_backend("mss")
    try:
        img = backend.grab(displays[0], 640)
        assert img.width > 0 and img.height > 0
    finally:
        close = getattr(backend, "close", None)
        if callable(close):
            close()

    app = _qt_app()
    win, line = _text_window(app)
    try:
        _x11_focus(int(win.winId()))
        center = line.mapToGlobal(line.rect().center())
        x, y = float(center.x()), float(center.y())
        inp = LinuxBackend()
        try:
            inp.post(OSEvent("mouse_move", x=x, y=y))
            inp.post(OSEvent("mouse_down", x=x, y=y, button="left"))
            inp.post(OSEvent("mouse_up", x=x, y=y, button="left"))
            _pump(app, 0.15)
            inp.post(OSEvent("unicode", text="AirDrive 42"))
            _pump(app, 0.35)
            assert line.text() == "AirDrive 42"
            cx, cy = cursor_position()
            assert abs(cx - x) <= 3.0 and abs(cy - y) <= 3.0
        finally:
            inp.close()
    finally:
        win.close()
        _pump(app, 0.05)


@needs_qt_x11
def test_x11_active_hotkeys_swallow_keys_and_push_to_talk():
    if shutil.which("xdotool") is None:
        pytest.skip("requires xdotool")

    from airdrive.hotkeys import GlobalHotkeys

    app = _qt_app()
    win, line = _text_window(app)
    events: list[object] = []
    hk = None
    try:
        _x11_focus(int(win.winId()))
        hk = GlobalHotkeys()
        hk.toggle_panel.connect(lambda: events.append("panel"))
        hk.toggle_voice_mode.connect(lambda: events.append("voice"))
        hk.ptt_changed.connect(lambda on: events.append(("ptt", bool(on))))
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not hk.available:
            _pump(app, 0.05)
        assert hk.available, f"no X11 hotkeys grabbed: {hk.error}"
        hk.set_ptt_enabled(True)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not hk.ptt_hotkey_registered:
            _pump(app, 0.05)
        assert hk.ptt_hotkey_registered, f"X11 PTT grab failed: {hk.error}"

        _x11_focus(int(win.winId()))
        subprocess.run(["xdotool", "key", "--delay", "40", "ctrl+d"], check=True, timeout=5)
        _pump(app, 0.25)
        assert "voice" in events
        assert line.text() == ""

        subprocess.run(["xdotool", "key", "--delay", "40", "ctrl+space"], check=True, timeout=5)
        _pump(app, 0.25)
        assert "panel" in events
        assert line.text() == ""

        subprocess.run(
            ["xdotool", "keydown", "Control_L", "keydown", "Alt_L", "keydown", "space"],
            check=True,
            timeout=5,
        )
        _pump(app, 0.15)
        assert ("ptt", True) in events
        subprocess.run(
            ["xdotool", "keyup", "space", "keyup", "Alt_L", "keyup", "Control_L"],
            check=True,
            timeout=5,
        )
        _pump(app, 0.25)
        assert ("ptt", False) in events
        assert line.text() == ""
    finally:
        if hk is not None:
            hk.stop()
        win.close()
        _pump(app, 0.05)
