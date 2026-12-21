"""Capture exclusion of AirDrive's own UI during controller/game runs."""
from __future__ import annotations

import os
import sys
import types

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.environ.get("QT_QPA_PLATFORM") == "offscreen" and sys.platform == "win32":
    font_dir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    if os.path.isdir(font_dir):
        os.environ.setdefault("QT_QPA_FONTDIR", font_dir)

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from airdrive import app as appmod
from airdrive import theme
from airdrive.bridge import Bridge
from airdrive.overlay import AirDriveOverlay
from airdrive.porcelain import AirDriveUi


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class _FakeUser32:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def SetWindowDisplayAffinity(self, hwnd, value) -> int:
        handle = int(hwnd.value) if hasattr(hwnd, "value") else int(hwnd)
        self.calls.append((handle, int(value)))
        return 1


def _install_fake_win32(monkeypatch) -> _FakeUser32:
    fake = _FakeUser32()
    monkeypatch.setattr(theme, "sys", types.SimpleNamespace(platform="win32"))
    monkeypatch.setattr(
        theme,
        "ctypes",
        types.SimpleNamespace(
            windll=types.SimpleNamespace(user32=fake),
            c_void_p=lambda value: types.SimpleNamespace(value=int(value)),
        ),
    )
    return fake


def _affinity_by_hwnd(fake: _FakeUser32) -> dict[int, int]:
    return dict(fake.calls)


def test_theme_capture_gate_forced_override_and_restore(monkeypatch):
    fake = _install_fake_win32(monkeypatch)
    monkeypatch.delenv("AIRDRIVE_CAPTURE_VISIBLE", raising=False)

    assert theme.capture_visible() is True
    # Default launch policy: no exclusion while capture_visible() is true.
    assert theme.exclude_from_capture(101) is False
    assert fake.calls == []

    # Forced exclusion bypasses the env gate (controller shared frames).
    assert theme.exclude_from_capture(101, force=True) is True
    assert fake.calls[-1] == (101, theme.WDA_EXCLUDEFROMCAPTURE)

    # Restore writes WDA_NONE.
    assert theme.restore_from_capture(101) is True
    assert fake.calls[-1] == (101, theme.WDA_NONE)

    # --hide-from-capture (env 0) still applies through the default path.
    monkeypatch.setenv("AIRDRIVE_CAPTURE_VISIBLE", "0")
    assert theme.capture_visible() is False
    assert theme.exclude_from_capture(101) is True
    assert fake.calls[-1] == (101, theme.WDA_EXCLUDEFROMCAPTURE)


def test_theme_capture_helpers_noop_off_windows(monkeypatch):
    fake = _install_fake_win32(monkeypatch)
    monkeypatch.setattr(theme, "sys", types.SimpleNamespace(platform="linux"))
    assert theme.exclude_from_capture(101, force=True) is False
    assert theme.restore_from_capture(101) is False
    assert fake.calls == []


def test_ui_set_capture_hidden_forces_every_window_and_restores(qapp, monkeypatch):
    fake = _install_fake_win32(monkeypatch)
    monkeypatch.delenv("AIRDRIVE_CAPTURE_VISIBLE", raising=False)

    ui = AirDriveUi()
    overlay = AirDriveOverlay(Bridge(), preview_size=(320, 200))
    btn = overlay._ensure_close_button()
    try:
        ui.set_overlay(overlay)

        # Default gate unchanged: a normal show/apply never forces exclusion.
        ui.orb._apply_capture_exclusion()
        assert not any(v == theme.WDA_EXCLUDEFROMCAPTURE for _, v in fake.calls)

        fake.calls.clear()
        ui.set_capture_hidden(True)
        by_hwnd = _affinity_by_hwnd(fake)
        for widget in (ui.orb, ui.panel, ui.subtitles, overlay, btn):
            assert by_hwnd.get(int(widget.winId())) == theme.WDA_EXCLUDEFROMCAPTURE

        # Idempotent: repeated calls stay forced and never restore.
        fake.calls.clear()
        ui.set_capture_hidden(True)
        assert fake.calls
        assert all(v == theme.WDA_EXCLUDEFROMCAPTURE for _, v in fake.calls)

        fake.calls.clear()
        ui.set_capture_hidden(False)
        by_hwnd = _affinity_by_hwnd(fake)
        for widget in (ui.orb, ui.panel, ui.subtitles, overlay, btn):
            assert by_hwnd.get(int(widget.winId())) == theme.WDA_NONE
    finally:
        ui.set_capture_hidden(False)
        overlay.close()
        overlay.deleteLater()
        ui.deleteLater()
        qapp.processEvents()


def test_ui_set_capture_hidden_includes_visible_dialogs(qapp, monkeypatch):
    fake = _install_fake_win32(monkeypatch)
    monkeypatch.delenv("AIRDRIVE_CAPTURE_VISIBLE", raising=False)

    ui = AirDriveUi()
    try:
        ui.open_settings()
        ui.show_history()
        qapp.processEvents()
        assert ui._dialog is not None and ui._history_dialog is not None

        fake.calls.clear()
        ui.set_capture_hidden(True)
        by_hwnd = _affinity_by_hwnd(fake)
        assert by_hwnd.get(int(ui._dialog.winId())) == theme.WDA_EXCLUDEFROMCAPTURE
        assert by_hwnd.get(int(ui._history_dialog.winId())) == theme.WDA_EXCLUDEFROMCAPTURE

        fake.calls.clear()
        ui.set_capture_hidden(False)
        by_hwnd = _affinity_by_hwnd(fake)
        assert by_hwnd.get(int(ui._dialog.winId())) == theme.WDA_NONE
        assert by_hwnd.get(int(ui._history_dialog.winId())) == theme.WDA_NONE
    finally:
        ui.set_capture_hidden(False)
        ui._dialog and ui._dialog.close()
        ui._history_dialog and ui._history_dialog.close()
        ui.deleteLater()
        qapp.processEvents()


def test_launch_time_hide_from_capture_survives_restore(qapp, monkeypatch):
    fake = _install_fake_win32(monkeypatch)
    monkeypatch.setenv("AIRDRIVE_CAPTURE_VISIBLE", "0")

    ui = AirDriveUi()
    overlay = AirDriveOverlay(Bridge(), preview_size=(320, 200))
    try:
        ui.set_overlay(overlay)
        ui.set_capture_hidden(True)
        fake.calls.clear()
        ui.set_capture_hidden(False)
        by_hwnd = _affinity_by_hwnd(fake)
        for widget in (ui.orb, ui.panel, ui.subtitles, overlay):
            assert by_hwnd.get(int(widget.winId())) == theme.WDA_EXCLUDEFROMCAPTURE
    finally:
        ui.set_capture_hidden(False)
        overlay.close()
        overlay.deleteLater()
        ui.deleteLater()
        qapp.processEvents()


def test_ui_set_capture_hidden_safe_with_missing_or_broken_widgets(qapp, monkeypatch):
    _install_fake_win32(monkeypatch)
    ui = AirDriveUi()

    class _Broken:
        def set_capture_hidden(self, hidden: bool) -> None:
            raise RuntimeError("boom")

    try:
        ui.set_overlay(object())  # no set_capture_excluded
        ui._dialog = _Broken()  # type: ignore[assignment]
        ui._history_dialog = object()  # type: ignore[assignment]
        ui.set_capture_hidden(True)
        ui.set_capture_hidden(True)
        ui.set_capture_hidden(False)
        ui.set_capture_hidden(False)
    finally:
        ui._dialog = None
        ui._history_dialog = None
        ui.deleteLater()
        qapp.processEvents()


def test_bridge_capture_hidden_signal_and_app_wiring(qapp):
    bridge = Bridge()
    seen: list[bool] = []
    bridge.capture_hidden_changed.connect(seen.append)
    bridge.capture_hidden_changed.emit(True)
    bridge.capture_hidden_changed.emit(False)
    assert seen == [True, False]

    class _Ui:
        def __init__(self) -> None:
            self.calls: list[bool] = []

        def set_capture_hidden(self, hidden: bool) -> None:
            self.calls.append(bool(hidden))

    ui = _Ui()
    assert appmod._connect_capture_hidden(
        bridge, ui, Qt.ConnectionType.QueuedConnection
    ) is True
    bridge.capture_hidden_changed.emit(True)
    qapp.processEvents()
    bridge.capture_hidden_changed.emit(False)
    qapp.processEvents()
    assert ui.calls == [True, False]
    assert appmod._connect_capture_hidden(object(), ui) is False
