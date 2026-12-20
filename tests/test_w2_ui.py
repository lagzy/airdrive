"""Wave 2 UI tests: adaptive routing setting, pause/undo/history UI, tray and hotkeys."""
from __future__ import annotations

import json
import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.environ.get("QT_QPA_PLATFORM") == "offscreen" and sys.platform == "win32":
    font_dir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    if os.path.isdir(font_dir):
        os.environ.setdefault("QT_QPA_FONTDIR", font_dir)

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication, QSystemTrayIcon

from airdrive import app as appmod
from airdrive import hotkeys as hotkeys_mod
from airdrive import tray as tray_mod
from airdrive.porcelain import (
    AirDriveUi,
    AskPanel,
    HistoryDialog,
    SettingsDialog,
    _icon_pixmap,
)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _cleanup_ui(instance: AirDriveUi, qapp) -> None:
    try:
        for dlg in (getattr(instance, "_history_dialog", None), getattr(instance, "_dialog", None)):
            if dlg is not None:
                dlg.close()
                dlg.deleteLater()
        if instance.panel.confirm_active():
            instance.panel.close_confirm()
        instance.panel.hide_panel()
    except Exception:
        pass
    for widget in (instance.subtitles, instance.panel, instance.orb):
        widget.hide()
    instance.deleteLater()
    qapp.processEvents()


@pytest.fixture
def ui(qapp):
    instance = AirDriveUi()
    yield instance
    _cleanup_ui(instance, qapp)


# ---------------------------------------------------------------------------
# Adaptive routing setting
# ---------------------------------------------------------------------------
def test_adaptive_routing_default_validation_and_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "SETTINGS_PATH", tmp_path / "airdrive.json")
    monkeypatch.setattr(appmod, "LOG_PATH", tmp_path / "airdrive.log")

    assert appmod.DEFAULTS["adaptive_routing"] is True
    loaded = appmod.load_settings()
    assert loaded["adaptive_routing"] is True

    (tmp_path / "airdrive.json").write_text(
        json.dumps({"adaptive_routing": False}), encoding="utf-8"
    )
    assert appmod.load_settings()["adaptive_routing"] is False

    # A non-bool persisted value falls back to the default (fail closed to on).
    (tmp_path / "airdrive.json").write_text(
        json.dumps({"adaptive_routing": "no"}), encoding="utf-8"
    )
    assert appmod.load_settings()["adaptive_routing"] is True

    data = dict(appmod.DEFAULTS)
    data["adaptive_routing"] = False
    appmod.save_settings(data)
    saved = json.loads((tmp_path / "airdrive.json").read_text(encoding="utf-8"))
    assert set(saved) == set(appmod.DEFAULTS)
    assert saved["adaptive_routing"] is False
    assert appmod.load_settings()["adaptive_routing"] is False


def test_adaptive_routing_dialog_collect_and_facade(qapp, ui):
    dlg = SettingsDialog()
    try:
        assert dlg.settings()["adaptive_routing"] is True
        assert dlg.adaptive_routing_combo.accessibleName().strip()
        assert dlg.adaptive_routing_combo.toolTip().strip()
        labels = [dlg.adaptive_routing_combo.itemText(i)
                  for i in range(dlg.adaptive_routing_combo.count())]
        joined = " | ".join(labels)
        assert "Adaptive model routing" in joined
        assert "Off — always use selected planner model" in joined

        dlg.set_settings({"adaptive_routing": False})
        assert dlg.settings()["adaptive_routing"] is False
        dlg.set_settings({"adaptive_routing": True})
        assert dlg.settings()["adaptive_routing"] is True

        emitted: list[dict] = []
        dlg.settings_changed.connect(emitted.append)
        dlg.set_settings({"adaptive_routing": False})
        dlg.save_btn.click()
        assert emitted and emitted[-1]["adaptive_routing"] is False
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()

    # Info rows stay visible/accessible, including the sensitive-window note.
    dlg2 = SettingsDialog()
    try:
        from PySide6.QtWidgets import QLabel

        labels = [w.text() for w in dlg2.findChildren(QLabel)]
        assert any("Sensitive windows" in t for t in labels)
        assert any("config.toml" in t for t in labels)
        assert any("Ctrl + Alt + P" in t for t in labels)
    finally:
        dlg2.close()
        dlg2.deleteLater()
        qapp.processEvents()

    assert ui.settings()["adaptive_routing"] is True
    ui.set_settings({"adaptive_routing": False})
    assert ui.settings()["adaptive_routing"] is False
    ui.set_settings({"adaptive_routing": True})
    assert ui.settings()["adaptive_routing"] is True

    ui_emitted: list[dict] = []
    ui.settings_changed.connect(ui_emitted.append)
    ui.open_settings()
    try:
        dialog = ui._dialog
        assert dialog is not None
        dialog.set_settings({"adaptive_routing": False})
        dialog.save_btn.click()
        assert ui.settings()["adaptive_routing"] is False
        assert ui_emitted and ui_emitted[-1]["adaptive_routing"] is False
    finally:
        if ui._dialog is not None:
            ui._dialog.close()


def test_adaptive_routing_forwarded_to_fake_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "LOG_PATH", tmp_path / "airdrive.log")

    class FakeEngine:
        def __init__(self) -> None:
            self.calls: list[bool] = []

        def set_adaptive_routing(self, enabled: bool) -> None:
            self.calls.append(bool(enabled))

    settings = dict(appmod.DEFAULTS)
    engine = FakeEngine()
    assert appmod._apply_adaptive_routing(settings, False, engine) is False
    assert settings["adaptive_routing"] is False
    assert engine.calls == [False]

    assert appmod._apply_adaptive_routing(settings, True, engine) is True
    assert settings["adaptive_routing"] is True
    assert engine.calls == [False, True]

    # String/legacy payloads are coerced, and engines without the setter are safe.
    assert appmod._apply_adaptive_routing(settings, "off", engine) is False
    assert engine.calls[-1] is False
    plain = object()
    assert appmod._apply_adaptive_routing(settings, True, plain) is True
    assert settings["adaptive_routing"] is True

    class FailingEngine:
        def set_adaptive_routing(self, enabled: bool) -> None:
            raise RuntimeError("boom")

    # Engine failure never crashes the settings callback; value still persists.
    assert appmod._apply_adaptive_routing(settings, False, FailingEngine()) is False
    assert settings["adaptive_routing"] is False


# ---------------------------------------------------------------------------
# Pause / undo / history controls on AskPanel
# ---------------------------------------------------------------------------
def test_icon_set_includes_pause_play_history_undo(qapp):
    for kind in ("pause", "play", "history", "undo"):
        pm = _icon_pixmap(kind, "#000000", 16.0)
        assert not pm.isNull()
        img = pm.toImage()
        opaque = 0
        for y in range(img.height()):
            for x in range(img.width()):
                if img.pixelColor(x, y).alpha() > 0:
                    opaque += 1
        assert opaque > 0, f"icon {kind} drew nothing"


def test_pause_undo_history_controls_state_tooltips_and_signals(qapp):
    panel = AskPanel()
    try:
        # Initial pause state
        assert panel.paused() is False
        assert panel.pause_btn.text() == "Pause"
        assert panel.pause_btn.isEnabled()
        assert panel.pause_btn.accessibleName() == "Pause AirDrive"
        assert "Pause" in panel.pause_btn.toolTip()
        assert "Ctrl + Alt + P" in panel.pause_btn.toolTip()
        assert panel._pause_icon == "pause"

        # Undo stays usable and explains reversibility.
        assert panel.undo_btn.text() == "Undo"
        assert panel.undo_btn.isEnabled()
        assert panel.undo_btn.accessibleName().strip()
        assert "reversible" in panel.undo_btn.toolTip().lower()

        # Header history button
        assert panel.history_btn.accessibleName().strip()
        assert panel.history_btn.toolTip().strip()

        events: list[str] = []
        panel.pause_clicked.connect(lambda: events.append("pause"))
        panel.undo_requested.connect(lambda: events.append("undo"))
        panel.history_requested.connect(lambda: events.append("history"))
        panel.pause_btn.click()
        panel.undo_btn.click()
        panel.history_btn.click()
        assert events == ["pause", "undo", "history"]

        # Paused presentation updates button + status hint.
        panel.set_state("working")
        assert panel.status_label.text() == "Working…"
        panel.set_paused(True)
        assert panel.paused() is True
        assert panel.pause_btn.text() == "Resume"
        assert panel.pause_btn.accessibleName() == "Resume AirDrive"
        assert "Resume" in panel.pause_btn.toolTip()
        assert "Ctrl + Alt + P" in panel.pause_btn.toolTip()
        assert panel._pause_icon == "play"
        assert panel.status_label.text() == "Paused"
        assert "paused" in panel.status_label.toolTip().lower()
        assert "Paused" in panel.footer_note.text()
        # Stop remains available for an in-flight task while paused.
        assert panel.stop_btn.isEnabled()

        panel.set_paused(False)
        assert panel.paused() is False
        assert panel.pause_btn.text() == "Pause"
        assert panel.pause_btn.accessibleName() == "Pause AirDrive"
        assert panel._pause_icon == "pause"
        assert panel.status_label.text() == "Working…"
        assert "Esc to stop" in panel.footer_note.text()

        panel.set_state("idle")
        assert panel.status_label.text() == "Ready"
    finally:
        panel.hide()
        panel.deleteLater()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# HistoryDialog
# ---------------------------------------------------------------------------
def test_history_dialog_empty_state_rows_rerun_and_resume(qapp):
    dlg = HistoryDialog()
    try:
        assert dlg.empty_label.text().strip()
        assert dlg.empty_label.accessibleName().strip()
        assert dlg.resume_btn.accessibleName() == "Resume last checkpoint"
        assert dlg.resume_btn.toolTip().strip()
        # Empty state
        dlg.set_history([])
        assert dlg.history() == []
        assert dlg.row_widgets == []
        assert dlg.rerun_buttons == []
        assert dlg.empty_label.isVisibleTo(dlg)
        assert not dlg._rows_container.isVisibleTo(dlg)

        reruns: list[str] = []
        resumes: list[int] = []
        dlg.rerun_requested.connect(reruns.append)
        dlg.resume_requested.connect(lambda: resumes.append(1))

        rows = [
            {
                "id": "task-1",
                "title": "Move report.pdf to Documents",
                "status": "done",
                "time": 1700000000,
                "summary": "Moved 1 file",
            },
            {
                "task_id": "task-2",
                "task": "Rename screenshot",
                "state": "failed",
                "summary": "Name already exists",
            },
            "not-a-dict",
            {"id": "", "title": "Missing id"},
        ]
        dlg.set_history(rows)
        normalized = dlg.history()
        assert len(normalized) == 3
        assert normalized[0]["title"] == "Move report.pdf to Documents"
        assert normalized[0]["status"] == "done"
        assert normalized[0]["time"]
        assert normalized[1]["id"] == "task-2"
        assert normalized[1]["title"] == "Rename screenshot"
        assert len(dlg.row_widgets) == 3
        assert len(dlg.rerun_buttons) == 3
        assert not dlg.empty_label.isVisibleTo(dlg)
        assert dlg._rows_container.isVisibleTo(dlg)
        assert "Move report.pdf" in dlg.row_widgets[0].accessibleName()
        assert "Move report.pdf" in dlg.rerun_buttons[0].accessibleName()
        assert dlg.rerun_buttons[0].isEnabled()
        assert not dlg.rerun_buttons[2].isEnabled()

        dlg.rerun_buttons[0].click()
        assert reruns == ["task-1"]
        dlg.resume_btn.click()
        assert resumes == [1]

        # Clearing returns to the empty state.
        dlg.set_history([])
        assert dlg.row_widgets == []
        assert dlg.rerun_buttons == []
        assert dlg.empty_label.isVisibleTo(dlg)
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# Tray
# ---------------------------------------------------------------------------
class _FakeAction:
    def __init__(self, text: str, callback) -> None:
        self._text = text
        self._callback = callback

    def text(self) -> str:
        return self._text

    def setText(self, text: str) -> None:  # noqa: N802
        self._text = text

    def trigger(self) -> None:
        if self._callback is not None:
            self._callback()


class _FakeMenu:
    def __init__(self) -> None:
        self.actions: list[_FakeAction] = []
        self.separators = 0

    def addAction(self, text: str, callback=None):  # noqa: N802
        action = _FakeAction(text, callback)
        self.actions.append(action)
        return action

    def addSeparator(self) -> None:  # noqa: N802
        self.separators += 1


class _FakeActivated:
    def __init__(self) -> None:
        self.slots: list = []

    def connect(self, slot) -> None:
        self.slots.append(slot)

    def emit(self, reason) -> None:
        for slot in self.slots:
            slot(reason)


class _FakeTrayIcon:
    def __init__(self, parent=None) -> None:
        self.parent = parent
        self.icon = None
        self.tooltip = ""
        self.menu = None
        self.shown = False
        self.hidden = False
        self.activated = _FakeActivated()

    def setIcon(self, icon) -> None:  # noqa: N802
        self.icon = icon

    def setToolTip(self, text: str) -> None:  # noqa: N802
        self.tooltip = text

    def setContextMenu(self, menu) -> None:  # noqa: N802
        self.menu = menu

    def show(self) -> None:
        self.shown = True

    def hide(self) -> None:
        self.hidden = True


def test_tray_disabled_safe_without_system_tray(qapp):
    tray = tray_mod.AirDriveTray()
    try:
        assert isinstance(tray, QObject)
        assert tray.available is False
        assert tray.is_available() is False
        assert tray.menu_labels() == []
        tray.set_paused(True)
        assert tray.paused is True
        tray.set_paused(False)
        assert tray.paused is False
        tray.hide()
        tray.show()
    finally:
        tray.deleteLater()
        qapp.processEvents()


def test_tray_menu_and_signal_wiring_with_mocked_qt(qapp, monkeypatch):
    created: dict[str, object] = {}
    menus: list[_FakeMenu] = []

    def make_menu():
        menu = _FakeMenu()
        menus.append(menu)
        return menu

    def make_tray(parent):
        icon = _FakeTrayIcon(parent)
        created["icon"] = icon
        return icon

    monkeypatch.setattr(tray_mod, "_tray_available", lambda: True)
    monkeypatch.setattr(tray_mod, "_create_menu", make_menu)
    monkeypatch.setattr(tray_mod, "_create_tray_icon", make_tray)

    tray = tray_mod.AirDriveTray()
    fake = created["icon"]
    try:
        assert tray.available is True
        assert fake.shown is True
        assert fake.menu is menus[0]
        assert fake.menu.separators == 2
        labels = tray.menu_labels()
        assert labels == [
            "Open AirDrive",
            "Pause AirDrive",
            "Undo last action",
            "History…",
            "Settings…",
            "Copy diagnostics",
            "Quit AirDrive",
        ]
        assert fake.icon is not None and not fake.icon.isNull()
        assert fake.tooltip == "AirDrive"

        seen: dict[str, int] = {
            "show": 0,
            "pause": 0,
            "undo": 0,
            "history": 0,
            "settings": 0,
            "diagnostics": 0,
            "quit": 0,
        }
        tray.show_panel.connect(lambda: seen.__setitem__("show", seen["show"] + 1))
        tray.toggle_pause.connect(lambda: seen.__setitem__("pause", seen["pause"] + 1))
        tray.undo_requested.connect(lambda: seen.__setitem__("undo", seen["undo"] + 1))
        tray.history_requested.connect(lambda: seen.__setitem__("history", seen["history"] + 1))
        tray.settings_requested.connect(lambda: seen.__setitem__("settings", seen["settings"] + 1))
        tray.copy_diagnostics.connect(
            lambda: seen.__setitem__("diagnostics", seen["diagnostics"] + 1)
        )
        tray.quit_requested.connect(lambda: seen.__setitem__("quit", seen["quit"] + 1))

        for action in menus[0].actions:
            action.trigger()
        assert seen == {
            "show": 1,
            "pause": 1,
            "undo": 1,
            "history": 1,
            "settings": 1,
            "diagnostics": 1,
            "quit": 1,
        }

        enum = getattr(QSystemTrayIcon, "ActivationReason", None)
        trigger = getattr(enum, "Trigger", 3) if enum is not None else 3
        double = getattr(enum, "DoubleClick", 2) if enum is not None else 2
        context = getattr(enum, "Context", 1) if enum is not None else 1
        fake.activated.emit(context)
        assert seen["show"] == 1
        fake.activated.emit(trigger)
        fake.activated.emit(double)
        assert seen["show"] == 3

        tray.set_paused(True)
        assert tray.paused is True
        assert tray.action_pause.text() == "Resume AirDrive"
        assert "paused" in fake.tooltip.lower()
        assert fake.icon is not None
        tray.set_paused(False)
        assert tray.action_pause.text() == "Pause AirDrive"
        assert fake.tooltip == "AirDrive"

        tray.hide()
        assert fake.hidden is True
    finally:
        tray.deleteLater()
        qapp.processEvents()

    # Rendered icons exist for both states without external assets.
    assert not tray_mod._tray_icon(False).isNull()
    assert not tray_mod._tray_icon(True).isNull()


# ---------------------------------------------------------------------------
# Global hotkeys
# ---------------------------------------------------------------------------
def test_hotkey_pause_constants_and_signal_without_registering(qapp):
    assert hotkeys_mod.HOTKEY_PANEL_ID == 9501
    assert hotkeys_mod.HOTKEY_VOICE_ID == 9502
    assert hotkeys_mod.HOTKEY_PTT_ID == 9503
    assert hotkeys_mod.HOTKEY_PAUSE_ID == 9504
    assert hotkeys_mod.PAUSE_MODS_LABEL == "Ctrl+Alt+P"
    assert hotkeys_mod.VK_P == 0x50
    assert hotkeys_mod.PTT_MODS_LABEL == "Ctrl+Alt+Space"
    assert "HOTKEY_PAUSE_ID" in hotkeys_mod.__all__
    assert "PAUSE_MODS_LABEL" in hotkeys_mod.__all__

    cls = hotkeys_mod.GlobalHotkeys
    assert hasattr(cls, "toggle_pause")
    assert hasattr(cls, "toggle_panel")
    assert hasattr(cls, "toggle_voice_mode")
    assert cls.PAUSE_HOTKEY_ID == 9504
    assert cls.PAUSE_MODS_LABEL == "Ctrl+Alt+P"

    # Construct without starting threads or touching RegisterHotKey.
    hotkeys = cls(autostart=False)
    try:
        assert hotkeys.running is False
        assert hotkeys.available == []
        assert hotkeys.pause_hotkey_registered is False
        assert hotkeys.ptt_hotkey_registered is False
        got: list[bool] = []
        hotkeys.toggle_pause.connect(lambda: got.append(True))
        hotkeys.toggle_pause.emit()
        assert got == [True]
    finally:
        hotkeys.stop()
        hotkeys.deleteLater()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# AirDriveUi <-> bridge/engine wiring
# ---------------------------------------------------------------------------
class _FakeBridge(QObject):
    paused_changed = Signal(bool)
    history_changed = Signal(list)


class _FakeEngine:
    def __init__(self) -> None:
        self.calls: list[object] = []
        self.history = [
            {"id": "task-1", "title": "First task", "status": "done"},
            {"id": "task-2", "title": "Second task", "status": "failed"},
        ]

    def toggle_pause(self) -> None:
        self.calls.append("toggle_pause")

    def undo_last(self) -> None:
        self.calls.append("undo_last")

    def rerun_task(self, task_id: str) -> None:
        self.calls.append(("rerun_task", task_id))

    def resume_checkpoint(self) -> None:
        self.calls.append("resume_checkpoint")

    def get_history(self):
        self.calls.append("get_history")
        return [dict(item) for item in self.history]

    def set_adaptive_routing(self, enabled: bool) -> None:
        self.calls.append(("set_adaptive_routing", bool(enabled)))


def test_airdrive_ui_signal_wiring_with_fake_bridge_and_engine(qapp, ui):
    bridge = _FakeBridge()
    engine = _FakeEngine()
    settings = dict(appmod.DEFAULTS)

    bridge.paused_changed.connect(lambda paused: ui.set_paused(bool(paused)))
    bridge.history_changed.connect(lambda items: ui.set_history(items))

    ui.pause_clicked.connect(engine.toggle_pause)
    ui.undo_requested.connect(engine.undo_last)

    def on_history_requested() -> None:
        ui.set_history(engine.get_history())
        ui.show_history()

    def on_rerun(task_id: str) -> None:
        engine.rerun_task(str(task_id))

    def on_resume() -> None:
        engine.resume_checkpoint()

    def on_settings_changed(data: dict) -> None:
        if "adaptive_routing" in data:
            appmod._apply_adaptive_routing(settings, data.get("adaptive_routing"), engine)

    ui.history_requested.connect(on_history_requested)
    ui.rerun_requested.connect(on_rerun)
    ui.resume_requested.connect(on_resume)
    ui.settings_changed.connect(on_settings_changed)

    # Pause button -> facade signal -> engine; bridge -> UI state.
    ui.panel.pause_btn.click()
    assert "toggle_pause" in engine.calls
    bridge.paused_changed.emit(True)
    qapp.processEvents()
    assert ui.paused() is True
    assert ui.panel.paused() is True
    assert ui.panel.pause_btn.text() == "Resume"
    assert ui.panel.status_label.text() == "Paused"
    bridge.paused_changed.emit(False)
    qapp.processEvents()
    assert ui.panel.paused() is False
    assert ui.panel.pause_btn.text() == "Pause"

    # Undo button -> facade -> engine.
    ui.panel.undo_btn.click()
    assert "undo_last" in engine.calls

    # History button opens the dialog and loads history from the engine.
    ui.panel.history_btn.click()
    assert "get_history" in engine.calls
    dialog = ui._history_dialog
    assert dialog is not None
    assert len(dialog.row_widgets) == 2
    assert dialog.rerun_buttons[0].isEnabled()

    # Rerun emits the task id through the facade to the engine.
    dialog.rerun_buttons[0].click()
    assert ("rerun_task", "task-1") in engine.calls

    # Resume last checkpoint.
    ui.show_history()
    dialog.resume_btn.click()
    assert "resume_checkpoint" in engine.calls

    # Bridge history updates reach the open UI.
    bridge.history_changed.emit([{"id": "task-9", "title": "Fresh task"}])
    qapp.processEvents()
    assert len(dialog.row_widgets) == 1
    assert dialog.row_widgets[0].accessibleName().endswith("Fresh task")

    # Settings dialog emits adaptive_routing and the app hook forwards it.
    ui.open_settings()
    try:
        assert ui._dialog is not None
        ui._dialog.set_settings({"adaptive_routing": False})
        ui._dialog.save_btn.click()
        assert ui.settings()["adaptive_routing"] is False
        assert ("set_adaptive_routing", False) in engine.calls
        assert settings["adaptive_routing"] is False
    finally:
        if ui._dialog is not None:
            ui._dialog.close()

    assert callable(getattr(ui, "copy_diagnostics_to_clipboard", None))


def test_settings_dialog_has_no_horizontal_overflow_and_ignores_closed_combo_wheel(qapp):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent

    dlg = SettingsDialog()
    try:
        dlg.show()
        for _ in range(8):
            qapp.processEvents()
        assert dlg._content.width() <= dlg._scroll.viewport().width()
        assert dlg._scroll.horizontalScrollBar().maximum() == 0
        # Long option labels are elided by PorcelainCombo rather than widening
        # the settings content and introducing horizontal scrolling.
        assert dlg.adaptive_routing_combo.minimumSizeHint().width() <= 100
        assert dlg.adaptive_routing_combo.width() <= dlg._scroll.viewport().width()

        combo = dlg.adaptive_routing_combo
        combo.set_value("true")
        before = combo.currentIndex()
        scroll_before = dlg._scroll.verticalScrollBar().value()
        event = QWheelEvent(
            QPointF(20, 18),
            QPointF(100, 100),
            QPoint(0, 0),
            QPoint(0, -120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.ScrollUpdate,
            False,
        )
        QApplication.sendEvent(combo, event)
        for _ in range(4):
            qapp.processEvents()
        assert combo.currentIndex() == before
        assert dlg._scroll.horizontalScrollBar().value() == 0
        assert dlg._scroll.verticalScrollBar().value() > scroll_before

        # Same protection for the planner model combo.
        model = dlg.model_combo
        model_before = model.value()
        model_event = QWheelEvent(
            QPointF(20, 18),
            QPointF(100, 100),
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.ScrollUpdate,
            False,
        )
        QApplication.sendEvent(model, model_event)
        qapp.processEvents()
        assert model.value() == model_before
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_history_dialog_long_tokens_clip_and_header_footer_stay_pinned(qapp):
    from PySide6.QtCore import QPoint

    dlg = HistoryDialog()
    try:
        long_token = "https://example.com/?q=" + ("a" * 220)
        rows = [
            {
                "id": f"h{i}",
                "title": long_token if i == 0 else f"Task number {i}",
                "status": "done",
                "summary": ("b" * 500) if i == 0 else "short summary",
                "created_at": 1700000000 + i,
            }
            for i in range(30)
        ]
        dlg.set_history(rows)
        dlg.show()
        for _ in range(8):
            qapp.processEvents()

        assert dlg.row_widgets[0].width() <= dlg.width()
        assert len(dlg.rerun_buttons) == 30
        for btn in dlg.rerun_buttons[:3]:
            right = btn.mapTo(dlg, QPoint(btn.width(), 0)).x()
            assert right <= dlg.width(), (right, dlg.width())
        assert "\u200b" in dlg.history()[0]["title"]

        # Header close button and Resume footer must stay inside the dialog
        # viewport after scrolling through all rows.
        bar = dlg._scroll.verticalScrollBar()
        assert bar.maximum() > 0
        bar.setValue(bar.maximum())
        for _ in range(8):
            qapp.processEvents()
        for widget in (dlg.close_btn, dlg.resume_btn):
            assert widget.isVisible()
            pos = widget.mapTo(dlg, QPoint(0, 0))
            assert 0 <= pos.y() and pos.y() + widget.height() <= dlg.height()
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()
