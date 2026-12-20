"""System tray integration for AirDrive (QSystemTrayIcon).

Optional by design: on offscreen/headless desktops or platforms without a
system tray the object constructs cleanly, reports ``available == False`` and
every method is a safe no-op. The tray shows a simple rendered AirDrive mark
(no external asset required) and forwards menu actions as Qt signals.
"""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QObject, QRectF, Qt, Signal

try:  # pragma: no cover - import guard for minimal Qt builds
    from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
    from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon
except Exception:  # pragma: no cover - QtWidgets is a hard dependency on desktop
    QApplication = None  # type: ignore[assignment]
    QMenu = None  # type: ignore[assignment]
    QSystemTrayIcon = None  # type: ignore[assignment]
    QColor = QIcon = QPainter = QPixmap = None  # type: ignore[assignment]


def _tray_available() -> bool:
    """True when a real system tray is present on this desktop session."""
    try:
        app = QApplication.instance()
        if app is None or QSystemTrayIcon is None:
            return False
        if str(app.platformName() or "").lower() in ("offscreen", "minimal"):
            return False
        return bool(QSystemTrayIcon.isSystemTrayAvailable())
    except Exception:
        return False


def _create_menu() -> Any:
    """Factory hook so tests can substitute a lightweight fake menu."""
    return QMenu()


def _create_tray_icon(parent: QObject) -> Any:
    """Factory hook so tests can substitute a lightweight fake tray icon."""
    return QSystemTrayIcon(parent)


def _tray_icon(paused: bool) -> Any:
    """Render the small tray mark: coral orb with a wave (or pause bars)."""
    try:
        pm = QPixmap(64, 64)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#9a9ca3") if paused else QColor("#ff6a3d"))
        p.drawEllipse(4.0, 4.0, 56.0, 56.0)
        from .orb import draw_icon

        draw_icon(
            p,
            "play" if paused else "wave",
            QRectF(14.0, 14.0, 36.0, 36.0),
            QColor("#ffffff"),
            4.0,
        )
        p.end()
        return QIcon(pm)
    except Exception:
        try:
            return QIcon()
        except Exception:
            return None


class AirDriveTray(QObject):
    """Tray icon + context menu; gracefully disabled without a system tray."""

    show_panel = Signal()
    toggle_pause = Signal()
    undo_requested = Signal()
    history_requested = Signal()
    settings_requested = Signal()
    copy_diagnostics = Signal()
    quit_requested = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._paused = False
        self._available = False
        self._hidden = False
        self._tray: Any = None
        self._menu: Any = None
        self._actions: dict[str, Any] = {}
        self.action_open: Any = None
        self.action_pause: Any = None
        self.action_undo: Any = None
        self.action_history: Any = None
        self.action_settings: Any = None
        self.action_diagnostics: Any = None
        self.action_quit: Any = None

        if not _tray_available():
            return
        try:
            self._menu = _create_menu()
            self._build_actions()
            self._tray = _create_tray_icon(self)
            self._tray.setIcon(_tray_icon(False))
            self._tray.setToolTip(self._tooltip())
            self._tray.setContextMenu(self._menu)
            activated = getattr(self._tray, "activated", None)
            if activated is not None and hasattr(activated, "connect"):
                activated.connect(self._on_activated)
            self._tray.show()
            self._available = True
        except Exception:
            self._available = False
            self._tray = None
            self._menu = None
            self._actions.clear()

    # -- construction helpers ---------------------------------------------
    def _add_action(self, key: str, text: str, signal: Signal) -> Any:
        action = self._menu.addAction(text, lambda *_a, s=signal: s.emit())
        self._actions[key] = action
        return action

    def _build_actions(self) -> None:
        self.action_open = self._add_action("open", "Open AirDrive", self.show_panel)
        self.action_pause = self._add_action("pause", "Pause AirDrive", self.toggle_pause)
        self.action_undo = self._add_action(
            "undo", "Undo last action", self.undo_requested
        )
        self._menu.addSeparator()
        self.action_history = self._add_action(
            "history", "History\u2026", self.history_requested
        )
        self.action_settings = self._add_action(
            "settings", "Settings\u2026", self.settings_requested
        )
        self.action_diagnostics = self._add_action(
            "diagnostics", "Copy diagnostics", self.copy_diagnostics
        )
        self._menu.addSeparator()
        self.action_quit = self._add_action("quit", "Quit AirDrive", self.quit_requested)

    def _tooltip(self) -> str:
        return "AirDrive \u2014 paused" if self._paused else "AirDrive"

    def _on_activated(self, reason: Any) -> None:
        enum = getattr(QSystemTrayIcon, "ActivationReason", None)
        trigger = getattr(enum, "Trigger", 3) if enum is not None else 3
        double = getattr(enum, "DoubleClick", 2) if enum is not None else 2
        if reason in (trigger, double):
            self.show_panel.emit()

    # -- public API --------------------------------------------------------
    @property
    def available(self) -> bool:
        return bool(self._available)

    @property
    def paused(self) -> bool:
        return bool(self._paused)

    def is_available(self) -> bool:
        return bool(self._available)

    def menu_labels(self) -> list[str]:
        """Current menu labels in display order (empty when disabled)."""
        out: list[str] = []
        for action in (
            self.action_open,
            self.action_pause,
            self.action_undo,
            self.action_history,
            self.action_settings,
            self.action_diagnostics,
            self.action_quit,
        ):
            if action is None:
                continue
            try:
                out.append(str(action.text()))
            except Exception:
                continue
        return out

    def set_paused(self, paused: bool) -> None:
        """Update icon/tooltip and the Pause/Resume menu label."""
        self._paused = bool(paused)
        action = self._actions.get("pause")
        if action is not None:
            try:
                action.setText("Resume AirDrive" if self._paused else "Pause AirDrive")
            except Exception:
                pass
        if self._tray is not None:
            try:
                self._tray.setToolTip(self._tooltip())
            except Exception:
                pass
            try:
                self._tray.setIcon(_tray_icon(self._paused))
            except Exception:
                pass

    def hide(self) -> None:
        """Hide the tray icon during shutdown (safe when never created)."""
        self._hidden = True
        if self._tray is not None:
            try:
                self._tray.hide()
            except Exception:
                pass

    def show(self) -> None:
        self._hidden = False
        if self._tray is not None:
            try:
                self._tray.show()
            except Exception:
                pass


__all__ = ["AirDriveTray"]
