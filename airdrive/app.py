"""AirDrive desktop — application entry point (Windows and Linux).

Run with:  python -m airdrive.app  (or the desktop shortcut / start-airdrive script)
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

from .core.platforms import local_platform
from .llm import (
    DEFAULT_EFFORT,
    DEFAULT_PLANNER_MODEL,
    normalize_effort,
    normalize_planner_model,
)
from .services import load_user_env

SETTINGS_PATH = Path.home() / ".config" / "airdrive" / "airdrive.json"
LOG_PATH = Path.home() / ".airdrive" / "airdrive.log"
DEFAULTS = {
    "orb_x": None,
    "orb_y": None,
    "custom_instructions": "",
    "action_speed": "fast",
    "voice_mode": "voice",
    "talk_mode": "auto",
    "mic_device": "auto",
    "confirm_mode": "yolo",
    "muted": False,
    "mode": "drive",
    "stt_model": "cohere",
    "planner_model": DEFAULT_PLANNER_MODEL,
    "reasoning_effort": DEFAULT_EFFORT,
}
SINGLE_NAME = f"airdrive-{local_platform()}-single"


def log_error(text: str) -> None:
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}\n")
    except Exception:
        pass


def load_settings() -> dict:
    data = dict(DEFAULTS)
    try:
        src = SETTINGS_PATH if SETTINGS_PATH.is_file() else None
        if src is not None:
            raw = json.loads(src.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k in DEFAULTS:
                    if k in raw:
                        data[k] = raw[k]
    except Exception:
        pass
    if data.get("action_speed") not in ("deliberate", "balanced", "fast"):
        data["action_speed"] = DEFAULTS["action_speed"]
    if data.get("voice_mode") not in ("voice", "typing"):
        data["voice_mode"] = "voice"
    if data.get("talk_mode") not in ("auto", "ptt"):
        data["talk_mode"] = "auto"
    if not isinstance(data.get("mic_device"), str) or not data["mic_device"].strip():
        data["mic_device"] = "auto"
    if data.get("confirm_mode") not in ("yolo", "risky"):
        data["confirm_mode"] = "yolo"
    if data.get("mode") not in ("drive", "dry-run", "guide"):
        data["mode"] = "drive"
    if data.get("stt_model") not in ("cohere", "parakeet", "gigaam", "mimo"):
        data["stt_model"] = "cohere"
    data["planner_model"] = normalize_planner_model(data.get("planner_model"))
    data["reasoning_effort"] = normalize_effort(
        data["planner_model"], data.get("reasoning_effort", DEFAULT_EFFORT)
    )
    if not isinstance(data.get("custom_instructions"), str):
        data["custom_instructions"] = ""
    return data


def save_settings(data: dict) -> None:
    try:
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        out = {k: data.get(k, DEFAULTS[k]) for k in DEFAULTS}
        SETTINGS_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    except Exception:
        log_error("save_settings failed:\n" + traceback.format_exc())


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="airdrive", description="AirDrive desktop (Pi harness + local speech)")
    p.add_argument("--text", help="start with this task")
    p.add_argument("--voice-file", help="feed a WAV file into the voice pipeline (testing)")
    p.add_argument("--mode", choices=["drive", "dry-run", "guide"])
    p.add_argument("--config", help="AirDrive config.toml path")
    p.add_argument("--capture-visible", action="store_true", help="show AirDrive UI in screen captures (testing)")
    p.add_argument("--no-single-instance", action="store_true")
    return p.parse_args(argv)


def _make_ui(bridge, settings: dict):
    from .porcelain import AirDriveUi

    sig = inspect.signature(AirDriveUi.__init__)
    params = sig.parameters
    kw = {}
    if "bridge" in params:
        kw["bridge"] = bridge
    if "settings" in params:
        kw["settings"] = settings
    try:
        return AirDriveUi(**kw)
    except TypeError:
        try:
            return AirDriveUi()
        except TypeError:
            return AirDriveUi(bridge)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.capture_visible:
        os.environ["AIRDRIVE_CAPTURE_VISIBLE"] = "1"
    load_user_env()

    from PySide6.QtCore import Qt, QTimer, QObject, Signal, Slot
    from PySide6.QtWidgets import QApplication

    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv[:1])

    class _QuitBridge(QObject):
        """Exit the Qt event loop from the GUI thread. Calling app.quit()
        from another thread (e.g. a UI Automation Invoke handler) silently
        leaves the loop running, so always route quit through a queued
        signal delivered to this object's (main) thread."""

        request = Signal()

        def __init__(self, owner_app: QApplication) -> None:
            super().__init__()
            self._app = owner_app
            self.request.connect(self._do_quit, Qt.ConnectionType.QueuedConnection)

        @Slot()
        def _do_quit(self) -> None:
            log_error(f"quit bridge: _do_quit on thread={threading.current_thread().name}")
            try:
                self._app.quit()
                log_error("quit bridge: app.quit() returned")
            except Exception:
                log_error("quit bridge: app.quit() raised:\n" + traceback.format_exc())

            # Safety net: the Windows Qt loop occasionally ignored quit()
            # after everything was already shut down cleanly. Force-exit the
            # process if exec() doesn't return promptly (daemon; harmless
            # when the normal path exits first).
            def _force_exit() -> None:
                time.sleep(1.5)
                log_error("quit bridge: watchdog force-exiting")
                os._exit(0)

            threading.Thread(target=_force_exit, daemon=True, name="quit-watchdog").start()

    quit_bridge = _QuitBridge(app)
    app.setApplicationName("AirDrive")
    app.setApplicationDisplayName("AirDrive")
    app.setOrganizationName("AirDrive")
    app.setQuitOnLastWindowClosed(False)

    from . import theme
    app.setFont(theme.font(10))

    # ---- single instance: a second launch recalls the running orb ----
    server = None
    if not args.no_single_instance:
        try:
            from PySide6.QtNetwork import QLocalServer, QLocalSocket

            probe = QLocalSocket()
            probe.connectToServer(SINGLE_NAME)
            if probe.waitForConnected(200):
                probe.write(b"show")
                probe.flush()
                probe.waitForBytesWritten(200)
                probe.disconnectFromServer()
                return 0
            QLocalServer.removeServer(SINGLE_NAME)
            server = QLocalServer()
            server.listen(SINGLE_NAME)
        except Exception:
            server = None

    settings = load_settings()
    mode = args.mode or settings.get("mode", "drive")
    settings["mode"] = mode

    from .bridge import Bridge
    from .engine import AirDriveEngine
    from .hotkeys import GlobalHotkeys
    from .overlay import AirDriveOverlay
    from .porcelain import AirDriveUi  # noqa: F401  (for import errors early)

    bridge = Bridge()
    overlay = AirDriveOverlay(bridge)
    overlay.show()

    ui = _make_ui(bridge, settings)
    try:
        ui.show()
    except Exception:
        pass
    try:
        overlay.set_say_anchor_provider(ui.say_anchor_rect)
    except Exception:
        log_error("overlay say anchor provider failed:\n" + traceback.format_exc())

    # ---- initial UI state from settings ----
    try:
        ui.set_settings({
            "custom_instructions": settings["custom_instructions"],
            "action_speed": settings["action_speed"],
            "voice_mode": settings["voice_mode"],
            "talk_mode": settings["talk_mode"],
            "mic_device": settings["mic_device"],
            "confirm_mode": settings["confirm_mode"],
            "stt_model": settings["stt_model"],
            "planner_model": settings["planner_model"],
            "reasoning_effort": settings["reasoning_effort"],
        })
    except Exception:
        log_error("set_settings failed:\n" + traceback.format_exc())
    try:
        ui.set_mode(mode)
    except Exception:
        pass
    # The orb always starts top-center by default. Old persisted orb_x/orb_y
    # values from previous builds must not pull it back to a stale corner.
    try:
        ui.set_voice_mode(settings["voice_mode"])
        ui.set_muted(bool(settings["muted"]) or settings["voice_mode"] == "typing")
        if hasattr(ui, "set_drawing_count"):
            ui.set_drawing_count(0)
    except Exception:
        pass

    # ---- engine ----
    engine = AirDriveEngine(
        bridge,
        config_path=args.config,
        mode=mode,
        custom_instructions=settings["custom_instructions"],
        action_speed=settings["action_speed"],
        voice_mode=settings["voice_mode"],
        talk_mode=settings["talk_mode"],
        mic_device=settings["mic_device"],
        muted=bool(settings["muted"]),
        voice_file=args.voice_file,
        initial_text=args.text,
        stt_model=settings["stt_model"],
        planner_model=settings["planner_model"],
        reasoning_effort=settings["reasoning_effort"],
        confirm_mode=settings["confirm_mode"],
    )

    # engine -> UI
    bridge.state_changed.connect(lambda s, d: _safe(ui.set_state, s, d))
    bridge.task_changed.connect(lambda t: _safe(ui.set_task, t))
    bridge.steps_changed.connect(lambda steps: _safe(ui.set_steps, steps))
    bridge.elapsed.connect(lambda sec: _safe(ui.set_elapsed, sec))
    bridge.transcript.connect(lambda kind, text: _safe(ui.set_transcript, kind, text))
    bridge.confirm_request.connect(lambda cmd, reason, timeout: _safe(ui.show_confirm, cmd, reason, timeout))
    bridge.confirm_closed.connect(lambda: _safe(ui.close_confirm))
    bridge.error.connect(lambda msg: _safe(ui.show_error, msg))
    bridge.log.connect(lambda msg: log_error(f"engine: {msg}"))
    if hasattr(bridge, "drawings_changed") and hasattr(ui, "set_drawing_count"):
        bridge.drawings_changed.connect(lambda n: _safe(ui.set_drawing_count, n))
    # Agent replies (say/done summaries) read as "AirDrive: …" in the panel;
    # answer cards live on the overlay, not as a transcript prefix.
    bridge.say_text.connect(lambda text: _safe(ui.set_transcript, "final", text))

    try:
        overlay.draw_event.connect(engine.draw_event)
    except Exception:
        log_error("overlay.draw_event connect failed:\n" + traceback.format_exc())

    def on_clipboard_image(png: bytes) -> None:
        try:
            from PySide6.QtGui import QGuiApplication, QImage

            img = QImage.fromData(bytes(png), "PNG")
            if img.isNull():
                log_error("clipboard_image: could not decode PNG")
                return
            QGuiApplication.clipboard().setImage(img)
            _safe(ui.set_transcript, "final", "Screenshot copied to clipboard.")
        except Exception:
            log_error("clipboard_image failed:\n" + traceback.format_exc())

    if hasattr(bridge, "clipboard_image"):
        bridge.clipboard_image.connect(on_clipboard_image)

    # UI -> engine
    ui.submitted.connect(engine.submit_text)
    ui.stop_clicked.connect(engine.stop_task)
    ui.confirm_reply.connect(engine.answer_confirm)

    def on_clear_drawings():
        try:
            overlay.clear_all(by_user=True)
        except Exception:
            log_error("overlay.clear_all failed:\n" + traceback.format_exc())
        _safe(ui.set_drawing_count, 0)

    if hasattr(ui, "clear_clicked"):
        ui.clear_clicked.connect(on_clear_drawings)

    state = {"voice_mode": settings["voice_mode"], "muted": bool(settings["muted"])}

    def on_mute(muted: bool):
        state["muted"] = bool(muted)
        settings["muted"] = state["muted"]
        engine.set_muted(state["muted"])
        save_settings(settings)

    ui.mute_toggled.connect(on_mute)

    def on_voice_mode(mode_name: str):
        if mode_name not in ("voice", "typing"):
            return
        state["voice_mode"] = mode_name
        settings["voice_mode"] = mode_name
        engine.set_voice_mode(mode_name)
        save_settings(settings)

    if hasattr(ui, "voice_mode_changed"):
        ui.voice_mode_changed.connect(on_voice_mode)

    def on_mode(mode_name: str):
        if mode_name not in ("drive", "dry-run", "guide"):
            return
        settings["mode"] = mode_name
        ui.set_mode(mode_name)
        engine.set_mode(mode_name)
        save_settings(settings)

    ui.mode_changed.connect(on_mode)

    def on_settings_changed(data: dict):
        data = data or {}
        if "custom_instructions" in data:
            settings["custom_instructions"] = str(data.get("custom_instructions") or "")
            engine.set_custom_instructions(settings["custom_instructions"])
        if data.get("action_speed") in ("deliberate", "balanced", "fast"):
            settings["action_speed"] = data["action_speed"]
            engine.set_action_speed(settings["action_speed"])
        if data.get("voice_mode") in ("voice", "typing"):
            on_voice_mode(data["voice_mode"])
            ui.set_voice_mode(data["voice_mode"])
        if "mic_device" in data:
            new_mic = str(data.get("mic_device") or "auto").strip() or "auto"
            if new_mic != settings.get("mic_device", "auto"):
                settings["mic_device"] = new_mic
                engine.set_mic_device(new_mic)
            else:
                settings["mic_device"] = new_mic
        if data.get("talk_mode") in ("auto", "ptt"):
            new_talk = data["talk_mode"]
            if new_talk != settings["talk_mode"]:
                settings["talk_mode"] = new_talk
                engine.set_talk_mode(new_talk)
                if hotkeys is not None:
                    _safe(hotkeys.set_ptt_enabled, new_talk == "ptt")
            else:
                settings["talk_mode"] = new_talk
            _safe(ui.set_talk_mode, new_talk)
        if data.get("confirm_mode") in ("yolo", "risky"):
            settings["confirm_mode"] = data["confirm_mode"]
            _safe(engine.set_confirm_mode, settings["confirm_mode"])
        if data.get("stt_model") in ("cohere", "parakeet", "gigaam", "mimo"):
            if data["stt_model"] != settings["stt_model"]:
                settings["stt_model"] = data["stt_model"]
                engine.set_stt_model(settings["stt_model"])
            else:
                settings["stt_model"] = data["stt_model"]
        if "planner_model" in data or "reasoning_effort" in data:
            new_model = normalize_planner_model(
                data.get("planner_model", settings["planner_model"])
            )
            new_effort = normalize_effort(
                new_model,
                data.get("reasoning_effort", settings["reasoning_effort"]),
            )
            if new_model != settings["planner_model"] or new_effort != settings["reasoning_effort"]:
                settings["planner_model"] = new_model
                settings["reasoning_effort"] = new_effort
                engine.set_llm(new_model, new_effort)
            else:
                settings["planner_model"] = new_model
                settings["reasoning_effort"] = new_effort
        save_settings(settings)

    ui.settings_changed.connect(on_settings_changed)

    def on_orb_moved(x: int, y: int):
        settings["orb_x"] = int(x)
        settings["orb_y"] = int(y)
        save_settings(settings)

    if hasattr(ui, "orb_moved"):
        ui.orb_moved.connect(on_orb_moved)

    # global hotkeys: Ctrl+Space toggles panel, Ctrl+D toggles Voice/Typing
    hotkeys = None
    try:
        hotkeys = GlobalHotkeys()
        hotkeys.toggle_panel.connect(lambda: _safe(ui.toggle_panel))
        # In push-to-talk mode claim Ctrl+Alt+Space as a real system hotkey
        # so Windows swallows the Space key (no stray space in focused inputs).
        hotkeys.set_ptt_enabled(settings.get("talk_mode") == "ptt")
    except Exception:
        log_error("hotkeys init failed:\n" + traceback.format_exc())

    def toggle_voice_mode():
        new_mode = "typing" if state["voice_mode"] == "voice" else "voice"
        on_voice_mode(new_mode)
        _safe(ui.set_voice_mode, new_mode)

    def on_ptt(down: bool):
        """Push-to-talk (hold Ctrl+Alt+Space): active only in push-talk mode."""
        if settings.get("talk_mode") != "ptt":
            return
        if down:
            engine.ptt_down()
        else:
            engine.ptt_up()

    if hotkeys is not None:
        hotkeys.toggle_voice_mode.connect(toggle_voice_mode)
        hotkeys.ptt_changed.connect(on_ptt)
        try:
            hotkeys.start()
        except Exception:
            log_error("hotkeys start failed:\n" + traceback.format_exc())

    def quit_app():
        log_error(f"quit_app: start thread={threading.current_thread().name}")
        try:
            save_settings(settings)
        except Exception:
            pass
        try:
            if hotkeys is not None:
                hotkeys.stop()
        except Exception:
            log_error("quit_app hotkeys.stop failed:\n" + traceback.format_exc())
        log_error("quit_app: hotkeys stopped")
        try:
            engine.shutdown()
        except Exception:
            log_error("quit_app engine.shutdown failed:\n" + traceback.format_exc())
        log_error("quit_app: engine shutdown done")
        try:
            overlay.close()
        except Exception:
            log_error("quit_app overlay.close failed:\n" + traceback.format_exc())
        log_error("quit_app: overlay closed")
        try:
            ui.close()
        except Exception:
            pass
        # Thread-safe: queued signal -> _QuitBridge._do_quit on the GUI thread.
        try:
            quit_bridge.request.emit()
            log_error("quit_app: queued quit emitted")
        except Exception:
            log_error("quit_app: queued quit emit failed:\n" + traceback.format_exc())
            app.quit()

    ui.quit_requested.connect(quit_app)

    if server is not None:
        def on_new_connection():
            while server.hasPendingConnections():
                conn = server.nextPendingConnection()
                try:
                    conn.waitForReadyRead(100)
                    conn.readAll()
                except Exception:
                    pass
                try:
                    conn.disconnectFromServer()
                except Exception:
                    pass
            _safe(ui.recall)

        server.newConnection.connect(on_new_connection)

    engine.start()
    app.aboutToQuit.connect(lambda: engine.shutdown())

    code = app.exec()
    try:
        if hotkeys is not None:
            hotkeys.stop()
    except Exception:
        pass
    try:
        engine.shutdown()
    except Exception:
        pass
    return int(code)


def _safe(fn, *args):
    try:
        return fn(*args)
    except Exception:
        log_error(f"UI slot {getattr(fn, '__name__', fn)} failed:\n" + traceback.format_exc())


def _excepthook(exc_type, exc, tb):
    log_error("".join(traceback.format_exception(exc_type, exc, tb)))
    sys.__excepthook__(exc_type, exc, tb)


if __name__ == "__main__":
    sys.excepthook = _excepthook
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        log_error("fatal:\n" + traceback.format_exc())
        raise
