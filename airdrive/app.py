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

from . import __version__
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
LOG_MAX_BYTES = 2 * 1024 * 1024
LOG_BACKUPS = 3
STT_MODEL_CHOICES = ("cohere", "parakeet", "gigaam", "mimo")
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
    "stt_model": "parakeet",
    "planner_model": DEFAULT_PLANNER_MODEL,
    "reasoning_effort": DEFAULT_EFFORT,
    "reduced_motion": False,
    "adaptive_routing": True,
    "onboarded_v1": False,
}
SINGLE_NAME = f"airdrive-{local_platform()}-single"

_LOG_LOCK = threading.Lock()
_QUIT_WATCHDOG_TIMEOUT_S = 8.0
_QUIT_WATCHDOG_POST_QUIT_S = 1.5
_QUIT_WATCHDOG_LOCK = threading.Lock()
_QUIT_WATCHDOG_FORCED = False


def _redact_for_log(text: str) -> str:
    """Scrub keys/tokens before anything reaches the log file (fail closed)."""
    try:
        from .core.redact import redact_provider_text

        return redact_provider_text(text)
    except Exception:
        return "[log entry suppressed: redaction failed]"


def _rotate_log(path: Path) -> None:
    try:
        if path.stat().st_size < LOG_MAX_BYTES:
            return
    except OSError:
        return
    for idx in range(LOG_BACKUPS, 0, -1):
        src = path if idx == 1 else path.with_name(f"{path.name}.{idx - 1}")
        dst = path.with_name(f"{path.name}.{idx}")
        try:
            if src.exists():
                os.replace(src, dst)
        except OSError:
            pass


def log_error(text: str) -> None:
    try:
        message = _redact_for_log(str(text))
        with _LOG_LOCK:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            _rotate_log(LOG_PATH)
            fd = os.open(str(LOG_PATH), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                if os.name != "nt":
                    try:
                        os.chmod(LOG_PATH, 0o600)
                    except OSError:
                        pass
                stream = os.fdopen(fd, "a", encoding="utf-8")
            except Exception:
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise
            with stream:
                stream.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")
    except Exception:
        pass


def _force_exit_from_watchdog() -> None:
    """Best-effort stop detached local services, then leave immediately."""
    global _QUIT_WATCHDOG_FORCED
    with _QUIT_WATCHDOG_LOCK:
        if _QUIT_WATCHDOG_FORCED:
            return
        _QUIT_WATCHDOG_FORCED = True
    log_error("quit watchdog: force-exiting")
    try:
        from .services import spawn_stop_all_servers

        spawn_stop_all_servers()
    except Exception:
        log_error("quit watchdog cleanup failed:\n" + traceback.format_exc())
    os._exit(0)


def _arm_quit_watchdog(timeout: float = _QUIT_WATCHDOG_TIMEOUT_S) -> None:
    """Arm a daemon force-exit safety net for a wedged shutdown path."""
    def _watchdog() -> None:
        time.sleep(max(0.0, float(timeout)))
        _force_exit_from_watchdog()

    threading.Thread(target=_watchdog, daemon=True, name="quit-watchdog").start()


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
    if data.get("stt_model") not in STT_MODEL_CHOICES:
        data["stt_model"] = DEFAULTS["stt_model"]
    if not isinstance(data.get("reduced_motion"), bool):
        data["reduced_motion"] = DEFAULTS["reduced_motion"]
    if not isinstance(data.get("adaptive_routing"), bool):
        data["adaptive_routing"] = DEFAULTS["adaptive_routing"]
    if not isinstance(data.get("onboarded_v1"), bool):
        data["onboarded_v1"] = DEFAULTS["onboarded_v1"]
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


def _apply_stt_selection(settings: dict, model: str, engine) -> None:
    """Ask the engine to switch; settings change only when it confirms.

    Always notify the engine, even when `model` equals the last confirmed
    setting: the user may be reverting a still-pending switch, which the
    engine handles by cancelling the superseded download/switch.
    """
    if model in STT_MODEL_CHOICES:
        engine.set_stt_model(model)


def _apply_confirmed_stt_model(settings: dict, model: str) -> bool:
    if model not in STT_MODEL_CHOICES:
        return False
    settings["stt_model"] = model
    return True


def _coerce_bool_setting(value, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    text = str(value if value is not None else "").strip().lower()
    if text in ("1", "true", "yes", "on", "adaptive", "enabled"):
        return True
    if text in ("0", "false", "no", "off", "disabled"):
        return False
    return bool(default)


def _apply_adaptive_routing(settings: dict, value, engine) -> bool:
    """Persist adaptive routing and push it to the engine when supported."""
    new_value = _coerce_bool_setting(
        value, bool(settings.get("adaptive_routing", True))
    )
    settings["adaptive_routing"] = new_value
    setter = getattr(engine, "set_adaptive_routing", None)
    if callable(setter):
        try:
            setter(new_value)
        except Exception:
            log_error("set_adaptive_routing failed:\n" + traceback.format_exc())
    return new_value


def _maybe_show_onboarding(settings: dict, ui) -> bool:
    """Show the first-run intro once, then remember it in settings."""
    if settings.get("onboarded_v1"):
        return False
    if hasattr(ui, "show_onboarding"):
        try:
            ui.show_onboarding()
        except Exception:
            log_error("show_onboarding failed:\n" + traceback.format_exc())
    settings["onboarded_v1"] = True
    save_settings(settings)
    return True


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="airdrive", description="AirDrive desktop (Pi harness + local speech)")
    p.add_argument("--text", help="start with this task")
    p.add_argument("--voice-file", help="feed a WAV file into the voice pipeline (testing)")
    p.add_argument("--mode", choices=["drive", "dry-run", "guide"])
    p.add_argument("--config", help="AirDrive config.toml path")
    p.add_argument("--capture-visible", action="store_true", help="show AirDrive UI in screen captures (default)")
    p.add_argument("--hide-from-capture", action="store_true", help="hide AirDrive UI from screen captures/remote viewers")
    p.add_argument("--no-single-instance", action="store_true")
    p.add_argument("--doctor", action="store_true", help="print read-only diagnostics and exit")
    p.add_argument("--version", action="version", version=f"AirDrive {__version__}")
    return p.parse_args(argv)


def _connect_capture_hidden(bridge, ui, qt_connection=None) -> bool:
    """Route controller capture-hidden changes to the UI (queued to Qt thread)."""
    sig = getattr(bridge, "capture_hidden_changed", None)
    setter = getattr(ui, "set_capture_hidden", None)
    if sig is None or not callable(setter):
        return False

    def _apply(hidden: bool) -> None:
        _safe(setter, bool(hidden))

    try:
        if qt_connection is not None:
            sig.connect(_apply, qt_connection)
        else:
            sig.connect(_apply)
        return True
    except Exception:
        log_error("capture_hidden_changed connect failed:\n" + traceback.format_exc())
        return False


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
    if args.doctor:
        from .doctor import format_report

        print(format_report())
        return 0
    if args.capture_visible:
        os.environ["AIRDRIVE_CAPTURE_VISIBLE"] = "1"
    if args.hide_from_capture:
        os.environ["AIRDRIVE_CAPTURE_VISIBLE"] = "0"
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
            _arm_quit_watchdog(_QUIT_WATCHDOG_POST_QUIT_S)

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
    set_overlay = getattr(ui, "set_overlay", None)
    if callable(set_overlay):
        _safe(set_overlay, overlay)
    try:
        ui.show()
    except Exception:
        pass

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
            "reduced_motion": bool(settings.get("reduced_motion", False)),
            "adaptive_routing": bool(settings["adaptive_routing"]),
        })
    except Exception:
        log_error("set_settings failed:\n" + traceback.format_exc())
    # First run: introduce the app once, then remember it was shown.
    _maybe_show_onboarding(settings, ui)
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
        adaptive_routing=bool(settings["adaptive_routing"]),
    )

    # Initial task history (if the engine exposes it).
    get_history = getattr(engine, "get_history", None)
    if callable(get_history):
        try:
            initial_history = get_history()
        except Exception:
            initial_history = None
            log_error("initial history load failed:\n" + traceback.format_exc())
        if initial_history is not None:
            set_history_ui = getattr(ui, "set_history", None)
            if callable(set_history_ui):
                _safe(set_history_ui, initial_history)

    tray = None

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

    def on_paused_changed(paused: bool) -> None:
        value = bool(paused)
        setter = getattr(ui, "set_paused", None)
        if callable(setter):
            _safe(setter, value)
        if tray is not None:
            _safe(tray.set_paused, value)

    def on_history_changed(items) -> None:
        setter = getattr(ui, "set_history", None)
        if callable(setter):
            _safe(setter, items)

    if hasattr(bridge, "paused_changed"):
        paused_sig = getattr(bridge, "paused_changed")
        paused_sig.connect(on_paused_changed, Qt.ConnectionType.QueuedConnection)
    if hasattr(bridge, "history_changed"):
        history_sig = getattr(bridge, "history_changed")
        history_sig.connect(on_history_changed, Qt.ConnectionType.QueuedConnection)

    def on_stt_model_changed(model_name: str):
        if not _apply_confirmed_stt_model(settings, model_name):
            return
        save_settings(settings)
        try:
            if hasattr(ui, "set_settings"):
                ui.set_settings({"stt_model": model_name})
        except Exception:
            log_error("stt_model_changed UI refresh failed:\n" + traceback.format_exc())

    if hasattr(bridge, "stt_model_changed"):
        bridge.stt_model_changed.connect(
            on_stt_model_changed, Qt.ConnectionType.QueuedConnection
        )
    _connect_capture_hidden(bridge, ui, Qt.ConnectionType.QueuedConnection)
    if hasattr(bridge, "drawings_changed") and hasattr(ui, "set_drawing_count"):
        bridge.drawings_changed.connect(lambda n: _safe(ui.set_drawing_count, n))
    if hasattr(bridge, "level") and hasattr(ui, "set_level"):
        bridge.level.connect(lambda v: _safe(ui.set_level, v))
    # Agent replies (say/done summaries) live only in the Control Capsule
    # bubble; the overlay speech bubble and panel transcript never repeat them.
    bridge.say_text.connect(lambda text: _safe(ui.show_say, text))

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

    def on_toggle_pause() -> None:
        fn = getattr(engine, "toggle_pause", None)
        if callable(fn):
            _safe(fn)

    def on_undo() -> None:
        fn = getattr(engine, "undo_last", None)
        if callable(fn):
            _safe(fn)

    def on_rerun(task_id) -> None:
        fn = getattr(engine, "rerun_task", None)
        if callable(fn):
            result = _safe(fn, str(task_id))
            if result is False:
                _safe(ui.show_error, "That task could not be rerun.")

    def on_resume_checkpoint() -> None:
        fn = getattr(engine, "resume_checkpoint", None)
        if callable(fn):
            result = _safe(fn)
            if result is False:
                _safe(ui.show_error, "No checkpoint to resume.")

    def on_history_requested() -> None:
        getter = getattr(engine, "get_history", None)
        if callable(getter):
            try:
                items = getter()
            except Exception:
                items = None
                log_error("get_history failed:\n" + traceback.format_exc())
            if items is not None:
                setter = getattr(ui, "set_history", None)
                if callable(setter):
                    _safe(setter, items)
        shower = getattr(ui, "show_history", None)
        if callable(shower):
            _safe(shower)

    for _sig_name, _slot in (
        ("pause_clicked", on_toggle_pause),
        ("undo_requested", on_undo),
        ("history_requested", on_history_requested),
        ("rerun_requested", on_rerun),
        ("resume_requested", on_resume_checkpoint),
    ):
        _sig = getattr(ui, _sig_name, None)
        if _sig is not None and hasattr(_sig, "connect"):
            _sig.connect(_slot)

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
        if data.get("stt_model") in STT_MODEL_CHOICES:
            # Persist only after the engine confirms the switch via
            # bridge.stt_model_changed (a failed switch must not stick).
            _apply_stt_selection(settings, data["stt_model"], engine)
        if "reduced_motion" in data:
            settings["reduced_motion"] = bool(data["reduced_motion"])
        if "adaptive_routing" in data:
            _apply_adaptive_routing(settings, data.get("adaptive_routing"), engine)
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
        pause_sig = getattr(hotkeys, "toggle_pause", None)
        if pause_sig is not None and hasattr(pause_sig, "connect"):
            pause_sig.connect(on_toggle_pause)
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
        _arm_quit_watchdog()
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
            if tray is not None:
                tray.hide()
        except Exception:
            log_error("quit_app tray.hide failed:\n" + traceback.format_exc())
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

    # ---- tray (optional; no-op without a system tray) ----
    try:
        from .tray import AirDriveTray

        candidate_tray = AirDriveTray()
        if getattr(candidate_tray, "available", False):
            tray = candidate_tray

            def on_tray_open() -> None:
                shower = getattr(ui, "show", None)
                if callable(shower):
                    _safe(shower)
                opener = getattr(ui, "show_panel", None) or getattr(ui, "recall", None)
                if callable(opener):
                    _safe(opener)

            def on_tray_settings() -> None:
                opener = getattr(ui, "open_settings", None)
                if callable(opener):
                    _safe(opener)

            def on_tray_diagnostics() -> None:
                copier = getattr(ui, "copy_diagnostics_to_clipboard", None)
                if callable(copier):
                    _safe(copier)

            tray.show_panel.connect(on_tray_open)
            tray.toggle_pause.connect(on_toggle_pause)
            tray.undo_requested.connect(on_undo)
            tray.history_requested.connect(on_history_requested)
            tray.settings_requested.connect(on_tray_settings)
            tray.copy_diagnostics.connect(on_tray_diagnostics)
            tray.quit_requested.connect(quit_app)
        else:
            candidate_tray.hide()
    except Exception:
        tray = None
        log_error("tray init failed:\n" + traceback.format_exc())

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
        if tray is not None:
            tray.hide()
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
