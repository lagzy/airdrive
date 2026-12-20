"""Wave 0 app-side tests: log redaction/rotation, quit watchdog, doctor, onboarding, STT confirmation."""
from __future__ import annotations

import json
import os
import stat
import threading
import traceback

import pytest

from airdrive import app as appmod
from airdrive import doctor as doctor_mod
from airdrive import services as services_mod


# ---------------------------------------------------------------- settings / D2
def test_settings_defaults_and_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "SETTINGS_PATH", tmp_path / "airdrive.json")
    monkeypatch.setattr(appmod, "LOG_PATH", tmp_path / "airdrive.log")

    assert appmod.DEFAULTS["stt_model"] == "parakeet"
    assert appmod.DEFAULTS["reduced_motion"] is False
    assert appmod.DEFAULTS["onboarded_v1"] is False

    loaded = appmod.load_settings()
    assert loaded["stt_model"] == "parakeet"
    assert loaded["reduced_motion"] is False
    assert loaded["onboarded_v1"] is False

    (tmp_path / "airdrive.json").write_text(
        json.dumps({"stt_model": "bogus", "reduced_motion": "yes", "onboarded_v1": 1}),
        encoding="utf-8",
    )
    loaded = appmod.load_settings()
    assert loaded["stt_model"] == "parakeet"
    assert loaded["reduced_motion"] is False
    assert loaded["onboarded_v1"] is False


def test_settings_roundtrip_preserves_new_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "SETTINGS_PATH", tmp_path / "airdrive.json")
    monkeypatch.setattr(appmod, "LOG_PATH", tmp_path / "airdrive.log")

    data = dict(appmod.DEFAULTS)
    data["reduced_motion"] = True
    data["onboarded_v1"] = True
    appmod.save_settings(data)

    saved = json.loads((tmp_path / "airdrive.json").read_text(encoding="utf-8"))
    assert set(saved) == set(appmod.DEFAULTS)
    assert saved["reduced_motion"] is True
    assert saved["onboarded_v1"] is True
    assert saved["stt_model"] == "parakeet"

    loaded = appmod.load_settings()
    assert loaded["reduced_motion"] is True
    assert loaded["onboarded_v1"] is True


def test_stt_selection_persists_only_after_confirmation(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "SETTINGS_PATH", tmp_path / "airdrive.json")
    monkeypatch.setattr(appmod, "LOG_PATH", tmp_path / "airdrive.log")

    class _Engine:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def set_stt_model(self, model: str) -> None:
            self.calls.append(model)

    settings = dict(appmod.DEFAULTS)
    engine = _Engine()
    appmod._apply_stt_selection(settings, "cohere", engine)
    assert engine.calls == ["cohere"]
    assert settings["stt_model"] == "parakeet"
    assert not (tmp_path / "airdrive.json").exists()

    # Re-selecting the confirmed/pending model is still forwarded so the
    # engine can cancel an in-flight switch back to it.
    appmod._apply_stt_selection(settings, "parakeet", engine)
    assert engine.calls == ["cohere", "parakeet"]

    assert appmod._apply_confirmed_stt_model(settings, "cohere") is True
    assert settings["stt_model"] == "cohere"
    assert appmod._apply_confirmed_stt_model(settings, "bogus") is False
    assert settings["stt_model"] == "cohere"


def test_onboarding_shown_once_and_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "SETTINGS_PATH", tmp_path / "airdrive.json")
    monkeypatch.setattr(appmod, "LOG_PATH", tmp_path / "airdrive.log")

    class _Ui:
        def __init__(self) -> None:
            self.shown = 0

        def show_onboarding(self) -> None:
            self.shown += 1

    settings = dict(appmod.DEFAULTS)
    ui = _Ui()
    assert appmod._maybe_show_onboarding(settings, ui) is True
    assert ui.shown == 1
    assert settings["onboarded_v1"] is True
    saved = json.loads((tmp_path / "airdrive.json").read_text(encoding="utf-8"))
    assert saved["onboarded_v1"] is True

    assert appmod._maybe_show_onboarding(settings, ui) is False
    assert ui.shown == 1

    other = dict(appmod.DEFAULTS)
    assert appmod._maybe_show_onboarding(other, object()) is True
    assert other["onboarded_v1"] is True


def test_bridge_exposes_stt_model_changed_signal():
    from PySide6.QtCore import QCoreApplication

    from airdrive.bridge import Bridge

    _ = QCoreApplication.instance() or QCoreApplication([])
    bridge = Bridge()
    got: list[str] = []
    bridge.stt_model_changed.connect(got.append)
    bridge.stt_model_changed.emit("parakeet")
    assert got == ["parakeet"]


# ---------------------------------------------------------------- R7 logging
def test_log_error_redacts_secrets_but_keeps_traceback(tmp_path, monkeypatch):
    log_path = tmp_path / "logs" / "airdrive.log"
    monkeypatch.setattr(appmod, "LOG_PATH", log_path)
    secret = "sk-test-super-secret-0123456789abcdef"
    monkeypatch.setenv("OPENCODE_GO_API_KEY", secret)

    try:
        raise RuntimeError(f"request failed Authorization: Bearer {secret} key={secret}")
    except RuntimeError:
        tb = traceback.format_exc()
    appmod.log_error(tb)
    appmod.log_error("Authorization: Bearer header-only-secret-1234567890")

    text = log_path.read_text(encoding="utf-8")
    assert secret not in text
    assert "header-only-secret-1234567890" not in text
    assert "Traceback (most recent call last)" in text
    assert "RuntimeError" in text
    assert "[redacted]" in text


def test_log_error_rotates_and_keeps_three_backups(tmp_path, monkeypatch):
    log_path = tmp_path / "airdrive.log"
    monkeypatch.setattr(appmod, "LOG_PATH", log_path)
    monkeypatch.setattr(appmod, "LOG_MAX_BYTES", 128)
    monkeypatch.setattr(appmod, "LOG_BACKUPS", 3)

    for i in range(12):
        appmod.log_error(f"line-{i} " + "x" * 64)

    backups = sorted(log_path.parent.glob("airdrive.log.*"))
    assert [p.name for p in backups] == ["airdrive.log.1", "airdrive.log.2", "airdrive.log.3"]
    assert "line-11" in log_path.read_text(encoding="utf-8")
    assert "line-11" not in (log_path.parent / "airdrive.log.1").read_text(encoding="utf-8")


@pytest.mark.skipif(os.name == "nt", reason="POSIX file mode check")
def test_log_error_creates_private_log_file(tmp_path, monkeypatch):
    log_path = tmp_path / "private" / "airdrive.log"
    monkeypatch.setattr(appmod, "LOG_PATH", log_path)
    appmod.log_error("hello")
    assert log_path.is_file()
    assert stat.S_IMODE(log_path.stat().st_mode) == 0o600


# ---------------------------------------------------------------- R9 quit watchdog
def test_force_exit_stops_services_before_os_exit(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "LOG_PATH", tmp_path / "airdrive.log")
    monkeypatch.setattr(appmod, "_QUIT_WATCHDOG_FORCED", False)
    calls: list[object] = []
    monkeypatch.setattr(services_mod, "spawn_stop_all_servers", lambda: calls.append("stop"))
    monkeypatch.setattr(appmod.os, "_exit", lambda code: calls.append(("exit", code)))

    appmod._force_exit_from_watchdog()
    assert calls == ["stop", ("exit", 0)]

    appmod._force_exit_from_watchdog()
    assert calls == ["stop", ("exit", 0)]


def test_watchdog_thread_fires_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "LOG_PATH", tmp_path / "airdrive.log")
    monkeypatch.setattr(appmod, "_QUIT_WATCHDOG_FORCED", False)
    done = threading.Event()
    calls: list[object] = []
    monkeypatch.setattr(services_mod, "spawn_stop_all_servers", lambda: calls.append("stop"))

    def _fake_exit(code: int) -> None:
        calls.append(("exit", code))
        done.set()

    monkeypatch.setattr(appmod.os, "_exit", _fake_exit)
    appmod._arm_quit_watchdog(0.01)
    assert done.wait(2.0), "quit watchdog did not fire"
    assert calls == ["stop", ("exit", 0)]


# ---------------------------------------------------------------- D1 CLI / doctor
def test_parse_args_doctor_and_version(capsys):
    args = appmod.parse_args(["--doctor"])
    assert args.doctor is True
    with pytest.raises(SystemExit) as exc:
        appmod.parse_args(["--version"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "AirDrive" in out
    assert appmod.__version__ in out


def test_main_doctor_prints_report_without_starting_qt(monkeypatch, capsys):
    monkeypatch.setattr(doctor_mod, "format_report", lambda: "DOCTOR-REPORT")
    assert appmod.main(["--doctor"]) == 0
    assert capsys.readouterr().out.strip() == "DOCTOR-REPORT"


def test_collect_diagnostics_schema_models_and_secret_safety(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "SETTINGS_PATH", tmp_path / "airdrive.json")
    monkeypatch.setattr(appmod, "LOG_PATH", tmp_path / "airdrive.log")
    secret = "sk-live-verysecret-1234567890"
    monkeypatch.setenv("OPENCODE_GO_API_KEY", secret)
    monkeypatch.setenv("OPENAI_API_KEY", secret + "-two")
    (tmp_path / "airdrive.json").write_text(
        json.dumps({
            "custom_instructions": f"use key {secret}",
            "stt_model": "parakeet",
            "reduced_motion": True,
        }),
        encoding="utf-8",
    )

    models_dir = tmp_path / "models"
    para = models_dir / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
    para.mkdir(parents=True)
    (para / "encoder.int8.onnx").write_bytes(b"x")
    monkeypatch.setenv("AIRDRIVE_MODELS_DIR", str(models_dir))

    diag = doctor_mod.collect_diagnostics()
    for key in (
        "version",
        "platform",
        "display",
        "python",
        "node_pi",
        "services",
        "models",
        "settings",
        "api_keys",
        "paths",
        "platform_tools",
        "hints",
    ):
        assert key in diag

    models = diag["models"]["models"]
    assert models["parakeet"]["present"] is True
    assert models["cohere"]["present"] is False
    assert models["gigaam"]["present"] is False
    assert models["mimo"]["cloud"] is True

    assert diag["api_keys"]["OPENCODE_GO_API_KEY"] is True
    assert diag["api_keys"]["OPENAI_API_KEY"] is True
    assert all(isinstance(v, bool) for v in diag["api_keys"].values())
    assert diag["settings"]["reduced_motion"] is True

    blob = json.dumps(diag)
    assert secret not in blob
    report = doctor_mod.format_report(diag)
    assert secret not in report
    assert "OPENCODE_GO_API_KEY: set" in report
    assert "parakeet" in report


def test_doctor_health_filtering_and_model_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(appmod, "SETTINGS_PATH", tmp_path / "airdrive.json")
    monkeypatch.setattr(appmod, "LOG_PATH", tmp_path / "airdrive.log")
    monkeypatch.setattr(appmod, "load_settings", lambda: dict(appmod.DEFAULTS))
    monkeypatch.setattr(
        services_mod,
        "health_info",
        lambda timeout=0.9: {
            "ok": True,
            "model": "parakeet-tdt-0.6b-v2-int8",
            "device": "cpu",
            "compute": "int8",
            "token": "must-not-appear",
        },
    )
    monkeypatch.setattr(
        services_mod,
        "proxy_health_info",
        lambda timeout=0.9: {"ok": True, "model": "proxy", "secret": "x"},
    )
    monkeypatch.setattr(
        services_mod,
        "port_open",
        lambda port, timeout=0.35: int(port) == services_mod.STT_PORT,
    )

    diag = doctor_mod.collect_diagnostics()
    svc = diag["services"]
    assert svc["health"]["ok"] is True
    assert "token" not in svc["health"]
    assert svc["proxy_health"]["ok"] is True
    assert "secret" not in svc["proxy_health"]
    assert svc["stt_port_open"] is True
    assert svc["proxy_port_open"] is False
    assert svc["model_isolation"]["matches"] is True
    assert "must-not-appear" not in json.dumps(diag)
    assert "must-not-appear" not in doctor_mod.format_report(diag)


def test_platform_hints_linux(monkeypatch):
    monkeypatch.delenv("AIRDRIVE_TESSERACT", raising=False)
    monkeypatch.setattr(doctor_mod.shutil, "which", lambda name: None)
    monkeypatch.setattr(doctor_mod, "_module_present", lambda name: False)
    display = {
        "display_set": False,
        "display": None,
        "wayland_display_set": True,
        "xdg_session_type": "wayland",
        "wayland": True,
    }
    node_pi = {
        "node_path": None,
        "node_version": None,
        "node_requirement": ">=22.19.0",
        "node_satisfies": None,
        "packages": {},
    }
    services_info = {"token_file_present": False, "token_env_present": False}
    tools, hints = doctor_mod._platform_tools_and_hints("linux", display, node_pi, services_info)
    assert tools["tesseract"] is False
    assert tools["pyatspi"] is False
    joined = "\n".join(hints)
    assert "Wayland" in joined
    assert "Tesseract" in joined
    assert "pyatspi" in joined
    assert "Node.js" in joined
    assert "service token" in joined


def test_platform_hints_windows(monkeypatch):
    monkeypatch.setattr(doctor_mod, "_module_present", lambda name: False)
    monkeypatch.setattr(doctor_mod, "_dist_version", lambda dist: None)
    display = {
        "display_set": True,
        "display": None,
        "wayland_display_set": False,
        "xdg_session_type": None,
        "wayland": False,
    }
    node_pi = {
        "node_path": "node",
        "node_version": "v24.16.0",
        "node_requirement": ">=22.19.0",
        "node_satisfies": True,
        "packages": {},
    }
    services_info = {"token_file_present": True, "token_env_present": False}
    tools, hints = doctor_mod._platform_tools_and_hints("windows", display, node_pi, services_info)
    assert tools == {"dxcam": False, "winrt": False, "winrt_ocr": False}
    joined = "\n".join(hints)
    assert "dxcam" in joined
    assert "WinRT OCR" in joined
    assert "Node.js" not in joined
