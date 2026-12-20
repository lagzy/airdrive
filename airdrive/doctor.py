"""Read-only diagnostics for AirDrive (`airdrive --doctor` and the UI notice).

Every probe here is bounded: filesystem metadata reads, module metadata checks,
short loopback port/HTTP probes and a timeout-bounded `node --version`. No
weights are imported, no files/directories are written, and secret values
(API keys, the service token) are never collected or printed -- only presence
booleans.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import __version__

# Keep in sync with services/server.py + services/download_models.py on purpose:
# the doctor must not import weight libraries or execute the services code to
# decide what is installed.
_MODEL_SPECS = {
    "cohere": ("cohere-transcribe-2.0-int8", "encoder.onnx.data", False),
    "parakeet": ("sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8", "encoder.int8.onnx", False),
    "gigaam": ("gigaam-v4-rnnt-int8", "rnnt/manifest.json", False),
    "mimo": (None, None, True),
}
_ENGINE_MODEL_STRINGS = {
    "cohere": "cohere-transcribe-2.0-int8",
    "parakeet": "parakeet-tdt-0.6b-v2-int8",
    "gigaam": "gigaam-v4-rnnt-int8",
    "mimo": "mimo-v2.6-pro",
}
_APP_PACKAGES = {
    "PySide6": "PySide6",
    "mss": "mss",
    "PIL": "Pillow",
    "httpx": "httpx",
    "numpy": "numpy",
    "sounddevice": "sounddevice",
    "sherpa_onnx": "sherpa-onnx",
    "uiautomation": "uiautomation",
    "dxcam": "dxcam",
    "winrt": "winrt-runtime",
    "Xlib": "python-xlib",
}
_NODE_VERSION_TIMEOUT_S = 3.0
_HEALTH_TIMEOUT_S = 0.9
_PORT_TIMEOUT_S = 0.25


def _module_present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _dist_version(dist: str) -> str | None:
    try:
        return importlib.metadata.version(dist)
    except Exception:
        return None


def _module_info(module: str, dist: str | None = None) -> dict[str, Any]:
    present = _module_present(module)
    version = _dist_version(dist or module)
    return {"present": bool(present or version), "version": version}


def _run_version(cmd: list[str], timeout: float) -> str | None:
    try:
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": timeout,
            "check": False,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(cmd, **kwargs)
        out = (proc.stdout or proc.stderr or "").strip().splitlines()
        return out[0].strip() if out else None
    except Exception:
        return None


def _version_tuple(text: str | None) -> tuple[int, int, int] | None:
    match = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", text or "")
    if not match:
        return None
    return tuple(int(match.group(i) or 0) for i in (1, 2, 3))  # type: ignore[return-value]


def _satisfies_min(have: str | None, requirement: str | None) -> bool | None:
    if not have or not requirement:
        return None
    match = re.search(r">=\s*(\d+(?:\.\d+){0,2})", requirement)
    if not match:
        return None
    got = _version_tuple(have)
    need = _version_tuple(match.group(1))
    if got is None or need is None:
        return None
    return got >= need


def _platform_section(local_platform_name: str) -> dict[str, Any]:
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "sys_platform": sys.platform,
        "platform": local_platform_name,
    }


def _display_section() -> dict[str, Any]:
    xdg_session = str(os.environ.get("XDG_SESSION_TYPE") or "").strip().lower()
    wayland = xdg_session == "wayland" or bool(os.environ.get("WAYLAND_DISPLAY"))
    display = str(os.environ.get("DISPLAY") or "")
    return {
        "display_set": bool(display),
        "display": display or None,
        "wayland_display_set": bool(os.environ.get("WAYLAND_DISPLAY")),
        "xdg_session_type": xdg_session or None,
        "wayland": wayland if sys.platform.startswith("linux") else False,
    }


def _python_section() -> dict[str, Any]:
    packages: dict[str, Any] = {}
    for name, dist in _APP_PACKAGES.items():
        if name in ("uiautomation", "dxcam", "winrt") and sys.platform != "win32":
            continue
        if name == "Xlib" and not sys.platform.startswith("linux"):
            continue
        packages[name] = _module_info(name, dist)
    return {
        "executable": sys.executable,
        "version": platform.python_version(),
        "in_venv": sys.prefix != sys.base_prefix,
        "prefix": sys.prefix,
        "packages": packages,
    }


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _node_pi_section() -> dict[str, Any]:
    node_path: str | None = None
    runtime_dir = Path(__file__).resolve().parent / "pi_runtime"
    bridge_script = runtime_dir / "bridge.mjs"
    pi_paths: dict[str, Any] = {}
    try:
        from . import pi_harness

        node_path = pi_harness.pi_node_path()
        runtime_dir = Path(getattr(pi_harness, "PI_RUNTIME_DIR", runtime_dir))
        bridge_script = Path(getattr(pi_harness, "BRIDGE_SCRIPT", runtime_dir / "bridge.mjs"))
        for label, fn in (
            ("state_dir", getattr(pi_harness, "pi_state_dir", None)),
            ("workspace_dir", getattr(pi_harness, "pi_workspace_dir", None)),
            ("session_dir", getattr(pi_harness, "pi_session_dir", None)),
            ("models_json", getattr(pi_harness, "pi_models_path", None)),
        ):
            if callable(fn):
                try:
                    pi_paths[label] = str(fn())
                except Exception:
                    pass
    except Exception:
        node_path = shutil.which("node")

    node_version = _run_version([node_path, "--version"], _NODE_VERSION_TIMEOUT_S) if node_path else None
    package_json = _read_json(runtime_dir / "package.json")
    deps = package_json.get("dependencies")
    if not isinstance(deps, dict):
        deps = {}
    packages: dict[str, Any] = {}
    min_node: str | None = None
    for pkg in ("@earendil-works/pi-coding-agent", "@earendil-works/pi-ai", "typebox"):
        expected = deps.get(pkg)
        installed_path = runtime_dir / "node_modules" / Path(*pkg.split("/")) / "package.json"
        installed_doc = _read_json(installed_path) if installed_path.is_file() else {}
        installed = installed_doc.get("version")
        engines = installed_doc.get("engines")
        if isinstance(engines, dict) and isinstance(engines.get("node"), str):
            min_node = engines["node"]
        packages[pkg] = {
            "expected": expected,
            "installed": installed,
            "present": bool(installed_path.is_file()),
            "match": bool(expected and installed and str(expected) == str(installed)),
        }
    return {
        "node_path": node_path,
        "node_version": node_version,
        "node_requirement": min_node,
        "node_satisfies": _satisfies_min(node_version, min_node),
        "runtime_dir": str(runtime_dir),
        "bridge_present": bridge_script.is_file(),
        "packages": packages,
        "available": bool(
            node_path
            and bridge_script.is_file()
            and all(p["present"] for p in packages.values())
        ),
        "paths": pi_paths,
    }


def _services_import():
    try:
        from . import services

        return services
    except Exception:
        return None


def _app_import():
    try:
        from . import app

        return app
    except Exception:
        return None


def _effective_settings() -> dict[str, Any]:
    app_mod = _app_import()
    if app_mod is None:
        return {}
    try:
        data = app_mod.load_settings()
    except Exception:
        return {}
    out = dict(data) if isinstance(data, dict) else {}
    # User instructions are free text, not a key; scrub any credential someone
    # may have pasted into them before including the value in diagnostics.
    if isinstance(out.get("custom_instructions"), str):
        raw_text = out["custom_instructions"][:4096]
        try:
            from .core.redact import redact

            redacted = redact(raw_text)
        except Exception:
            redacted = "[redacted]" if raw_text else ""
        out["custom_instructions"] = redacted[:1000] + ("…" if len(redacted) > 1000 else "")
    return out


def _paths_section(app_mod, services_mod, pi_paths: dict[str, Any]) -> dict[str, Any]:
    home = Path.home()
    settings_path = Path(
        getattr(app_mod, "SETTINGS_PATH", home / ".config" / "airdrive" / "airdrive.json")
    )
    log_path = Path(getattr(app_mod, "LOG_PATH", home / ".airdrive" / "airdrive.log"))
    config_paths: list[dict[str, Any]] = []
    try:
        from .core.config import CONFIG_PATHS

        for p in CONFIG_PATHS:
            path = Path(p)
            config_paths.append({"path": str(path), "exists": path.is_file()})
    except Exception:
        pass
    services_dir = Path(
        getattr(services_mod, "SERVICES_DIR", home / "airdrive-services")
        if services_mod is not None
        else home / "airdrive-services"
    )

    def _size(path: Path) -> int | None:
        try:
            return path.stat().st_size if path.is_file() else None
        except OSError:
            return None

    return {
        "settings": str(settings_path),
        "settings_exists": settings_path.is_file(),
        "log": str(log_path),
        "log_bytes": _size(log_path),
        "config": config_paths,
        "services_dir": str(services_dir),
        "services_log": str(services_dir / "services.log"),
        "services_log_bytes": _size(services_dir / "services.log"),
        "pi": pi_paths,
    }


def _port_open(services_mod, port: int) -> bool:
    if services_mod is not None:
        fn = getattr(services_mod, "port_open", None)
        if callable(fn):
            try:
                return bool(fn(port, timeout=_PORT_TIMEOUT_S))
            except TypeError:
                try:
                    return bool(fn(port))
                except Exception:
                    pass
            except Exception:
                pass
    try:
        import socket

        with socket.create_connection(("127.0.0.1", port), timeout=_PORT_TIMEOUT_S):
            return True
    except OSError:
        return False


def _token_file_status(path: Path) -> tuple[bool, bool | None]:
    try:
        if not path.is_file() or path.stat().st_size <= 0:
            return False, None
    except OSError:
        return False, None
    if os.name == "nt":
        return True, None
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
        return True, (mode & 0o077) == 0
    except OSError:
        return True, None


def _services_section(services_mod, settings: dict[str, Any]) -> dict[str, Any]:
    home = Path.home()
    base_dir = Path(
        getattr(services_mod, "SERVICES_DIR", home / "airdrive-services")
        if services_mod is not None
        else home / "airdrive-services"
    )
    token_path = Path(
        getattr(services_mod, "TOKEN_PATH", home / ".airdrive" / "service_token")
        if services_mod is not None
        else home / ".airdrive" / "service_token"
    )
    token_file_present, token_mode_ok = _token_file_status(token_path)
    token_env_present = bool(str(os.environ.get("AIRDRIVE_SERVICE_TOKEN") or "").strip())

    stt_port = int(getattr(services_mod, "STT_PORT", 8178) if services_mod is not None else 8178)
    proxy_port = int(getattr(services_mod, "PROXY_PORT", 8179) if services_mod is not None else 8179)
    stt_open = _port_open(services_mod, stt_port)
    proxy_open = _port_open(services_mod, proxy_port)

    health_raw: Any = None
    if services_mod is not None:
        fn = getattr(services_mod, "health_info", None)
        if callable(fn):
            try:
                health_raw = fn(timeout=_HEALTH_TIMEOUT_S)
            except TypeError:
                try:
                    health_raw = fn()
                except Exception:
                    health_raw = None
            except Exception:
                health_raw = None
    health: dict[str, Any] | None = None
    if isinstance(health_raw, dict):
        health = {}
        for key in ("ok", "model", "device", "compute"):
            value = health_raw.get(key)
            if isinstance(value, (str, bool, int, float)):
                health[key] = value

    proxy_health_raw: Any = None
    if services_mod is not None:
        fn = getattr(services_mod, "proxy_health_info", None)
        if callable(fn):
            try:
                proxy_health_raw = fn(timeout=_HEALTH_TIMEOUT_S)
            except TypeError:
                try:
                    proxy_health_raw = fn()
                except Exception:
                    proxy_health_raw = None
            except Exception:
                proxy_health_raw = None
    proxy_health: dict[str, Any] | None = None
    if isinstance(proxy_health_raw, dict):
        proxy_health = {}
        for key in ("ok", "model", "device", "compute"):
            value = proxy_health_raw.get(key)
            if isinstance(value, (str, bool, int, float)):
                proxy_health[key] = value

    selected = str(settings.get("stt_model") or "")
    expected_model = _ENGINE_MODEL_STRINGS.get(selected)
    running_model = health.get("model") if isinstance(health, dict) else None
    model_matches = (
        bool(str(running_model) == expected_model)
        if isinstance(running_model, str) and expected_model
        else None
    )
    if sys.platform == "win32":
        py = base_dir / ".venv" / "Scripts" / "python.exe"
    else:
        py = base_dir / ".venv" / "bin" / "python"
    server = base_dir / "server.py"
    return {
        "dir": str(base_dir),
        "server_present": server.is_file(),
        "venv_python_present": py.is_file(),
        "token_path": str(token_path),
        "token_file_present": token_file_present,
        "token_file_mode_ok": token_mode_ok,
        "token_env_present": token_env_present,
        "token_available": token_file_present or token_env_present,
        "stt_port": stt_port,
        "stt_port_open": stt_open,
        "proxy_port": proxy_port,
        "proxy_port_open": proxy_open,
        "health": health,
        "proxy_health": proxy_health,
        "model_isolation": {
            "selected_stt_model": selected or None,
            "expected_model": expected_model,
            "running_model": running_model if isinstance(running_model, str) else None,
            "matches": model_matches,
        },
    }


def _models_section(services_mod) -> dict[str, Any]:
    env_dir = str(os.environ.get("AIRDRIVE_MODELS_DIR") or "").strip()
    if env_dir:
        root = Path(env_dir).expanduser()
    else:
        base = getattr(services_mod, "SERVICES_DIR", None) if services_mod is not None else None
        if base is None:
            base = Path.home() / "airdrive-services"
        root = Path(base) / "models"
    models: dict[str, Any] = {}
    for name, (target, marker, cloud) in _MODEL_SPECS.items():
        if cloud or target is None or marker is None:
            models[name] = {"present": True, "cloud": True, "path": None, "marker": None}
            continue
        path = root / target
        present = False
        try:
            present = (path / marker).is_file()
        except OSError:
            present = False
        models[name] = {
            "present": present,
            "cloud": False,
            "path": str(path),
            "marker": marker,
        }
    return {"dir": str(root), "models": models}


def _api_keys_section(services_mod) -> dict[str, Any]:
    names: set[str] = set()
    try:
        from .core.config import DEFAULT_KEY_ENVS

        for envs in DEFAULT_KEY_ENVS.values():
            names.update(envs)
    except Exception:
        pass
    if services_mod is not None:
        try:
            names.update(str(n) for n in getattr(services_mod, "KEY_NAMES", ()))
        except Exception:
            pass
    return {name: bool(str(os.environ.get(name) or "").strip()) for name in sorted(names)}


def _platform_tools_and_hints(
    platform_name: str, display: dict[str, Any], node_pi: dict[str, Any],
    services_info: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    hints: list[str] = []
    tools: dict[str, Any] = {}
    if platform_name == "linux":
        tesseract = os.environ.get("AIRDRIVE_TESSERACT") or shutil.which("tesseract")
        tesseract_ok = bool(tesseract)
        pyatspi_ok = _module_present("pyatspi")
        tools["tesseract"] = tesseract_ok
        tools["pyatspi"] = pyatspi_ok
        if display.get("wayland"):
            hints.append(
                "Wayland session detected: global hotkeys and some capture paths need an X11/Xorg session."
            )
        if not display.get("display_set") and not display.get("wayland_display_set"):
            hints.append("No graphical display detected (DISPLAY and WAYLAND_DISPLAY are unset).")
        if not tesseract_ok:
            hints.append(
                "Tesseract OCR not found; install tesseract-ocr and the English language pack for Linux OCR."
            )
        if not pyatspi_ok:
            hints.append("pyatspi not available; install python3-pyatspi for AT-SPI control discovery.")
    elif platform_name == "windows":
        dxcam_ok = _module_present("dxcam")
        winrt_ok = _module_present("winrt") or _dist_version("winrt-runtime") is not None
        winrt_ocr_ok = _dist_version("winrt-Windows.Media.Ocr") is not None
        tools["dxcam"] = dxcam_ok
        tools["winrt"] = winrt_ok
        tools["winrt_ocr"] = winrt_ocr_ok
        if not dxcam_ok:
            hints.append("dxcam not available; screen capture falls back to mss.")
        if not winrt_ok or not winrt_ocr_ok:
            hints.append(
                "WinRT OCR not available; install the winrt-Windows.Media.Ocr and related winrt packages."
            )
    if not node_pi.get("node_path"):
        hints.append("Node.js not found; the Pi harness needs Node.js on PATH or in its standard location.")
    elif node_pi.get("node_satisfies") is False:
        hints.append(
            f"Node.js {node_pi.get('node_version') or ''} is older than the Pi runtime requirement "
            f"{node_pi.get('node_requirement')}."
        )
    for pkg, info in (node_pi.get("packages") or {}).items():
        if not info.get("present"):
            hints.append(f"Pi runtime package {pkg} is not installed.")
        elif not info.get("match"):
            hints.append(
                f"Pi runtime package {pkg} is {info.get('installed')}, expected {info.get('expected')}."
            )
    if not services_info.get("token_file_present") and not services_info.get("token_env_present"):
        hints.append(
            "Local service token not found; start AirDrive once to create ~/.airdrive/service_token."
        )
    return tools, hints


def collect_diagnostics() -> dict[str, Any]:
    """Return a JSON-serializable snapshot of AirDrive's environment and health."""
    try:
        from .core.platforms import local_platform

        platform_name = local_platform()
    except Exception:
        platform_name = "windows" if sys.platform == "win32" else (
            "linux" if sys.platform.startswith("linux") else "macos"
        )

    services_mod = _services_import()
    if services_mod is not None:
        load_env = getattr(services_mod, "load_user_env", None)
        if callable(load_env):
            try:
                load_env()
            except Exception:
                pass
    app_mod = _app_import()
    settings = _effective_settings()
    display = _display_section()
    node_pi = _node_pi_section()
    services_info = _services_section(services_mod, settings)
    tools, hints = _platform_tools_and_hints(platform_name, display, node_pi, services_info)
    return {
        "version": __version__,
        "platform": _platform_section(platform_name),
        "display": display,
        "python": _python_section(),
        "node_pi": node_pi,
        "services": services_info,
        "models": _models_section(services_mod),
        "settings": settings,
        "api_keys": _api_keys_section(services_mod),
        "paths": _paths_section(app_mod, services_mod, node_pi.get("paths") or {}),
        "platform_tools": tools,
        "hints": hints,
    }


def _yes_no(value: Any) -> str:
    if value is None:
        return "unknown"
    return "yes" if value else "no"


def format_report(diag: dict[str, Any] | None = None) -> str:
    """Human-readable report for `airdrive --doctor`; never includes secrets."""
    if diag is None:
        diag = collect_diagnostics()
    lines: list[str] = [f"AirDrive {diag.get('version', __version__)} doctor", ""]

    plat = diag.get("platform") or {}
    lines.append(
        f"Platform: {plat.get('platform')} ({plat.get('system')} {plat.get('release')}, {plat.get('machine')})"
    )
    disp = diag.get("display") or {}
    lines.append(
        "Display: "
        f"DISPLAY={_yes_no(disp.get('display_set'))} "
        f"WAYLAND_DISPLAY={_yes_no(disp.get('wayland_display_set'))} "
        f"session={disp.get('xdg_session_type') or '-'} "
        f"wayland={_yes_no(disp.get('wayland'))}"
    )
    py = diag.get("python") or {}
    lines.append(
        f"Python: {py.get('version')} at {py.get('executable')} "
        f"(venv={_yes_no(py.get('in_venv'))})"
    )
    pkgs = py.get("packages") or {}
    missing_pkgs = [name for name, info in pkgs.items() if not info.get("present")]
    lines.append(
        "Python packages: "
        + (", ".join(
            f"{name} {info.get('version') or ''}".strip() if info.get("present") else f"{name}=MISSING"
            for name, info in pkgs.items()
        ))
    )
    if missing_pkgs:
        lines.append(f"  missing: {', '.join(missing_pkgs)}")

    lines.append("")
    np = diag.get("node_pi") or {}
    lines.append(f"Node: {np.get('node_path') or 'MISSING'} ({np.get('node_version') or 'version unknown'})")
    if np.get("node_requirement"):
        lines.append(
            f"  required {np.get('node_requirement')}: satisfies={_yes_no(np.get('node_satisfies'))}"
        )
    lines.append(
        f"Pi runtime: {np.get('runtime_dir')} bridge={_yes_no(np.get('bridge_present'))} "
        f"available={_yes_no(np.get('available'))}"
    )
    for pkg, info in (np.get("packages") or {}).items():
        lines.append(
            f"  {pkg}: installed={info.get('installed') or 'MISSING'} "
            f"expected={info.get('expected') or '-'} match={_yes_no(info.get('match'))}"
        )

    lines.append("")
    svc = diag.get("services") or {}
    lines.append(
        f"Services: dir={svc.get('dir')} server={_yes_no(svc.get('server_present'))} "
        f"venv_python={_yes_no(svc.get('venv_python_present'))}"
    )
    lines.append(
        f"  ports: stt/{svc.get('stt_port')}={_yes_no(svc.get('stt_port_open'))} "
        f"proxy/{svc.get('proxy_port')}={_yes_no(svc.get('proxy_port_open'))}"
    )
    health = svc.get("health")
    if isinstance(health, dict):
        lines.append(
            "  health: "
            + " ".join(f"{k}={health.get(k)}" for k in ("ok", "model", "device", "compute") if k in health)
        )
    else:
        lines.append("  health: not answering")
    proxy_health = svc.get("proxy_health")
    if isinstance(proxy_health, dict):
        lines.append(
            "  proxy health: "
            + " ".join(f"{k}={proxy_health.get(k)}" for k in ("ok", "model", "device", "compute") if k in proxy_health)
        )
    else:
        lines.append("  proxy health: not answering")
    lines.append(
        f"  token: file={_yes_no(svc.get('token_file_present'))} "
        f"env={_yes_no(svc.get('token_env_present'))} "
        f"mode_ok={_yes_no(svc.get('token_file_mode_ok'))} path={svc.get('token_path')}"
    )
    iso = svc.get("model_isolation") or {}
    lines.append(
        f"  model isolation: selected={iso.get('selected_stt_model') or '-'} "
        f"expected={iso.get('expected_model') or '-'} running={iso.get('running_model') or '-'} "
        f"matches={_yes_no(iso.get('matches'))}"
    )

    lines.append("")
    models = diag.get("models") or {}
    lines.append(f"Local models: {models.get('dir')}")
    for name, info in (models.get("models") or {}).items():
        if info.get("cloud"):
            lines.append(f"  {name}: cloud (no local weights)")
        else:
            lines.append(
                f"  {name}: {'present' if info.get('present') else 'MISSING'} "
                f"({info.get('path')}, marker {info.get('marker')})"
            )

    lines.append("")
    settings = diag.get("settings") or {}
    if settings:
        lines.append("Effective settings:")
        for key in sorted(settings):
            lines.append(f"  {key}: {settings[key]}")
    else:
        lines.append("Effective settings: unavailable")

    keys = diag.get("api_keys") or {}
    lines.append("API keys present (values never shown):")
    if keys:
        for name, present in keys.items():
            lines.append(f"  {name}: {'set' if present else 'not set'}")
    else:
        lines.append("  (none checked)")

    lines.append("")
    paths = diag.get("paths") or {}
    lines.append(f"Settings path: {paths.get('settings')} (exists={_yes_no(paths.get('settings_exists'))})")
    lines.append(f"Log path: {paths.get('log')} ({paths.get('log_bytes')} bytes)" if paths.get("log_bytes") is not None else f"Log path: {paths.get('log')} (missing)")
    for cfg in paths.get("config") or []:
        lines.append(f"Config: {cfg.get('path')} (exists={_yes_no(cfg.get('exists'))})")
    lines.append(f"Services dir: {paths.get('services_dir')}")
    if paths.get("services_log"):
        lines.append(
            f"Services log: {paths.get('services_log')} ({paths.get('services_log_bytes')} bytes)"
            if paths.get("services_log_bytes") is not None
            else f"Services log: {paths.get('services_log')} (missing)"
        )
    for label, value in (paths.get("pi") or {}).items():
        lines.append(f"Pi {label}: {value}")

    tools = diag.get("platform_tools") or {}
    if tools:
        lines.append("")
        lines.append(
            "Platform tools: " + " ".join(f"{k}={_yes_no(v)}" for k, v in sorted(tools.items()))
        )
    hints = diag.get("hints") or []
    if hints:
        lines.append("")
        lines.append("Hints:")
        for hint in hints:
            lines.append(f"  - {hint}")

    report = "\n".join(lines)
    try:
        from .core.redact import redact

        report = redact(report)
    except Exception:
        return "AirDrive doctor: report redaction failed; diagnostics suppressed."
    return report
