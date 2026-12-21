"""Manage AirDrive's local services (loopback speech-to-text + OpenCode Go proxy).

The AirDrive services process (`~/airdrive-services/server.py`)
provides two loopback-only endpoints:
  127.0.0.1:8178  local speech-to-text (`whisper-local` endpoint)
  127.0.0.1:8179  OpenCode Go header-injecting proxy for the planner model

The STT engine/model is chosen at start with AIRDRIVE_STT_ENGINE/AIRDRIVE_STT_MODEL:
  parakeet -> NVIDIA Parakeet TDT 0.6B v2 int8 (default; fast, light)
  cohere   -> Cohere Transcribe 2.0 full int8 (2.15 GB, ~19 s load)
  gigaam   -> GigaAM-v4 RNN-T e2e int8, ru+en (onnxruntime, ~242 MB, ~2 s load)
  mimo     -> MiMo v2.6 Pro audio model via OpenCode Go cloud (no local
              weights; auto language, native script; ~2-3 s per request)
"""
from __future__ import annotations

import hashlib
import http.client
import importlib.util
import json
import os
import posixpath
import queue
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

SERVICES_DIR = Path.home() / "airdrive-services"
STT_PORT = 8178
PROXY_PORT = 8179
KEY_NAMES = ("OPENAI_COMPATIBLE_API_KEY", "TYPESAFE_API_KEY", "OPENCODE_GO_API_KEY")
TOKEN_PATH = Path.home() / ".airdrive" / "service_token"
DEFAULT_STT_ENGINE = "parakeet"
DEFAULT_STT_MODEL = "parakeet-tdt-0.6b-v2-int8"
LOG_ROTATE_BYTES = 2 * 1024 * 1024
# Optional override for tests/integrators; otherwise <SERVICES_DIR>/server.pid.
PID_PATH: Path | None = None

# Environment passed to the services child process: system/paths, locale,
# AIRDRIVE_* knobs and (only when explicitly set) OPENCODE_GO_API_KEY. Other
# provider keys in the parent process never reach the local services.
_ENV_ALLOWLIST = frozenset({
    # Windows system / paths
    "SYSTEMROOT", "WINDIR", "PATH", "PATHEXT", "COMSPEC", "TEMP", "TMP",
    "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA",
    "PROGRAMDATA", "ALLUSERSPROFILE", "PUBLIC", "PROGRAMFILES",
    "PROGRAMFILES(X86)", "COMMONPROGRAMFILES", "COMMONPROGRAMFILES(X86)",
    "SYSTEMDRIVE", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "OS",
    "USERNAME", "USERDOMAIN", "COMPUTERNAME",
    # POSIX system / paths / TLS
    "HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "TZ",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
    "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "XDG_RUNTIME_DIR",
    "XDG_CACHE_HOME", "XDG_CONFIG_HOME",
    # language / locale / Python text encoding
    "LANG", "LANGUAGE", "PYTHONUTF8", "PYTHONIOENCODING",
})
_TOKEN_LOCK = threading.Lock()


def _token_file(path: Path | None = None) -> Path:
    return TOKEN_PATH if path is None else path


def service_token(create: bool = True) -> str:
    """Shared loopback-services bearer token.

    Prefers AIRDRIVE_SERVICE_TOKEN; otherwise ~/.airdrive/service_token,
    generating it with mode 0600 when `create` is true. Returns "" when no
    token exists and creation is disabled.
    """
    env_token = os.environ.get("AIRDRIVE_SERVICE_TOKEN", "").strip()
    if env_token:
        return env_token
    path = _token_file()
    try:
        existing = path.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    except OSError:
        pass
    if not create:
        return ""
    with _TOKEN_LOCK:
        try:
            existing = path.read_text(encoding="utf-8").strip()
            if existing:
                return existing
        except OSError:
            pass
        token = secrets.token_urlsafe(32)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(path.parent, 0o700)
            except OSError:
                pass
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(token + "\n")
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
            return token
        except OSError as exc:
            raise RuntimeError(f"cannot write services token at {path}: {exc.strerror or type(exc).__name__}") from None


def _load_env_file(path: Path) -> None:
    """Read KEY=VALUE / export KEY='VALUE' lines for known key names only."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.strip()
        if name not in KEY_NAMES or os.environ.get(name):
            continue
        val = value.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if val:
            os.environ[name] = val


def load_user_env() -> None:
    """Fill API key env vars from registry (Windows) or ~/.config/airdrive/env."""
    if sys.platform != "win32":
        _load_env_file(Path.home() / ".config" / "airdrive" / "env")
        return
    try:
        import winreg
    except Exception:
        return
    for name in KEY_NAMES:
        if os.environ.get(name):
            continue
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                value, _ = winreg.QueryValueEx(k, name)
            if value:
                os.environ[name] = str(value)
        except Exception:
            pass


def port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.35) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _auth_headers() -> dict[str, str]:
    try:
        token = service_token(create=False)
    except TypeError:
        try:
            token = service_token()
        except Exception:
            token = ""
    except Exception:
        token = ""
    return {"Authorization": f"Bearer {token}"} if token else {}


def _health_json(port: int, path: str = "/health", timeout: float = 1.2) -> dict | None:
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            conn.request("GET", path, headers=_auth_headers())
            resp = conn.getresponse()
            data = resp.read(4096)
        finally:
            conn.close()
        if resp.status != 200:
            return None
        parsed = json.loads(data.decode("utf-8", "replace"))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def health_info(timeout: float = 1.2) -> dict | None:
    """Authenticated GET /health on the local STT server; None when unavailable."""
    return _health_json(STT_PORT, "/health", timeout)


def proxy_health_info(timeout: float = 1.2) -> dict | None:
    """Authenticated GET /health on the local proxy; None when unavailable."""
    return _health_json(PROXY_PORT, "/health", timeout)


def current_stt_model() -> str | None:
    info = health_info()
    if info and isinstance(info.get("model"), str):
        return info["model"]
    return None


def services_ready() -> bool:
    """Both services answer their authenticated health checks (not just open ports)."""
    return health_info() is not None and proxy_health_info() is not None


def _tail(path: Path, n: int = 400) -> str:
    try:
        data = path.read_bytes()[-n:]
        return data.decode("utf-8", "replace").strip()
    except Exception:
        return ""


def _pid_path() -> Path:
    return Path(PID_PATH) if PID_PATH is not None else SERVICES_DIR / "server.pid"


def _normalize_language(language: str | None) -> str:
    raw = str(language or "").strip().lower().replace("_", "-")
    base = raw.split("-", 1)[0]
    if base in ("", "auto", "detect"):
        return ""
    if len(base) in (2, 3) and base.isalpha() and base.isascii():
        return base
    return ""


def server_build_id(path: Path | None = None) -> str:
    """SHA-256 of the installed services/server.py, or "" when it is missing."""
    target = Path(path) if path is not None else SERVICES_DIR / "server.py"
    try:
        return hashlib.sha256(target.read_bytes()).hexdigest()
    except OSError:
        return ""


def bundled_services_dir() -> Path | None:
    """Repository/bundle ``services/`` source directory beside the app, if present."""
    candidate = Path(__file__).resolve().parent.parent / "services"
    try:
        if (candidate / "server.py").is_file():
            return candidate
    except OSError:
        pass
    return None


def sync_services_source(log=None) -> bool:
    """Copy bundled services scripts into SERVICES_DIR when they changed.

    Source checkouts update ``services/server.py`` faster than the installed
    copy under ``~/airdrive-services``. Without this sync the running app
    keeps launching the old server and its build-id check only compares the
    stale installed file with itself. Atomic writes avoid half-copied files.
    """
    source = bundled_services_dir()
    if source is None:
        return False
    try:
        if SERVICES_DIR.resolve() == source.resolve() or not SERVICES_DIR.is_dir():
            return False
    except OSError:
        return False
    changed = False
    for name in ("server.py", "download_models.py", "requirements.txt"):
        src = source / name
        if not src.is_file():
            continue
        try:
            data = src.read_bytes()
        except OSError:
            continue
        target = SERVICES_DIR / name
        try:
            if target.is_file() and target.read_bytes() == data:
                continue
        except OSError:
            pass
        tmp = target.with_name(f"{target.name}.tmp-{os.getpid()}")
        try:
            tmp.write_bytes(data)
            os.replace(tmp, target)
        except OSError as exc:
            try:
                tmp.unlink()
            except OSError:
                pass
            if log:
                try:
                    log(f"could not update local services {name}: {type(exc).__name__}")
                except Exception:
                    pass
            continue
        changed = True
        if log:
            try:
                log(f"updated local services {name}")
            except Exception:
                pass
    return changed


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        # os.kill(pid, 0) on Windows can deliver a console control event;
        # query the process handle directly instead.
        import ctypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return ctypes.get_last_error() == 5  # access denied: it exists
        try:
            code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return code.value == 259  # STILL_ACTIVE
            return True
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _terminate_pid(pid: int, timeout: float = 5.0) -> bool:
    if pid <= 0 or pid == os.getpid():
        return False
    if not _pid_alive(pid):
        return True
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=5, creationflags=0x08000000,
            )
        except Exception:
            pass
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return True
        except OSError:
            pass
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.1)
    if sys.platform != "win32":
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


def _windows_process_text(pid: int) -> str | None:
    script = (
        f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}' "
        "-ErrorAction SilentlyContinue; if ($p) { "
        "Write-Output ([string]$p.ExecutablePath); Write-Output ([string]$p.CommandLine) }"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            timeout=8, creationflags=0x08000000,
        )
    except Exception:
        return None
    if getattr(proc, "returncode", 1) != 0:
        return None
    return str(getattr(proc, "stdout", "") or "")


def _proc_cmdline_text(pid: int) -> str | None:
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
    except OSError:
        return None
    text = raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()
    return text or None


def _ps_process_text(pid: int) -> str | None:
    try:
        proc = subprocess.run(
            ["ps", "-p", str(int(pid)), "-o", "args="],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=5,
        )
    except Exception:
        return None
    if getattr(proc, "returncode", 1) != 0:
        return None
    text = str(getattr(proc, "stdout", "") or "").strip()
    return text or None


def _posix_process_text(pid: int) -> str | None:
    text = _proc_cmdline_text(pid)
    if text is not None:
        return text
    return _ps_process_text(pid)


def _cmdline_matches_server(text: str | None, server_path: Path | None = None) -> bool:
    """Argv check: exact expected server.py path or .../airdrive-services/server.py."""
    if not text:
        return False
    expected = Path(server_path) if server_path is not None else SERVICES_DIR / "server.py"
    candidates: set[str] = set()
    for raw in (str(expected), str(expected.resolve(strict=False))):
        candidates.add(posixpath.normpath(raw.replace("\\", "/")))
    try:
        tokens = shlex.split(text, posix=True)
    except ValueError:
        tokens = text.split()
    for token in tokens:
        clean = token.strip().strip("\"'")
        if not clean or clean.startswith("-"):
            continue
        norm = posixpath.normpath(clean.replace("\\", "/"))
        if norm in candidates:
            return True
        if (posixpath.basename(norm) == "server.py"
                and posixpath.basename(posixpath.dirname(norm)) == "airdrive-services"):
            return True
    flat = text.replace("\\", "/")
    bounds = " \t\r\n\"'"
    for needle in (*candidates, "airdrive-services/server.py"):
        if not needle:
            continue
        start = 0
        while True:
            idx = flat.find(needle, start)
            if idx < 0:
                break
            before_ok = idx == 0 or flat[idx - 1] in bounds
            end = idx + len(needle)
            after_ok = end == len(flat) or flat[end] in bounds
            if before_ok and after_ok:
                return True
            start = idx + 1
    return False


def _pid_is_airdrive_server(pid: int, server_path: Path | None = None) -> bool:
    """True only when the live PID's command line identifies our server."""
    if pid <= 0:
        return False
    expected = Path(server_path) if server_path is not None else SERVICES_DIR / "server.py"
    if sys.platform == "win32":
        text = _windows_process_text(pid)
        if text is None:
            return False
        norm = os.path.normcase(text).replace("\\", "/")
        expected_norm = os.path.normcase(
            os.path.normpath(str(expected))).replace("\\", "/")
        if expected_norm and expected_norm in norm:
            return True
        return "airdrive-services/server.py" in norm
    return _cmdline_matches_server(_posix_process_text(pid), expected)


def _wait_up(timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if services_ready():
            return True
        time.sleep(0.25)
    return False


def _wait_down(timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not port_open(STT_PORT, timeout=0.12) and not port_open(PROXY_PORT, timeout=0.12):
            return True
        time.sleep(0.2)
    return False


def spawn_stop_all_servers() -> None:
    """Ask the OS to stop local service processes without waiting (emergency exit).

    Used by the quit watchdog so force-exit is not delayed by PowerShell/pkill
    startup. The detached child finishes cleanup after the parent leaves.
    """
    if sys.platform != "win32":
        try:
            subprocess.Popen(
                ["pkill", "-f", "airdrive-services/server.py"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL, start_new_session=True,
            )
        except Exception:
            pass
        return
    script = (
        "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "
        "'*airdrive-services*server.py*' } | ForEach-Object { Stop-Process -Id "
        "$_.ProcessId -Force -ErrorAction SilentlyContinue }"
    )
    try:
        subprocess.Popen(
            ["powershell", "-NoProfile", "-Command", script],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL, creationflags=0x08000000,
        )
    except Exception:
        pass


def stop_all_servers() -> None:
    """Stop any airdrive-services/server.py processes (ours or stale ones).

    The PID file written by the server is tried first, but only after the
    live process command line proves it is our server; otherwise an unrelated
    process that reused the PID is left alone and the verified platform scan
    runs as the fallback for servers started before PID files existed.
    """
    path = _pid_path()
    pid: int | None = None
    try:
        pid = int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        pid = None
    if pid is not None:
        alive = pid > 0 and pid != os.getpid() and _pid_alive(pid)
        if alive and _pid_is_airdrive_server(pid):
            if _terminate_pid(pid):
                try:
                    path.unlink()
                except OSError:
                    pass
                return
        try:
            path.unlink()
        except OSError:
            pass
    if sys.platform != "win32":
        try:
            subprocess.run(["pkill", "-f", "airdrive-services/server.py"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8)
        except Exception:
            pass
        return
    script = (
        "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "
        "'*airdrive-services*server.py*' } | ForEach-Object { Stop-Process -Id "
        "$_.ProcessId -Force -ErrorAction SilentlyContinue }"
    )
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=15, creationflags=0x08000000,
        )
    except Exception:
        pass


def _rotate_log(path: Path, limit: int = LOG_ROTATE_BYTES) -> None:
    """Rotate services.log/.err to a single .1 backup once they pass `limit`."""
    try:
        if path.is_file() and path.stat().st_size >= limit:
            backup = path.with_name(path.name + ".1")
            try:
                backup.unlink()
            except FileNotFoundError:
                pass
            os.replace(path, backup)
    except OSError:
        pass


def _minimal_env() -> dict[str, str]:
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if (upper in _ENV_ALLOWLIST or key.startswith("AIRDRIVE_")
                or upper.startswith("LC_")):
            env[key] = value
    return env


def _service_env(engine: str, model: str, token: str,
                 language: str | None = None) -> dict[str, str]:
    env = _minimal_env()
    go_key = os.environ.get("OPENCODE_GO_API_KEY", "").strip()
    if go_key:
        env["OPENCODE_GO_API_KEY"] = go_key
    # MiMo auto-detects RU/EN (and other languages); an empty env value keeps
    # it out of the "en" default that local single-language engines need.
    stt_language = "" if _engine_name(engine) == "mimo" else (_normalize_language(language) or "en")
    env.update({
        "AIRDRIVE_STT_ENGINE": engine,
        "AIRDRIVE_STT_MODEL": model,
        "AIRDRIVE_STT_THREADS": "4",
        "AIRDRIVE_STT_LANGUAGE": stt_language,
        "AIRDRIVE_STT_PORT": str(STT_PORT),
        "AIRDRIVE_PROXY_PORT": str(PROXY_PORT),
        "AIRDRIVE_SERVICE_TOKEN": token,
        "HF_HOME": str(SERVICES_DIR / "hf-cache"),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
    })
    return env


def _engine_name(engine: str) -> str:
    name = str(engine or "").strip().lower()
    return "parakeet" if name == "sherpa" else name


def _models_dir() -> Path:
    return SERVICES_DIR / "models"


def _download_models_module():
    candidates = [
        SERVICES_DIR / "download_models.py",
        Path(__file__).resolve().parent.parent / "services" / "download_models.py",
    ]
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location(
                "airdrive_services_download_models", path)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod, path
    raise RuntimeError("services/download_models.py is missing")


def model_present(engine: str) -> bool:
    """True when `engine`'s local weights are installed (cloud engines always)."""
    name = _engine_name(engine)
    if name == "mimo":
        return True
    try:
        mod, _ = _download_models_module()
        models = getattr(mod, "MODELS", {})
        if name not in models:
            return False
        return bool(mod.is_present(name, _models_dir()))
    except Exception:
        return False


def _services_python() -> Path:
    if sys.platform == "win32":
        return SERVICES_DIR / ".venv" / "Scripts" / "python.exe"
    return SERVICES_DIR / ".venv" / "bin" / "python"


def ensure_model_ready(engine: str, log=None, cancel_check=None) -> None:
    """Download missing local weights for `engine`, streaming progress to `log`.

    Raises RuntimeError on missing venv/downloader, cancellation, or failure.
    """
    def say(msg: str) -> None:
        if log:
            try:
                log(msg)
            except Exception:
                pass

    name = _engine_name(engine)
    if name == "mimo" or model_present(name):
        return
    try:
        mod, script = _download_models_module()
    except RuntimeError as exc:
        raise RuntimeError(str(exc)) from None
    if name not in getattr(mod, "MODELS", {}):
        raise RuntimeError(f"unknown speech model {engine!r}")
    py = _services_python()
    if not py.is_file():
        raise RuntimeError(f"local services venv missing at {py}")
    models_dir = _models_dir()
    try:
        models_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeError(
            f"cannot create models directory {models_dir}: {type(exc).__name__}") from None
    if cancel_check is not None and cancel_check():
        raise RuntimeError(f"model download cancelled ({name})")
    env = _minimal_env()
    go_key = os.environ.get("OPENCODE_GO_API_KEY", "").strip()
    if go_key:
        env["OPENCODE_GO_API_KEY"] = go_key
    env.update({
        "HF_HOME": str(SERVICES_DIR / "hf-cache"),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
    })
    say(f"downloading local speech model {name}…")
    popen_kwargs: dict = {}
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = 0x08000000
    else:
        popen_kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(
            [str(py), "-u", str(script), "--model", name,
             "--models-dir", str(models_dir)],
            cwd=str(script.parent), env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", bufsize=1, **popen_kwargs,
        )
    except Exception as exc:
        raise RuntimeError(f"could not start model download: {type(exc).__name__}") from None

    lines: queue.Queue[str | None] = queue.Queue()

    def reader() -> None:
        try:
            stream = proc.stdout
            if stream is not None:
                for line in stream:
                    lines.put(line.rstrip())
        except Exception:
            pass
        finally:
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
            lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    cancelled = False
    try:
        while True:
            if cancel_check is not None and cancel_check():
                cancelled = True
                break
            try:
                line = lines.get(timeout=0.2)
            except queue.Empty:
                if proc.poll() is not None:
                    break
                continue
            if line is None:
                break
            text = line.strip()
            if text:
                say(f"{name}: {text}")
    finally:
        if cancelled:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        try:
            rc = proc.wait(timeout=1 if cancelled else 30)
        except Exception:
            try:
                proc.kill()
                rc = proc.wait(timeout=3)
            except Exception:
                rc = -1
    if cancelled:
        raise RuntimeError(f"model download cancelled ({name})")
    if rc != 0:
        raise RuntimeError(f"{name}: model download failed (exit {rc})")
    if not model_present(name):
        raise RuntimeError(f"{name}: model download finished but weights are missing")


def ensure_services(log=None, wait_s: float = 50.0,
                    engine: str = DEFAULT_STT_ENGINE,
                    model: str = DEFAULT_STT_MODEL,
                    language: str | None = None) -> subprocess.Popen | None:
    """Ensure local STT runs `engine`/`model` and the Go proxy answers.

    Returns the child process when this call started it, else None. A stale,
    unauthenticated, or differently-configured server is restarted; an
    unverified model (cur=None) is never accepted. Raises RuntimeError when
    the services do not come up in time.
    """
    def say(msg: str) -> None:
        if log:
            log(msg)

    try:
        token = service_token(create=True)
    except TypeError:
        token = service_token()
    # Refresh the installed server from the app bundle before comparing its
    # build id, so a stale server is detected and restarted with the new code.
    sync_services_source(log)
    is_mimo = _engine_name(engine) == "mimo"
    desired_language = "" if is_mimo else (_normalize_language(language) or "en")
    expected_build = server_build_id()

    def matches() -> bool:
        cur = current_stt_model()
        if cur is None or cur != model:
            return False
        info = health_info()
        if not isinstance(info, dict):
            return False
        if expected_build and str(info.get("build_id") or "") != expected_build:
            return False
        reported = str(info.get("engine") or "").strip().lower()
        if reported and reported != _engine_name(engine):
            return False
        if "language" in info:
            reported_lang = _normalize_language(info.get("language"))
            if is_mimo:
                if reported_lang:
                    return False
            elif (reported_lang or "en") != desired_language:
                return False
        return True

    if services_ready():
        if matches():
            return None
        cur = current_stt_model()
        say(f"restarting local services ({cur or 'unverified'} -> {engine}/{model})…")
        stop_all_servers()
        if not _wait_down(12.0):
            raise RuntimeError("could not stop the previous local services")
    elif port_open(STT_PORT) or port_open(PROXY_PORT):
        # Half-up: give an in-flight start a moment, then clean up and restart.
        if _wait_up(4.0) and matches():
            return None
        stop_all_servers()
        if not _wait_down(10.0):
            raise RuntimeError("local services are half-up (8178/8179) and did not stop")

    load_user_env()
    server = SERVICES_DIR / "server.py"
    if sys.platform == "win32":
        py = SERVICES_DIR / ".venv" / "Scripts" / "python.exe"
    else:
        py = SERVICES_DIR / ".venv" / "bin" / "python"
    if not server.is_file() or not py.is_file():
        raise RuntimeError(f"local services missing at {SERVICES_DIR}")

    env = _service_env(engine, model, token, language)
    out_path = SERVICES_DIR / "services.log"
    err_path = SERVICES_DIR / "services.log.err"
    _rotate_log(out_path)
    _rotate_log(err_path)
    out = open(out_path, "ab", buffering=0)
    err = open(err_path, "ab", buffering=0)
    say(f"starting local speech + proxy services ({engine}/{model}, {desired_language or 'auto'})…")
    popen_kwargs: dict = {}
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
    else:
        popen_kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(
            [str(py), str(server)], cwd=str(SERVICES_DIR), env=env,
            stdout=out, stderr=err, stdin=subprocess.DEVNULL, **popen_kwargs,
        )
    finally:
        out.close()
        err.close()
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        code = proc.poll()
        if code is not None:
            raise RuntimeError(f"local services exited ({code}): {_tail(err_path) or _tail(out_path)}")
        if services_ready() and matches():
            say(f"local services ready ({model})")
            return proc
        time.sleep(0.3)
    stop_services(proc)
    raise RuntimeError("local services did not come up (see airdrive-services/services.log)")


def stop_services(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=4)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
