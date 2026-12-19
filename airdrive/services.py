"""Manage AirDrive's local services (loopback speech-to-text + OpenCode Go proxy).

The AirDrive services process (`~/airdrive-services/server.py`)
provides two loopback-only endpoints:
  127.0.0.1:8178  local speech-to-text (`whisper-local` endpoint)
  127.0.0.1:8179  OpenCode Go header-injecting proxy for the planner model

The STT engine/model is chosen at start with AIRDRIVE_STT_ENGINE/AIRDRIVE_STT_MODEL:
  cohere   -> Cohere Transcribe 2.0 full int8 (2.15 GB, ~19 s load)
  parakeet -> NVIDIA Parakeet TDT 0.6B v2 int8 (fast, light)
  gigaam   -> GigaAM-v4 RNN-T e2e int8, ru+en (onnxruntime, ~242 MB, ~2 s load)
  mimo     -> MiMo v2.6 Flash audio model via OpenCode Go cloud (no local
              weights; auto language, native script; ~2-3 s per request)
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

SERVICES_DIR = Path.home() / "airdrive-services"
STT_PORT = 8178
PROXY_PORT = 8179
KEY_NAMES = ("OPENAI_COMPATIBLE_API_KEY", "TYPESAFE_API_KEY", "OPENCODE_GO_API_KEY")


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


def health_info(timeout: float = 1.2) -> dict | None:
    """GET /health on the local STT server; None when it is not answering."""
    try:
        conn = http.client.HTTPConnection("127.0.0.1", STT_PORT, timeout=timeout)
        try:
            conn.request("GET", "/health")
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


def current_stt_model() -> str | None:
    info = health_info()
    if info and isinstance(info.get("model"), str):
        return info["model"]
    return None


def services_ready() -> bool:
    return port_open(STT_PORT) and port_open(PROXY_PORT)


def _tail(path: Path, n: int = 400) -> str:
    try:
        data = path.read_bytes()[-n:]
        return data.decode("utf-8", "replace").strip()
    except Exception:
        return ""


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


def stop_all_servers() -> None:
    """Stop any airdrive-services/server.py processes (ours or stale ones)."""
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


def ensure_services(log=None, wait_s: float = 50.0,
                    engine: str = "cohere",
                    model: str = "cohere-transcribe-2.0-int8") -> subprocess.Popen | None:
    """Ensure local STT runs `engine`/`model` and the Go proxy answers.

    Returns the child process when this call started it, else None. If a
    server is already running with a different STT model, it is restarted.
    Raises RuntimeError when the services do not come up in time.
    """
    def say(msg: str) -> None:
        if log:
            log(msg)

    if services_ready():
        cur = current_stt_model()
        if cur is None or cur == model:
            return None
        say(f"switching local speech model: {cur} -> {model}…")
        stop_all_servers()
        if not _wait_down(12.0):
            raise RuntimeError("could not stop the previous local services")
    elif port_open(STT_PORT) or port_open(PROXY_PORT):
        # Half-up: give an in-flight start a moment, then clean up and restart.
        if _wait_up(4.0):
            cur = current_stt_model()
            if cur is None or cur == model:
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

    env = os.environ.copy()
    key = env.get("OPENCODE_GO_API_KEY") or env.get("OPENAI_COMPATIBLE_API_KEY")
    if key:
        env["OPENCODE_GO_API_KEY"] = key
        env.setdefault("OPENAI_COMPATIBLE_API_KEY", key)
        env.setdefault("TYPESAFE_API_KEY", key)
    env.update({
        "AIRDRIVE_STT_ENGINE": engine,
        "AIRDRIVE_STT_MODEL": model,
        "AIRDRIVE_STT_THREADS": "4",
        "AIRDRIVE_STT_LANGUAGE": "en",
        "AIRDRIVE_STT_PORT": str(STT_PORT),
        "AIRDRIVE_PROXY_PORT": str(PROXY_PORT),
        "HF_HOME": str(SERVICES_DIR / "hf-cache"),
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    })
    out_path = SERVICES_DIR / "services.log"
    err_path = SERVICES_DIR / "services.log.err"
    out = open(out_path, "ab", buffering=0)
    err = open(err_path, "ab", buffering=0)
    say(f"starting local speech + proxy services ({engine}/{model})…")
    popen_kwargs: dict = {}
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
    else:
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(
        [str(py), str(server)], cwd=str(SERVICES_DIR), env=env,
        stdout=out, stderr=err, stdin=subprocess.DEVNULL, **popen_kwargs,
    )
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        code = proc.poll()
        if code is not None:
            raise RuntimeError(f"local services exited ({code}): {_tail(err_path) or _tail(out_path)}")
        if services_ready():
            cur = current_stt_model()
            if cur is None or cur == model:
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
