"""Wave 0 services hardening: auth token, env allowlist, proxy guards, models."""
from __future__ import annotations

import asyncio
import http.client
import importlib.util
import io
import json
import os
import stat
import sys
import threading
import types
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from airdrive import services
from airdrive.core.audio import stt
from airdrive.core.safety import egress


def _load_server():
    path = Path(__file__).resolve().parents[1] / "services" / "server.py"
    spec = importlib.util.spec_from_file_location("w0_services_server", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class _FakeEngine:
    engine = "parakeet"
    model_name = "parakeet-tdt-0.6b-v2-int8"
    device = "cpu"
    compute = "int8"

    def transcribe(self, wav, language):
        return "", 0.0


def _start_server(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1]


def _request(port: int, method: str, path: str, headers: dict | None = None, body: bytes = b""):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, body=body or None, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, data
    finally:
        conn.close()


def test_service_token_env_file_and_mode(monkeypatch, tmp_path):
    token_path = tmp_path / ".airdrive" / "service_token"
    monkeypatch.setattr(services, "TOKEN_PATH", token_path)
    monkeypatch.delenv("AIRDRIVE_SERVICE_TOKEN", raising=False)
    assert services.service_token(create=False) == ""
    assert not token_path.exists()

    token = services.service_token()
    assert len(token) >= 32
    assert token_path.read_text(encoding="utf-8").strip() == token
    if os.name == "posix":
        assert stat.S_IMODE(token_path.stat().st_mode) == 0o600
    assert services.service_token(create=False) == token

    monkeypatch.setenv("AIRDRIVE_SERVICE_TOKEN", "env-token")
    assert services.service_token() == "env-token"


def test_server_requires_bearer_token_on_health_and_models(monkeypatch, tmp_path):
    server = _load_server()
    monkeypatch.setenv("AIRDRIVE_SERVICE_TOKEN", "secret-token")
    monkeypatch.setattr(server, "TOKEN_PATH", tmp_path / "token")
    monkeypatch.setattr(server, "ENGINE", _FakeEngine())

    stt_srv, stt_port = _start_server(server.STTHandler)
    proxy_srv, proxy_port = _start_server(server.ProxyHandler)
    try:
        for method, path in (("GET", "/health"), ("GET", "/v1/models")):
            status, _ = _request(stt_port, method, path)
            assert status == 401
            status, _ = _request(stt_port, method, path, {"Authorization": "Bearer wrong"})
            assert status == 401
            status, body = _request(stt_port, method, path, {"Authorization": "Bearer secret-token"})
            assert status == 200
            payload = json.loads(body)
            assert payload["engine"] == "parakeet"
            assert payload["cloud"] is False

        status, _ = _request(proxy_port, "GET", "/health")
        assert status == 401
        status, body = _request(proxy_port, "GET", "/health", {"Authorization": "Bearer secret-token"})
        assert status == 200 and json.loads(body)["ok"] is True

        status, _ = _request(proxy_port, "POST", "/v1/chat/completions",
                             {"Content-Length": "2"}, b"{}")
        assert status == 401
        status, _ = _request(proxy_port, "POST", "/v1/audio/transcriptions",
                             {"Authorization": "Bearer secret-token", "Content-Length": "2"}, b"{}")
        assert status == 404
    finally:
        for srv in (stt_srv, proxy_srv):
            srv.shutdown()
            srv.server_close()


def test_health_info_and_services_ready_verify_authenticated_health(monkeypatch, tmp_path):
    server = _load_server()
    monkeypatch.setattr(server, "TOKEN_PATH", tmp_path / "token")
    monkeypatch.setattr(server, "ENGINE", _FakeEngine())
    monkeypatch.setattr(server, "_service_token", lambda: "tok-a")

    stt_srv, stt_port = _start_server(server.STTHandler)
    proxy_srv, proxy_port = _start_server(server.ProxyHandler)
    try:
        monkeypatch.setattr(services, "STT_PORT", stt_port)
        monkeypatch.setattr(services, "PROXY_PORT", proxy_port)
        monkeypatch.setattr(services, "TOKEN_PATH", tmp_path / "token")
        monkeypatch.setenv("AIRDRIVE_SERVICE_TOKEN", "tok-a")
        info = services.health_info()
        assert info is not None and info["engine"] == "parakeet"
        assert services.services_ready() is True

        monkeypatch.setenv("AIRDRIVE_SERVICE_TOKEN", "wrong")
        assert services.health_info() is None
        assert services.proxy_health_info() is None
        assert services.services_ready() is False
    finally:
        for srv in (stt_srv, proxy_srv):
            srv.shutdown()
            srv.server_close()


def test_local_whisper_sends_service_token_when_available(monkeypatch):
    monkeypatch.setenv("AIRDRIVE_SERVICE_TOKEN", "tok-123")
    calls = []

    class FakeResponse:
        status_code = 200
        is_redirect = False
        content = b""

        def json(self):
            return {"text": "hello"}

    class FakeClient:
        def __init__(self, **kwargs):
            self.is_closed = False

        async def post(self, url, **kwargs):
            calls.append(kwargs)
            return FakeResponse()

        async def aclose(self):
            self.is_closed = True

    monkeypatch.setattr(stt.httpx, "AsyncClient", FakeClient)
    whisper = stt.LocalWhisper("whisper-1", "http://127.0.0.1:8178/v1")
    assert asyncio.run(whisper.transcribe(b"\0\0" * 160, 16000)) == "hello"
    assert calls[0]["headers"]["authorization"] == "Bearer tok-123"


def test_service_env_is_minimal_and_forwards_only_explicit_go_key(monkeypatch):
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "compat")
    monkeypatch.setenv("TYPESAFE_API_KEY", "typesafe")
    monkeypatch.setenv("UNRELATED_SECRET", "nope")
    monkeypatch.setenv("AIRDRIVE_DEBUG", "1")
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)

    env = services._service_env("parakeet", "parakeet-tdt-0.6b-v2-int8", "tok")
    assert env["AIRDRIVE_SERVICE_TOKEN"] == "tok"
    assert env["AIRDRIVE_DEBUG"] == "1"
    assert env["AIRDRIVE_STT_ENGINE"] == "parakeet"
    assert "OPENCODE_GO_API_KEY" not in env
    assert "OPENAI_COMPATIBLE_API_KEY" not in env
    assert "TYPESAFE_API_KEY" not in env
    assert "UNRELATED_SECRET" not in env

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "go-key")
    env = services._service_env("parakeet", "parakeet-tdt-0.6b-v2-int8", "tok")
    assert env["OPENCODE_GO_API_KEY"] == "go-key"


def test_ensure_services_restarts_stale_and_passes_token(monkeypatch, tmp_path):
    monkeypatch.setattr(services, "TOKEN_PATH", tmp_path / "token")
    monkeypatch.delenv("AIRDRIVE_SERVICE_TOKEN", raising=False)
    calls = []
    monkeypatch.setattr(services, "server_build_id", lambda path=None: "build-x")
    monkeypatch.setattr(services, "services_ready", lambda: True)
    monkeypatch.setattr(services, "health_info",
                        lambda: {"engine": "parakeet", "model": "parakeet-tdt-0.6b-v2-int8",
                                 "language": "en", "build_id": "build-x"})
    monkeypatch.setattr(services, "current_stt_model",
                        lambda: "parakeet-tdt-0.6b-v2-int8")
    monkeypatch.setattr(services, "stop_all_servers", lambda: calls.append("stop"))
    assert services.ensure_services(log=None, wait_s=0.1) is None
    assert calls == []

    # cur=None must never be accepted as ready: restart and pass the token.
    monkeypatch.setattr(services, "current_stt_model", lambda: None)
    monkeypatch.setattr(services, "_wait_down", lambda timeout: True)
    monkeypatch.setattr(services, "load_user_env", lambda: None)
    svc = tmp_path / "svc"
    (svc / "server.py").parent.mkdir(parents=True, exist_ok=True)
    (svc / "server.py").write_text("# server\n", encoding="utf-8")
    if sys.platform == "win32":
        py = svc / ".venv" / "Scripts" / "python.exe"
    else:
        py = svc / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text("", encoding="utf-8")
    monkeypatch.setattr(services, "SERVICES_DIR", svc)
    seen = []

    class StopPopen(Exception):
        pass

    def fake_popen(*args, **kwargs):
        seen.append(kwargs)
        raise StopPopen()

    monkeypatch.setattr(services.subprocess, "Popen", fake_popen)
    with pytest.raises(StopPopen):
        services.ensure_services(log=None, wait_s=0.1)
    assert calls == ["stop"]
    env = seen[0]["env"]
    token = (tmp_path / "token").read_text(encoding="utf-8").strip()
    assert env["AIRDRIVE_SERVICE_TOKEN"] == token
    assert env["AIRDRIVE_STT_ENGINE"] == "parakeet"
    assert "OPENAI_COMPATIBLE_API_KEY" not in env


def test_rotate_log_rotates_only_when_large(tmp_path):
    log_path = tmp_path / "services.log"
    log_path.write_bytes(b"x" * (services.LOG_ROTATE_BYTES + 1))
    backup = tmp_path / "services.log.1"
    backup.write_bytes(b"old")
    services._rotate_log(log_path)
    assert not log_path.exists()
    assert backup.read_bytes() == b"x" * (services.LOG_ROTATE_BYTES + 1)

    small = tmp_path / "small.log"
    small.write_bytes(b"y")
    services._rotate_log(small)
    assert small.read_bytes() == b"y"


def test_model_present_checks_installed_weights(monkeypatch, tmp_path):
    svc = tmp_path / "svc"
    (svc / "models").mkdir(parents=True)
    monkeypatch.setattr(services, "SERVICES_DIR", svc)
    assert services.model_present("parakeet") is False
    assert services.model_present("mimo") is True
    assert services.model_present("unknown") is False

    marker = (svc / "models" / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
              / "encoder.int8.onnx")
    marker.parent.mkdir(parents=True)
    marker.write_bytes(b"weights")
    assert services.model_present("parakeet") is True


def test_ensure_model_ready_streams_progress_cancels_and_fails(monkeypatch, tmp_path):
    svc = tmp_path / "svc"
    (svc / "models").mkdir(parents=True)
    monkeypatch.setattr(services, "SERVICES_DIR", svc)
    monkeypatch.setattr(services, "_services_python", lambda: Path(sys.executable))
    marker = svc / "models" / "parakeet" / "marker"
    fake_mod = types.SimpleNamespace(
        MODELS={"parakeet": {}},
        is_present=lambda name, models_dir: (models_dir / "parakeet" / "marker").is_file(),
    )
    script = svc / "download_models.py"
    script.write_text(
        "import pathlib, sys\n"
        "print('downloading weights', flush=True)\n"
        "d = pathlib.Path(sys.argv[sys.argv.index('--models-dir') + 1]) / 'parakeet'\n"
        "d.mkdir(parents=True, exist_ok=True)\n"
        "(d / 'marker').write_text('ok')\n"
        "print('download ready', flush=True)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(services, "_download_models_module", lambda: (fake_mod, script))
    assert services.model_present("parakeet") is False
    logs: list[str] = []
    services.ensure_model_ready("parakeet", log=logs.append)
    assert services.model_present("parakeet") is True
    assert any("downloading weights" in line for line in logs)
    assert any("download ready" in line for line in logs)

    marker.unlink()
    with pytest.raises(RuntimeError, match="cancelled"):
        services.ensure_model_ready("parakeet", cancel_check=lambda: True)

    failing = svc / "fail_download.py"
    failing.write_text("import sys\nprint('boom', flush=True)\nsys.exit(3)\n", encoding="utf-8")
    monkeypatch.setattr(services, "_download_models_module", lambda: (fake_mod, failing))
    with pytest.raises(RuntimeError, match="failed"):
        services.ensure_model_ready("parakeet", log=logs.append)
    assert services.model_present("parakeet") is False


def test_server_default_engine_is_parakeet(monkeypatch):
    server = _load_server()
    monkeypatch.delenv("AIRDRIVE_STT_ENGINE", raising=False)
    monkeypatch.delenv("AIRDRIVE_STT_MODEL", raising=False)
    loaded = []
    monkeypatch.setattr(server.STTEngine, "_load_parakeet",
                        lambda self: loaded.append(self.engine))
    engine = server.STTEngine()
    assert engine.engine == "parakeet"
    assert engine.model_name == "parakeet-tdt-0.6b-v2-int8"
    assert loaded == ["parakeet"]


def test_reinforce_chat_body_skips_tools_and_pi_marker():
    server = _load_server()
    plain = json.dumps({
        "messages": [
            {"role": "system", "content": "You are AirDrive."},
            {"role": "user", "content": "hi"},
        ]
    }).encode()
    out = server.reinforce_chat_body(plain)
    assert "FORMAT LAW" in json.loads(out)["messages"][0]["content"]

    skipped = [
        {"messages": [{"role": "user", "content": "hi"}],
         "tools": [{"type": "function", "function": {"name": "click"}}]},
        {"messages": [{"role": "user", "content": "hi"}], "tool_choice": "auto"},
        {"messages": [
            {"role": "system", "content": "You are AirDrive (AirDrive-Pi), a desktop agent."},
            {"role": "user", "content": "hi"},
        ]},
        {"messages": [
            {"role": "system", "content": [{"type": "text", "text": "AirDrive-Pi prompt"}]},
            {"role": "user", "content": "hi"},
        ]},
    ]
    for req in skipped:
        body = json.dumps(req).encode()
        assert server.reinforce_chat_body(body) is body


def test_go_key_uses_only_opencode_go_key(monkeypatch):
    server = _load_server()
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "compat")
    monkeypatch.setenv("TYPESAFE_API_KEY", "typesafe")
    assert server.go_key() == ""
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "  go-key  ")
    assert server.go_key() == "go-key"


def test_proxy_forward_midstream_error_terminates_chunked_and_redacts(monkeypatch):
    server = _load_server()
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "secret-go-key")
    logs = []
    monkeypatch.setattr(server, "log", lambda *a: logs.append(" ".join(str(x) for x in a)))

    class BrokenResponse:
        status_code = 200
        headers = {"content-type": "text/event-stream"}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def iter_bytes(self):
            yield b"data: 1\n\n"
            raise RuntimeError("boom secret-go-key")

    class FakeClient:
        def stream(self, method, url, **kwargs):
            return BrokenResponse()

    class Handler:
        path = "/v1/chat/completions"

        def __init__(self):
            self.wfile = io.BytesIO()
            self.status = None
            self.sent_headers = []
            self.json_responses = []
            self.close_connection = False

        def send_response(self, code):
            self.status = code

        def send_header(self, key, value):
            self.sent_headers.append((key, value))

        def end_headers(self):
            pass

        def _json(self, code, obj):
            self.json_responses.append((code, obj))

    monkeypatch.setattr(server, "_proxy_client", lambda: FakeClient())
    handler = Handler()
    server.ProxyHandler._forward(
        handler, "POST", b'{"messages":[{"role":"user","content":"hi"}]}')
    chunk = b"data: 1\n\n"
    assert handler.wfile.getvalue() == (
        b"%x\r\n%s\r\n" % (len(chunk), chunk)) + b"0\r\n\r\n"
    assert handler.close_connection is True
    assert any("boom" in line and "[redacted]" in line and "secret-go-key" not in line
               for line in logs)


def test_proxy_without_go_key_returns_generic_500(monkeypatch):
    server = _load_server()
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "compat-secret")

    class Handler:
        path = "/v1/chat/completions"

        def __init__(self):
            self.wfile = io.BytesIO()
            self.responses = []

        def send_response(self, code):
            self.status = code

        def send_header(self, key, value):
            pass

        def end_headers(self):
            pass

        def _json(self, code, obj):
            self.responses.append((code, obj))

    handler = Handler()
    server.ProxyHandler._forward(
        handler, "POST", b'{"messages":[{"role":"user","content":"hi"}]}')
    assert handler.responses == [(500, {"error": "proxy unavailable"})]


def test_proxy_busy_returns_503(monkeypatch, tmp_path):
    server = _load_server()
    monkeypatch.setenv("AIRDRIVE_SERVICE_TOKEN", "tok")
    monkeypatch.setattr(server, "TOKEN_PATH", tmp_path / "token")

    class NeverAcquire:
        def acquire(self, blocking=False):
            return False

        def release(self):
            raise AssertionError("not acquired")

    monkeypatch.setattr(server, "_PROXY_SEMAPHORE", NeverAcquire())
    srv, port = _start_server(server.ProxyHandler)
    try:
        status, body = _request(
            port, "POST", "/v1/chat/completions",
            {"Authorization": "Bearer tok", "Content-Length": "2"}, b"{}")
        assert status == 503
        assert json.loads(body)["error"] == "proxy busy"
    finally:
        srv.shutdown()
        srv.server_close()


def test_stt_is_local_rejects_cloud_mimo(monkeypatch):
    cfg = types.SimpleNamespace()

    def fail_health(*args, **kwargs):
        raise AssertionError("known cloud model should not need a health call")

    monkeypatch.setattr("airdrive.services.health_info", fail_health)
    assert egress.stt_is_local("whisper-local:mimo-v2.6-pro", cfg) is False
    assert egress.stt_is_local("fake:hello", cfg) is True
    assert egress.stt_is_local("off", cfg) is True

    monkeypatch.setattr("airdrive.services.health_info",
                        lambda *a, **k: {"engine": "mimo", "cloud": True,
                                         "model": "mimo-v2.6-pro"})
    assert egress.stt_is_local("whisper-local:whisper-1", cfg) is False

    monkeypatch.setattr("airdrive.services.health_info",
                        lambda *a, **k: {"engine": "parakeet", "cloud": False,
                                         "model": "parakeet-tdt-0.6b-v2-int8"})
    assert egress.stt_is_local("whisper-local:whisper-1", cfg) is True
