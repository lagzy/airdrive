"""Wave 1 services: priority/streaming STT, language, PID/build health, models."""
from __future__ import annotations

import asyncio
import hashlib
import http.client
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
import types
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from airdrive import services
from airdrive.core.audio import stt
from airdrive.core.audio.local_speech import LocalSpeechError


def _load_server():
    path = Path(__file__).resolve().parents[1] / "services" / "server.py"
    spec = importlib.util.spec_from_file_location("w1_services_server", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _load_models():
    path = Path(__file__).resolve().parents[1] / "services" / "download_models.py"
    spec = importlib.util.spec_from_file_location("w1_download_models", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _multipart(fields: dict[str, str], file_bytes: bytes = b"wav-data"):
    boundary = "----w1testboundary"
    parts = []
    for name, value in fields.items():
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n"
            f"{value}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
        f"filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n".encode("utf-8")
        + file_bytes + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _start(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def _post(port, fields, token="tok", file_bytes=b"wav-data"):
    body, ctype = _multipart(fields, file_bytes)
    headers = {"Content-Type": ctype, "Content-Length": str(len(body))}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=8)
    try:
        conn.request("POST", "/v1/audio/transcriptions", body=body, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read(), dict(resp.getheaders())
    finally:
        conn.close()


def _sse_events(raw: bytes):
    events = []
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("data:"):
            events.append(json.loads(line[5:].strip()))
    return events


class _Engine:
    engine = "parakeet"
    model_name = "parakeet-tdt-0.6b-v2-int8"
    device = "cpu"
    compute = "int8"
    language = "en"

    def __init__(self, text="hello", delay=0.0):
        self.text = text
        self.delay = delay
        self.calls = []
        self.languages = []
        self.last_stats = {}

    def transcribe(self, wav, language):
        self.languages.append(language)
        self.calls.append(wav)
        if self.delay:
            time.sleep(self.delay)
        return self.text, 0.01


class _StreamEngine(_Engine):
    def transcribe_stream(self, wav, language, on_delta=None):
        self.languages.append(language)
        self.calls.append(wav)
        for delta in ("Open", " Paint."):
            if on_delta is not None:
                on_delta(delta)
        return "Open Paint.", 0.02


@pytest.fixture
def server_setup(monkeypatch, tmp_path):
    server = _load_server()
    monkeypatch.setenv("AIRDRIVE_SERVICE_TOKEN", "tok")
    monkeypatch.setattr(server, "TOKEN_PATH", tmp_path / "token")
    engine = _Engine()
    monkeypatch.setattr(server, "ENGINE", engine)
    return server, engine


def test_stale_partials_are_skipped_and_return_empty(monkeypatch, server_setup):
    server, engine = server_setup
    srv, port = _start(server.STTHandler)
    try:
        status, raw, _ = _post(port, {"priority": "partial", "utterance_id": "u1",
                                      "partial_seq": "5", "language": "en"})
        assert status == 200 and json.loads(raw)["text"] == "hello"
        assert len(engine.calls) == 1

        status, raw, _ = _post(port, {"priority": "partial", "utterance_id": "u1",
                                      "partial_seq": "3", "language": "en"})
        assert status == 200 and json.loads(raw)["text"] == ""
        assert len(engine.calls) == 1  # stale partial never reached the engine

        status, raw, _ = _post(port, {"priority": "final", "utterance_id": "u1"})
        assert status == 200 and json.loads(raw)["text"] == "hello"
        assert len(engine.calls) == 2

        status, raw, _ = _post(port, {"priority": "partial", "utterance_id": "u1",
                                      "partial_seq": "9", "language": "en"})
        assert status == 200 and json.loads(raw)["text"] == ""
        assert len(engine.calls) == 2  # final queued: later partials are stale
    finally:
        srv.shutdown()
        srv.server_close()


def test_scheduler_prioritizes_final_over_early_and_partial():
    server = _load_server()
    q = server.STTScheduler(max_active=1)
    p1 = q.admit("partial", "a", 1)
    assert q.acquire(p1) is True
    p2 = q.admit("partial", "b", 1)
    e1 = q.admit("early", "c", 0)
    f1 = q.admit("final", "d", 0)
    q.release(p1)
    assert q.acquire(f1, timeout=0.5) is True
    q.release(f1)
    assert q.acquire(e1, timeout=0.1) is True
    q.release(e1)
    assert q.acquire(p2, timeout=0.1) is True
    q.release(p2)


def test_scheduler_marks_waiting_partial_stale_once_final_queued():
    server = _load_server()
    q = server.STTScheduler(max_active=1)
    active = q.admit("partial", "u", 1)
    assert q.acquire(active) is True
    waiting = q.admit("partial", "u", 2)
    final = q.admit("final", "u", 0)
    q.release(active)
    assert q.acquire(final, timeout=0.2) is True
    q.release(final)
    assert q.acquire(waiting, timeout=0.2) is False
    assert q._active == 0  # a skipped partial never holds a slot
    assert q.admit("partial", "u", 3) is None
    skipped = q.admit("partial", "u", 4)
    assert skipped is None and q._waiting == [] and q._active == 0
    nxt = q.admit("final", "v", 0)
    assert q.acquire(nxt, timeout=0.2) is True  # slot is still available
    q.release(nxt)


def test_scheduler_expires_utterance_state_and_caps_table():
    server = _load_server()
    q = server.STTScheduler(max_active=1)
    final = q.admit("final", "reused", 0)
    assert q.acquire(final, timeout=0.1) is True
    q.release(final)
    assert q.admit("partial", "reused", 1) is None  # still within TTL

    q._utterances["reused"]["ts"] = time.monotonic() - server.STALE_TTL_S - 1
    reused = q.admit("partial", "reused", 1)
    assert reused is not None  # expired state allows an ID to be reused
    assert q.acquire(reused, timeout=0.1) is True
    q.release(reused)

    now = time.monotonic()
    q2 = server.STTScheduler(max_active=1)
    q2._utterances = {
        f"u{i}": {"final": False, "max_seq": 0, "ts": now - i} for i in range(80)
    }
    admitted = q2.admit("partial", "fresh", 1)
    assert admitted is not None
    assert len(q2._utterances) <= 64
    assert "fresh" in q2._utterances
    q2.release(admitted)  # not acquired, harmless


def test_stream_endpoint_emits_real_deltas_then_done(server_setup):
    server, _ = server_setup
    engine = _StreamEngine()
    server.ENGINE = engine
    srv, port = _start(server.STTHandler)
    try:
        status, raw, headers = _post(port, {"stream": "1", "priority": "final",
                                            "utterance_id": "s1", "language": "en-US"})
        assert status == 200
        assert headers.get("Content-Type") == "text/event-stream"
        events = _sse_events(raw)
        assert events == [
            {"text": "Open", "delta": "Open", "done": False},
            {"text": "Open Paint.", "delta": " Paint.", "done": False},
            {"text": "Open Paint.", "delta": "", "done": True},
        ]
        assert engine.languages == ["en"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_stream_endpoint_local_engine_emits_final_event_and_errors(monkeypatch, tmp_path):
    server = _load_server()
    monkeypatch.setenv("AIRDRIVE_SERVICE_TOKEN", "tok")
    monkeypatch.setattr(server, "TOKEN_PATH", tmp_path / "token")
    srv, port = _start(server.STTHandler)
    try:
        token = "tok"
        server.ENGINE = _Engine(text="local words")
        status, raw, _ = _post(port, {"stream": "1", "utterance_id": "l1"}, token=token)
        assert status == 200
        assert _sse_events(raw) == [
            {"text": "local words", "delta": "local words", "done": True},
        ]

        class Broken(_Engine):
            def transcribe_stream(self, wav, language, on_delta=None):
                raise RuntimeError("boom")

        server.ENGINE = Broken()
        status, raw, _ = _post(port, {"stream": "1", "utterance_id": "l2"}, token=token)
        assert status == 200
        events = _sse_events(raw)
        assert events and events[-1].get("error") == "transcription failed"
        assert events[-1].get("done") is True
    finally:
        srv.shutdown()
        srv.server_close()


def test_stream_endpoint_requires_auth_and_normalizes_language(monkeypatch, server_setup):
    server, engine = server_setup
    srv, port = _start(server.STTHandler)
    try:
        status, _, _ = _post(port, {"stream": "1"}, token=None)
        assert status == 401
        status, _, _ = _post(port, {"stream": "1"}, token="wrong")
        assert status == 401

        status, raw, _ = _post(port, {"stream": "1", "language": "fr-FR", "utterance_id": "f1"})
        assert status == 200 and _sse_events(raw)[-1]["done"] is True
        status, raw, _ = _post(port, {"language": "auto", "utterance_id": "f2"})
        assert status == 200 and json.loads(raw)["text"] == "hello"
        assert engine.languages == ["fr", ""]
    finally:
        srv.shutdown()
        srv.server_close()


def test_health_reports_build_id_language_and_requires_auth(monkeypatch, tmp_path):
    server = _load_server()
    monkeypatch.setenv("AIRDRIVE_SERVICE_TOKEN", "tok")
    monkeypatch.setattr(server, "TOKEN_PATH", tmp_path / "token")
    monkeypatch.setattr(server, "ENGINE", _Engine())
    srv, port = _start(server.STTHandler)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/health")
        assert conn.getresponse().status == 401
        conn.close()

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/health", headers={"Authorization": "Bearer tok"})
        resp = conn.getresponse()
        data = json.loads(resp.read())
        conn.close()
        expected = hashlib.sha256(
            (Path(__file__).resolve().parents[1] / "services" / "server.py").read_bytes()
        ).hexdigest()
        assert data["build_id"] == expected == server.BUILD_ID
        assert data["language"] == "en"
    finally:
        srv.shutdown()
        srv.server_close()


def test_server_cohere_uses_normalized_env_language(monkeypatch):
    server = _load_server()
    seen = {}

    class FakeRecognizer:
        @staticmethod
        def from_cohere_transcribe(**kwargs):
            seen.update(kwargs)
            return object()

    monkeypatch.setitem(sys.modules, "sherpa_onnx",
                        types.SimpleNamespace(OfflineRecognizer=FakeRecognizer))
    monkeypatch.setenv("AIRDRIVE_STT_ENGINE", "cohere")
    monkeypatch.setenv("AIRDRIVE_STT_LANGUAGE", "RU-ru")
    engine = server.STTEngine()
    assert seen["language"] == "ru"
    assert engine.language == "ru"


def test_mimo_transcribe_forwards_deltas(monkeypatch):
    server = _load_server()

    class Resp:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_lines(self):
            yield 'data: {"choices":[{"delta":{"content":"Open"}}]}'
            yield 'data: {"choices":[{"delta":{"content":" Paint."}}]}'
            yield "data: [DONE]"

    class FakeClient:
        def stream(self, method, url, json=None, headers=None):
            return Resp()

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "test-key")
    monkeypatch.setattr(server, "_mimo_client", lambda: FakeClient())
    import numpy as np

    tone = 0.02 * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000.0).astype(np.float32)
    engine = object.__new__(server.STTEngine)
    engine.engine = "mimo"
    engine.model_name = "mimo-v2.6-pro"
    engine.last_stats = {}
    engine._wav_to_16k = lambda wav: tone
    deltas = []
    text, _ = engine._transcribe_mimo(b"unused", "en", on_delta=deltas.append)
    assert text == "Open Paint."
    assert deltas == ["Open", " Paint."]


def test_mimo_transcribe_stream_calls_callback(monkeypatch):
    server = _load_server()
    engine = object.__new__(server.STTEngine)
    engine.engine = "mimo"
    engine.model_name = "mimo-v2.6-pro"
    deltas = []
    monkeypatch.setattr(engine, "_transcribe_mimo",
                        lambda wav, lang, on_delta=None: (on_delta("a"), ("a", 0.1))[1])
    text, secs = engine.transcribe_stream(b"x", "en", deltas.append)
    assert text == "a" and secs == 0.1 and deltas == ["a"]


def test_local_whisper_priority_form_and_stream_callback(monkeypatch):
    monkeypatch.setenv("AIRDRIVE_SERVICE_TOKEN", "tok-9")
    calls = []
    events = [
        {"text": "hello", "delta": "hello", "done": False},
        {"text": "hello world", "delta": " world", "done": False},
        {"text": "hello world", "delta": "", "done": True},
    ]

    class FakeResponse:
        status_code = 200
        is_redirect = False
        content = b""

        def json(self):
            return {"text": "hello world"}

        async def aiter_lines(self):
            for event in events:
                yield "data: " + json.dumps(event)
                yield ""

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class FakeClient:
        def __init__(self, **kwargs):
            self.is_closed = False

        async def post(self, url, **kwargs):
            calls.append(("post", url, kwargs))
            return FakeResponse()

        def stream(self, method, url, **kwargs):
            calls.append(("stream", method, url, kwargs))
            return FakeResponse()

        async def aclose(self):
            self.is_closed = True

    monkeypatch.setattr(stt.httpx, "AsyncClient", FakeClient)
    whisper = stt.LocalWhisper("whisper-1", "http://127.0.0.1:8178/v1")
    pcm = b"\0\0" * 160
    out = asyncio.run(whisper.transcribe_with_priority(
        pcm, 16000, priority="partial", utterance_id="u7", partial_seq=4))
    assert out == "hello world"
    kind, url, kwargs = calls[0]
    assert kind == "post"
    assert kwargs["data"]["priority"] == "partial"
    assert kwargs["data"]["utterance_id"] == "u7"
    assert kwargs["data"]["partial_seq"] == "4"
    assert kwargs["headers"]["authorization"] == "Bearer tok-9"

    seen = []

    async def partial(text):
        seen.append(text)

    out = asyncio.run(whisper.transcribe_stream(
        pcm, 16000, on_partial=partial, priority="final",
        utterance_id="u7", partial_seq=0))
    assert out == "hello world"
    assert seen == ["hello", "hello world"]
    kind, method, url, kwargs = calls[1]
    assert kind == "stream" and method == "POST"
    assert kwargs["data"]["stream"] == "1"
    assert kwargs["data"]["priority"] == "final"
    assert kwargs["data"]["utterance_id"] == "u7"
    assert kwargs["data"]["partial_seq"] == "0"


def test_local_whisper_stream_error_event_raises_local_speech_error(monkeypatch):
    class FakeResponse:
        status_code = 200
        is_redirect = False

        async def aiter_lines(self):
            yield 'data: {"error": "transcription failed", "done": true}'

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class FakeClient:
        def __init__(self, **kwargs):
            self.is_closed = False

        def stream(self, method, url, **kwargs):
            return FakeResponse()

        async def aclose(self):
            self.is_closed = True

    monkeypatch.setattr(stt.httpx, "AsyncClient", FakeClient)
    whisper = stt.LocalWhisper("whisper-1", "http://127.0.0.1:8178/v1")
    with pytest.raises(LocalSpeechError):
        asyncio.run(whisper.transcribe_stream(b"\0\0" * 160, 16000))


def test_service_env_mimo_is_auto_language(monkeypatch):
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    for lang in ("en", "ru", "auto", ""):
        env = services._service_env("mimo", "mimo-v2.6-pro", "t", lang)
        assert env["AIRDRIVE_STT_ENGINE"] == "mimo"
        assert env["AIRDRIVE_STT_LANGUAGE"] == ""


def test_sync_services_source_updates_stale_installed_scripts(monkeypatch, tmp_path):
    installed = tmp_path / "airdrive-services"
    installed.mkdir()
    stale = installed / "server.py"
    stale.write_text("# stale server\n", encoding="utf-8")
    monkeypatch.setattr(services, "SERVICES_DIR", installed)
    source = Path(__file__).resolve().parents[1] / "services"
    logs: list[str] = []
    assert services.sync_services_source(logs.append) is True
    assert stale.read_bytes() == (source / "server.py").read_bytes()
    assert (installed / "download_models.py").read_bytes() == (source / "download_models.py").read_bytes()
    assert any("updated local services server.py" in line for line in logs)
    # Idempotent once installed scripts match the bundle.
    assert services.sync_services_source(logs.append) is False


def test_ensure_services_syncs_bundle_before_build_check_and_restarts(monkeypatch, tmp_path):
    installed = tmp_path / "airdrive-services"
    installed.mkdir()
    stale_bytes = b"# old installed server\n"
    (installed / "server.py").write_bytes(stale_bytes)
    old_build = hashlib.sha256(stale_bytes).hexdigest()
    monkeypatch.setattr(services, "TOKEN_PATH", tmp_path / "token")
    monkeypatch.delenv("AIRDRIVE_SERVICE_TOKEN", raising=False)
    monkeypatch.setattr(services, "SERVICES_DIR", installed)
    monkeypatch.setattr(services, "services_ready", lambda: True)
    monkeypatch.setattr(services, "current_stt_model",
                        lambda: "parakeet-tdt-0.6b-v2-int8")
    monkeypatch.setattr(services, "health_info", lambda: {
        "engine": "parakeet", "model": "parakeet-tdt-0.6b-v2-int8",
        "language": "en", "build_id": old_build,
    })
    stopped = []
    monkeypatch.setattr(services, "stop_all_servers", lambda: stopped.append(True))
    monkeypatch.setattr(services, "_wait_down", lambda timeout: True)
    monkeypatch.setattr(services, "load_user_env", lambda: None)
    if sys.platform == "win32":
        py = installed / ".venv" / "Scripts" / "python.exe"
    else:
        py = installed / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("", encoding="utf-8")

    class Started(Exception):
        pass

    seen = []
    def fake_popen(*args, **kwargs):
        seen.append(kwargs)
        raise Started()

    monkeypatch.setattr(services.subprocess, "Popen", fake_popen)
    with pytest.raises(Started):
        services.ensure_services(log=None, wait_s=0.1)
    source = Path(__file__).resolve().parents[1] / "services" / "server.py"
    assert (installed / "server.py").read_bytes() == source.read_bytes()
    assert stopped == [True]
    assert seen and seen[0]["env"]["AIRDRIVE_STT_LANGUAGE"] == "en"


def test_ensure_services_accepts_mimo_auto_health_but_rejects_en(monkeypatch, tmp_path):
    installed = tmp_path / "airdrive-services"
    installed.mkdir()
    monkeypatch.setattr(services, "SERVICES_DIR", installed)
    monkeypatch.setattr(services, "TOKEN_PATH", tmp_path / "token")
    monkeypatch.delenv("AIRDRIVE_SERVICE_TOKEN", raising=False)
    monkeypatch.setattr(services, "services_ready", lambda: True)
    monkeypatch.setattr(services, "current_stt_model", lambda: "mimo-v2.6-pro")
    monkeypatch.setattr(services, "server_build_id", lambda path=None: "b1")
    health = {"engine": "mimo", "model": "mimo-v2.6-pro",
              "language": "auto", "build_id": "b1"}
    monkeypatch.setattr(services, "health_info", lambda: health)
    # Configured language "en" is ignored for MiMo; auto health is accepted.
    assert services.ensure_services(log=None, wait_s=0.1, engine="mimo",
                                    model="mimo-v2.6-pro", language="en") is None
    stopped = []
    monkeypatch.setattr(services, "stop_all_servers", lambda: stopped.append(True))
    monkeypatch.setattr(services, "_wait_down", lambda timeout: True)
    monkeypatch.setattr(services, "load_user_env", lambda: None)
    health["language"] = "en"
    with pytest.raises(RuntimeError):
        services.ensure_services(log=None, wait_s=0.1, engine="mimo",
                                 model="mimo-v2.6-pro", language="en")
    assert stopped == [True]


def test_service_env_language_normalization(monkeypatch):
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    assert services._service_env("parakeet", "m", "t")["AIRDRIVE_STT_LANGUAGE"] == "en"
    assert services._service_env("parakeet", "m", "t", "")["AIRDRIVE_STT_LANGUAGE"] == "en"
    assert services._service_env("parakeet", "m", "t", "auto")["AIRDRIVE_STT_LANGUAGE"] == "en"
    assert services._service_env("parakeet", "m", "t", "fr-FR")["AIRDRIVE_STT_LANGUAGE"] == "fr"
    assert services._service_env("parakeet", "m", "t", "bad!")["AIRDRIVE_STT_LANGUAGE"] == "en"


def test_ensure_services_restarts_on_old_build_or_language(monkeypatch, tmp_path):
    monkeypatch.setattr(services, "TOKEN_PATH", tmp_path / "token")
    monkeypatch.delenv("AIRDRIVE_SERVICE_TOKEN", raising=False)
    monkeypatch.setattr(services, "server_build_id", lambda path=None: "new-build")
    calls = []
    monkeypatch.setattr(services, "services_ready", lambda: True)
    monkeypatch.setattr(services, "current_stt_model", lambda: "parakeet-tdt-0.6b-v2-int8")
    monkeypatch.setattr(services, "stop_all_servers", lambda: calls.append("stop"))
    monkeypatch.setattr(services, "SERVICES_DIR", tmp_path / "missing-services")
    monkeypatch.setattr(services, "_wait_down", lambda timeout: True)
    monkeypatch.setattr(services, "load_user_env", lambda: None)

    health = {"engine": "parakeet", "model": "parakeet-tdt-0.6b-v2-int8",
              "language": "en", "build_id": "old-build"}
    monkeypatch.setattr(services, "health_info", lambda *a, **k: health)
    with pytest.raises(RuntimeError):
        services.ensure_services(log=None, wait_s=0.1)  # old build -> restart attempted
    assert calls == ["stop"]

    calls.clear()
    health = {"engine": "parakeet", "model": "parakeet-tdt-0.6b-v2-int8",
              "language": "ru", "build_id": "new-build"}
    with pytest.raises(RuntimeError):
        services.ensure_services(log=None, wait_s=0.1, language="en")
    assert calls == ["stop"]

    calls.clear()
    health = {"engine": "parakeet", "model": "parakeet-tdt-0.6b-v2-int8",
              "language": "fr", "build_id": "new-build"}
    assert services.ensure_services(log=None, wait_s=0.1, language="fr-FR") is None
    assert calls == []


def test_server_pid_file_and_stop(monkeypatch, tmp_path):
    server = _load_server()
    pid_file = tmp_path / "server.pid"
    monkeypatch.setattr(server, "PID_PATH", pid_file)
    server.write_pid_file()
    assert pid_file.read_text(encoding="utf-8").strip() == str(os.getpid())
    server.remove_pid_file()
    assert not pid_file.exists()

    pid_file.write_text("424242\n", encoding="utf-8")
    seen = []
    monkeypatch.setattr(server, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(server, "_pid_is_airdrive_server", lambda pid, server_path=None: True)
    monkeypatch.setattr(server, "_terminate_pid", lambda pid, timeout=5.0: seen.append(pid) or True)
    assert server.main(["--stop"]) == 0
    assert seen == [424242]
    assert not pid_file.exists()

    # A reused/unrelated PID is refused, never terminated.
    pid_file.write_text("424243\n", encoding="utf-8")
    monkeypatch.setattr(server, "_pid_is_airdrive_server", lambda pid, server_path=None: False)
    assert server.main(["--stop"]) == 1
    assert seen == [424242]
    assert pid_file.exists()

    # Missing/unreadable identity also refuses.
    monkeypatch.setattr(server, "_pid_is_airdrive_server", lambda pid, server_path=None: False)
    assert server.stop_server_from_pid_file() == 1
    assert seen == [424242]

    # Dead PID file is cleaned without attempting a kill.
    monkeypatch.setattr(server, "_pid_alive", lambda pid: False)
    assert server.main(["--stop"]) == 0
    assert not pid_file.exists()
    assert seen == [424242]


def test_stop_all_servers_prefers_pid_file_then_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(services, "SERVICES_DIR", tmp_path)
    pid_file = tmp_path / "server.pid"
    pid_file.write_text("424242\n", encoding="utf-8")
    monkeypatch.setattr(services, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(services, "_pid_is_airdrive_server",
                        lambda pid, server_path=None: True)
    killed = []
    monkeypatch.setattr(services, "_terminate_pid", lambda pid, timeout=5.0: killed.append(pid) or True)
    fallback = []
    monkeypatch.setattr(services.subprocess, "run",
                        lambda *a, **k: fallback.append(a))
    services.stop_all_servers()
    assert killed == [424242]
    assert fallback == []
    assert not pid_file.exists()

    # Live but unrelated/reused PID: never kill it; use the verified scan.
    pid_file.write_text("424243\n", encoding="utf-8")
    monkeypatch.setattr(services, "_pid_is_airdrive_server",
                        lambda pid, server_path=None: False)
    services.stop_all_servers()
    assert killed == [424242]
    assert len(fallback) == 1
    assert not pid_file.exists()

    # Stale PID file: remove it and use the old platform fallback.
    pid_file.write_text("424244\n", encoding="utf-8")
    monkeypatch.setattr(services, "_pid_alive", lambda pid: False)
    services.stop_all_servers()
    assert len(fallback) == 2
    assert not pid_file.exists()


def test_pid_identity_check_matches_only_airdrive_server(monkeypatch, tmp_path):
    server = _load_server()
    monkeypatch.setattr(server, "SERVICES_DIR", tmp_path)
    if sys.platform == "win32":
        monkeypatch.setattr(
            server.subprocess, "run",
            lambda *a, **k: types.SimpleNamespace(
                returncode=0, stdout="python.exe C:\\x\\airdrive-services\\server.py\n"))
        assert server._pid_is_airdrive_server(1234) is True
        monkeypatch.setattr(
            server.subprocess, "run",
            lambda *a, **k: types.SimpleNamespace(
                returncode=0, stdout=f'python.exe "{tmp_path / "server.py"}"\n'))
        assert server._pid_is_airdrive_server(1234) is True
        monkeypatch.setattr(
            server.subprocess, "run",
            lambda *a, **k: types.SimpleNamespace(
                returncode=0, stdout="notepad.exe C:\\Windows\\notepad.exe\n"))
        assert server._pid_is_airdrive_server(1234) is False
        monkeypatch.setattr(
            server.subprocess, "run",
            lambda *a, **k: types.SimpleNamespace(returncode=1, stdout=""))
        assert server._pid_is_airdrive_server(1234) is False
    else:
        monkeypatch.setattr(server, "_posix_process_text",
                            lambda pid: "/venv/bin/python /opt/airdrive-services/server.py")
        assert server._pid_is_airdrive_server(1234) is True
        monkeypatch.setattr(server, "_posix_process_text",
                            lambda pid: "/venv/bin/python /opt/other/app.py")
        assert server._pid_is_airdrive_server(1234) is False
        monkeypatch.setattr(server, "_posix_process_text", lambda pid: None)
        assert server._pid_is_airdrive_server(1234) is False

    # services.py helper mirrors the same verification.
    monkeypatch.setattr(services, "SERVICES_DIR", tmp_path)
    if sys.platform == "win32":
        monkeypatch.setattr(
            services.subprocess, "run",
            lambda *a, **k: types.SimpleNamespace(
                returncode=0, stdout="python.exe C:\\x\\airdrive-services\\server.py\n"))
        assert services._pid_is_airdrive_server(1234) is True
        monkeypatch.setattr(
            services.subprocess, "run",
            lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="other.exe\n"))
        assert services._pid_is_airdrive_server(1234) is False
    else:
        monkeypatch.setattr(services, "_posix_process_text",
                            lambda pid: "/venv/bin/python /opt/other/app.py")
        assert services._pid_is_airdrive_server(1234) is False


def test_posix_cmdline_identity_tightened_and_ps_fallback(monkeypatch, tmp_path):
    server = _load_server()
    monkeypatch.setattr(server, "SERVICES_DIR", tmp_path)
    expected = tmp_path / "server.py"

    assert server._cmdline_matches_server(
        "/venv/bin/python /opt/airdrive-services/server.py --stop", expected) is True
    assert server._cmdline_matches_server(
        f"/venv/bin/python {expected.as_posix()}", expected) is True
    assert server._cmdline_matches_server(
        "/venv/bin/python '/opt/My Dir/airdrive-services/server.py'", expected) is True
    assert server._cmdline_matches_server(
        "/venv/bin/python /opt/other/server.py", expected) is False
    assert server._cmdline_matches_server("/usr/bin/server.py", expected) is False
    assert server._cmdline_matches_server("", expected) is False
    assert server._cmdline_matches_server(None, expected) is False

    # /proc/cmdline unavailable (e.g. macOS) -> ps -p PID -o args= fallback.
    monkeypatch.setattr(server, "_proc_cmdline_text", lambda pid: None)
    ps_calls = []

    def fake_ps(*args, **kwargs):
        ps_calls.append(args[0] if args else kwargs.get("args"))
        return types.SimpleNamespace(
            returncode=0,
            stdout="/venv/bin/python /opt/airdrive-services/server.py\n")

    monkeypatch.setattr(server.subprocess, "run", fake_ps)
    text = server._posix_process_text(4242)
    assert text == "/venv/bin/python /opt/airdrive-services/server.py"
    assert server._cmdline_matches_server(text, expected) is True
    assert ps_calls == [["ps", "-p", "4242", "-o", "args="]]

    monkeypatch.setattr(
        server.subprocess, "run",
        lambda *a, **k: types.SimpleNamespace(
            returncode=0, stdout="/venv/bin/python /opt/other/server.py\n"))
    assert server._cmdline_matches_server(server._posix_process_text(4242), expected) is False
    monkeypatch.setattr(
        server.subprocess, "run",
        lambda *a, **k: types.SimpleNamespace(returncode=1, stdout=""))
    assert server._posix_process_text(4242) is None

    # /proc available -> ps is not invoked.
    monkeypatch.setattr(server, "_proc_cmdline_text",
                        lambda pid: "/venv/bin/python /opt/airdrive-services/server.py")
    monkeypatch.setattr(
        server.subprocess, "run",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("ps should not run")))
    assert server._posix_process_text(4242) == "/venv/bin/python /opt/airdrive-services/server.py"

    # services.py helper mirrors the same path check and ps fallback.
    monkeypatch.setattr(services, "SERVICES_DIR", tmp_path)
    assert services._cmdline_matches_server(
        "/venv/bin/python /opt/airdrive-services/server.py", expected) is True
    assert services._cmdline_matches_server(
        "/venv/bin/python /opt/other/server.py", expected) is False
    monkeypatch.setattr(services, "_proc_cmdline_text", lambda pid: None)
    monkeypatch.setattr(
        services.subprocess, "run",
        lambda *a, **k: types.SimpleNamespace(
            returncode=0, stdout="/venv/bin/python /opt/airdrive-services/server.py\n"))
    assert services._cmdline_matches_server(
        services._posix_process_text(4242), expected) is True
    monkeypatch.setattr(
        services.subprocess, "run",
        lambda *a, **k: types.SimpleNamespace(returncode=1, stdout=""))
    assert services._posix_process_text(4242) is None


def test_stop_all_servers_real_pid_kill(monkeypatch, tmp_path):
    monkeypatch.setattr(services, "SERVICES_DIR", tmp_path)
    script = tmp_path / "server.py"
    script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, str(script)])
    try:
        (tmp_path / "server.pid").write_text(f"{proc.pid}\n", encoding="utf-8")
        services.stop_all_servers()
        proc.wait(timeout=12)
        assert proc.poll() is not None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def _fake_models_env(monkeypatch, tmp_path, files: dict[str, bytes], remote=None):
    mod = _load_models()
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    def fake_snapshot(spec, dest):
        for rel, data in files.items():
            path = dest / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    monkeypatch.setattr(mod, "_download_snapshot", fake_snapshot)
    monkeypatch.setattr(mod, "_remote_files", lambda repo: remote)
    return mod, models_dir


def test_download_models_staging_atomic_manifest_and_verify(monkeypatch, tmp_path):
    payload = b"encoder weights" * 10
    spec_data = {
        "encoder.int8.onnx": payload,
        "tokens.txt": b"a b c\n",
    }
    remote = {
        "encoder.int8.onnx": {"size": len(payload),
                              "sha256": hashlib.sha256(payload).hexdigest()},
        "tokens.txt": {"size": 6, "sha256": hashlib.sha256(b"a b c\n").hexdigest()},
    }
    mod, models_dir = _fake_models_env(monkeypatch, tmp_path, spec_data, remote)
    # Pre-existing incomplete target must be replaced atomically on success.
    target = models_dir / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
    target.mkdir()
    (target / "stale.txt").write_text("old", encoding="utf-8")

    assert mod.download("parakeet", models_dir) == 0
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model"] == "parakeet"
    assert manifest["marker"] == "encoder.int8.onnx"
    assert manifest["files"]["encoder.int8.onnx"]["sha256"] == remote["encoder.int8.onnx"]["sha256"]
    assert manifest["files"]["encoder.int8.onnx"]["size"] == len(payload)
    assert not (target / "stale.txt").exists()
    assert not list(models_dir.glob(".*.staging-*"))
    assert mod.is_present("parakeet", models_dir) is True

    # Corrupting a manifest-listed size fails closed.
    (target / "tokens.txt").write_bytes(b"short")
    assert mod.is_present("parakeet", models_dir) is False


def test_download_models_rejects_size_and_sha_mismatch(monkeypatch, tmp_path):
    payload = b"weights"
    remote = {
        "encoder.int8.onnx": {"size": len(payload) + 1,
                              "sha256": hashlib.sha256(payload).hexdigest()},
    }
    mod, models_dir = _fake_models_env(
        monkeypatch, tmp_path, {"encoder.int8.onnx": payload}, remote)
    target = models_dir / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
    assert mod.download("parakeet", models_dir) == 1
    assert not target.exists()
    assert not list(models_dir.glob(".*.staging-*"))

    remote = {
        "encoder.int8.onnx": {"size": len(payload), "sha256": "0" * 64},
    }
    mod, models_dir = _fake_models_env(
        monkeypatch, tmp_path, {"encoder.int8.onnx": payload}, remote)
    target = models_dir / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
    assert mod.download("parakeet", models_dir) == 1
    assert not target.exists()


def test_download_models_offline_metadata_and_missing_marker(monkeypatch, tmp_path):
    mod, models_dir = _fake_models_env(
        monkeypatch, tmp_path,
        {"encoder.int8.onnx": b"weights", "tokens.txt": b"t"},
        remote=None)
    target = models_dir / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
    assert mod.download("parakeet", models_dir) == 0
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["files"]["encoder.int8.onnx"]["sha256"] == hashlib.sha256(b"weights").hexdigest()
    assert mod.is_present("parakeet", models_dir) is True

    mod, models_dir = _fake_models_env(
        monkeypatch, tmp_path / "missing", {"tokens.txt": b"t"}, remote=None)
    assert mod.download("parakeet", models_dir) == 1
    assert not (models_dir / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8").exists()


def test_download_models_legacy_marker_and_default_parakeet(monkeypatch, tmp_path):
    mod = _load_models()
    models_dir = tmp_path / "models"
    target = models_dir / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
    target.mkdir(parents=True)
    assert mod.is_present("parakeet", models_dir) is False
    (target / "encoder.int8.onnx").write_bytes(b"weights")
    assert mod.is_present("parakeet", models_dir) is True  # legacy install
    assert mod.MODELS["parakeet"]["marker"] == "encoder.int8.onnx"
    called = []
    monkeypatch.setattr(mod, "download", lambda model, models_dir: called.append(model) or 0)
    assert mod.main(["--models-dir", str(tmp_path / "out")]) == 0
    assert called == ["parakeet"]
