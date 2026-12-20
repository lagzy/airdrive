"""Speed-critical transport tests: pooled STT/proxy clients and bounded bodies."""
from __future__ import annotations

import asyncio
import importlib.util
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from airdrive.core.audio import stt


def _load_server_module():
    path = Path(__file__).resolve().parents[1] / "services" / "server.py"
    spec = importlib.util.spec_from_file_location("airdrive_services_server_speed_test", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def server():
    return _load_server_module()


class _FakeResponse:
    def __init__(self, text: str = "hello"):
        self.status_code = 200
        self.is_redirect = False
        self.content = b""
        self._text = text

    def json(self):
        return {"text": self._text}


def _fake_async_clients(monkeypatch, *, fail_with: Exception | None = None):
    created = []

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.is_closed = False
            self.post_count = 0
            created.append(self)

        async def post(self, url, **kwargs):
            self.post_count += 1
            if fail_with is not None:
                raise fail_with
            return _FakeResponse()

        async def aclose(self):
            self.is_closed = True

    monkeypatch.setattr(stt.httpx, "AsyncClient", FakeAsyncClient)
    return created


def test_local_whisper_reuses_one_client_within_event_loop(monkeypatch):
    created = _fake_async_clients(monkeypatch)
    whisper = stt.LocalWhisper("whisper-1", "http://127.0.0.1:9/v1/")
    pcm = b"\0\0" * 160

    async def run_two():
        return await whisper.transcribe(pcm, 16000), await whisper.transcribe(pcm, 16000)

    assert asyncio.run(run_two()) == ("hello", "hello")
    assert len(created) == 1
    client = created[0]
    assert client.post_count == 2
    assert client.kwargs["trust_env"] is False
    assert client.kwargs["follow_redirects"] is False
    assert client.kwargs["timeout"] == httpx.Timeout(60.0, connect=2.0)
    assert whisper.last_request == {"model": "whisper-1", "response_format": "json"}
    assert whisper.last_ms >= 0.0
    assert not client.is_closed


def test_local_whisper_replaces_closed_client_and_aclose_is_idempotent(monkeypatch):
    created = _fake_async_clients(monkeypatch)
    whisper = stt.LocalWhisper("whisper-1", "http://127.0.0.1:9009/v1")
    pcm = b"\0\0" * 160

    async def main():
        await whisper.transcribe(pcm, 16000)
        first = whisper._client()
        await whisper.aclose()
        assert first.is_closed
        await whisper.aclose()  # safe to call again
        await whisper.transcribe(pcm, 16000)
        second = whisper._client()
        await whisper.aclose()
        return first, second

    first, second = asyncio.run(main())
    assert first is not second
    assert second.is_closed
    assert len(created) == 2


def test_local_whisper_does_not_reuse_client_from_another_loop(monkeypatch):
    created = _fake_async_clients(monkeypatch)
    whisper = stt.LocalWhisper("whisper-1", "http://127.0.0.1:9010/v1")
    pcm = b"\0\0" * 160

    async def once():
        await whisper.transcribe(pcm, 16000)
        return whisper._client()

    first = asyncio.run(once())
    second = asyncio.run(once())
    assert first is not second
    assert len(created) == 2


def test_local_whisper_transport_error_semantics_unchanged(monkeypatch):
    _fake_async_clients(monkeypatch, fail_with=httpx.ConnectError("refused"))
    whisper = stt.LocalWhisper("whisper-1", "http://127.0.0.1:9011/v1")

    with pytest.raises(stt.LocalSpeechError) as info:
        asyncio.run(whisper.transcribe(b"\0\0" * 160, 16000))

    assert str(info.value) == "No local Whisper server. See Settings."
    assert "No local Whisper server answers at 127.0.0.1:9011 (ConnectError)" in info.value.detail
    assert whisper.last_ms == 0.0


def test_local_whisper_still_rejects_non_loopback_url():
    with pytest.raises(stt.LocalURLError):
        stt.LocalWhisper("whisper-1", "http://example.com/v1")


def test_proxy_client_is_reused_recreated_when_closed_and_thread_safe(monkeypatch, server):
    monkeypatch.setattr(server, "_PROXY_CLIENT", None)
    created = []

    class FakeClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.is_closed = False
            created.append(self)

    monkeypatch.setattr(httpx, "Client", FakeClient)
    first = server._proxy_client()
    second = server._proxy_client()
    assert first is second
    assert len(created) == 1
    assert first.kwargs["timeout"] == httpx.Timeout(300.0, connect=15.0)
    limits = first.kwargs["limits"]
    assert limits.max_connections >= 16
    assert limits.max_keepalive_connections >= 8

    first.is_closed = True
    third = server._proxy_client()
    assert third is not first
    assert len(created) == 2

    monkeypatch.setattr(server, "_PROXY_CLIENT", None)
    with ThreadPoolExecutor(max_workers=8) as pool:
        clients = list(pool.map(lambda _: server._proxy_client(), range(32)))
    assert len({id(c) for c in clients}) == 1


def test_proxy_forward_streams_chunked_through_persistent_client(monkeypatch, server):
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "test-key")

    class FakeStreamResponse:
        status_code = 200
        headers = {"content-type": "text/event-stream"}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def iter_bytes(self):
            yield b"data: 1\n\n"
            yield b""
            yield b"data: 2\n\n"

    class FakeProxyClient:
        def __init__(self):
            self.calls = []
            self.closed = False

        def stream(self, method, url, **kwargs):
            self.calls.append((method, url, kwargs))
            return FakeStreamResponse()

    class FakeHandler:
        path = "/v1/chat/completions"

        def __init__(self):
            self.wfile = io.BytesIO()
            self.status = None
            self.sent_headers = []
            self.json_responses = []

        def send_response(self, code):
            self.status = code

        def send_header(self, key, value):
            self.sent_headers.append((key, value))

        def end_headers(self):
            pass

        def _json(self, code, obj):
            self.json_responses.append((code, obj))

    fake_client = FakeProxyClient()
    monkeypatch.setattr(server, "_proxy_client", lambda: fake_client)
    handler = FakeHandler()
    server.ProxyHandler._forward(handler, "POST", b'{"messages":[{"role":"user","content":"hi"}]}')

    assert fake_client.closed is False
    assert len(fake_client.calls) == 1
    method, url, kwargs = fake_client.calls[0]
    assert method == "POST"
    assert url == server.GO_BASE + "/chat/completions"
    assert kwargs["headers"]["Authorization"] == "Bearer test-key"
    assert "FORMAT LAW" in kwargs["content"].decode()
    assert handler.status == 200
    assert ("Transfer-Encoding", "chunked") in handler.sent_headers
    assert ("Content-Type", "text/event-stream") in handler.sent_headers
    expected = (
        b"%x\r\ndata: 1\n\n\r\n"
        b"%x\r\ndata: 2\n\n\r\n"
        b"0\r\n\r\n"
    ) % (len(b"data: 1\n\n"), len(b"data: 2\n\n"))
    assert handler.wfile.getvalue() == expected


def test_checked_content_length_accepts_only_bounded_ascii_digits(server):
    assert server.checked_content_length({"Content-Length": " 1024 "}, 1024) == 1024
    assert server.checked_content_length({"Content-Length": "0"}, 0) == 0

    for raw in (None, "", "abc", "-1", "+1", "1_0", "1.5", "١٢"):
        headers = {} if raw is None else {"Content-Length": raw}
        with pytest.raises(server.BodySizeError):
            server.checked_content_length(headers, 100)

    with pytest.raises(server.BodySizeError):
        server.checked_content_length({"Content-Length": "101"}, 100)
    with pytest.raises(server.BodySizeError):
        server.checked_content_length({"Content-Length": "9" * 5000}, 100)


def test_read_request_body_rejects_before_reading_and_413_json(server):
    class Unreadable:
        def read(self, n):
            raise AssertionError("the body must not be read when Content-Length is missing or too large")

    class FakeHandler:
        def __init__(self, headers, rfile):
            self.headers = headers
            self.rfile = rfile
            self.close_connection = False
            self.responses = []

        def _json(self, code, obj):
            self.responses.append((code, obj))

    oversized = FakeHandler({"Content-Length": str(server.MAX_STT_BODY + 1)}, Unreadable())
    assert server.read_request_body(oversized, server.MAX_STT_BODY) is None
    assert oversized.close_connection is True
    assert oversized.responses and oversized.responses[0][0] == 413

    missing = FakeHandler({}, Unreadable())
    assert server.read_request_body(missing, server.MAX_STT_BODY) is None
    assert missing.close_connection is True
    assert missing.responses and missing.responses[0][0] == 413

    ok = FakeHandler({"Content-Length": "5"}, io.BytesIO(b"hello"))
    assert server.read_request_body(ok, 5) == b"hello"
    assert ok.close_connection is False
    assert ok.responses == []

    empty = FakeHandler({"Content-Length": "0"}, Unreadable())
    assert server.read_request_body(empty, 5) == b""
    assert empty.responses == []


def test_stt_log_summary_never_logs_transcript_text(server):
    assert server.stt_log_summary("") == "empty"
    text = "open the secret plans"
    summary = server.stt_log_summary(text)
    assert summary == f"chars={len(text)}"
    assert "secret" not in summary
    assert "open" not in summary
