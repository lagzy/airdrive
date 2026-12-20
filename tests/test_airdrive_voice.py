"""PTT hold semantics, mic auto-selection, and MIMO silence gating tests."""
from __future__ import annotations

import asyncio
import importlib.util
import math
import struct
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from airdrive.core.audio import sources, vad
from airdrive.core.audio.voice import VoicePipeline
from airdrive.voice import VoiceController

RATE = 16000
CHUNK_MS = 30


def _chunk(seconds: float, *, amp: int = 8000, freq: float = 220.0, phase: int = 0) -> bytes:
    n = max(1, int(RATE * seconds))
    out = bytearray()
    for i in range(n):
        value = int(amp * math.sin(2.0 * math.pi * freq * (phase + i) / RATE))
        out.extend(struct.pack("<h", value))
    return bytes(out)


def _silence(seconds: float) -> bytes:
    return b"\x00\x00" * max(1, int(RATE * seconds))


def _wav(pcm: bytes, rate: int = RATE) -> bytes:
    import io

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


class FakeSTT:
    name = "fake:test"

    def __init__(self, reply: str = "open chrome") -> None:
        self.reply = reply
        self.calls: list[tuple[int, int]] = []

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        self.calls.append((len(pcm), rate))
        return self.reply


def test_hold_vad_never_auto_ends_and_flushes_everything():
    hold = vad.HoldVAD(RATE)
    first = hold.feed(_chunk(0.25))
    assert [e.kind for e in first] == ["start", "speech"]
    together = _chunk(0.25, amp=8000) + _silence(1.5)
    events = hold.feed(together)
    assert [e.kind for e in events] == ["speech"]
    assert hold.utterance() == _chunk(0.25) + together
    final = hold.flush()
    assert [e.kind for e in final] == ["end"]
    assert final[0].pcm == hold_buffer(first, together)
    assert hold.flush() == []
    assert hold.utterance() == b""


def hold_buffer(first_events, rest: bytes) -> bytes:
    # The first feed starts the buffer with the whole 0.25 s first chunk.
    return _chunk(0.25) + rest


def test_pipeline_manual_mode_stays_open_through_pause_until_flush():
    stt = FakeSTT("open chrome")
    finals: list[str] = []
    intents: list[str] = []
    processing: list[bool] = []

    speech = _chunk(0.30)
    pause = _silence(1.2)
    sentinel_calls = {"calls": 0}

    async def source():
        yield speech, RATE
        for _ in range(4):
            yield pause[: RATE // 2 * 2], RATE  # 0.5 s silence chunks while held
        # No end may have fired yet: STT hasn't been called before release.
        assert sentinel_calls["calls"] == 0
        yield b"", RATE
        sentinel_calls["calls"] += 1

    pipe = VoicePipeline(
        stt,
        None,
        partial_every_s=999.0,
        early=False,
        vad_kind="silero",
        manual=lambda: True,
        on_intent=lambda text: intents.append(text),
        on_final=lambda text: finals.append(text),
        on_processing=lambda active: processing.append(active),
    )
    asyncio.run(pipe.run(source()))
    assert stt.calls == [(len(speech) + 4 * (RATE // 2 * 2), RATE)]
    assert intents == ["open chrome"]
    assert finals == ["open chrome"]
    assert processing == [True, False]


def test_pipeline_auto_mode_still_auto_ends_on_silence():
    stt = FakeSTT("hello")
    finals: list[str] = []
    chunks = [_chunk(0.2), _silence(0.6)]

    async def source():
        for c in chunks:
            yield c, RATE
        # Auto VAD already finalized on the silence; no release sentinel needed.

    pipe = VoicePipeline(
        stt,
        None,
        partial_every_s=999.0,
        early=False,
        vad_kind="energy",
        manual=lambda: False,
        on_final=lambda text: finals.append(text),
    )
    asyncio.run(pipe.run(source()))
    assert len(stt.calls) == 1
    assert finals == ["hello"]


def test_pipeline_skips_stt_for_silence():
    stt = FakeSTT("hallucinated")
    finals: list[str] = []

    async def source():
        yield _silence(0.4), RATE
        yield b"", RATE

    pipe = VoicePipeline(
        stt,
        None,
        partial_every_s=999.0,
        early=False,
        manual=lambda: True,
        on_final=lambda text: finals.append(text),
    )
    asyncio.run(pipe.run(source()))
    assert stt.calls == []
    assert finals == []


def test_voice_controller_manual_wav_finalizes_once(tmp_path):
    wav_path = tmp_path / "ptt.wav"
    wav_path.write_bytes(_wav(_chunk(0.2) + _silence(0.7)))
    stt = FakeSTT("open chrome")
    cfg = SimpleNamespace(stt="fake:test", stt_early="off", partial_every_s=999.0)
    finals: list[str] = []
    ctl = VoiceController(
        cfg,
        None,
        on_intent=lambda text: None,
        on_final=lambda text: finals.append(text),
        wav_path=str(wav_path),
        stt=stt,
        manual=lambda: True,
    )
    asyncio.run(ctl.run())
    assert finals == ["open chrome"]
    assert len(stt.calls) == 1


def test_pick_input_device_skips_dead_default(monkeypatch):
    class FakeDefault:
        device = (1, 9)

    class FakeSD:
        default = FakeDefault()

        def query_devices(self, idx):
            return {"max_input_channels": 1, "name": f"dev{idx}"}

    def fake_list():
        return [
            sources.InputDevice(1, "Buds", "MME", 1, 44100),
            sources.InputDevice(2, "Built-in", "MME", 2, 48000),
        ]

    monkeypatch.setattr(sources, "_sounddevice", lambda: FakeSD())
    monkeypatch.setattr(sources, "list_input_devices", fake_list)
    monkeypatch.setattr(sources, "_probe_input_alive", lambda sd, idx: idx == 2)
    assert sources.pick_input_device("auto") == 2
    assert sources.pick_input_device("Built-in") == 2
    assert sources.pick_input_device("Buds") == 1
    assert sources.pick_input_device("2") == 2
    assert sources.pick_input_device("missing-device") == 2


def _load_server_module():
    path = Path(__file__).resolve().parents[1] / "services" / "server.py"
    spec = importlib.util.spec_from_file_location("airdrive_services_server_test", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_mimo_preprocess_rejects_silence_and_normalizes_speech(monkeypatch):
    import numpy as np

    server = _load_server_module()
    silent = np.zeros(16000, dtype=np.float32)
    x, info = server.STTEngine._preprocess(silent)
    assert x is None
    assert info["gain"] == 0.0

    tone = 0.02 * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000.0).astype(np.float32)
    x, info = server.STTEngine._preprocess(tone)
    assert x is not None and len(x) > 1000
    assert info["gain"] > 1.0
    assert info["rms"] > 0.05

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "test-key")
    engine = object.__new__(server.STTEngine)
    engine.model_name = "mimo-v2.6-flash"
    text, seconds = engine._transcribe_mimo(_wav(_silence(0.5)))
    assert text == ""
    assert seconds == 0.0
    assert engine.last_stats["rms"] == 0.0
