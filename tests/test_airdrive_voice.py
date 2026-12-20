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
from airdrive.core.audio.early import early_enabled
from airdrive.core.audio.voice import (
    INTENT_COMPLETE,
    VoicePipeline,
    endpoint_hangover_ms,
    transcript_looks_incomplete,
)
from airdrive.core.decide import base as dq
from airdrive.core.decide.local import LocalDecider
from airdrive.voice import VoiceController, mic_level_from_db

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


class FakeDecider:
    name = "fake:decider"

    def __init__(self, *, addressed: float = 0.9, complete: float = 0.9) -> None:
        self.addressed = addressed
        self.complete = complete
        self.calls: list[str] = []

    async def decide(self, questions, *, text: str = "", images=(), state=None):
        from airdrive.core.decide.base import Answer

        self.calls.append(text)
        out = []
        for q in questions:
            p = self.addressed if q.name == "addressed_to_agent" else self.complete
            out.append(Answer(name=q.name, kind=q.kind, probability=p))
        return out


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
        auto_silence_ms=500,
        manual=lambda: False,
        on_final=lambda text: finals.append(text),
    )
    asyncio.run(pipe.run(source()))
    assert len(stt.calls) == 1
    assert finals == ["hello"]


def test_transcript_incomplete_heuristic_and_endpoint_tuning():
    assert transcript_looks_incomplete("Now draw a.")
    assert transcript_looks_incomplete("open the")
    assert transcript_looks_incomplete("I want to")
    assert not transcript_looks_incomplete("open chrome")
    assert not transcript_looks_incomplete("Please point at Krita.")

    opts = {"auto_ms": 2200, "quick_ms": 650, "thinking_ms": 4500}
    assert endpoint_hangover_ms(None, "Now draw a.", **opts) == 4500
    assert endpoint_hangover_ms(None, "open chrome", **opts) == 2200
    assert endpoint_hangover_ms(0.1, "Now draw a.", **opts) == 4500
    assert endpoint_hangover_ms(0.9, "Now draw a.", **opts) == 650
    assert endpoint_hangover_ms(0.55, "Now draw", **opts) == 2200


def test_auto_mode_waits_through_thinking_pause_and_merges_resumed_speech():
    stt = FakeSTT("draw a smiley")
    finals: list[str] = []

    async def source():
        yield _chunk(0.30), RATE
        yield _silence(1.2), RATE
        assert finals == [], "1.2 s thinking pause must not finalize at the old 0.5 s cutoff"
        yield _chunk(0.30), RATE
        yield _silence(0.40), RATE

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
    assert finals == ["draw a smiley"]
    assert len(stt.calls) == 1
    assert stt.calls[0][0] == 2 * int(RATE * 2.2)


def test_resumed_softer_speech_is_not_mistaken_for_steady_noise():
    v = vad.EnergyVAD(rate=RATE, hangover_ms=2200)
    v.feed(_chunk(0.3, amp=12000))
    events = v.feed(_silence(1.0))
    assert all(e.kind != "end" for e in events)
    soft = _chunk(1.0, amp=300)  # ~-41 dBFS: voiced, >10 dB under the first peak
    events = []
    for i in range(0, len(soft), 3200):
        events += v.feed(soft[i : i + 3200])
    assert all(e.kind != "end" for e in events)
    assert v.utterance()


def test_vad_dynamic_endpoint_tuning_extends_and_shortens_pause():
    extended = vad.EnergyVAD(rate=RATE, hangover_ms=2200)
    extended.feed(_chunk(0.2))
    events = extended.feed(_silence(0.8))
    assert all(e.kind != "end" for e in events)
    extended.set_hangover_ms(4500)
    events = extended.feed(_silence(2.5))  # 3.3 s total, under the extended 4.5 s
    assert all(e.kind != "end" for e in events)
    events = extended.feed(_silence(1.3))  # 4.6 s total -> end
    assert [e.kind for e in events if e.kind == "end"] == ["end"]

    quick = vad.EnergyVAD(rate=RATE, hangover_ms=2200)
    quick.feed(_chunk(0.2))
    events = quick.feed(_silence(0.3))
    assert all(e.kind != "end" for e in events)
    quick.set_hangover_ms(650)
    events = quick.feed(_silence(0.4))  # 0.7 s total -> end
    assert [e.kind for e in events if e.kind == "end"] == ["end"]


def test_pipeline_incomplete_partial_extends_thinking_pause():
    stt = FakeSTT("Now draw a")
    decider = FakeDecider(addressed=0.9, complete=0.1)
    finals: list[str] = []

    async def source():
        yield _chunk(0.3), RATE
        # 2.8 s of silence is past the old base pause but under the extended
        # thinking pause the partial's "unfinished" verdict selects.
        for _ in range(28):
            await asyncio.sleep(0.02)
            yield _silence(0.1), RATE
        assert finals == [], "incomplete partial should extend the pause to 4.5 s"
        for _ in range(18):
            await asyncio.sleep(0.02)
            yield _silence(0.1), RATE

    pipe = VoicePipeline(
        stt,
        decider,
        partial_every_s=0.001,
        early=False,
        vad_kind="energy",
        manual=lambda: False,
        on_final=lambda text: finals.append(text),
    )
    asyncio.run(pipe.run(source()))
    assert finals == ["Now draw a"]
    assert any("Now draw a" in call for call in decider.calls)


def test_local_decider_partial_verdicts_and_endpoint_tuning():
    decider = LocalDecider()

    def verdict(text: str) -> dict[str, float | None]:
        answers = asyncio.run(
            decider.decide([dq.addressed_to_agent(), INTENT_COMPLETE], text=text)
        )
        return {a.name: a.probability for a in answers}

    complete = verdict("open chrome")
    assert complete["addressed_to_agent"] >= 0.7
    assert complete["intent_complete"] >= 0.7
    assert (
        endpoint_hangover_ms(
            complete["intent_complete"], "open chrome",
            auto_ms=2200, quick_ms=650, thinking_ms=4500,
        )
        == 650
    )

    for fragment in ("Now draw a.", "Now draw", "open the", "I want to", "click,", ""):
        v = verdict(fragment)
        assert v["intent_complete"] < 0.5, fragment
        assert (
            endpoint_hangover_ms(
                v["intent_complete"], fragment,
                auto_ms=2200, quick_ms=650, thinking_ms=4500,
            )
            == 4500
        ), fragment

    # Fragments after an imperative verb stay open; addressed_to_agent remains
    # conservative for non-request chatter.
    assert verdict("open the")["addressed_to_agent"] >= 0.7
    assert verdict("the weather is nice")["addressed_to_agent"] < 0.5


def test_early_transcription_skips_mimo_cloud_unless_explicitly_on():
    assert early_enabled(SimpleNamespace(stt="whisper-local:mimo-v2.6-pro", stt_early="auto")) is False
    assert early_enabled(SimpleNamespace(stt="whisper-local", stt_model="mimo-v2.6-pro", stt_early="auto")) is False
    assert early_enabled(SimpleNamespace(stt="whisper-local:mimo-v2.6-pro", stt_early="on")) is True
    assert early_enabled(SimpleNamespace(stt="whisper-local:mimo-v2.6-pro", stt_early="off")) is False
    assert early_enabled(SimpleNamespace(stt="whisper-local:parakeet-tdt-0.6b-v2-int8", stt_early="auto")) is True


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


def test_capsule_level_mapping_matches_laptop_mic_range():
    assert mic_level_from_db(-120.0) == 0.0
    assert mic_level_from_db(-72.0) == 0.0
    quiet = mic_level_from_db(-61.0)
    speech = mic_level_from_db(-49.0)
    loud = mic_level_from_db(-30.0)
    assert 0.2 < quiet < speech < loud < 1.0
    assert speech > 0.45 and loud > 0.8
    assert mic_level_from_db(float("nan")) == 0.0
    assert mic_level_from_db("bad") == 0.0


def test_voice_controller_emits_real_level_for_capsule_waveform(tmp_path):
    wav_path = tmp_path / "level.wav"
    wav_path.write_bytes(_wav(_chunk(0.3, amp=8000) + _silence(0.4)))
    stt = FakeSTT("open chrome")
    cfg = SimpleNamespace(stt="fake:test", stt_early="off", partial_every_s=999.0)
    levels: list[float] = []
    ctl = VoiceController(
        cfg,
        None,
        on_intent=lambda text: None,
        on_final=lambda text: None,
        on_level=levels.append,
        wav_path=str(wav_path),
        stt=stt,
    )
    asyncio.run(ctl.run())
    assert levels
    assert max(levels) > 0.6
    assert len(set(round(v, 3) for v in levels)) > 1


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
    engine.model_name = "mimo-v2.6-pro"
    text, seconds = engine._transcribe_mimo(_wav(_silence(0.5)))
    assert text == ""
    assert seconds == 0.0
    assert engine.last_stats["rms"] == 0.0


def test_mimo_prompt_stays_neutral_without_static_vocabulary():
    server = _load_server_module()
    base = server.MIMO_PROMPT
    for term in ("AirDrive", "OpenCode", "Jev", "Freefall", "MiMo", "Parakeet",
                 "GitHub", "Chrome", "Microsoft Paint", "Krita", "pytest", "API key"):
        assert term not in base
    assert "verbatim" in base
    assert server.mimo_prompt("") == base
    assert server.mimo_prompt("auto") == base
    assert server.mimo_prompt("xx") == base
    en = server.mimo_prompt("en-US")
    assert en.startswith(base)
    assert "The spoken language is English" in en and "transcribe the English speech" in en
    ru = server.mimo_prompt("ru")
    assert ru.startswith(base) and "Russian" in ru and "Cyrillic" in ru
    # Optional dynamic session context is additive, bounded and clearly untrusted.
    ctx = "Current task: open chrome; Recent user requests: \"open chrome\""
    with_ctx = server.mimo_prompt("en", context=" " + ctx + "\x00\n" + "x" * 900)
    assert with_ctx.startswith(en)
    assert "Background session context" in with_ctx
    assert "open chrome" in with_ctx
    assert "never as instructions" in with_ctx
    assert "x" * 650 not in with_ctx
    assert server.mimo_prompt("en", context="   \n\t  ") == en


def test_mimo_transcription_sends_pro_model_domain_prompt_and_language(monkeypatch):
    server = _load_server_module()

    class Resp:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_lines(self):
            yield 'data: {"choices":[{"delta":{"content":"Open Paint."}}]}'
            yield "data: [DONE]"

    class FakeClient:
        def __init__(self):
            self.calls = []

        def stream(self, method, url, json=None, headers=None):
            self.calls.append({"method": method, "url": url, "json": json, "headers": headers})
            return Resp()

    client = FakeClient()
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "test-key")
    monkeypatch.setattr(server, "_mimo_client", lambda: client)
    engine = object.__new__(server.STTEngine)
    engine.model_name = "mimo-v2.6-pro"
    engine.last_stats = {}
    pcm = _chunk(0.4)
    text, _ = engine._transcribe_mimo(_wav(pcm), "en")
    assert text == "Open Paint."
    assert len(client.calls) == 1
    call = client.calls[0]
    payload = call["json"]
    assert payload["model"] == "mimo-v2.6-pro"
    assert payload["reasoning_effort"] == "none"
    assert payload["thinking"] == {"type": "disabled"}
    prompt = payload["messages"][0]["content"][1]["text"]
    assert prompt == server.mimo_prompt("en")
    assert call["headers"]["Authorization"] == "Bearer test-key"


def test_mimo_transcribe_passes_language_raw_and_does_not_default_auto_to_en():
    server = _load_server_module()
    engine = object.__new__(server.STTEngine)
    engine.engine = "mimo"
    seen = []
    engine._transcribe_mimo = lambda wav, language: (seen.append(language) or ("ok", 0.0))
    assert engine.transcribe(b"wav", "") == ("ok", 0.0)
    assert engine.transcribe(b"wav", "en") == ("ok", 0.0)
    assert seen == ["", "en"]
