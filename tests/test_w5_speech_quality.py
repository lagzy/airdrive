"""Wave 5 speech quality: auto-talk pre-roll and repair/correction deferral."""

from __future__ import annotations

import asyncio
import math
import struct

from airdrive.core.audio import utterance as ut
from airdrive.core.audio import vad
from airdrive.core.audio.voice import VoicePipeline, endpoint_hangover_ms

RATE = 16000


def _chunk(seconds: float, *, amp: int = 8000, freq: float = 220.0, phase: int = 0) -> bytes:
    n = max(1, int(RATE * seconds))
    return b"".join(
        struct.pack("<h", int(amp * math.sin(2.0 * math.pi * freq * (phase + i) / RATE)))
        for i in range(n)
    )


def _silence(seconds: float) -> bytes:
    return b"\x00\x00" * max(1, int(RATE * seconds))


class FakeSTT:
    name = "fake:repair"

    def __init__(self, reply="open the"):
        self.reply = reply
        self.calls: list[int] = []

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        self.calls.append(len(pcm))
        if callable(self.reply):
            return self.reply(pcm, rate)
        return self.reply


def test_dangling_verb_open_word_and_repair_cue_helpers():
    # Dangling function words and open/verb tails.
    for text, tail in [
        ("open the", "the"),
        ("Now draw a.", "a"),
        ("I want to", "i want to"),
        ("open", "open"),
        ("please open", "open"),
        ("Now draw", "draw"),
        ("open with", "with"),
        ("open chrome or", "or"),
        ("open chrome and", "and"),
    ]:
        assert ut.dangling_tail(text) == tail, text
        assert ut.transcript_looks_incomplete(text), text
    # Normal complete commands must not false-wait.
    for text in [
        "open chrome",
        "open the door",
        "Please point at Krita.",
        "go to the settings page",
        "click the save button",
        "wait 5 seconds",
        "the door is open",
        "stop",
        "undo",
        "actually open chrome",
        "I mean open chrome",
        "",
        "[BLANK_AUDIO]",
    ]:
        assert ut.dangling_tail(text) == "", text
        assert not ut.ends_with_repair_cue(text), text
        assert not ut.transcript_looks_incomplete(text), text
    # Repair cues at the end, including pure-cue transcripts.
    for text in ["actually", "wait", "I mean", "open chrome actually", "hold on", "sorry"]:
        assert ut.ends_with_repair_cue(text), text
        assert ut.transcript_looks_incomplete(text), text
    assert ut.repair_cue_only("wait")
    assert ut.repair_cue_only("actually wait")
    assert not ut.repair_cue_only("open the")


def test_endpoint_hangover_extends_repair_cues_even_when_decider_says_complete():
    opts = dict(auto_ms=2200, quick_ms=650, thinking_ms=4500)
    assert endpoint_hangover_ms(0.99, "actually", **opts) == 4500
    assert endpoint_hangover_ms(0.99, "wait", **opts) == 4500
    assert endpoint_hangover_ms(None, "open the", **opts) == 4500
    # Existing decider override contract for ordinary dangling phrasing stays.
    assert endpoint_hangover_ms(0.9, "Now draw a.", **opts) == 650
    assert endpoint_hangover_ms(None, "open chrome", **opts) == 2200
    assert endpoint_hangover_ms(0.9, "open chrome", **opts) == 650


def test_energy_vad_preroll_keeps_at_least_160ms_before_onset_with_small_chunks():
    v = vad.EnergyVAD(rate=RATE, hangover_ms=400)
    chunk_s = 0.010
    events = []
    # 300 ms silence, 300 ms speech, 600 ms silence, all in 10 ms chunks.
    for _ in range(30):
        events += v.feed(_silence(chunk_s))
    for i in range(30):
        events += v.feed(_chunk(chunk_s, phase=int(i * chunk_s * 220)))
    for _ in range(60):
        events += v.feed(_silence(chunk_s))
    end = [e for e in events if e.kind == "end"]
    assert len(end) == 1
    pcm = end[0].pcm
    # Utterance starts with the pre-roll silence; at least 160 ms precedes speech.
    lead = len(_silence(0.160))
    assert pcm[:lead] == b"\x00" * lead
    assert len(pcm) > lead + len(_chunk(0.100))


def test_auto_talk_complete_command_dispatches_without_repair_wait():
    stt = FakeSTT("open chrome")

    async def source():
        yield _chunk(0.25), RATE
        yield _silence(0.05), RATE
        yield _silence(0.05), RATE  # hangover 100 ms -> end
        assert finals == ["open chrome"], "complete command must not wait for repair pause"
        yield _silence(0.05), RATE

    finals: list[str] = []

    async def run():
        pipe = VoicePipeline(
            stt,
            None,
            partial_every_s=999.0,
            early=False,
            vad_kind="energy",
            manual=lambda: False,
            auto_silence_ms=100,
            repair_silence_ms=5000,
            on_final=lambda text: finals.append(text),
        )
        await pipe.run(source())

    asyncio.run(run())
    assert finals == ["open chrome"]


def test_auto_talk_repair_cue_defers_then_dispatches_after_bounded_pause():
    stt = FakeSTT("open the")
    finals: list[str] = []
    intents: list[str] = []

    async def source():
        yield _chunk(0.25), RATE
        yield _silence(0.05), RATE
        yield _silence(0.05), RATE  # end + first 50 ms of repair quiet
        assert finals == []
        yield _silence(0.05), RATE  # 100 ms < 200 ms repair pause
        assert finals == []
        yield _silence(0.05), RATE  # 150 ms < 200 ms
        assert finals == []
        yield _silence(0.05), RATE  # 200 ms -> bounded wait elapsed
        assert finals == ["open the"]
        assert intents == ["open the"]
        yield _silence(0.05), RATE
        assert finals == ["open the"]

    async def run():
        pipe = VoicePipeline(
            stt,
            None,
            partial_every_s=999.0,
            early=False,
            vad_kind="energy",
            manual=lambda: False,
            auto_silence_ms=100,
            repair_silence_ms=200,
            on_intent=intents.append,
            on_final=finals.append,
        )
        await pipe.run(source())

    asyncio.run(run())
    assert finals == ["open the"]
    assert intents == ["open the"]


def test_auto_talk_continuation_merges_before_dispatch():
    def reply(pcm: bytes, rate: int) -> str:
        return "open the" if len(pcm) < 13000 else "settings page"

    stt = FakeSTT(reply)
    finals: list[str] = []
    intents: list[str] = []

    async def source():
        yield _chunk(0.25), RATE
        yield _silence(0.05), RATE
        yield _silence(0.05), RATE  # end of "open the" -> deferred
        assert finals == []
        yield _silence(0.05), RATE
        yield _silence(0.05), RATE  # 150 ms quiet < 300 ms pause
        assert finals == []
        yield _chunk(0.25), RATE  # continuation "settings page"
        yield _silence(0.05), RATE
        yield _silence(0.05), RATE  # end of continuation -> combined dispatch
        assert finals == ["open the settings page"], finals
        assert intents == ["open the settings page"], intents
        yield _silence(0.05), RATE

    async def run():
        pipe = VoicePipeline(
            stt,
            None,
            partial_every_s=999.0,
            early=False,
            vad_kind="energy",
            manual=lambda: False,
            auto_silence_ms=100,
            repair_silence_ms=300,
            on_intent=intents.append,
            on_final=finals.append,
        )
        await pipe.run(source())

    asyncio.run(run())
    assert finals == ["open the settings page"]
    assert intents == ["open the settings page"]


def test_auto_talk_repair_extensions_are_bounded():
    stt = FakeSTT("and")
    finals: list[str] = []

    async def source():
        for i in range(3):
            yield _chunk(0.25), RATE
            yield _silence(0.05), RATE
            yield _silence(0.05), RATE  # end of this utterance
            if i < 2:
                assert finals == [], f"extension {i + 1} must still be deferred"
            else:
                assert finals == ["and and and"], finals

    async def run():
        pipe = VoicePipeline(
            stt,
            None,
            partial_every_s=999.0,
            early=False,
            vad_kind="energy",
            manual=lambda: False,
            auto_silence_ms=100,
            repair_silence_ms=5000,
            repair_max_extensions=2,
            on_final=finals.append,
        )
        await pipe.run(source())

    asyncio.run(run())
    assert finals == ["and and and"]


def test_ptt_release_finalizes_dangling_transcript_promptly():
    stt = FakeSTT("open the")
    finals: list[str] = []
    intents: list[str] = []

    async def source():
        yield _chunk(0.25), RATE
        yield b"", RATE  # explicit push-to-talk release sentinel
        await asyncio.sleep(0)
        assert finals == ["open the"], "PTT release must not defer"
        assert intents == ["open the"]

    async def run():
        pipe = VoicePipeline(
            stt,
            None,
            partial_every_s=999.0,
            early=False,
            vad_kind="energy",
            manual=lambda: True,
            repair_silence_ms=5000,
            on_intent=intents.append,
            on_final=finals.append,
        )
        await pipe.run(source())

    asyncio.run(run())
    assert finals == ["open the"]
    assert intents == ["open the"]
