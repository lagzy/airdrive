"""R7 muted-audio draining / push-to-talk release and R9 voice cancellation."""
from __future__ import annotations

import asyncio
import math
import struct
from types import SimpleNamespace

import pytest

import airdrive.voice as voice_mod
import airdrive.core.audio.voice as pipeline_mod
from airdrive.core.audio.vad import EnergyVAD
from airdrive.core.audio.voice import VoicePipeline
from airdrive.core.decide.base import Answer
from airdrive.voice import VoiceController

RATE = 16000


def _chunk(seconds: float, *, amp: int = 8000, freq: float = 220.0) -> bytes:
    n = max(1, int(RATE * seconds))
    return b"".join(
        struct.pack("<h", int(amp * math.sin(2.0 * math.pi * freq * i / RATE)))
        for i in range(n)
    )


def _silence(seconds: float) -> bytes:
    return b"\x00\x00" * max(1, int(RATE * seconds))


async def _wait_until(predicate, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition was not reached in time")
        await asyncio.sleep(0.01)


class Feed:
    """Controllable async audio source; send() returns once the pump queued it."""

    def __init__(self) -> None:
        self.q: asyncio.Queue = asyncio.Queue()
        self.resumed = asyncio.Event()

    def source(self):
        return self._gen()

    async def _gen(self):
        while True:
            item = await self.q.get()
            if item is None:
                return
            yield item
            self.resumed.set()

    async def send(self, item) -> None:
        self.resumed.clear()
        self.q.put_nowait(item)
        await self.resumed.wait()

    def close(self) -> None:
        self.q.put_nowait(None)


def _patch_energy_vad(monkeypatch) -> None:
    def make(kind, rate, hangover_ms=None):
        return EnergyVAD(rate=rate, hangover_ms=400)

    monkeypatch.setattr(pipeline_mod, "make_vad", make)


def _patch_source(monkeypatch, feed: Feed) -> None:
    monkeypatch.setattr(
        voice_mod,
        "wav_chunks",
        lambda path, realtime=True: feed.source(),
    )


def _controller(cfg, stt, **kwargs) -> VoiceController:
    kwargs.setdefault("on_intent", lambda text: None)
    kwargs.setdefault("on_final", lambda text: None)
    return VoiceController(
        cfg, None, wav_path="test.wav", stt=stt, **kwargs
    )


class GatedSTT:
    name = "fake:gated"

    def __init__(self, *, block_first: bool = True) -> None:
        self.calls: list[tuple[bytes, int]] = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.block_first = block_first

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        idx = len(self.calls)
        self.calls.append((pcm, rate))
        if idx == 0 and self.block_first:
            self.started.set()
            await self.release.wait()
        return f"utterance {idx}"


def test_muted_controller_drains_queued_audio_and_keeps_auto_talk(monkeypatch):
    """Pre-mute audio queued behind an in-flight STT call is never transcribed."""

    async def run() -> None:
        feed = Feed()
        _patch_energy_vad(monkeypatch)
        _patch_source(monkeypatch, feed)
        stt = GatedSTT()
        finals: list[str] = []
        intents: list[str] = []
        holder: dict[str, VoiceController] = {}

        def on_final(text: str) -> None:
            finals.append(text)
            # The first utterance is already finalized; mute before the pump's
            # queued pre-mute audio is consumed by the next utterance.
            if len(finals) == 1:
                holder["ctl"].set_muted(True)

        cfg = SimpleNamespace(stt="fake:test", stt_early="off", partial_every_s=999.0)
        ctl = _controller(
            cfg, stt, on_final=on_final, on_intent=intents.append
        )
        holder["ctl"] = ctl
        task = asyncio.create_task(ctl.run())
        speech = _chunk(0.3)
        silence = _silence(0.6)
        try:
            # First auto-talk utterance ends in silence and blocks in final STT.
            await feed.send((speech, RATE))
            await feed.send((speech, RATE))
            await feed.send((silence, RATE))
            await asyncio.wait_for(stt.started.wait(), 2.0)

            # Queue a second utterance while the pipeline is still busy, then
            # let the first final emit and mute in its on_final callback.
            await feed.send((speech, RATE))
            await feed.send((silence, RATE))
            stt.release.set()
            await _wait_until(lambda: len(finals) == 1)
            assert finals == ["utterance 0"]
            await asyncio.sleep(0.05)  # let the drain/skip path run
            assert len(stt.calls) == 1, "queued pre-mute audio reached STT after mute"

            # Unmuting accepts new auto-talk speech without draining it.
            ctl.set_muted(False)
            await feed.send((speech, RATE))
            await feed.send((silence, RATE))
            await _wait_until(lambda: len(finals) == 2)
            assert finals == ["utterance 0", "utterance 1"]
            assert intents == ["utterance 0", "utterance 1"]
            assert len(stt.calls) == 2
            # The new utterance only contains its own speech + silence.
            assert len(stt.calls[1][0]) == len(speech) + len(silence)
        finally:
            feed.close()
            await asyncio.wait_for(task, 2.0)

    asyncio.run(run())


def test_mute_invalidates_buffered_pipeline_audio_but_ptt_release_finalizes(monkeypatch):
    """Muting drops the VAD buffer; a later PTT release still finalizes the new hold."""

    class LenSTT:
        name = "fake:len"

        def __init__(self) -> None:
            self.calls: list[int] = []

        async def transcribe(self, pcm: bytes, rate: int) -> str:
            self.calls.append(len(pcm))
            return "new command" if len(pcm) <= len(new_speech) else "old speech"

    async def run() -> None:
        nonlocal new_speech
        feed = Feed()
        _patch_source(monkeypatch, feed)
        stt = LenSTT()
        new_speech = _chunk(0.2)
        finals: list[str] = []
        partials: list[str] = []
        partial_seen = asyncio.Event()
        cfg = SimpleNamespace(stt="fake:test", stt_early="off", partial_every_s=0.001)
        ctl = _controller(
            cfg,
            stt,
            manual=lambda: True,
            on_intent=lambda text: None,
            on_final=finals.append,
            on_partial=lambda text: (partials.append(text), partial_seen.set()),
        )
        task = asyncio.create_task(ctl.run())
        try:
            old_hold = _chunk(0.3) + _chunk(0.25)
            await feed.send((_chunk(0.3), RATE))
            await asyncio.sleep(0.02)
            await feed.send((_chunk(0.25), RATE))
            await asyncio.wait_for(partial_seen.wait(), 2.0)
            assert partials == ["old speech"]

            # Plain mute (no flush) with an active PTT buffer and no new chunks.
            ctl.set_muted(True)
            ctl.set_muted(False)

            # New hold: pre-mute buffer must be gone, new audio still works.
            await feed.send((new_speech, RATE))
            await asyncio.sleep(0.02)
            ctl.set_muted(True)
            ctl.flush_now()  # push-to-talk release: preserve + finalize this hold
            await feed.send((_chunk(0.05), RATE))  # triggers the flush sentinel
            await _wait_until(lambda: len(finals) == 1)
            assert finals == ["new command"]
            assert stt.calls == [len(old_hold), len(new_speech)]
        finally:
            feed.close()
            await asyncio.wait_for(task, 2.0)

    new_speech = b""
    asyncio.run(run())


def test_mute_discards_in_flight_final_transcription(monkeypatch):
    """An STT result that lands after the mute must not emit intent/final."""

    async def run() -> None:
        feed = Feed()
        _patch_energy_vad(monkeypatch)
        _patch_source(monkeypatch, feed)
        stt = GatedSTT()
        finals: list[str] = []
        intents: list[str] = []
        cfg = SimpleNamespace(stt="fake:test", stt_early="off", partial_every_s=999.0)
        ctl = _controller(
            cfg, stt, on_final=finals.append, on_intent=intents.append
        )
        task = asyncio.create_task(ctl.run())
        speech = _chunk(0.3)
        silence = _silence(0.6)
        try:
            await feed.send((speech, RATE))
            await feed.send((speech, RATE))
            await feed.send((silence, RATE))
            await asyncio.wait_for(stt.started.wait(), 2.0)

            ctl.set_muted(True)
            stt.release.set()
            await asyncio.sleep(0.05)
            assert finals == [] and intents == []
            assert len(stt.calls) == 1

            # A fresh utterance after unmute is still transcribed normally.
            ctl.set_muted(False)
            await feed.send((speech, RATE))
            await feed.send((silence, RATE))
            await _wait_until(lambda: len(finals) == 1)
            assert finals == ["utterance 1"]
            assert intents == ["utterance 1"]
        finally:
            feed.close()
            await asyncio.wait_for(task, 2.0)

    asyncio.run(run())


def test_mute_suppresses_in_flight_partial_transcription(monkeypatch):
    """A partial STT result that lands after mute is not captioned or acted on."""

    async def run() -> None:
        feed = Feed()
        _patch_source(monkeypatch, feed)
        stt = GatedSTT()
        partials: list[str] = []
        finals: list[str] = []
        cfg = SimpleNamespace(stt="fake:test", stt_early="off", partial_every_s=0.001)
        ctl = _controller(
            cfg,
            stt,
            manual=lambda: True,
            on_partial=partials.append,
            on_final=finals.append,
        )
        task = asyncio.create_task(ctl.run())
        old_hold = _chunk(0.3) + _chunk(0.25)
        new_speech = _chunk(0.2)
        try:
            await feed.send((_chunk(0.3), RATE))
            await asyncio.sleep(0.02)
            await feed.send((_chunk(0.25), RATE))
            await asyncio.wait_for(stt.started.wait(), 2.0)  # partial STT in flight

            ctl.set_muted(True)
            stt.release.set()
            await asyncio.sleep(0.05)
            assert partials == [], "in-flight partial surfaced after mute"

            # New hold after unmute works; the pre-mute buffer is gone.
            ctl.set_muted(False)
            await feed.send((new_speech, RATE))
            await asyncio.sleep(0.02)
            ctl.set_muted(True)
            ctl.flush_now()
            await feed.send((_chunk(0.05), RATE))
            await _wait_until(lambda: len(finals) == 1)
            assert finals == ["utterance 1"]
            assert partials == []
            assert [len(pcm) for pcm, _ in stt.calls] == [len(old_hold), len(new_speech)]
        finally:
            feed.close()
            await asyncio.wait_for(task, 2.0)

    asyncio.run(run())


class PartialBlockingDecider:
    name = "fake:partial-blocking"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.partial_started = asyncio.Event()
        self.partial_release = asyncio.Event()

    async def decide(self, questions, *, text: str = "", images=(), state=None):
        names = [q.name for q in questions]
        self.calls.append(names)
        if len(questions) >= 2:
            self.partial_started.set()
            await self.partial_release.wait()
        return [Answer(name=q.name, kind=q.kind, probability=0.9) for q in questions]


class RecordingSTT:
    name = "fake:recording"

    def __init__(self, reply: str = "open chrome") -> None:
        self.reply = reply
        self.calls: list[bytes] = []

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        self.calls.append(pcm)
        return self.reply


def _partial_and_end_source(decider: PartialBlockingDecider):
    async def source():
        yield _chunk(0.25), RATE
        await asyncio.sleep(0.02)
        yield _chunk(0.25), RATE
        await asyncio.wait_for(decider.partial_started.wait(), 2.0)
        yield _silence(0.25), RATE

    return source()


def test_judge_grace_cancellation_propagates_without_final_transcribe():
    async def run() -> None:
        stt = RecordingSTT()
        decider = PartialBlockingDecider()
        finals: list[str] = []
        intents: list[str] = []
        pipe = VoicePipeline(
            stt,
            decider,
            partial_every_s=0.001,
            min_words_for_intent=2,
            early=False,
            vad_kind="energy",
            auto_silence_ms=150,
            on_intent=intents.append,
            on_final=finals.append,
        )
        task = asyncio.create_task(pipe.run(_partial_and_end_source(decider)))
        await asyncio.wait_for(decider.partial_started.wait(), 2.0)
        await asyncio.sleep(0.05)  # now inside the judge-grace wait
        assert not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finals == [] and intents == []
        assert len(stt.calls) == 1, "cancelled pipeline transcribed the final audio"

    asyncio.run(run())


def test_judge_grace_timeout_falls_back_to_final(monkeypatch):
    monkeypatch.setattr(pipeline_mod, "_JUDGE_GRACE_S", 0.05)

    async def run() -> None:
        stt = RecordingSTT("open chrome")
        decider = PartialBlockingDecider()
        finals: list[str] = []
        intents: list[str] = []
        pipe = VoicePipeline(
            stt,
            decider,
            partial_every_s=0.001,
            min_words_for_intent=2,
            early=False,
            vad_kind="energy",
            auto_silence_ms=150,
            on_intent=intents.append,
            on_final=finals.append,
        )
        await asyncio.wait_for(
            pipe.run(_partial_and_end_source(decider)), 3.0
        )
        # Partial STT awaited first; the grace timeout then falls back to the
        # full final path and emits the transcript.
        assert len(stt.calls) == 2
        assert finals == ["open chrome"]
        assert intents == ["open chrome"]
        assert decider.calls[-1] == ["addressed_to_agent"]

    asyncio.run(run())


def test_partial_callback_exception_does_not_lose_final_transcript():
    async def run() -> None:
        stt = RecordingSTT("open chrome")
        finals: list[str] = []
        intents: list[str] = []
        partials: list[str] = []

        def broken_partial(text: str) -> None:
            partials.append(text)
            raise RuntimeError("ui callback failed")

        async def source():
            yield _chunk(0.25), RATE
            await asyncio.sleep(0.02)
            yield _chunk(0.25), RATE
            await asyncio.sleep(0.05)  # let the partial task fail
            yield _silence(0.25), RATE

        pipe = VoicePipeline(
            stt,
            None,
            partial_every_s=0.001,
            early=False,
            vad_kind="energy",
            auto_silence_ms=150,
            on_intent=intents.append,
            on_final=finals.append,
            on_partial=broken_partial,
        )
        await asyncio.wait_for(pipe.run(source()), 3.0)
        assert partials == ["open chrome"]
        assert finals == ["open chrome"]
        assert intents == ["open chrome"]
        assert len(stt.calls) == 2
    asyncio.run(run())
