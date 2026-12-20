"""Wave 1 voice: fast_stop, PTT pre-roll/tail and streaming/priority STT."""
from __future__ import annotations

import array
import asyncio
import math
import struct
from types import SimpleNamespace

import pytest

import airdrive.voice as voice_mod
from airdrive.core.audio.voice import VoicePipeline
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


def _peak(pcm: bytes) -> int:
    s = array.array("h")
    s.frombytes(pcm[: len(pcm) // 2 * 2])
    return max((abs(x) for x in s), default=0)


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


def _controller(cfg, stt, **kwargs) -> VoiceController:
    kwargs.setdefault("on_intent", lambda text: None)
    kwargs.setdefault("on_final", lambda text: None)
    return VoiceController(cfg, None, wav_path="test.wav", stt=stt, **kwargs)


# --------------------------------------------------------------- fast_stop
class AmpSTT:
    name = "fake:amp"

    def __init__(self) -> None:
        self.calls: list[bytes] = []

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        self.calls.append(pcm)
        return "stop" if _peak(pcm) < 5000 else "open chrome"


class RecordingDecider:
    name = "fake:recording-decider"

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def decide(self, questions, *, text: str = "", images=(), state=None):
        from airdrive.core.decide.base import Answer

        self.calls.append(text)
        return [Answer(name=q.name, kind=q.kind, probability=0.9) for q in questions]


def test_fast_stop_fires_before_min_words_and_suppresses_intent_final():
    async def run() -> None:
        stt = AmpSTT()
        decider = RecordingDecider()
        fast_seen: list[str] = []
        intents: list[str] = []
        finals: list[str] = []
        partials: list[str] = []
        processing: list[bool] = []

        def fast_stop(text: str) -> bool:
            fast_seen.append(text)
            return text == "stop"

        async def source():
            yield _chunk(0.15, amp=2000), RATE  # utterance 1: "stop"
            await asyncio.sleep(0.01)
            yield _chunk(0.15, amp=2000), RATE
            await asyncio.sleep(0.05)
            yield b"", RATE
            await asyncio.sleep(0.02)
            yield _chunk(0.15, amp=9000), RATE  # utterance 2: "open chrome"
            await asyncio.sleep(0.01)
            yield _chunk(0.15, amp=9000), RATE
            await asyncio.sleep(0.05)
            yield b"", RATE

        pipe = VoicePipeline(
            stt,
            decider,
            partial_every_s=0.0,
            min_words_for_intent=99,  # fast_stop must run before this gate
            early=False,
            manual=lambda: True,
            fast_stop=fast_stop,
            on_intent=intents.append,
            on_final=finals.append,
            on_partial=partials.append,
            on_processing=processing.append,
        )
        await asyncio.wait_for(pipe.run(source()), 3.0)

        assert fast_seen[0] == "stop"
        assert intents == ["open chrome"]
        assert finals == ["open chrome"]
        assert decider.calls == ["open chrome"]
        assert partials[0] == "stop"  # live caption; no intent/final for stopped speech
        assert processing == [True, False]  # only the second utterance finalized

    asyncio.run(run())


def test_fast_stop_false_or_raising_falls_back_to_normal_path():
    for mode in ("false", "raise"):
        async def run() -> None:
            def fast_stop(text: str) -> bool:
                if mode == "raise":
                    raise RuntimeError("parser down")
                return False

            async def source():
                yield _chunk(0.15, amp=9000), RATE
                await asyncio.sleep(0.01)
                yield _chunk(0.15, amp=9000), RATE
                await asyncio.sleep(0.05)
                yield b"", RATE

            intents: list[str] = []
            finals: list[str] = []
            pipe = VoicePipeline(
                AmpSTT(),
                None,
                partial_every_s=0.0,
                min_words_for_intent=1,
                early=False,
                manual=lambda: True,
                fast_stop=fast_stop,
                on_intent=intents.append,
                on_final=finals.append,
            )
            await asyncio.wait_for(pipe.run(source()), 3.0)
            assert intents == ["open chrome"]
            assert finals == ["open chrome"]

        asyncio.run(run())


def test_voice_controller_forwards_fast_stop():
    called = lambda text: True  # noqa: E731
    cfg = SimpleNamespace(stt="fake:test", stt_early="off", partial_every_s=1.0)
    ctl = VoiceController(
        cfg,
        None,
        on_intent=lambda text: None,
        on_final=lambda text: None,
        fast_stop=called,
    )
    pipe = ctl._make_pipeline(AmpSTT())
    assert pipe.fast_stop is called


class IgnoreDecider:
    name = "fake:ignore"

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def decide(self, questions, *, text: str = "", images=(), state=None):
        from airdrive.core.decide.base import Answer

        self.calls.append(text)
        return [Answer(name=q.name, kind=q.kind, probability=0.05) for q in questions]


class FinalOnlyStopSTT:
    """Final streams the caption directly; no partial is ever scheduled."""

    name = "fake:final-stop"

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        return "stop"

    async def transcribe_stream(
        self,
        pcm: bytes,
        rate: int,
        *,
        on_partial=None,
        priority: str = "final",
        utterance_id: str = "",
        partial_seq: int = 0,
    ):
        if on_partial is not None:
            on_partial("stop")
        return "stop"


def test_final_stop_fires_before_decider_when_no_partial_stop():
    async def run() -> None:
        decider = IgnoreDecider()
        fast_seen: list[str] = []
        intents: list[str] = []
        finals: list[str] = []
        partials: list[str] = []

        def fast_stop(text: str) -> bool:
            fast_seen.append(text)
            return text == "stop"

        async def source():
            yield _chunk(0.15, amp=9000), RATE
            await asyncio.sleep(0.01)
            yield _chunk(0.15, amp=9000), RATE
            await asyncio.sleep(0.05)
            yield b"", RATE

        pipe = VoicePipeline(
            FinalOnlyStopSTT(),
            decider,
            partial_every_s=99.0,
            early=False,
            manual=lambda: True,
            fast_stop=fast_stop,
            on_intent=intents.append,
            on_final=finals.append,
            on_partial=partials.append,
        )
        await asyncio.wait_for(pipe.run(source()), 3.0)

        assert fast_seen == ["stop"]
        assert decider.calls == []  # stop bypasses the addressed decider
        assert intents == [] and finals == []
        assert partials == ["stop"]  # streamed caption still reaches the UI
        assert "stop" in [ev.kind for ev in pipe.events]

    asyncio.run(run())


# ------------------------------------------------------- streaming / priority
class StreamSTT:
    name = "fake:stream"

    def __init__(self) -> None:
        self.stream_calls: list[tuple[str, str, int]] = []
        self.priority_calls: list[tuple[str, str, int]] = []
        self.transcribe_calls = 0

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        self.transcribe_calls += 1
        raise AssertionError("transcribe() should not be used when streaming exists")

    async def transcribe_stream(
        self,
        pcm: bytes,
        rate: int,
        *,
        on_partial=None,
        priority: str = "final",
        utterance_id: str = "",
        partial_seq: int = 0,
    ):
        self.stream_calls.append((priority, utterance_id, partial_seq))
        if on_partial is not None:
            on_partial("open")
            on_partial("open chrome")
        return "open chrome"

    async def transcribe_with_priority(
        self,
        pcm: bytes,
        rate: int,
        *,
        priority: str = "final",
        utterance_id: str = "",
        partial_seq: int = 0,
    ):
        self.priority_calls.append((priority, utterance_id, partial_seq))
        return "open chrome"


def test_pipeline_streams_partial_and_final_captions_with_monotonic_seq():
    async def run() -> None:
        stt = StreamSTT()
        partials: list[str] = []
        finals: list[str] = []
        intents: list[str] = []

        async def source():
            yield _chunk(0.15), RATE
            await asyncio.sleep(0.01)
            yield _chunk(0.15), RATE
            await asyncio.sleep(0.05)
            yield _chunk(0.15), RATE
            await asyncio.sleep(0.05)
            yield b"", RATE

        pipe = VoicePipeline(
            stt,
            None,
            partial_every_s=0.0,
            min_words_for_intent=99,
            early=False,
            manual=lambda: True,
            on_intent=intents.append,
            on_final=finals.append,
            on_partial=partials.append,
        )
        await asyncio.wait_for(pipe.run(source()), 3.0)

        prios = [call[0] for call in stt.stream_calls]
        assert "partial" in prios and prios[-1] == "final"
        assert stt.priority_calls == []
        assert stt.transcribe_calls == 0
        ids = {call[1] for call in stt.stream_calls}
        assert len(ids) == 1
        run_prefix, suffix = next(iter(ids)).rsplit(":", 1)
        assert run_prefix and suffix == "1"
        seqs = [call[2] for call in stt.stream_calls]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
        assert "open" in partials and "open chrome" in partials
        assert intents == ["open chrome"]
        assert finals == ["open chrome"]

    asyncio.run(run())


class PrioritySTT:
    name = "fake:priority"

    def __init__(self) -> None:
        self.priority_calls: list[tuple[str, str, int]] = []
        self.transcribe_calls = 0

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        self.transcribe_calls += 1
        raise AssertionError("transcribe() should not be used when priority exists")

    async def transcribe_with_priority(
        self,
        pcm: bytes,
        rate: int,
        *,
        priority: str = "final",
        utterance_id: str = "",
        partial_seq: int = 0,
    ):
        self.priority_calls.append((priority, utterance_id, partial_seq))
        return "open chrome"


def test_pipeline_priority_fallback_uses_partial_and_final_priorities():
    async def run() -> None:
        stt = PrioritySTT()
        finals: list[str] = []

        async def source():
            yield _chunk(0.15), RATE
            await asyncio.sleep(0.01)
            yield _chunk(0.15), RATE
            await asyncio.sleep(0.05)
            yield b"", RATE

        pipe = VoicePipeline(
            stt,
            None,
            partial_every_s=0.0,
            min_words_for_intent=99,
            early=False,
            manual=lambda: True,
            on_final=finals.append,
        )
        await asyncio.wait_for(pipe.run(source()), 3.0)

        prios = [call[0] for call in stt.priority_calls]
        assert prios[0] == "partial" and prios[-1] == "final"
        assert stt.transcribe_calls == 0
        ids = {call[1] for call in stt.priority_calls}
        assert len(ids) == 1
        run_prefix, suffix = next(iter(ids)).rsplit(":", 1)
        assert run_prefix and suffix == "1"
        seqs = [call[2] for call in stt.priority_calls]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
        assert finals == ["open chrome"]

    asyncio.run(run())


def test_pipeline_early_uses_early_priority_and_skips_final():
    async def run() -> None:
        stt = PrioritySTT()
        finals: list[str] = []

        async def source():
            yield _chunk(0.15), RATE
            await asyncio.sleep(0.005)
            yield _chunk(0.15), RATE
            for _ in range(10):  # > 250 ms quiet: early transcription starts
                yield _silence(0.03), RATE
                await asyncio.sleep(0.002)
            await asyncio.sleep(0.05)
            yield b"", RATE

        pipe = VoicePipeline(
            stt,
            None,
            partial_every_s=999.0,
            early=True,
            manual=lambda: True,
            on_final=finals.append,
        )
        await asyncio.wait_for(pipe.run(source()), 3.0)

        assert [call[0] for call in stt.priority_calls] == ["early"]
        run_prefix, suffix = stt.priority_calls[0][1].rsplit(":", 1)
        assert run_prefix and suffix == "1"
        assert stt.transcribe_calls == 0
        assert finals == ["open chrome"]

    asyncio.run(run())


def test_utterance_ids_are_run_scoped_and_shared_across_priorities():
    async def one_run(stt: PrioritySTT) -> list[tuple[str, str, int]]:
        async def source():
            # Utterance 1: partial + final (no long pause for early).
            yield _chunk(0.15), RATE
            await asyncio.sleep(0.01)
            yield _chunk(0.15), RATE
            await asyncio.sleep(0.05)
            yield b"", RATE
            await asyncio.sleep(0.02)
            # Utterance 2: partial + early (quiet pause starts early STT).
            yield _chunk(0.15), RATE
            await asyncio.sleep(0.01)
            yield _chunk(0.15), RATE
            for _ in range(10):
                yield _silence(0.03), RATE
                await asyncio.sleep(0.002)
            await asyncio.sleep(0.05)
            yield b"", RATE

        start = len(stt.priority_calls)
        pipe = VoicePipeline(
            stt,
            None,
            partial_every_s=0.0,
            min_words_for_intent=99,
            early=True,
            manual=lambda: True,
            on_final=lambda text: None,
        )
        await asyncio.wait_for(pipe.run(source()), 4.0)
        return stt.priority_calls[start:]

    stt = PrioritySTT()
    first = asyncio.run(one_run(stt))
    second = asyncio.run(one_run(stt))

    first_prefix = None
    by_suffix: dict[str, set[str]] = {}
    for priority, uid, _seq in first:
        assert ":" in uid
        prefix, suffix = uid.rsplit(":", 1)
        if first_prefix is None:
            first_prefix = prefix
        assert prefix == first_prefix, "utterances of one run must share its run id"
        by_suffix.setdefault(suffix, set()).add(priority)
    assert first_prefix
    assert {"partial", "final"} <= by_suffix["1"]
    assert {"partial", "early"} <= by_suffix["2"]

    second_prefixes = {uid.rsplit(":", 1)[0] for _prio, uid, _seq in second}
    assert len(second_prefixes) == 1
    assert next(iter(second_prefixes)) != first_prefix, "restarted pipeline reused IDs"

    seqs = [call[2] for call in first + second]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)


class GatedStreamSTT:
    name = "fake:gated-stream"

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls: list[str] = []

    async def transcribe_stream(
        self,
        pcm: bytes,
        rate: int,
        *,
        on_partial=None,
        priority: str = "final",
        utterance_id: str = "",
        partial_seq: int = 0,
    ):
        self.calls.append(priority)
        if priority == "partial":
            if on_partial is not None:
                on_partial("open")
            self.started.set()
            await self.release.wait()
            if on_partial is not None:
                on_partial("open chrome")  # lands after the mute epoch
            return "open chrome"
        return "open chrome"


def test_streaming_partial_after_mute_never_captions_or_acts():
    async def run() -> None:
        stt = GatedStreamSTT()
        epoch = {"value": 0}
        partials: list[str] = []
        finals: list[str] = []
        intents: list[str] = []

        async def source():
            yield _chunk(0.15), RATE
            await asyncio.sleep(0.01)
            yield _chunk(0.15), RATE
            await asyncio.wait_for(stt.started.wait(), 2.0)
            epoch["value"] += 1  # muted while the partial stream is in flight
            stt.release.set()
            await asyncio.sleep(0.05)
            yield b"", RATE

        pipe = VoicePipeline(
            stt,
            None,
            partial_every_s=0.0,
            min_words_for_intent=1,
            early=False,
            manual=lambda: True,
            discard_epoch=lambda: epoch["value"],
            on_intent=intents.append,
            on_final=finals.append,
            on_partial=partials.append,
        )
        await asyncio.wait_for(pipe.run(source()), 3.0)

        assert partials == ["open"], "post-mute streamed caption surfaced"
        assert intents == [] and finals == []
        assert all(call in {"partial", "final"} for call in stt.calls)

    asyncio.run(run())


class GatedFinalStreamSTT:
    name = "fake:gated-final-stream"

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls: list[str] = []

    async def transcribe_stream(
        self,
        pcm: bytes,
        rate: int,
        *,
        on_partial=None,
        priority: str = "final",
        utterance_id: str = "",
        partial_seq: int = 0,
    ):
        self.calls.append(priority)
        if on_partial is not None:
            on_partial("open")
        self.started.set()
        await self.release.wait()
        if on_partial is not None:
            on_partial("open chrome")  # lands after mute
        return "open chrome"


def test_streaming_final_after_mute_never_captions_or_finalizes():
    async def run() -> None:
        stt = GatedFinalStreamSTT()
        epoch = {"value": 0}
        partials: list[str] = []
        finals: list[str] = []
        intents: list[str] = []

        async def source():
            yield _chunk(0.2), RATE
            await asyncio.sleep(0.01)
            yield _chunk(0.2), RATE
            await asyncio.sleep(0.01)
            yield b"", RATE

        async def mute_mid_final() -> None:
            await asyncio.wait_for(stt.started.wait(), 2.0)
            epoch["value"] += 1
            stt.release.set()

        trigger = asyncio.create_task(mute_mid_final())
        pipe = VoicePipeline(
            stt,
            None,
            partial_every_s=999.0,
            early=False,
            manual=lambda: True,
            discard_epoch=lambda: epoch["value"],
            on_intent=intents.append,
            on_final=finals.append,
            on_partial=partials.append,
        )
        try:
            await asyncio.wait_for(pipe.run(source()), 3.0)
        finally:
            await trigger

        assert partials == ["open"], "post-mute final streamed caption surfaced"
        assert intents == [] and finals == []
        assert stt.calls == ["final"]

    asyncio.run(run())


# ------------------------------------------------------- PTT pre-roll / tail
class CaptureSTT:
    name = "fake:capture"

    def __init__(self) -> None:
        self.calls: list[bytes] = []

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        self.calls.append(pcm)
        return "open chrome"


def test_ptt_preroll_prepends_last_300ms_and_keeps_150ms_tail(monkeypatch):
    async def run() -> None:
        feed = Feed()
        monkeypatch.setattr(
            voice_mod, "wav_chunks", lambda path, realtime=True: feed.source()
        )
        stt = CaptureSTT()
        finals: list[str] = []
        cfg = SimpleNamespace(stt="fake:test", stt_early="off", partial_every_s=999.0)
        ctl = _controller(
            cfg, stt, manual=lambda: True, on_final=finals.append
        )
        task = asyncio.create_task(ctl.run())
        try:
            ctl.set_ptt_held(False, allow_preroll=True)
            ctl.set_muted(True)
            idle: list[bytes] = []
            for i in range(12):  # 360 ms while muted; ring keeps the last 300 ms
                c = _silence(0.03) if i < 2 else _chunk(0.03, amp=3000 + i * 100)
                idle.append(c)
                await feed.send((c, RATE))

            hold = _chunk(0.3, amp=9000)
            ctl.set_ptt_held(True)
            ctl.set_muted(False)
            await feed.send((hold, RATE))
            await asyncio.sleep(0.01)

            tail = [_chunk(0.03, amp=7000 + i * 100) for i in range(5)]
            ctl.set_ptt_held(False, allow_preroll=True)
            ctl.set_muted(True)
            ctl.flush_now()
            for c in tail:
                await feed.send((c, RATE))
            await _wait_until(lambda: len(finals) == 1)

            expected = b"".join(idle[2:]) + hold + b"".join(tail)
            assert finals == ["open chrome"]
            assert stt.calls == [expected]
        finally:
            feed.close()
            await asyncio.wait_for(task, 2.0)

    asyncio.run(run())


def test_ptt_allow_preroll_false_clears_ring_and_skips_tail(monkeypatch):
    async def run() -> None:
        feed = Feed()
        monkeypatch.setattr(
            voice_mod, "wav_chunks", lambda path, realtime=True: feed.source()
        )
        stt = CaptureSTT()
        finals: list[str] = []
        cfg = SimpleNamespace(stt="fake:test", stt_early="off", partial_every_s=999.0)
        ctl = _controller(
            cfg, stt, manual=lambda: True, on_final=finals.append
        )
        task = asyncio.create_task(ctl.run())
        try:
            ctl.set_ptt_held(False, allow_preroll=True)
            ctl.set_muted(True)
            await feed.send((_chunk(0.1, amp=5000), RATE))  # ring filled

            # User muted / typing: forget the ring and do not keep a tail.
            ctl.set_ptt_held(False, allow_preroll=False)
            hold = _chunk(0.2, amp=9000)
            ctl.set_ptt_held(True, allow_preroll=True)
            ctl.set_muted(False)
            await feed.send((hold, RATE))
            await asyncio.sleep(0.01)

            ctl.set_ptt_held(False, allow_preroll=False)
            ctl.set_muted(True)
            ctl.flush_now()
            await feed.send((_chunk(0.03, amp=7000), RATE))  # triggers flush, dropped
            await _wait_until(lambda: len(finals) == 1)

            assert finals == ["open chrome"]
            assert stt.calls == [hold], "ring leaked muted audio or release kept a tail"
        finally:
            feed.close()
            await asyncio.wait_for(task, 2.0)

    asyncio.run(run())
