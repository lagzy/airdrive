"""Voice pipeline: audio chunks -> VAD -> partial + final STT ->
`addressed_to_agent` decision -> utterance callbacks.

Acting before the utterance ends: while speech is ongoing we transcribe the
audio so far every `partial_every_s`. As soon as a partial is judged
addressed to the agent with p >= `act_threshold`, `on_intent(partial)` fires
and the brain can start. The final transcript is delivered later through
`on_final` so the brain can correct course.

Auto-talk endpointing listens through thinking pauses: the base pause is
`auto_silence_ms`; a partial transcript judged complete shortens it to
`quick_silence_ms`, while a partial that still looks unfinished (or ends on
an article/preposition) extends it to `thinking_silence_ms`. Speech resumed
during the pause stays in the same utterance.
"""

from __future__ import annotations

import asyncio
import itertools
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import AsyncIterator, Awaitable, Callable

from ..decide import base as dq
from ..decide.base import Decider
from .early import EarlyTranscriber
from .stt import STT
from .utterance import (
    SILENCE_DBFS,
    clean_transcript,
    ends_with_repair_cue,
    heard_speech,
    repair_cue_only,
    transcript_looks_incomplete,
)
from .vad import EnergyVAD, HoldVAD, make_vad, rms_dbfs

INTENT_COMPLETE = dq.Question(
    name="intent_complete",
    kind="predicate",
    instructions=(
        "This is a partial live transcript; the speaker may still be talking. Does it "
        "already contain a complete, actionable request (what to do and on what), so an "
        "assistant could start acting now without waiting for the rest?"
    ),
)

_JUDGE_GRACE_S = 1.2  # wait for an in-flight partial verdict before finalizing
# Spend guard for partial verdicts: the same transcript is judged once per
# utterance, and changed transcripts wait at least this long between calls.
# The normal partial cadence (1 s) is far above it, so responsiveness is kept.
_PARTIAL_DECIDE_MIN_INTERVAL_S = 0.25

# Monotonic across pipelines too: the long-lived loopback server orders
# stale partials per utterance_id by partial_seq, and a reopened microphone
# creates a fresh VoicePipeline in the same process.
_PARTIAL_SEQ = itertools.count(1)


def _join_repair_text(before: str, after: str) -> str:
    """Combine a deferred auto-talk fragment with its continuation.

    A pending fragment that is only a repair cue ("wait", "actually", "I mean")
    is dropped rather than spoken into the combined command.
    """
    a, b = (before or "").strip(), (after or "").strip()
    if not a:
        return b
    if not b:
        return a
    if repair_cue_only(a):
        return b
    return f"{a} {b}"


def endpoint_hangover_ms(
    complete_prob: float | None,
    text: str,
    *,
    auto_ms: int,
    quick_ms: int,
    thinking_ms: int,
) -> int:
    """Pick the pause length for the current partial transcript.

    A clearly complete request closes quickly; a clearly unfinished one gets
    an extended thinking pause; unknown/in-between cases use the base pause.
    A trailing repair cue always gets the extended pause so "actually" or
    "wait" cannot finalize quickly even if the decider thinks it is complete.
    """
    if ends_with_repair_cue(text):
        return thinking_ms
    if complete_prob is None:
        return thinking_ms if transcript_looks_incomplete(text) else auto_ms
    if complete_prob >= 0.6:
        return quick_ms
    if complete_prob < 0.5:
        return thinking_ms
    return auto_ms


@dataclass
class VoiceEvent:
    kind: str  # partial | intent | final | stop | ignored | stt_error
    text: str
    t: float  # seconds since pipeline start
    probability: float | None = None
    stt_ms: float = 0.0
    decide_ms: float = 0.0


@dataclass
class _FinalText:
    """Result of final transcription, before dispatch/deferral."""

    text: str
    stt_ms: float = 0.0
    handled: bool = False  # stop word already emitted; do not dispatch text


class TranscriptionFailed(RuntimeError):
    """Speech was heard but could not be transcribed: not the same as silence
    or speech meant for someone else (public issue #166)."""


class VoiceDecisionFailed(RuntimeError):
    """The decider could not judge a final transcript and no request was accepted."""


def stt_failure_reason(exc: BaseException) -> str:
    """A short reason for a failed transcription: a status code or the kind of
    failure, never the provider's response text."""
    import httpx

    if isinstance(exc, httpx.TimeoutException):
        return "timed out"
    if isinstance(exc, httpx.ConnectError):
        return "no server answered"
    if isinstance(exc, httpx.TransportError):
        return "network error"
    text = str(exc)
    if m := re.search(r"\bHTTP (\d{3})\b", text):
        return f"HTTP {m.group(1)}"
    if "no API key" in text:
        return "no API key"
    return type(exc).__name__


class _EarlySTT:
    """STT view for EarlyTranscriber that routes early runs with priority "early".

    Priority-aware loopback servers use the tag to drop stale partials once
    the final is queued; plain STT implementations keep the transcribe() path.
    """

    def __init__(self, stt, utterance_id: str, next_seq: Callable[[], int]):
        self._stt = stt
        self.name = getattr(stt, "name", "stt")
        self._utterance_id = utterance_id
        self._next_seq = next_seq

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        pri = getattr(self._stt, "transcribe_with_priority", None)
        if callable(pri):
            return await pri(
                pcm,
                rate,
                priority="early",
                utterance_id=self._utterance_id,
                partial_seq=self._next_seq(),
            )
        stream = getattr(self._stt, "transcribe_stream", None)
        if callable(stream):
            return await stream(
                pcm,
                rate,
                on_partial=None,
                priority="early",
                utterance_id=self._utterance_id,
                partial_seq=self._next_seq(),
            )
        return await self._stt.transcribe(pcm, rate)


@dataclass
class VoicePipeline:
    stt: STT
    decider: Decider | None
    partial_every_s: float = 1.0
    act_threshold: float = 0.7
    min_words_for_intent: int = 4
    # How many partial transcripts of an utterance must be seen before an
    # intent may be triggered from a partial alone. 1 = legacy behavior;
    # 2 keeps one unstable first partial (e.g. a misheard short command)
    # from starting a task before a second partial or the final arrives.
    partial_intent_after: int = 1
    # Transcribe the final in the VAD's hangover pause (audio/early.py).
    early: bool = False
    # VAD that cuts the microphone stream into utterances: "energy" (RMS
    # EnergyVAD) or "silero"/"auto" (sherpa-onnx Silero VAD, the
    # vad-microphone-simulated-streaming-asr pattern: partial decodes of the
    # current segment while speaking, final when the segment ends). Missing
    # sherpa_onnx/model falls back to EnergyVAD.
    vad_kind: str = "energy"
    # Auto-talk endpoints: normal pause before finalizing (thinking room),
    # shorter pause when the partial already reads as a complete request, and
    # longer pause when it reads as unfinished.
    auto_silence_ms: int = 2200
    quick_silence_ms: int = 650
    thinking_silence_ms: int = 4500
    # Auto-talk repair deferral: a finalized transcript ending on a repair cue
    # or dangling open word waits this much extra quiet for the speaker to
    # continue, at most `repair_max_extensions` times. PTT release never waits.
    repair_silence_ms: int = 1500
    repair_max_extensions: int = 2
    events: list[VoiceEvent] = field(default_factory=list)
    # Reasons of the final transcriptions that failed (stt_failure_reason).
    stt_failures: list[str] = field(default_factory=list)
    had_final_decision_failure: bool = field(default=False, init=False)
    on_intent: Callable[[str], Awaitable[None] | None] | None = None
    on_final: Callable[[str], Awaitable[None] | None] | None = None
    # Live partial captions for UI subtitles (every partial transcription,
    # before the intent check so even short fragments show while speaking).
    on_partial: Callable[[str], Awaitable[None] | None] | None = None
    # Speech ended -> final STT + intent decision in flight (UI "processing…").
    on_processing: Callable[[bool], Awaitable[None] | None] | None = None
    # Slow cloud STT (MiMo, 2-3 s per request): let an in-flight partial of
    # the just-ended utterance finish in the background as a late caption
    # instead of cancelling it, while the final runs concurrently. Off for
    # local models (their partials are fast and a cancelled partial must
    # never surface).
    late_partials: bool = False
    # Push-to-talk: True while the current hold should record until the
    # explicit release sentinel (no silence auto-end).
    manual: Callable[[], bool] | None = None
    # Tier-0 deterministic fast path: called synchronously with an early
    # partial transcript before the slow decider. True fires on_intent
    # immediately (for strict safe local commands only).
    fast_intent: Callable[[str], bool] | None = None
    # Monotonic discard generation for buffered audio. When it advances,
    # audio/utterances captured before it are stale: they are dropped instead
    # of being transcribed, judged or emitted (VoiceController bumps it when
    # the user mutes; an explicit push-to-talk release is preserved).
    discard_epoch: Callable[[], int] | None = None
    # Spoken stop while a task is running: called with each partial and final
    # transcript before min_words / the addressed decider. True marks the
    # utterance fired and suppresses its intent/final (the callback itself
    # stopped the task). Final handling matters for slow cloud STT (MiMo),
    # where a short "stop" often has only a late partial or final transcript.
    fast_stop: Callable[[str], bool] | None = None
    _partial_verdict_cache: dict[str, tuple[float | None, float | None, float]] = field(
        default_factory=dict, init=False, repr=False
    )
    _last_partial_verdict: tuple[float | None, float | None, float] | None = field(
        default=None, init=False, repr=False
    )
    _partial_verdict_at: float = field(default=0.0, init=False, repr=False)

    def _reset_partial_verdict_cache(self) -> None:
        self._partial_verdict_cache.clear()
        self._last_partial_verdict = None
        self._partial_verdict_at = 0.0

    def _next_partial_seq(self) -> int:
        return next(_PARTIAL_SEQ)

    async def _transcribe(
        self,
        pcm: bytes,
        rate: int,
        *,
        priority: str,
        utterance_id: int | str,
        use_stream: bool,
        guard: Callable[[], bool] | None,
        last_holder: list[str],
        start: float,
    ) -> str:
        """Transcribe one request with streaming captions and priority.

        Uses stt.transcribe_stream when available (partial/final streaming
        captions), then stt.transcribe_with_priority, else stt.transcribe.
        Streaming captions pass the same stale/mute guard as the result: an
        in-flight caption after mute or utterance end never reaches the UI.
        """
        if use_stream:
            stream_fn = getattr(self.stt, "transcribe_stream", None)
            if callable(stream_fn):
                spawned: list[asyncio.Task] = []
                t0 = time.perf_counter()

                def on_stream(raw) -> None:
                    if guard is not None:
                        try:
                            if not guard():
                                return
                        except Exception:
                            return
                    try:
                        cleaned = clean_transcript(raw)
                    except Exception:
                        return
                    if not cleaned or cleaned == last_holder[0]:
                        return
                    last_holder[0] = cleaned
                    self.events.append(
                        VoiceEvent(
                            "partial",
                            cleaned,
                            time.monotonic() - start,
                            stt_ms=(time.perf_counter() - t0) * 1000,
                        )
                    )
                    cb = self.on_partial
                    if cb is None:
                        return
                    try:
                        r = cb(cleaned)
                    except Exception:
                        return
                    if asyncio.iscoroutine(r):
                        try:
                            task = asyncio.create_task(r)
                        except RuntimeError:
                            r.close()
                        else:
                            spawned.append(task)

                try:
                    text = await stream_fn(
                        pcm,
                        rate,
                        on_partial=on_stream,
                        priority=priority,
                        utterance_id=str(utterance_id),
                        partial_seq=self._next_partial_seq(),
                    )
                except BaseException:
                    for task in spawned:
                        if not task.done():
                            task.cancel()
                    if spawned:
                        await asyncio.gather(*spawned, return_exceptions=True)
                    raise
                if spawned:
                    await asyncio.gather(*spawned, return_exceptions=True)
                return text
        pri_fn = getattr(self.stt, "transcribe_with_priority", None)
        if callable(pri_fn):
            return await pri_fn(
                pcm,
                rate,
                priority=priority,
                utterance_id=str(utterance_id),
                partial_seq=self._next_partial_seq(),
            )
        return await self.stt.transcribe(pcm, rate)

    async def _addressed(self, text: str) -> tuple[float | None, float]:
        """P(addressed to agent) for a final transcript."""
        if self.decider is None:
            return 1.0, 0.0
        t0 = time.perf_counter()
        try:
            async with asyncio.timeout(5.0):
                answers = await self.decider.decide([dq.addressed_to_agent()], text=text)
            probs = [a.probability for a in answers if a.probability is not None]
            return (min(probs) if probs else None), (time.perf_counter() - t0) * 1000
        except Exception:
            return None, (time.perf_counter() - t0) * 1000

    async def _partial_verdict(self, text: str) -> tuple[float | None, float | None, float]:
        """P(addressed) and P(intent_complete) for a partial transcript."""
        if self.decider is None:
            return 1.0, 1.0, 0.0
        cached = self._partial_verdict_cache.get(text)
        if cached is not None:
            return cached[0], cached[1], 0.0
        now = time.monotonic()
        if (
            self._last_partial_verdict is not None
            and now - self._partial_verdict_at < _PARTIAL_DECIDE_MIN_INTERVAL_S
        ):
            return self._last_partial_verdict[0], self._last_partial_verdict[1], 0.0
        t0 = time.perf_counter()
        try:
            async with asyncio.timeout(5.0):
                answers = await self.decider.decide(
                    [dq.addressed_to_agent(), INTENT_COMPLETE], text=text
                )
            by_name = {a.name: a.probability for a in answers if a.probability is not None}
            verdict = (
                by_name.get("addressed_to_agent"),
                by_name.get("intent_complete"),
                (time.perf_counter() - t0) * 1000,
            )
            self._partial_verdict_cache[text] = verdict
            self._last_partial_verdict = verdict
            self._partial_verdict_at = time.monotonic()
            return verdict
        except Exception:
            return None, None, (time.perf_counter() - t0) * 1000

    def _epoch_now(self) -> int:
        fn = self.discard_epoch
        return int(fn()) if fn is not None else 0

    async def _emit(self, cb, text: str) -> None:
        if cb is None:
            return
        r = cb(text)
        if asyncio.iscoroutine(r):
            await r

    async def run(self, chunks: AsyncIterator[tuple[bytes, int]]) -> list[VoiceEvent]:
        start = time.monotonic()
        vad: EnergyVAD | HoldVAD | None = None
        vad_manual = False
        last_partial = 0.0
        self.had_final_decision_failure = False
        self._fired = False
        # Run-scoped utterance IDs: the loopback server keeps final/max_seq
        # state by utterance_id across voice restarts, so a fresh pipeline
        # must never reuse IDs from an earlier run.
        run_id = uuid.uuid4().hex

        def utterance_key(seq: int) -> str:
            return f"{run_id}:{seq}"
        pending: asyncio.Task | None = None
        pending_fired = False
        pending_stage = ""  # "" | "stt" (decoding) | "judge" (intent check in flight)
        accept_partials = False
        early: EarlyTranscriber | None = None
        partial_seen = 0  # non-empty partial transcripts of the current utterance
        utterance_seq = 0  # bumped on every VAD "start": stale partials are dropped
        finalized_seq = -1  # last utterance whose final transcript was emitted
        detached: set[asyncio.Task] = set()
        vad_epoch = self._epoch_now()
        utterance_epoch = vad_epoch
        suppress_final = False  # fast_stop handled this utterance: no intent/final
        # Deferred auto-talk final: {"text", "extensions", "silent", "stt_ms",
        # "epoch", "seq", "fired"} while waiting a bounded extra pause.
        repair: dict | None = None
        utterance_open = False

        async def discard_buffered() -> None:
            """Drop pending work and buffered audio for an invalidated epoch."""
            nonlocal pending, pending_fired, pending_stage, accept_partials
            nonlocal early, partial_seen, utterance_seq, vad, vad_manual
            nonlocal suppress_final, repair, utterance_open
            accept_partials = False
            suppress_final = False
            repair = None
            utterance_open = False
            utterance_seq += 1  # stale partials can no longer match
            pending_fired = False
            pending_stage = ""
            task, pending = pending, None
            if task is not None:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            if early is not None:
                early.cancel()
                early = None
            vad = None
            vad_manual = False
            partial_seen = 0
            self._fired = False
            tasks = [t for t in detached if not t.done()]
            for t in tasks:
                t.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
                detached.clear()

        async def partial(pcm: bytes, rate: int, pcm_seq: int, pcm_epoch: int) -> None:
            nonlocal pending_fired, pending_stage, partial_seen, suppress_final
            if pcm_seq != utterance_seq or not accept_partials or self._epoch_now() > pcm_epoch:
                return
            pending_stage = "stt"
            t0 = time.perf_counter()
            last_holder = [""]
            capture_seq = pcm_seq

            def partial_guard() -> bool:
                if pcm_seq != utterance_seq:
                    return False
                if self._epoch_now() > pcm_epoch:
                    return False
                if accept_partials:
                    return True
                return bool(
                    self.late_partials
                    and finalized_seq < capture_seq
                    and not self._fired
                )

            try:
                text = clean_transcript(
                    await self._transcribe(
                        pcm,
                        rate,
                        priority="partial",
                        utterance_id=utterance_key(pcm_seq),
                        use_stream=True,
                        guard=partial_guard,
                        last_holder=last_holder,
                        start=start,
                    )
                )
            except Exception:
                if pcm_seq == utterance_seq and accept_partials:
                    pending_stage = ""
                return
            if repair is not None and text:
                # A continuation of a deferred fragment is judged as the full
                # command, never dispatched as a standalone half-command.
                text = _join_repair_text(repair["text"], text)
            if self._epoch_now() > pcm_epoch:
                # Muted (or invalidated) while the partial was decoding:
                # never surface it as a caption, intent or verdict.
                if pcm_seq == utterance_seq and accept_partials:
                    pending_stage = ""
                return
            stt_ms = (time.perf_counter() - t0) * 1000
            if pcm_seq != utterance_seq or not accept_partials:
                # Utterance ended while this partial was still decoding (slow
                # cloud STT such as MiMo: 2-3 s per request). Still surface the
                # caption if its own final has not landed yet and no newer
                # utterance started; never judge or act on it.
                if (
                    self.late_partials
                    and text
                    and pcm_seq == utterance_seq
                    and finalized_seq < pcm_seq
                    and not self._fired
                ):
                    if last_holder[0] != text:
                        self.events.append(
                            VoiceEvent("partial", text, time.monotonic() - start, stt_ms=stt_ms)
                        )
                        await self._emit(self.on_partial, text)
                return
            pending_stage = ""
            streamed = last_holder[0]
            if not (text and streamed == text):
                ev = VoiceEvent("partial", text, time.monotonic() - start, stt_ms=stt_ms)
                self.events.append(ev)
            if text:
                partial_seen += 1
                if streamed != text:
                    await self._emit(self.on_partial, text)
            if self._epoch_now() > pcm_epoch or self._fired:
                return
            # Spoken stop: cheap callback before min_words/decider. True means
            # the engine already stopped the task for this utterance, so mark
            # fired and suppress its intent/final altogether.
            if (
                text
                and self.fast_stop is not None
                and accept_partials
                and pcm_seq == utterance_seq
                and not self._fired
            ):
                try:
                    stop_fired = bool(self.fast_stop(text))
                except Exception:
                    stop_fired = False
                if stop_fired and self._epoch_now() <= pcm_epoch:
                    self._fired = True
                    pending_fired = True
                    suppress_final = True
                    return
            # Tier-0 fast path: a strict local command can act on the first
            # partial, before the decider or final STT adds latency. Skip
            # empty/single-character fragments; the callback decides what
            # text is strict enough.
            if (
                self.fast_intent is not None
                and accept_partials
                and pcm_seq == utterance_seq
                and not self._fired
                and len(text.strip()) >= 2
            ):
                try:
                    fast_fired = bool(self.fast_intent(text))
                except Exception:
                    fast_fired = False
                if fast_fired and self._epoch_now() <= pcm_epoch:
                    self._fired = True
                    pending_fired = True
                    if vad is not None and not vad_manual and pcm_seq == utterance_seq:
                        vad.set_hangover_ms(self.quick_silence_ms)
                    self.events.append(
                        VoiceEvent("intent", text, time.monotonic() - start, 1.0, stt_ms, 0.0)
                    )
                    await self._emit(self.on_intent, text)
                    return
            # Apply the cheap unfinished-phrase hint before any slow decider
            # call so a phrase like "Now draw a..." keeps the window open
            # immediately when its partial transcript arrives.
            if (
                text
                and transcript_looks_incomplete(text)
                and vad is not None
                and not vad_manual
                and pcm_seq == utterance_seq
                and accept_partials
            ):
                vad.set_hangover_ms(self.thinking_silence_ms)
            if len(text.split()) < self.min_words_for_intent:
                return
            pending_stage = "judge"
            try:
                p_addressed, p_complete, dms = await self._partial_verdict(text)
            finally:
                if pcm_seq == utterance_seq and accept_partials:
                    pending_stage = ""
            if self._epoch_now() > pcm_epoch:
                return
            if accept_partials and pcm_seq == utterance_seq and vad is not None and not vad_manual:
                ms = endpoint_hangover_ms(
                    p_complete,
                    text,
                    auto_ms=self.auto_silence_ms,
                    quick_ms=self.quick_silence_ms,
                    thinking_ms=self.thinking_silence_ms,
                )
                if transcript_looks_incomplete(text):
                    ms = max(ms, self.thinking_silence_ms)
                vad.set_hangover_ms(ms)
            probs = [x for x in (p_addressed, p_complete) if x is not None]
            p = min(probs) if probs else None
            if (
                accept_partials
                and pcm_seq == utterance_seq
                and p is not None
                and p >= self.act_threshold
                and not self._fired
                and partial_seen >= max(1, int(self.partial_intent_after))
            ):
                self._fired = True
                pending_fired = True
                if vad is not None and not vad_manual and pcm_seq == utterance_seq:
                    vad.set_hangover_ms(self.quick_silence_ms)
                self.events.append(VoiceEvent("intent", text, time.monotonic() - start, p, stt_ms, dms))
                await self._emit(self.on_intent, text)

        async def finish_utterance(
            pcm: bytes, rate: int, pcm_seq: int, pcm_epoch: int, *, allow_defer: bool = False
        ) -> None:
            nonlocal pending, pending_fired, accept_partials, early, pending_stage, finalized_seq
            nonlocal suppress_final, repair
            # A recognizer or decider may still return a result when cancelled.
            accept_partials = False
            if self._epoch_now() > pcm_epoch:
                # Muted/invalidated before this utterance could close: drop
                # pending work and buffered audio, never transcribe or emit.
                task, pending = pending, None
                pending_stage = ""
                if task is not None:
                    if not task.done():
                        task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                if early is not None:
                    early.cancel()
                    early = None
                return
            # Spoken stop handled this utterance: drop pending work, skip the
            # final transcription and emit no intent/final.
            if suppress_final:
                suppress_final = False
                repair = None
                task, pending = pending, None
                pending_stage = ""
                if task is not None:
                    if not task.done():
                        task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                if early is not None:
                    early.cancel()
                    early = None
                finalized_seq = pcm_seq
                self._fired = False
                pending_fired = False
                return
            # Stop unpublished partials. An intent callback that already
            # started may need the final transcript before it can return.
            if (
                self.late_partials
                and pending is not None
                and not pending.done()
                and not pending_fired
                and pending_stage == "stt"
                and pcm_seq == utterance_seq
            ):
                # A slow STT partial is still decoding the utterance-so-far:
                # let it finish in the background as a late caption and run
                # the final right away (the local server handles MiMo's
                # network call in parallel). It can no longer act or judge.
                detached.add(pending)
                pending.add_done_callback(detached.discard)
                pending = None
                pending_stage = ""
            elif pending is not None and not pending_fired:
                task, pending = pending, None
                was_judge = pending_stage == "judge"
                pending_stage = ""
                if not task.done() and was_judge:
                    # The transcript is already in hand and only the intent
                    # check is running (slow local models such as Cohere).
                    # Give it a short grace so that verdict is not thrown
                    # away; on timeout fall back to the full final path.
                    try:
                        await asyncio.wait_for(asyncio.shield(task), timeout=_JUDGE_GRACE_S)
                    except asyncio.TimeoutError:
                        pass
                    except asyncio.CancelledError:
                        # Never swallow cancellation of the running pipeline
                        # (timeouts are TimeoutError; this is an outer cancel).
                        current = asyncio.current_task()
                        if not task.done():
                            task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                        if current is not None and current.cancelling():
                            raise
                    except Exception:
                        pass
                if not task.done():
                    task.cancel()
                # Await the partial task's exception (e.g. a failing UI
                # callback) without losing the final transcript below.
                await asyncio.gather(task, return_exceptions=True)
            if self._epoch_now() > pcm_epoch:
                if early is not None:
                    early.cancel()
                    early = None
                return
            await self._emit(self.on_processing, True)
            try:
                current, early = early, None
                result = await self._final(
                    pcm, rate, start, current, pcm_epoch, utterance_key(utterance_seq)
                )
                if result is not None and result.handled:
                    repair = None
                    if self._epoch_now() <= pcm_epoch:
                        finalized_seq = pcm_seq
                        self._fired = False
                    return
                if result is not None and result.text:
                    if repair is not None:
                        text = _join_repair_text(repair["text"], result.text)
                        extensions = repair["extensions"]
                        stt_ms = repair["stt_ms"] + result.stt_ms
                    else:
                        text = result.text
                        extensions = 0
                        stt_ms = result.stt_ms
                    if (
                        allow_defer
                        and transcript_looks_incomplete(text)
                        and extensions < self.repair_max_extensions
                        and self._epoch_now() <= pcm_epoch
                    ):
                        # Do not dispatch a half-command: wait for a bounded
                        # extra pause for the correction/continuation.
                        repair = {
                            "text": text,
                            "extensions": extensions + 1,
                            "silent": 0,
                            "stt_ms": stt_ms,
                            "epoch": pcm_epoch,
                            "seq": pcm_seq,
                            "fired": self._fired,
                        }
                        return
                    repair = None
                    if self._epoch_now() <= pcm_epoch:
                        await self._dispatch_final(text, start, pcm_epoch, stt_ms)
                        if self._epoch_now() <= pcm_epoch:
                            finalized_seq = pcm_seq
                            self._fired = False
                    return
                # Empty/failed continuation of a deferred fragment: keep the
                # pending fragment and let the bounded quiet wait resume.
                if repair is not None:
                    repair["silent"] = 0
                    return
                if self._epoch_now() <= pcm_epoch:
                    finalized_seq = pcm_seq
                    self._fired = False
            finally:
                await self._emit(self.on_processing, False)

        async def flush_deferred_repair() -> None:
            """Dispatch a deferred auto-talk fragment now (timeout/flush/end)."""
            nonlocal repair, finalized_seq
            item, repair = repair, None
            if item is None or self._epoch_now() > item["epoch"]:
                return
            await self._dispatch_final(item["text"], start, item["epoch"], item["stt_ms"])
            if self._epoch_now() <= item["epoch"]:
                finalized_seq = item["seq"]
                self._fired = False

        try:
            async for pcm, rate in chunks:
                current_epoch = self._epoch_now()
                if current_epoch > vad_epoch:
                    await discard_buffered()
                    after = self._epoch_now()
                    if after != current_epoch:
                        vad_epoch = after
                        continue  # this chunk predates the newer discard
                    vad_epoch = current_epoch
                if not pcm:
                    # Empty chunk = flush sentinel (push-to-talk release):
                    # finalize the in-progress utterance now and reset the VAD
                    # so the next hold starts a fresh segment.
                    if vad is not None:
                        for ev in vad.flush():
                            await finish_utterance(ev.pcm, rate, utterance_seq, utterance_epoch)
                        if vad_manual:
                            vad = None
                    utterance_open = False
                    await flush_deferred_repair()
                    continue
                manual_now = bool(self.manual and self.manual())
                if vad is not None and vad_manual != manual_now:
                    for ev in vad.flush():
                        await finish_utterance(ev.pcm, rate, utterance_seq, utterance_epoch)
                    vad = None
                    utterance_open = False
                    repair = None  # never mix an auto-talk fragment into PTT
                    if self._epoch_now() > vad_epoch:
                        await discard_buffered()
                        vad_epoch = self._epoch_now()
                        continue
                if vad is None:
                    vad_epoch = self._epoch_now()
                    if manual_now:
                        vad = HoldVAD(rate=rate)
                        vad_manual = True
                    else:
                        kind = (self.vad_kind or "energy").strip().lower()
                        vad = (
                            EnergyVAD(rate=rate, hangover_ms=self.auto_silence_ms)
                            if kind == "energy"
                            else make_vad(kind, rate, hangover_ms=self.auto_silence_ms)
                        )
                        vad_manual = False
                # Copy the utterance so far only when we can submit it.
                partial_due = (
                    accept_partials
                    and (pending is None or pending.done())
                    and time.monotonic() - last_partial >= self.partial_every_s
                )
                fed = False
                chunk_started = False
                for ev in vad.feed(pcm, emit_speech=partial_due):
                    if ev.kind == "start":
                        utterance_seq += 1
                        utterance_epoch = self._epoch_now()
                        suppress_final = False
                        utterance_open = True
                        chunk_started = True
                        if repair is not None:
                            # Continuation of a deferred fragment: keep the
                            # original intent-fired state and reuse its text.
                            repair["silent"] = 0
                            self._fired = bool(repair.get("fired", False))
                        else:
                            self._fired = False
                        if self.early:
                            # Starts from the floor the VAD has learned, so a
                            # fan heard before the request is not taken for voice.
                            early = EarlyTranscriber(
                                _EarlySTT(
                                    self.stt,
                                    utterance_key(utterance_seq),
                                    self._next_partial_seq,
                                ),
                                rate,
                                noise_db=vad.noise_db,
                            )
                        fed = True  # this chunk is the VAD's pre-roll, not the pause
                        accept_partials = True
                        last_partial = time.monotonic()
                        partial_seen = 0
                        self._reset_partial_verdict_cache()
                    elif ev.kind == "speech":
                        if early is not None and not fed:
                            early.feed(pcm, ev.pcm)
                            fed = True
                        last_partial = time.monotonic()
                        pending_fired = False
                        pending = asyncio.create_task(
                            partial(ev.pcm, rate, utterance_seq, utterance_epoch)
                        )
                    elif ev.kind == "end":
                        if early is not None and not fed:
                            early.feed(pcm, ev.pcm)
                            fed = True
                        utterance_open = False
                        await finish_utterance(
                            ev.pcm,
                            rate,
                            utterance_seq,
                            utterance_epoch,
                            allow_defer=not vad_manual,
                        )
                if early is not None and not fed:
                    # No speech snapshot this chunk (none is copied between
                    # partials): the early run copies the utterance only when
                    # it starts.
                    early.feed(pcm, vad.utterance)
                if repair is not None and not utterance_open and not chunk_started:
                    # Only quiet audio counts toward the bounded extra pause.
                    db = rms_dbfs(pcm)
                    floor = getattr(vad, "noise_db", -60.0) + 6.0
                    if db <= max(SILENCE_DBFS, floor):
                        repair["silent"] += len(pcm) // 2
                        if repair["silent"] * 1000 >= max(1, self.repair_silence_ms) * rate:
                            await flush_deferred_repair()
            current_epoch = self._epoch_now()
            if current_epoch > vad_epoch:
                await discard_buffered()
            if vad is not None:
                for ev in vad.flush():
                    await finish_utterance(ev.pcm, rate, utterance_seq, utterance_epoch)
                utterance_open = False
            await flush_deferred_repair()
            if pending is not None:
                task, pending = pending, None
                await asyncio.gather(task, return_exceptions=True)
            if detached:
                await asyncio.gather(*list(detached), return_exceptions=True)
            return self.events
        finally:
            accept_partials = False
            if pending is not None:
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
            for t in list(detached):
                if not t.done():
                    t.cancel()
            if detached:
                await asyncio.gather(*list(detached), return_exceptions=True)
                detached.clear()
            if early is not None:
                early.cancel()

    async def _final(
        self,
        pcm: bytes,
        rate: int,
        start: float,
        early: EarlyTranscriber | None = None,
        pcm_epoch: int | None = None,
        utterance_id: int | str = "",
    ) -> _FinalText | None:
        def stale() -> bool:
            return pcm_epoch is not None and self._epoch_now() > pcm_epoch

        if not pcm or not heard_speech(pcm, rate):
            if early is not None:
                early.cancel()
            return None
        if stale():
            if early is not None:
                early.cancel()
            return None
        t0 = time.perf_counter()
        try:
            text = await early.take() if early is not None else None
            if stale():
                return None
            if text is None:
                last_holder = [""]
                text = await self._transcribe(
                    pcm,
                    rate,
                    priority="final",
                    utterance_id=utterance_id,
                    use_stream=True,
                    guard=lambda: not stale(),
                    last_holder=last_holder,
                    start=start,
                )
                if stale():
                    return None
            text = clean_transcript(text)
        except Exception as exc:
            if stale():
                return None
            reason = stt_failure_reason(exc)
            self.stt_failures.append(reason)
            self.events.append(VoiceEvent("stt_error", reason, time.monotonic() - start))
            return None
        stt_ms = (time.perf_counter() - t0) * 1000
        if not text:
            return None
        # A final stop word is authoritative even when no partial fired it
        # (MiMo short utterances / late partials) and bypasses the addressed
        # decider just like partial fast_stop.
        if self.fast_stop is not None:
            try:
                stop_fired = bool(self.fast_stop(text))
            except Exception:
                stop_fired = False
            if stop_fired:
                self._fired = True
                self.events.append(
                    VoiceEvent("stop", text, time.monotonic() - start, 1.0, stt_ms, 0.0)
                )
                return _FinalText(text=text, stt_ms=stt_ms, handled=True)
        return _FinalText(text=text, stt_ms=stt_ms)

    async def _dispatch_final(
        self,
        text: str,
        start: float,
        pcm_epoch: int | None,
        stt_ms: float,
    ) -> None:
        def stale() -> bool:
            return pcm_epoch is not None and self._epoch_now() > pcm_epoch

        fired = self._fired
        if fired:
            p, dms = 1.0, 0.0
        else:
            p, dms = await self._addressed(text)
            if stale():
                return
        # p is None only when a configured decider failed or gave no answer:
        # fail closed, so speech nobody judged as addressed never starts a task.
        if p is None:
            self.had_final_decision_failure = True
        kind = "final" if (p is not None and p >= 0.5) else "ignored"
        self.events.append(VoiceEvent(kind, text, time.monotonic() - start, p, stt_ms, dms))
        if kind == "final":
            if not self._fired:
                self._fired = True
                await self._emit(self.on_intent, text)
            await self._emit(self.on_final, text)
