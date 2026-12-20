"""Continuous local microphone voice capture for AirDrive.

Wraps AirDrive's VoicePipeline (VAD -> partial/final local STT -> decider)
around the live microphone or a WAV file. Muting consumes audio without
feeding it to the VAD, so muted speech never reaches transcription.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import AsyncIterator, Callable

from airdrive.core.audio import session_context as stt_session_context
from airdrive.core.audio.early import early_enabled
from airdrive.core.audio.sources import (
    input_device_label,
    mic_chunks,
    pick_input_device,
    wav_chunks,
)
from airdrive.core.audio.stt import make_stt
from airdrive.core.audio.vad import rms_dbfs
from airdrive.core.audio.voice import VoicePipeline

__all__ = ["VoiceController", "mic_level_from_db"]

_LEVEL_EVERY_S = 0.05  # ~20 updates/s for the capsule waveform
_PTT_PREROLL_S = 0.300  # RAM ring kept while push-to-talk is up
_PTT_TAIL_S = 0.150  # post-release audio kept before the flush sentinel


def mic_level_from_db(db: float) -> float:
    """Map microphone dBFS into a 0..1 level for the capsule waveform.

    Laptop and Bluetooth mics often peak around -50..-30 dBFS at arm's
    length, so the visual meter uses -72..-18 dBFS with a gentle curve.
    Quiet rooms and digital silence sit at 0; louder speech approaches 1.
    This only drives UI metering and never affects VAD or transcription.
    """
    try:
        value = float(db)
    except (TypeError, ValueError):
        return 0.0
    if value != value:  # NaN
        return 0.0
    lin = max(0.0, min(1.0, (value + 72.0) / 54.0))
    return lin ** 0.68


class VoiceController:
    """Owns one continuous voice capture loop.

    Callbacks may be sync or async. `on_intent` fires when a partial/final is
    judged addressed to the agent; `on_final` fires on the completed
    utterance; `on_error` receives short, non-sensitive error strings;
    `on_level` receives a 0..1 microphone level for UI meters.
    """

    def __init__(
        self,
        cfg,
        decider=None,
        *,
        on_intent,
        on_final,
        on_partial=None,
        on_processing=None,
        on_error=None,
        on_level=None,
        on_log=None,
        mic_device=None,
        manual=None,
        wav_path=None,
        stt=None,
        fast_intent=None,
        fast_stop=None,
        context_provider=None,
    ):
        self.cfg = cfg
        self.decider = decider
        self.on_intent = on_intent
        self.on_final = on_final
        self.on_partial = on_partial
        self.on_processing = on_processing
        self.on_error = on_error
        self.on_level = on_level
        self.on_log = on_log
        self.mic_device = str(mic_device or "auto")
        self.manual = manual
        self.wav_path = wav_path
        self._stt = stt
        self.fast_intent = fast_intent
        self.fast_stop = fast_stop
        # Dynamic session context (recent finalized user requests + active
        # task) for cloud STT such as MiMo. No static vocabulary list; only
        # what actually happened in this session is attached per request.
        self.context_provider = context_provider
        self._memory_context = (
            stt_session_context.SESSION_CONTEXT if context_provider is None else None
        )
        # Push-to-talk pre-roll ring and release tail (see set_ptt_held).
        self._ptt_tracking = False
        self._ptt_held = False
        self._ptt_allow_preroll = True
        self._ptt_just_held = False
        self._ptt_tail_active = False
        self._ptt_tail_elapsed = 0.0
        self._ptt_tail_epoch = 0
        self._ptt_release_flush_pending = False
        self._preroll_pcm = bytearray()
        self._preroll_rate = 0
        self._mic_resolved = False
        self._mic_index: int | None = None
        self.stop_event = asyncio.Event()
        self._stop_flag = threading.Event()
        self._muted = threading.Event()
        self._flush = threading.Event()
        self._state_lock = threading.Lock()
        self._mute_epoch = 0
        self._drop_before_epoch = 0
        self._pending_drop_epoch: int | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._last_level = 0.0
        # MiMo STT is a cloud call (2-3 s): its early partials arrive after
        # the utterance ends, so keep them as late captions. Local models
        # cancel in-flight partials as before.
        self.late_partials = "mimo" in str(getattr(cfg, "stt", "")).lower()

    # ---- thread-safe-ish controls (UI thread) ----
    @property
    def muted(self) -> bool:
        return self._muted.is_set()

    def _commit_pending_drop(self) -> None:
        """Commit a mute invalidation after the synchronous call batch."""
        with self._state_lock:
            pending = self._pending_drop_epoch
            if pending is None:
                return
            if pending > self._drop_before_epoch:
                self._drop_before_epoch = pending
            self._pending_drop_epoch = None

    def _effective_drop_epoch(self) -> int:
        """Audio captured before this generation is stale (muted)."""
        # Observing the epoch commits a pending drop, so a later explicit
        # flush cannot resurrect audio that was already discarded.
        self._commit_pending_drop()
        with self._state_lock:
            return self._drop_before_epoch

    def set_muted(self, muted: bool) -> None:
        if muted:
            with self._state_lock:
                if self._muted.is_set():
                    return
                self._muted.set()
                self._mute_epoch += 1
                self._pending_drop_epoch = self._mute_epoch
            # Commit on the next loop turn. A push-to-talk release calls
            # flush_now() synchronously right after set_muted(True), which
            # cancels this drop so the held utterance still finalizes.
            loop = self._loop
            if loop is not None and not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(self._commit_pending_drop)
                except RuntimeError:
                    pass
            return
        with self._state_lock:
            if not self._muted.is_set():
                return
            self._muted.clear()
            if self._pending_drop_epoch is not None:
                if self._pending_drop_epoch > self._drop_before_epoch:
                    self._drop_before_epoch = self._pending_drop_epoch
                self._pending_drop_epoch = None

    def _preroll_clear_locked(self) -> None:
        self._preroll_pcm.clear()
        self._preroll_rate = 0

    def _preroll_add_locked(self, pcm: bytes, rate: int) -> None:
        if not pcm or rate <= 0:
            return
        if int(rate) != self._preroll_rate:
            self._preroll_pcm.clear()
            self._preroll_rate = int(rate)
        self._preroll_pcm.extend(pcm)
        limit = max(2, int(self._preroll_rate * _PTT_PREROLL_S) * 2)
        excess = len(self._preroll_pcm) - limit
        if excess > 0:
            # Drop whole samples from the oldest end of the ring.
            del self._preroll_pcm[: (excess + 1) & ~1]

    def set_ptt_held(self, held: bool, *, allow_preroll: bool = True) -> None:
        """Track push-to-talk key state for the ~300 ms pre-roll and ~150 ms tail.

        While PTT is up and `allow_preroll` is true (not user-muted or typing),
        the capture pump keeps the last 300 ms of PCM in RAM and prepends it
        when a hold starts, so the first syllable is not clipped. On release
        ~150 ms of audio is kept before the flush sentinel finalizes the hold.
        Controllers that never call this keep the Wave 0 behavior unchanged.
        """
        held = bool(held)
        allow = bool(allow_preroll)
        with self._state_lock:
            was = self._ptt_held
            self._ptt_tracking = True
            self._ptt_held = held
            self._ptt_allow_preroll = allow
            if held and not was:
                # A quick re-press while a release tail is pending must still
                # finalize the previous hold (flush sentinel before the new hold).
                self._ptt_release_flush_pending = bool(self._ptt_tail_active)
                self._ptt_tail_active = False
                self._ptt_tail_elapsed = 0.0
                if allow:
                    self._ptt_just_held = True
                else:
                    self._ptt_just_held = False
                    self._preroll_clear_locked()
            elif not held and was:
                self._ptt_just_held = False
                if allow:
                    self._ptt_tail_active = True
                    self._ptt_tail_elapsed = 0.0
                    self._ptt_tail_epoch = self._mute_epoch
                    self._ptt_release_flush_pending = True
                else:
                    self._ptt_tail_active = False
                    self._ptt_tail_elapsed = 0.0
                    self._ptt_release_flush_pending = False
                self._preroll_clear_locked()
            elif not allow:
                self._ptt_just_held = False
                self._ptt_tail_active = False
                self._ptt_tail_elapsed = 0.0
                self._ptt_release_flush_pending = False
                self._preroll_clear_locked()

    def flush_now(self) -> None:
        """Finalize the current utterance now (push-to-talk release).

        The next microphone chunk is sent through as an empty flush sentinel;
        the pipeline ends the VAD segment and transcribes its final even
        while the mic is muted again. An intentional flush preserves the
        utterance that a simultaneous `set_muted(True)` would otherwise
        discard."""
        with self._state_lock:
            self._pending_drop_epoch = None
            self._flush.set()

    def set_stop(self) -> None:
        self._stop_flag.set()
        with self._state_lock:
            self._preroll_clear_locked()
            self._ptt_tail_active = False
            self._ptt_just_held = False
            self._ptt_release_flush_pending = False
        loop = self._loop
        if loop is not None and not loop.is_closed():
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is loop:
                self.stop_event.set()
            else:
                loop.call_soon_threadsafe(self.stop_event.set)
        else:
            self.stop_event.set()

    # ---- callback helpers ----
    async def _emit(self, cb, *args) -> None:
        if cb is None:
            return
        try:
            r = cb(*args)
            if asyncio.iscoroutine(r):
                await r
        except Exception as exc:  # never let a UI callback kill capture
            if cb is not self.on_error and self.on_error is not None:
                await self._emit(self.on_error, type(exc).__name__)

    async def _error(self, message: str) -> None:
        await self._emit(self.on_error, message)

    def _stopping(self) -> bool:
        return self._stop_flag.is_set() or self.stop_event.is_set()

    # ---- source wrapper ----
    async def _source(self, inner: AsyncIterator[tuple[bytes, int]]) -> AsyncIterator[tuple[bytes, int]]:
        """Capture-time gating (PTT/auto-talk) with a background pump.

        The VAD/STT pipeline can block for seconds on a cloud STT final
        (MiMo ~2-3 s). A pump task keeps pulling microphone chunks meanwhile
        and applies mute / flush state at capture time, so speech spoken
        while the previous utterance is still transcribing is queued (not
        dropped because PTT was already released when the pipeline reads it).
        Audio queued before a mute carries its mute generation and is
        discarded when the pipeline reads it, so it never reaches STT or
        acts after the user muted.
        """
        q: asyncio.Queue = asyncio.Queue()
        done = object()

        async def pump() -> None:
            try:
                async for pcm, rate in inner:
                    if self._stopping():
                        break
                    pre = b""
                    pre_rate = rate
                    tail_chunk = False
                    tail_epoch = 0
                    flush_after_tail = False
                    flush_before_pre = False
                    with self._state_lock:
                        tracking = self._ptt_tracking
                        held = self._ptt_held
                        allow = self._ptt_allow_preroll
                        if self._ptt_just_held:
                            self._ptt_just_held = False
                            if self._ptt_release_flush_pending:
                                self._ptt_release_flush_pending = False
                                self._flush.clear()
                                flush_before_pre = True
                            pre = bytes(self._preroll_pcm)
                            pre_rate = self._preroll_rate or rate
                            self._preroll_clear_locked()
                        elif self._ptt_tail_active and not held:
                            tail_chunk = True
                            tail_epoch = self._ptt_tail_epoch
                            secs = (len(pcm) / 2.0 / rate) if rate > 0 else 0.0
                            self._ptt_tail_elapsed += secs
                            if self._ptt_tail_elapsed >= _PTT_TAIL_S:
                                self._ptt_tail_active = False
                                self._ptt_tail_elapsed = 0.0
                                self._ptt_release_flush_pending = False
                                self._flush.clear()
                                flush_after_tail = True
                        if (
                            tracking
                            and not held
                            and allow
                            and not tail_chunk
                            and not self._ptt_tail_active
                        ):
                            self._preroll_add_locked(pcm, rate)
                    if flush_before_pre:
                        q.put_nowait(("flush", rate))
                    if pre:
                        with self._state_lock:
                            ring_epoch = self._mute_epoch
                        q.put_nowait(("pcm", pre, pre_rate, ring_epoch))
                    if tail_chunk:
                        if pcm:
                            q.put_nowait(("pcm", pcm, rate, tail_epoch))
                        if flush_after_tail:
                            q.put_nowait(("flush", rate))
                        continue
                    if self._flush.is_set():
                        self._flush.clear()
                        q.put_nowait(("flush", rate))
                        continue
                    if self._muted.is_set():
                        continue
                    with self._state_lock:
                        epoch = self._mute_epoch
                    if self.on_level is not None and pcm:
                        now = time.monotonic()
                        if now - self._last_level >= _LEVEL_EVERY_S:
                            self._last_level = now
                            level = mic_level_from_db(rms_dbfs(pcm))
                            await self._emit(self.on_level, level)
                    q.put_nowait(("pcm", pcm, rate, epoch))
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # surfaced to the consumer on next pull
                q.put_nowait(("error", exc))
            finally:
                q.put_nowait(done)

        def drop_stale(drop_epoch: int) -> None:
            kept = []
            while True:
                try:
                    item = q.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if item is done:
                    kept.append(item)
                elif item[0] == "pcm" and item[3] < drop_epoch:
                    continue
                else:
                    kept.append(item)
            for item in kept:
                q.put_nowait(item)

        pump_task = asyncio.create_task(pump())
        last_drop = self._effective_drop_epoch()
        try:
            while True:
                item = await q.get()
                if item is done:
                    return
                if item[0] == "error":
                    raise item[1]
                drop_epoch = self._effective_drop_epoch()
                if drop_epoch != last_drop:
                    last_drop = drop_epoch
                    drop_stale(drop_epoch)
                if self._stopping():
                    return
                if item[0] == "flush":
                    yield (b"", item[1])
                elif item[3] >= drop_epoch:
                    yield (item[1], item[2])
        finally:
            if not pump_task.done():
                pump_task.cancel()
                try:
                    await pump_task
                except (asyncio.CancelledError, Exception):
                    pass

    async def _on_final_with_context(self, text: str) -> None:
        """Remember this finalized utterance for the next STT request, then emit."""
        if self._memory_context is not None:
            try:
                self._memory_context.remember_user_text(text)
            except Exception:
                pass
        await self._emit(self.on_final, text)

    def _make_pipeline(self, stt) -> VoicePipeline:
        return VoicePipeline(
            stt,
            self.decider,
            partial_every_s=getattr(self.cfg, "partial_every_s", 1.0),
            manual=self.manual,
            min_words_for_intent=2,
            # Act on partials only after a second partial: one short first
            # partial can mishear a command ("Open the front." vs "open
            # Chrome"); the second look or the final is much more reliable.
            partial_intent_after=2,
            early=early_enabled(self.cfg),
            # sherpa-onnx Silero VAD: cut the mic stream into speech segments;
            # the current segment is decoded every partial_every_s (simulated
            # streaming, like sherpa-onnx-vad-microphone-simulated-streaming-asr
            # with an offline recognizer) and finalized on its end. Falls back
            # to the energy VAD when sherpa_onnx or silero_vad.onnx is missing.
            vad_kind="silero",
            on_intent=self.on_intent,
            on_final=self._on_final_with_context,
            on_partial=self.on_partial,
            on_processing=self.on_processing,
            late_partials=self.late_partials,
            fast_intent=self.fast_intent,
            fast_stop=self.fast_stop,
            discard_epoch=self._effective_drop_epoch,
        )

    async def _run_once(self, stt) -> None:
        pipeline = self._make_pipeline(stt)
        if self.wav_path:
            source = self._source(wav_chunks(str(self.wav_path), realtime=True))
        else:
            if not self._mic_resolved:
                self._mic_index = await asyncio.to_thread(pick_input_device, self.mic_device)
                self._mic_resolved = True
                if self.on_log is not None:
                    await self._emit(self.on_log, f"voice mic: {input_device_label(self._mic_index)}")
            source = self._source(mic_chunks(device=self._mic_index))
        await pipeline.run(source)

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        self.stop_event.clear()
        if self._stop_flag.is_set():
            return

        stt = self._stt
        if stt is None:
            try:
                provider = self.context_provider or stt_session_context.current_text
                try:
                    stt = make_stt(self.cfg.stt, self.cfg, context_provider=provider)
                except TypeError:
                    stt = make_stt(self.cfg.stt, self.cfg)
                    setter = getattr(stt, "set_context_provider", None)
                    if callable(setter):
                        setter(provider)
            except Exception as exc:
                await self._error(f"stt: {exc}")
                return
            self._stt = stt

        try:
            if self.wav_path:
                try:
                    await self._run_once(stt)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    await self._error(f"voice: {exc}")
                return

            # Live microphone: reopen on errors and keep listening until stopped.
            while not self._stopping():
                try:
                    await self._run_once(stt)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    await self._error(f"mic: {exc}")
                    self._mic_resolved = False
                if self._stopping():
                    return
                try:
                    await asyncio.sleep(2.0)
                except asyncio.CancelledError:
                    raise
        finally:
            with self._state_lock:
                self._preroll_clear_locked()
                self._ptt_tail_active = False
                self._ptt_just_held = False
                self._ptt_release_flush_pending = False
            aclose = getattr(stt, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except Exception:
                    pass
            if self._stt is stt:
                self._stt = None
