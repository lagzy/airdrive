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
        self._mic_resolved = False
        self._mic_index: int | None = None
        self.stop_event = asyncio.Event()
        self._stop_flag = threading.Event()
        self._muted = threading.Event()
        self._flush = threading.Event()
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

    def set_muted(self, muted: bool) -> None:
        if muted:
            self._muted.set()
        else:
            self._muted.clear()

    def flush_now(self) -> None:
        """Finalize the current utterance now (push-to-talk release).

        The next microphone chunk is sent through as an empty flush sentinel;
        the pipeline ends the VAD segment and transcribes its final even
        while the mic is muted again."""
        self._flush.set()

    def set_stop(self) -> None:
        self._stop_flag.set()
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
        """
        q: asyncio.Queue = asyncio.Queue()
        done = object()

        async def pump() -> None:
            try:
                async for pcm, rate in inner:
                    if self._stopping():
                        break
                    if self._flush.is_set():
                        self._flush.clear()
                        q.put_nowait((b"", rate))
                        continue
                    if self._muted.is_set():
                        continue
                    if self.on_level is not None and pcm:
                        now = time.monotonic()
                        if now - self._last_level >= _LEVEL_EVERY_S:
                            self._last_level = now
                            level = mic_level_from_db(rms_dbfs(pcm))
                            await self._emit(self.on_level, level)
                    q.put_nowait((pcm, rate))
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # surfaced to the consumer on next pull
                q.put_nowait(("__error__", exc))
            finally:
                q.put_nowait(done)

        pump_task = asyncio.create_task(pump())
        try:
            while True:
                item = await q.get()
                if item is done:
                    return
                if isinstance(item[0], str):
                    raise item[1]
                if self._stopping():
                    return
                yield item
        finally:
            if not pump_task.done():
                pump_task.cancel()
                try:
                    await pump_task
                except (asyncio.CancelledError, Exception):
                    pass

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
            on_final=self.on_final,
            on_partial=self.on_partial,
            on_processing=self.on_processing,
            late_partials=self.late_partials,
            fast_intent=self.fast_intent,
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
                stt = make_stt(self.cfg.stt, self.cfg)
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
            aclose = getattr(stt, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except Exception:
                    pass
            if self._stt is stt:
                self._stt = None
