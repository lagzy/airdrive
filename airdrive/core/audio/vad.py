"""Energy VAD with adaptive noise floor and hangover. Pure Python.

The utterance ends after `hangover_ms` of silence. A steady sound below the
speech level (a fan or a hum close to the mic) is not silence to an energy
gate, so on its own it would keep the utterance open until it stops or
`max_utterance_s`. Noise escape: once the sound after the speech has stayed
at least `noise_escape_db` under its loudest part and within
`noise_steady_db` of one level for `noise_escape_ms`, the utterance ends
anyway. Speech rises and falls by more than that from syllable to syllable,
so it is never taken for that noise.
A shorter hangover was measured and dropped: below 500 ms it cut off words
said after a short pause (docs/benchmarks.md, end-of-speech replay).
"""

from __future__ import annotations

import array
import math
from dataclasses import dataclass, field


def rms_dbfs(pcm: bytes) -> float:
    s = array.array("h")
    s.frombytes(pcm[: len(pcm) // 2 * 2])
    if not s:
        return -120.0
    acc = sum(x * x for x in s) / len(s)
    if acc <= 0:
        return -120.0
    return 20 * math.log10(math.sqrt(acc) / 32768.0)


@dataclass
class VADEvent:
    kind: str  # start | speech | end
    pcm: bytes = b""  # whole utterance so far (speech) or final (end)
    t: float = 0.0  # seconds since stream start


@dataclass
class EnergyVAD:
    rate: int = 16000
    margin_db: float = 12.0  # above the noise floor
    min_db: float = -45.0  # absolute floor for speech
    start_ms: int = 90  # speech needed to open
    hangover_ms: int = 500  # silence needed to close
    noise_escape_ms: int = 750  # steady noise this long after speech closes too (0: off)
    noise_escape_db: float = 10.0  # at least this far below the loudest speech
    noise_steady_db: float = 6.0  # and within this range of levels the whole time
    max_utterance_s: float = 20.0
    noise_db: float = -60.0
    # Audio kept before the chunk that opens speech (so word onsets are not
    # clipped, including in auto-talk). Time-based rather than chunk-count so
    # small chunks cannot shrink it below the 160 ms lead-in; 300 ms leaves at
    # least ~160 ms before onset after the 90 ms start detector.
    preroll_ms: int = 300
    base_hangover_ms: int = 0  # endpoint reset value (0 -> hangover_ms)
    _voiced_samples: int = 0
    _silent_samples: int = 0
    _steady_samples: int = 0  # how long the sound has been steady and quiet
    _steady_lo: float = 0.0  # the range of levels in that run
    _steady_hi: float = 0.0
    _peak_db: float = -120.0  # loudest chunk of this utterance
    _active: bool = False
    _buf: bytearray = field(default_factory=bytearray)
    _pre: list[bytes] = field(default_factory=list)
    _pre_bytes: int = 0
    _total_samples: int = 0

    def __post_init__(self) -> None:
        if not self.base_hangover_ms:
            self.base_hangover_ms = int(self.hangover_ms)
        self.hangover_ms = self.base_hangover_ms
        self.preroll_ms = max(160, int(self.preroll_ms))

    def _remember_pre(self, pcm: bytes) -> None:
        """Keep the newest chunk whole and at least `preroll_ms` of earlier audio."""
        self._pre.append(pcm)
        self._pre_bytes += len(pcm)
        limit = max(2, int(self.rate * self.preroll_ms / 1000) * 2)
        # Never pop the newest chunk; keep enough history before it to cover
        # the lead-in even when chunks are larger than the window.
        while len(self._pre) > 2:
            prior = self._pre_bytes - len(self._pre[-1])
            if prior - len(self._pre[0]) < limit:
                break
            self._pre_bytes -= len(self._pre.pop(0))

    def _clear_pre(self) -> None:
        self._pre = []
        self._pre_bytes = 0

    @property
    def _t(self) -> float:
        return self._total_samples / self.rate

    def set_hangover_ms(self, ms: int) -> None:
        """Tune how long the current pause may last (e.g. a thinking pause
        after an unfinished phrase vs. a completed request)."""
        limit = max(150, int(self.max_utterance_s * 1000))
        self.hangover_ms = max(150, min(int(ms), limit))

    def feed(self, pcm: bytes, *, emit_speech: bool = True) -> list[VADEvent]:
        """Process every sample. Callers can skip the growing speech snapshot between partials."""
        # Count PCM16 samples so fractional milliseconds survive across chunks.
        if not pcm:
            return []
        samples = len(pcm) // 2
        self._total_samples += samples
        db = rms_dbfs(pcm)
        voiced = db > max(self.min_db, self.noise_db + self.margin_db)
        if not voiced and not self._active:
            self.noise_db = 0.95 * self.noise_db + 0.05 * db
        out: list[VADEvent] = []
        if not self._active:
            # Time-based pre-roll (default 300 ms) so auto-talk word onsets
            # survive the 90 ms start detector regardless of chunk size.
            self._remember_pre(pcm)
            self._voiced_samples = self._voiced_samples + samples if voiced else 0
            self._peak_db = max(self._peak_db, db) if voiced else -120.0
            if self._voiced_samples * 1000 >= self.start_ms * self.rate:
                self._active = True
                self._silent_samples = 0
                self._steady_samples = 0
                self.hangover_ms = self.base_hangover_ms
                self._buf = bytearray(b"".join(self._pre))
                out.append(VADEvent("start", t=self._t))
            return out
        self._buf.extend(pcm)
        resumed = self._silent_samples > 0
        if voiced:
            if resumed:
                # Speech resumed during a pause: start the endpoint wait
                # over from the normal base value; a new partial can tune
                # it again for the rest of this utterance. Also treat the
                # resumed voice as the new peak so a softer continuation is
                # not mistaken for steady room noise by the noise escape.
                self.hangover_ms = self.base_hangover_ms
                self._steady_samples = 0
                self._steady_lo = self._steady_hi = db
                self._peak_db = db
            else:
                self._peak_db = max(self._peak_db, db)
        self._silent_samples = 0 if voiced else self._silent_samples + samples
        self._steady(db, voiced, samples)
        if emit_speech:
            out.append(VADEvent("speech", bytes(self._buf), self._t))
        escaped = self.noise_escape_ms > 0 and self._steady_samples * 1000 >= self.noise_escape_ms * self.rate
        if escaped:
            # That steady sound is the room now: the next request has to rise
            # above it, and the noise alone opens nothing.
            self.noise_db = max(self.noise_db, self._steady_hi)
        if (
            self._silent_samples * 1000 >= self.hangover_ms * self.rate
            or escaped
            or len(self._buf) / 2 / self.rate >= self.max_utterance_s
        ):
            out.append(VADEvent("end", bytes(self._buf), self._t))
            self._active = False
            self._voiced_samples = 0
            self._peak_db = -120.0
            self._buf = bytearray()
            self._clear_pre()
            self.hangover_ms = self.base_hangover_ms
        return out

    def utterance(self) -> bytes:
        """The open utterance so far (pre-roll included), or b"" between utterances."""
        return bytes(self._buf) if self._active else b""

    def _steady(self, db: float, voiced: bool, samples: int) -> None:
        """Track the run of quiet, steady sound (see the module doc). Silence
        neither extends nor breaks it: the hangover handles silence."""
        if not voiced:
            return
        if db > self._peak_db - self.noise_escape_db:
            self._steady_samples = 0  # speech-loud: not noise
            return
        lo, hi = min(self._steady_lo, db), max(self._steady_hi, db)
        if self._steady_samples and hi - lo <= self.noise_steady_db:
            self._steady_lo, self._steady_hi = lo, hi
            self._steady_samples += samples
        else:  # the first quiet chunk, or the level moved: a new run starts here
            self._steady_lo = self._steady_hi = db
            self._steady_samples = samples

    def flush(self) -> list[VADEvent]:
        out: list[VADEvent] = []
        if self._active and self._buf:
            out.append(VADEvent("end", bytes(self._buf), self._t))
        # Full reset so a flush (push-to-talk release) starts the next
        # utterance clean instead of carrying the previous pre-roll/voicing.
        self._active = False
        self._buf = bytearray()
        self._voiced_samples = 0
        self._silent_samples = 0
        self._steady_samples = 0
        self._peak_db = -120.0
        self._clear_pre()
        self.hangover_ms = self.base_hangover_ms
        return out


class HoldVAD:
    """Manual push-to-talk recorder: opens on the first delivered chunk,
    never auto-ends on silence, and returns everything on flush (release).

    Chunks reaching the pipeline in hold mode are already gated by the
    push-to-talk key; the utterance ends only on the explicit flush sentinel.
    """

    def __init__(self, rate: int = 16000):
        self.rate = int(rate) or 16000
        self.noise_db = -60.0
        self._active = False
        self._buf = bytearray()
        self._total = 0

    @property
    def _t(self) -> float:
        return self._total / self.rate

    def set_hangover_ms(self, _ms: int) -> None:
        """HoldVAD ends only on the explicit flush, never on silence."""
        return None

    def feed(self, pcm: bytes, *, emit_speech: bool = True) -> list[VADEvent]:
        if not pcm:
            return []
        n = len(pcm) // 2
        if not n:
            return []
        self._total += n
        out: list[VADEvent] = []
        if not self._active:
            self._active = True
            self._buf = bytearray(pcm)
            out.append(VADEvent("start", t=self._t))
        else:
            self._buf.extend(pcm)
        if emit_speech:
            out.append(VADEvent("speech", bytes(self._buf), self._t))
        return out

    def utterance(self) -> bytes:
        return bytes(self._buf) if self._active else b""

    def flush(self) -> list[VADEvent]:
        out: list[VADEvent] = []
        if self._active and self._buf:
            out.append(VADEvent("end", bytes(self._buf), self._t))
        self._active = False
        self._buf = bytearray()
        self._total = 0
        return out


def silero_model_path() -> str | None:
    """Path to the sherpa-onnx Silero VAD model (silero_vad.onnx), or None."""
    import os
    from pathlib import Path

    env = os.environ.get("AIRDRIVE_SILERO_VAD")
    if env and os.path.isfile(env):
        return env
    p = Path.home() / "airdrive-services" / "models" / "silero_vad.onnx"
    return str(p) if p.is_file() else None


class SileroVAD:
    """sherpa-onnx Silero VAD, same events/interface as :class:`EnergyVAD`.

    The sherpa-onnx vad-microphone-simulated-streaming-asr pattern for a
    non-streaming recognizer: Silero VAD flags speech while the current
    utterance so far is returned for partial ("simulated streaming")
    transcription. Its internal silence segments are drained, not used as
    the endpoint: the endpoint is the adaptive hangover below, so a thinking
    pause does not cut the request and resumed speech stays in the same
    utterance.
    Requires the optional ``sherpa_onnx`` + ``numpy`` (silero fallback:
    :func:`make_vad` returns EnergyVAD when they are missing).
    """

    def __init__(
        self,
        rate: int = 16000,
        model_path: str | None = None,
        threshold: float = 0.5,
        min_silence_s: float = 0.5,
        min_speech_s: float = 0.25,
        max_speech_s: float = 20.0,
        num_threads: int = 1,
        hangover_ms: int | None = None,
        preroll_ms: int = 1000,
    ):
        import sherpa_onnx

        path = model_path or silero_model_path()
        if not path:
            raise FileNotFoundError("silero_vad.onnx not found (set AIRDRIVE_SILERO_VAD)")
        self.rate = int(rate)
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = path
        cfg.silero_vad.threshold = float(threshold)
        cfg.silero_vad.min_silence_duration = float(min_silence_s)
        cfg.silero_vad.min_speech_duration = float(min_speech_s)
        cfg.silero_vad.max_speech_duration = float(max_speech_s)
        cfg.sample_rate = self.rate
        cfg.num_threads = int(num_threads)
        self._vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60)
        self.noise_db: float = -60.0  # adaptive noise floor (dBFS)
        self._active = False
        self._total = 0
        self._cur_pcm = b""
        # The end of an utterance is decided here (same silence/hangover +
        # steady-noise escape as EnergyVAD), not by Silero's internal silence
        # timer: on a noisy mic Silero's speech flag flickers, so its segment
        # never finalizes and no "end" event would ever arrive.
        self._pre: list[bytes] = []
        self._pre_bytes = 0
        self.preroll_ms = max(160, int(preroll_ms))
        self._silent_samples = 0
        self._steady_samples = 0
        self._steady_lo = 0.0
        self._steady_hi = 0.0
        self._peak_db = -120.0
        self.margin_db = 12.0
        self.min_db = -45.0
        self.base_hangover_ms = int(hangover_ms) if hangover_ms else (int(min_silence_s * 1000) or 500)
        self.hangover_ms = self.base_hangover_ms
        self.noise_escape_ms = 750
        self.noise_escape_db = 10.0
        self.noise_steady_db = 6.0
        self.max_utterance_s = float(max_speech_s)
        # 2-pass 80 Hz one-pole high-pass on the mic stream: strips DC and
        # rumble/hum (laptop/Bluetooth mics) before the VAD, the RMS level
        # and the transcription.
        self._hp_a = 1.0 / (1.0 + 2.0 * math.pi * 80.0 / self.rate)
        self._hp_state = [[0.0, 0.0], [0.0, 0.0]]

    @property
    def _t(self) -> float:
        return self._total / self.rate

    def set_hangover_ms(self, ms: int) -> None:
        """Tune how long the current pause may last (thinking vs. done)."""
        limit = max(150, int(self.max_utterance_s * 1000))
        self.hangover_ms = max(150, min(int(ms), limit))

    @staticmethod
    def _pcm16(samples) -> bytes:
        import numpy as np

        x = np.asarray(samples, dtype=np.float32)
        if not x.size:
            return b""
        return np.clip(x * 32768.0, -32768.0, 32767.0).astype(np.int16).tobytes()

    def _track_steady(self, db: float, voiced: bool, samples: int) -> None:
        if not voiced:
            return
        if db > self._peak_db - self.noise_escape_db:
            self._steady_samples = 0
            return
        lo, hi = min(self._steady_lo, db), max(self._steady_hi, db)
        if self._steady_samples and hi - lo <= self.noise_steady_db:
            self._steady_lo, self._steady_hi = lo, hi
            self._steady_samples += samples
        else:
            self._steady_lo = self._steady_hi = db
            self._steady_samples = samples

    def _remember_pre(self, pcm: bytes) -> None:
        self._pre.append(pcm)
        self._pre_bytes += len(pcm)
        limit = max(2, int(self.rate * self.preroll_ms / 1000) * 2)
        while len(self._pre) > 2:
            prior = self._pre_bytes - len(self._pre[-1])
            if prior - len(self._pre[0]) < limit:
                break
            self._pre_bytes -= len(self._pre.pop(0))

    def _end_utterance(self) -> None:
        self._active = False
        self._cur_pcm = b""
        self._pre = []
        self._pre_bytes = 0
        self._silent_samples = 0
        self._steady_samples = 0
        self._peak_db = -120.0
        self.hangover_ms = self.base_hangover_ms
        try:
            self._vad.reset()
        except Exception:
            pass

    def feed(self, pcm: bytes, *, emit_speech: bool = True) -> list[VADEvent]:
        import numpy as np

        if not pcm:
            return []
        n = len(pcm) // 2
        if not n:
            return []
        x = np.frombuffer(pcm[: n * 2], dtype=np.int16).astype(np.float32) / 32768.0
        self._total += n
        a = self._hp_a
        for p in range(2):
            px, py = self._hp_state[p]
            out_x = np.empty_like(x)
            for i in range(n):
                xi = float(x[i])
                cur = xi - px + a * py
                out_x[i] = cur
                px = xi
                py = cur
            self._hp_state[p] = (px, py)
            x = out_x
        pcm_f = np.clip(x * 32768.0, -32768.0, 32767.0).astype(np.int16).tobytes()
        acc = float(np.mean(x * x))
        db = 20.0 * math.log10(math.sqrt(acc)) if acc > 1e-12 else -120.0
        voiced = db > max(self.min_db, self.noise_db + self.margin_db)

        self._vad.accept_waveform(x)
        speech_now = bool(self._vad.is_speech_detected())
        out: list[VADEvent] = []
        if not self._active:
            if not voiced:
                self.noise_db = 0.95 * self.noise_db + 0.05 * db
            self._remember_pre(pcm_f)  # time-based (~1 s) pre-roll
            if speech_now:
                self._active = True
                self._cur_pcm = b"".join(self._pre)
                self._silent_samples = 0
                self._steady_samples = 0
                self._peak_db = db if voiced else -120.0
                self.hangover_ms = self.base_hangover_ms
                out.append(VADEvent("start", t=self._t))
                if emit_speech and self._cur_pcm:
                    out.append(VADEvent("speech", self._cur_pcm, self._t))
            return out

        self._cur_pcm += pcm_f
        resumed = self._silent_samples > 0
        if voiced:
            if resumed:
                self.hangover_ms = self.base_hangover_ms
                self._steady_samples = 0
                self._steady_lo = self._steady_hi = db
                self._peak_db = db
            else:
                self._peak_db = max(self._peak_db, db)
        self._silent_samples = 0 if voiced else self._silent_samples + n
        self._track_steady(db, voiced, n)
        if emit_speech and speech_now:
            out.append(VADEvent("speech", self._cur_pcm, self._t))

        escaped = (
            self.noise_escape_ms > 0
            and self._steady_samples * 1000 >= self.noise_escape_ms * self.rate
        )
        if escaped:
            self.noise_db = max(self.noise_db, self._steady_hi)

        # Silero ends an internal segment after its own short silence timer
        # (or when speech flickers on a noisy mic). Drain those segments so
        # the detector can flag resumed speech, but never let them end the
        # user's utterance: only the adaptive hangover / max length does.
        while not self._vad.empty():
            self._vad.pop()

        if (
            self._silent_samples * 1000 >= self.hangover_ms * self.rate
            or escaped
            or len(self._cur_pcm) / 2 / self.rate >= self.max_utterance_s
        ):
            out.append(VADEvent("end", self._cur_pcm, self._t))
            self._end_utterance()
        return out

    def utterance(self) -> bytes:
        return bytes(self._cur_pcm) if self._active else b""

    def flush(self) -> list[VADEvent]:
        out: list[VADEvent] = []
        if self._active and self._cur_pcm:
            out.append(VADEvent("end", self._cur_pcm, self._t))
        self._end_utterance()
        try:
            self._vad.flush()
        except Exception:
            pass
        while not self._vad.empty():
            self._vad.pop()
        return out


def make_vad(kind: str = "energy", rate: int = 16000, *, hangover_ms: int | None = None):
    """VAD for VoicePipeline: "energy" (RMS), "silero" (sherpa-onnx Silero)
    or "auto" (Silero when available, else energy). Unknown kinds and a
    missing sherpa_onnx/model fall back to EnergyVAD. `hangover_ms` sets the
    base auto-talk pause before finalizing."""
    k = (kind or "energy").strip().lower()
    if k in ("silero", "auto"):
        try:
            return SileroVAD(rate=rate, hangover_ms=hangover_ms)
        except Exception:
            pass
    if hangover_ms:
        return EnergyVAD(rate=rate, hangover_ms=int(hangover_ms))
    return EnergyVAD(rate=rate)
