"""Audio sources yielding mono PCM16 chunks: WAV files (real-time paced or
fast) and the live microphone (optional `voice` extra)."""

from __future__ import annotations

import array
import asyncio
import os
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator

CHUNK_MS = 30


def read_wav(path: str | Path) -> tuple[bytes, int]:
    """Return (mono PCM16LE bytes, sample_rate). Reject incomplete frames before transcription."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError("only 16-bit PCM WAV is supported")
        rate = w.getframerate()
        ch = w.getnchannels()
        frames = w.getnframes()
        data = w.readframes(frames)
        if len(data) != frames * ch * 2:
            raise ValueError("truncated PCM WAV: audio ends before the declared frame count")
        # getnframes() rounds down. A further read stays inside the WAV data chunk.
        if w.readframes(1):
            raise ValueError("truncated PCM WAV: incomplete final frame")
    if ch == 1:
        return data, rate
    samples = array.array("h")
    samples.frombytes(data)
    mono = array.array("h", (sum(samples[i : i + ch]) // ch for i in range(0, len(samples), ch)))
    return mono.tobytes(), rate


def write_wav(path: str | Path, pcm: bytes, rate: int) -> None:
    if rate <= 0:
        raise ValueError("WAV sample rate must be positive")
    if len(pcm) % 2:
        raise ValueError("PCM16 audio must contain whole samples")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)


def resample(pcm: bytes, src: int, dst: int) -> bytes:
    """Linear resampling of mono PCM16, good enough for speech."""
    if src == dst:
        return pcm
    s = array.array("h")
    s.frombytes(pcm)
    n = int(len(s) * dst / src)
    if src > dst > 0 and src % dst == 0:
        # Every output lands on an input sample. Keep the same floor length.
        step = src // dst
        return s[: n * step : step].tobytes()
    out = array.array("h", [0]) * n
    if 2 * src == 3 * dst:
        # 24 kHz to 16 kHz: each triple yields its first sample and the midpoint
        # of the other two. A trailing pair contributes only its first sample.
        out[::2] = s[:-1:3]
        for i, a, b in zip(range(1, n, 2), s[1::3], s[2::3]):
            out[i] = int((a + b) / 2)  # truncate toward zero, including negative halves
        return out.tobytes()
    for i in range(n):
        pos = i * src / dst
        j = int(pos)
        frac = pos - j
        a = s[j] if j < len(s) else 0
        b = s[j + 1] if j + 1 < len(s) else a
        out[i] = int(a + (b - a) * frac)
    return out.tobytes()


async def wav_chunks(
    path: str | Path, realtime: bool = True, chunk_ms: int = CHUNK_MS
) -> AsyncIterator[tuple[bytes, int]]:
    # PowerShell can pass ~ through to --voice-file. Keep explicit ./~/ paths literal.
    source = Path(path).expanduser() if str(path).startswith(("~/", "~" + os.sep)) else path
    try:
        pcm, rate = read_wav(source)
    except OSError as exc:
        # Keep the user's spelling in errors so a profile name cannot break redirected output.
        if exc.filename == str(source):
            exc.filename = str(path)
        raise
    step = rate * chunk_ms // 1000 * 2
    for i in range(0, len(pcm), step):
        if realtime:
            await asyncio.sleep(chunk_ms / 1000)
        yield pcm[i : i + step], rate


@dataclass(frozen=True)
class InputDevice:
    index: int
    name: str
    hostapi: str
    max_channels: int
    default_rate: int


def _sounddevice():
    try:
        import sounddevice as sd
    except ImportError as exc:  # pragma: no cover - optional
        raise RuntimeError("live mic needs the voice extra: pip install 'airdrive[voice]'") from exc
    return sd


def _clean_device_name(name: object) -> str:
    return " ".join(str(name or "").split())


_VIRTUAL_INPUT_HINTS = (
    "sound mapper",
    "primary sound",
    "переназначение",
    "первичный драйвер",
)


def list_input_devices() -> list[InputDevice]:
    """Input devices for the settings picker (virtual mappers skipped)."""
    sd = _sounddevice()
    try:
        hostapis = list(sd.query_hostapis())
    except Exception:
        hostapis = []
    try:
        devices = list(sd.query_devices())
    except Exception:
        return []
    out: list[InputDevice] = []
    seen: set[str] = set()
    for idx, info in enumerate(devices):
        try:
            channels = int(info.get("max_input_channels") or 0)
        except Exception:
            continue
        if channels <= 0:
            continue
        name = _clean_device_name(info.get("name"))
        if not name:
            continue
        low = name.casefold()
        if any(tag in low for tag in _VIRTUAL_INPUT_HINTS):
            continue
        if low in seen:
            continue
        seen.add(low)
        host = ""
        try:
            host = _clean_device_name(hostapis[int(info.get("hostapi", 0))].get("name"))
        except Exception:
            pass
        try:
            default_rate = int(round(float(info.get("default_samplerate") or 0)))
        except Exception:
            default_rate = 0
        out.append(InputDevice(idx, name, host, channels, default_rate))
    return out


def _probe_input_alive(sd, index: int, samplerate: int = 16000, seconds: float = 0.35) -> bool:
    """True when a short recording contains real signal, not digital silence."""
    try:
        sd.check_input_settings(device=index, samplerate=samplerate, channels=1, dtype="int16")
        frames = max(1, int(samplerate * seconds))
        data = sd.rec(frames, samplerate=samplerate, channels=1, dtype="int16", device=index)
        sd.wait()
        arr = data.reshape(-1).astype("float32")
        if arr.size == 0:
            return False
        rms = float(((arr * arr).mean()) ** 0.5)
        return rms >= 1.5
    except Exception:
        return False


def pick_input_device(preference: object = None) -> int | None:
    """Resolve an explicit mic preference or auto-pick a working input.

    Preference can be "auto", a device index, or a device name. Auto keeps
    the OS default input only if it is delivering real signal; otherwise it
    falls back to the first other input that passes a short probe. Falls back
    to the OS default if no candidate passes.
    """
    sd = _sounddevice()
    pref = str(
        preference if preference is not None else os.environ.get("AIRDRIVE_MIC_DEVICE", "")
    ).strip()
    devices = list_input_devices()

    if pref and pref.casefold() != "auto":
        chosen: int | None = None
        if pref.lstrip("-").isdigit():
            idx = int(pref)
            try:
                info = sd.query_devices(idx)
                if int(info.get("max_input_channels") or 0) > 0:
                    chosen = idx
            except Exception:
                chosen = None
        else:
            want = _clean_device_name(pref).casefold()
            for dev in devices:
                if dev.name.casefold() == want or want in dev.name.casefold():
                    chosen = dev.index
                    break
        if chosen is not None:
            return chosen

    default_idx: int | None = None
    try:
        raw = sd.default.device
        if isinstance(raw, (tuple, list)) and raw:
            if raw[0] is not None and int(raw[0]) >= 0:
                default_idx = int(raw[0])
        elif isinstance(raw, int) and raw >= 0:
            default_idx = int(raw)
    except Exception:
        default_idx = None

    if default_idx is not None and any(dev.index == default_idx for dev in devices):
        if _probe_input_alive(sd, default_idx):
            return default_idx

    for dev in devices:
        if dev.index == default_idx:
            continue
        if _probe_input_alive(sd, dev.index):
            return dev.index

    if default_idx is not None:
        return default_idx
    return devices[0].index if devices else None


def input_device_label(index: int | None) -> str:
    if index is None:
        return "default input"
    try:
        sd = _sounddevice()
        info = sd.query_devices(int(index))
        name = _clean_device_name(info.get("name")) or f"device #{index}"
        return f"#{int(index)} {name}"
    except Exception:
        return f"device #{int(index)}"


async def mic_chunks(
    rate: int = 16000,
    chunk_ms: int = CHUNK_MS,
    device: object = None,
) -> AsyncIterator[tuple[bytes, int]]:
    """Live microphone via sounddevice, auto-selecting a non-silent input."""
    sd = _sounddevice()
    if device is None:
        chosen = await asyncio.to_thread(pick_input_device, None)
    else:
        try:
            chosen = int(device)
        except (TypeError, ValueError):
            chosen = await asyncio.to_thread(pick_input_device, device)
    try:
        sd.stop()
    except Exception:
        pass

    actual_rate = int(rate)
    try:
        sd.check_input_settings(device=chosen, samplerate=actual_rate, channels=1, dtype="int16")
    except Exception:
        try:
            info = sd.query_devices(chosen) if chosen is not None else sd.query_devices(kind="input")
            fallback_rate = int(round(float(info.get("default_samplerate") or 0)))
            if fallback_rate <= 0:
                raise RuntimeError("no supported sample rate")
            sd.check_input_settings(device=chosen, samplerate=fallback_rate, channels=1, dtype="int16")
            actual_rate = fallback_rate
        except Exception as exc:
            raise RuntimeError(
                f"microphone unavailable ({input_device_label(chosen)}): {exc}"
            ) from exc

    loop = asyncio.get_running_loop()
    q: asyncio.Queue[bytes] = asyncio.Queue()

    def cb(indata, frames, t, status):  # pragma: no cover - needs hardware
        loop.call_soon_threadsafe(q.put_nowait, bytes(indata))

    blocksize = max(1, int(actual_rate * chunk_ms / 1000))
    kwargs = dict(
        samplerate=actual_rate,
        channels=1,
        dtype="int16",
        blocksize=blocksize,
        callback=cb,
    )
    if chosen is not None:
        kwargs["device"] = chosen
    try:
        stream = sd.RawInputStream(**kwargs)
    except Exception as exc:
        raise RuntimeError(
            f"microphone opening failed ({input_device_label(chosen)}): {exc}"
        ) from exc
    with stream:
        while True:
            raw = await q.get()
            if actual_rate != int(rate) and raw:
                raw = resample(raw, actual_rate, int(rate))
            yield raw, int(rate)
