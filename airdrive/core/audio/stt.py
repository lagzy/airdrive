"""Pluggable speech-to-text. Specs:

  openai:<model>          OpenAI /v1/audio/transcriptions (e.g. gpt-4o-mini-transcribe)
  groq:<model>            any OpenAI-compatible transcription endpoint via base_urls
  gemini:<model>          Google Gemini generateContent with inline WAV audio
  whisper-local[:<model>] a Whisper server on this Mac (whisper.cpp or faster-whisper),
                          loopback only: the audio never leaves the machine (README: Voice that stays on your Mac)
  openai-compatible:<model> a local or self-hosted server; the key is optional
  deepseek:asr            DeepSeek /v1/tools/asr (one model, up to 120 s per request;
                          only when DeepSeek is the model, see cli.serve_notes)
  parakeet:v3, canary:180m-flash, whisper:small, whisper:turbo
                          a speech model on this computer, no key (audio/local_speech.py)
  fake:<text>             returns fixed text (tests)

`stt_language` (config, `--stt-language`) is an ISO 639-1 code such as "es"
sent as the transcription `language` (Gemini: named in its prompt); empty
means the service detects it.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import io
import ipaddress
import json
import math
import re
import time
import wave
from typing import Protocol

import httpx

from ..config import Config, split_spec
from ..providers._http import _safe_error_text, client
from .local_speech import LocalSpeechError, LocalTranscription, is_local

LOCAL_VENDOR = "whisper-local"
LOCAL_RATE = 16000  # what Whisper models take; resampling here keeps the server simple
LOCAL_DEFAULT_MODEL = "whisper-1"  # whisper.cpp ignores the name; faster-whisper servers want a real one
_PRIORITIES = frozenset({"final", "early", "partial"})


def _priority_value(priority: str | None) -> str:
    text = str(priority or "").strip().lower()
    if not text:
        return "final"
    return text if text in _PRIORITIES else "partial"

# Codes for the languages the docs and the app offer. Any ISO 639-1 code works.
LANGUAGES = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "ar": "Arabic",
    "hi": "Hindi",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "ru": "Russian",
    "it": "Italian",
    "nl": "Dutch",
    "pl": "Polish",
    "tr": "Turkish",
    "uk": "Ukrainian",
}
_CODE = re.compile(r"^[a-z]{2,3}$")


def normalize_language(code: str | None) -> str:
    """ "es", "ES", "pt-BR", "pt_BR" -> "es", "es", "pt", "pt". "" or "auto" -> "".

    Whisper takes the bare ISO 639-1 code; the region only matters to the
    planner, which reads the same language either way."""
    raw = (code or "").strip().lower().replace("_", "-")
    if raw in {"", "auto", "detect"}:
        return ""
    base = raw.split("-", 1)[0]
    if not _CODE.match(base):
        raise ValueError(f"unknown language {code!r}: use an ISO 639-1 code such as es, fr or pt-BR, or auto")
    return base


def language_name(code: str | None) -> str:
    base = normalize_language(code)
    return LANGUAGES.get(base, base)


def is_mimo_model(model: str | None) -> bool:
    """True for the MiMo speech model, which auto-detects spoken language.

    MiMo must not be pinned to the configured ``stt_language`` (often ``en``
    for local Whisper/Parakeet): doing so forces Russian speech into English.
    Its neutral prompt transcribes the language actually spoken instead.
    """
    return "mimo" in str(model or "").strip().lower()


VENDOR_LABELS = {"openai": "OpenAI", "groq": "Groq", "deepseek": "DeepSeek", "gemini": "Gemini"}


class MissingSTTKey(RuntimeError):
    """The configured speech-to-text vendor has no key."""

    def __init__(self, name: str):
        super().__init__(f"no API key for STT {name}")
        vendor = split_spec(name)[0]
        self.vendor_label = VENDOR_LABELS.get(vendor, vendor)


def missing_key(stt: object) -> bool:
    """True when `stt` would refuse every utterance for want of a key, so a
    caller can say so before recording instead of after each utterance.
    Local, scripted and keyless backends have no key to miss. The backends'
    own transcribe() checks the same `key_missing`, so the two never disagree."""
    return getattr(stt, "key_missing", False) is True


class STT(Protocol):
    name: str

    async def transcribe(self, pcm: bytes, rate: int) -> str: ...


def pcm_to_wav(pcm: bytes, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


# Local OpenAI-compatible servers (LiteLLM, vLLM, faster-whisper-server, ...)
# often run without a key, like the openai-compatible planner provider.
KEYLESS_VENDORS = {"openai-compatible"}


class OpenAITranscription:
    def __init__(self, model: str, api_key: str | None, base_url: str, vendor: str = "openai", language: str = ""):
        self.model = model
        self.vendor = vendor
        self.name = f"{vendor}:{model}"
        self._key = api_key
        self.base_url = base_url
        self.language = normalize_language(language)
        self.last_ms = 0.0
        self.last_request: dict[str, str] = {}  # form fields of the last call (tests, logs); never the key

    def form(self) -> dict[str, str]:
        data = {"model": self.model, "response_format": "json"}
        if self.language:
            data["language"] = self.language
        return data

    @property
    def key_missing(self) -> bool:
        return not self._key and self.vendor not in KEYLESS_VENDORS

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        if self.key_missing:
            raise MissingSTTKey(self.name)
        t0 = time.perf_counter()
        data = self.form()
        self.last_request = data
        resp = await client(self.base_url).post(
            f"{self.base_url}/audio/transcriptions",
            headers={"authorization": f"Bearer {self._key}"} if self._key else {},
            data=data,
            files={"file": ("audio.wav", pcm_to_wav(pcm, rate), "audio/wav")},
            timeout=httpx.Timeout(30.0),
        )
        self.last_ms = (time.perf_counter() - t0) * 1000
        if resp.status_code >= 400:
            raise RuntimeError(f"STT HTTP {resp.status_code}: {_safe_error_text(resp.content, 200)}")
        return (resp.json().get("text") or "").strip()


class GeminiTranscription:
    _PROMPT = "Transcribe this audio verbatim. Return only the spoken words, or an empty string if there is no speech."

    def __init__(self, model: str, api_key: str | None, base_url: str, language: str = ""):
        self.model = (model or "gemini-3.5-flash-lite").removeprefix("models/")
        self.name = f"gemini:{self.model}"
        self._key = api_key
        self.base_url = base_url
        self.language = normalize_language(language)
        self.last_ms = 0.0

    @property
    def prompt(self) -> str:
        if not self.language:
            return self._PROMPT
        return f"The speaker uses {language_name(self.language)}. " + self._PROMPT

    @property
    def key_missing(self) -> bool:
        return not self._key

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        if self.key_missing:
            raise MissingSTTKey(self.name)
        audio_b64 = base64.b64encode(pcm_to_wav(pcm, rate)).decode("ascii")
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inline_data": {"mime_type": "audio/wav", "data": audio_b64}},
                        {"text": self.prompt},
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 256},
        }
        t0 = time.perf_counter()
        resp = await client(self.base_url).post(
            f"{self.base_url}/models/{self.model}:generateContent",
            headers={"x-goog-api-key": self._key, "content-type": "application/json"},
            json=payload,
            timeout=httpx.Timeout(30.0),
        )
        self.last_ms = (time.perf_counter() - t0) * 1000
        if resp.status_code >= 400:
            raise RuntimeError(f"STT HTTP {resp.status_code}: {_safe_error_text(resp.content, 200)}")
        parts = [
            part.get("text", "")
            for cand in resp.json().get("candidates", [])
            for part in cand.get("content", {}).get("parts", [])
            if part.get("text") and not part.get("thought")
        ]
        return "".join(parts).strip()


class LocalURLError(ValueError):
    """The local speech-to-text URL is not a loopback address."""


def loopback_url(url: str) -> str:
    """The base URL if it points at this Mac's loopback interface, else raise.

    Only literal 127.0.0.0/8 or ::1 pass: a name such as "localhost" could be
    pointed elsewhere in /etc/hosts, and anything else would send the audio
    off the Mac."""
    try:
        u = httpx.URL(url)
    except Exception as exc:
        raise LocalURLError(f"bad local speech-to-text URL {url!r}") from exc
    if u.scheme not in {"http", "https"} or not u.host:
        raise LocalURLError(f"local speech-to-text URL must be http://127.0.0.1:PORT/v1, got {url!r}")
    try:
        ok = ipaddress.ip_address(u.host).is_loopback
    except ValueError:
        ok = False
    if not ok:
        raise LocalURLError(f"local speech-to-text must listen on 127.0.0.1 (this Mac only), got host {u.host!r}")
    if u.userinfo:
        raise LocalURLError("local speech-to-text URL must not carry a user name or password")
    return str(u).rstrip("/")


class LocalWhisper(OpenAITranscription):
    """OpenAI-compatible transcription on a Whisper server bound to loopback.

    Audio stays on this Mac: the URL must be 127.0.0.1 or ::1, redirects are
    refused (never followed), proxy settings from the environment are ignored
    (a proxy would carry the audio off the Mac), and no key is sent."""

    def __init__(
        self,
        model: str,
        base_url: str,
        language: str = "",
        timeout_s: float = 60.0,
        context_provider=None,
    ):
        super().__init__(model or LOCAL_DEFAULT_MODEL, None, loopback_url(base_url), LOCAL_VENDOR, language)
        if is_mimo_model(self.model):
            # MiMo is multilingual on-device-style auto detection; never send
            # the config language hint that would translate Russian to English.
            self.language = ""
        self.timeout_s = timeout_s
        self.context_provider = context_provider
        self._client_obj: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None

    def set_context_provider(self, provider) -> None:
        """Install/remove a callable returning compact session context."""
        self.context_provider = provider

    def _context_value(self) -> str:
        """Optional per-session context for cloud STT (MiMo), sanitized/bounded.

        Local endpoints ignore it; the loopback service decides whether the
        active engine can use it and strips it before logging.
        """
        fn = self.context_provider
        if not callable(fn):
            return ""
        try:
            raw = fn()
        except Exception:
            return ""
        text = str(raw or "")
        text = "".join(ch if (ch >= " " or ch == " ") else " " for ch in text)
        text = " ".join(text.split()).strip()
        return text[:600]

    def form(self) -> dict[str, str]:
        """Base form plus optional dynamic session context (refreshed per call)."""
        data = super().form()
        context = self._context_value()
        if context:
            data["context"] = context
        return data

    @property
    def key_missing(self) -> bool:
        return False  # a Whisper server on this Mac takes no key

    def _client(self) -> httpx.AsyncClient:
        """One pooled client per instance and event loop. Keep-alive avoids a
        new TCP handshake on every partial and final transcript."""
        loop = asyncio.get_running_loop()
        c = self._client_obj
        if c is not None and c.is_closed:
            c = None
        if c is None or self._client_loop is not loop:
            # An AsyncClient's pool belongs to the loop that opened its sockets;
            # never hand a client from one loop to another.
            c = httpx.AsyncClient(
                trust_env=False,
                follow_redirects=False,
                timeout=httpx.Timeout(self.timeout_s, connect=2.0),
            )
            self._client_obj = c
            self._client_loop = loop
        return c

    async def aclose(self) -> None:
        """Close the pooled client on its own event loop; safe to call again."""
        c, loop = self._client_obj, self._client_loop
        self._client_obj = None
        self._client_loop = None
        if c is None or c.is_closed:
            return
        try:
            if loop is not None and loop is not asyncio.get_running_loop():
                return  # its loop is gone; let the GC reclaim the pool
            await c.aclose()
        except RuntimeError:
            pass

    def _auth_headers(self) -> dict[str, str]:
        """Bearer token for AirDrive's authenticated loopback service, when one exists."""
        try:
            from ...services import service_token
            try:
                token = service_token(create=False)
            except TypeError:
                token = service_token()
        except Exception:
            token = ""
        return {"authorization": f"Bearer {token}"} if token else {}

    def _raise_transport_error(self, exc: httpx.TransportError):
        # The message is the whole hint the app's 40-character overlay
        # shows; brain.log gets the detail. Only the loopback host and
        # port are named, never the URL's path or query.
        where = httpx.URL(self.base_url).netloc.decode("ascii")
        raise LocalSpeechError(
            "No local Whisper server. See Settings.",
            f"No local Whisper server answers at {where} ({type(exc).__name__}). Start it as in "
            "the README section Voice that stays on your Mac, pick a speech model on this Mac, or turn off Voice stays on this Mac "
            "in Settings > Voice.",
        ) from exc

    def _check_status(self, resp) -> None:
        status = int(getattr(resp, "status_code", 200) or 200)
        if getattr(resp, "is_redirect", False) or 300 <= status < 400:
            # The audio reached the loopback server; only the redirect is not followed.
            raise LocalSpeechError(
                f"Local Whisper redirected (HTTP {status}).",
                f"Local Whisper redirected (HTTP {status}); not followed.",
            )
        if status >= 400:
            # No server text: it can echo the transcript or the request.
            raise LocalSpeechError(
                f"Local Whisper error (HTTP {status}).",
                f"Local Whisper error (HTTP {status}). Try again or type.",
            )

    @staticmethod
    def _read_json_text(resp) -> str:
        try:
            data = resp.json()
            return (data.get("text") or "").strip()
        except (ValueError, AttributeError):
            raise LocalSpeechError(
                "Local Whisper answer unreadable.", "Local Whisper returned an unreadable answer."
            ) from None

    def _priority_form(self, priority: str, utterance_id: str, partial_seq: int) -> dict[str, str]:
        data = self.form()
        data["priority"] = _priority_value(priority)
        data["utterance_id"] = str(utterance_id or "")
        try:
            data["partial_seq"] = str(int(partial_seq or 0))
        except (TypeError, ValueError):
            data["partial_seq"] = "0"
        return data

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        from .sources import resample

        t0 = time.perf_counter()
        data = self.form()
        self.last_request = data
        wav = pcm_to_wav(resample(pcm, rate, LOCAL_RATE), LOCAL_RATE)
        url = f"{self.base_url}/audio/transcriptions"
        try:
            resp = await self._client().post(
                url, data=data, files={"file": ("audio.wav", wav, "audio/wav")},
                headers=self._auth_headers(),
            )
        except httpx.TransportError as exc:
            self._raise_transport_error(exc)
        self.last_ms = (time.perf_counter() - t0) * 1000
        self._check_status(resp)
        return self._read_json_text(resp)

    async def transcribe_with_priority(
        self,
        pcm: bytes,
        rate: int,
        *,
        priority: str = "final",
        utterance_id: str = "",
        partial_seq: int = 0,
    ) -> str:
        """Transcribe with queue priority; stale partials come back as ""."""
        from .sources import resample

        t0 = time.perf_counter()
        data = self._priority_form(priority, utterance_id, partial_seq)
        self.last_request = data
        wav = pcm_to_wav(resample(pcm, rate, LOCAL_RATE), LOCAL_RATE)
        url = f"{self.base_url}/audio/transcriptions"
        try:
            resp = await self._client().post(
                url, data=data, files={"file": ("audio.wav", wav, "audio/wav")},
                headers=self._auth_headers(),
            )
        except httpx.TransportError as exc:
            self._raise_transport_error(exc)
        self.last_ms = (time.perf_counter() - t0) * 1000
        self._check_status(resp)
        return self._read_json_text(resp)

    async def transcribe_stream(
        self,
        pcm: bytes,
        rate: int,
        *,
        on_partial=None,
        priority: str = "final",
        utterance_id: str = "",
        partial_seq: int = 0,
    ) -> str:
        """Transcribe via the SSE stream, calling on_partial(accumulated_text)."""
        from .sources import resample

        t0 = time.perf_counter()
        data = self._priority_form(priority, utterance_id, partial_seq)
        data["stream"] = "1"
        self.last_request = data
        wav = pcm_to_wav(resample(pcm, rate, LOCAL_RATE), LOCAL_RATE)
        url = f"{self.base_url}/audio/transcriptions"
        try:
            async with self._client().stream(
                "POST", url, data=data, files={"file": ("audio.wav", wav, "audio/wav")},
                headers=self._auth_headers(),
            ) as resp:
                self.last_ms = (time.perf_counter() - t0) * 1000
                self._check_status(resp)
                return await self._consume_stream(resp, on_partial, t0)
        except httpx.TransportError as exc:
            self._raise_transport_error(exc)

    async def _consume_stream(self, resp, on_partial, t0: float) -> str:
        accumulated = ""
        last_emitted = None
        final_text: str | None = None
        async for raw in _sse_lines(resp):
            line = raw.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                event = json.loads(payload)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("error"):
                raise LocalSpeechError(
                    "Local Whisper error (stream).",
                    "Local Whisper stream failed; try again or type.",
                )
            text = event.get("text")
            if isinstance(text, str):
                accumulated = text
            if event.get("done"):
                final_text = accumulated
                break
            if on_partial is not None and accumulated and accumulated != last_emitted:
                last_emitted = accumulated
                result = on_partial(accumulated)
                if inspect.isawaitable(result):
                    await result
        self.last_ms = (time.perf_counter() - t0) * 1000
        return (final_text if final_text is not None else accumulated).strip()


async def _sse_lines(resp):
    """Yield SSE lines from an httpx-like response, with a bytes fallback."""
    aiter_lines = getattr(resp, "aiter_lines", None)
    if callable(aiter_lines):
        async for line in aiter_lines():
            yield line
        return
    buf = ""
    async for chunk in resp.aiter_bytes():
        buf += chunk.decode("utf-8", "replace") if isinstance(chunk, (bytes, bytearray)) else str(chunk)
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            yield line.rstrip("\r")
    if buf:
        yield buf.rstrip("\r")


async def probe_local(base_url: str, timeout_s: float = 1.0) -> str:
    """Does a local Whisper server answer? Plain words, never raises.

    Asks for a tiny GET (the model list when the server has one, else its
    front page); sends no audio. Same loopback, no-redirect, no-proxy rules."""
    try:
        base = loopback_url(base_url)
    except LocalURLError as exc:
        return f"REFUSED: {exc}"
    origin = str(httpx.URL(base).copy_with(path="/", query=None, fragment=None))
    async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=timeout_s) as c:
        for url in (f"{base}/models", origin):
            try:
                r = await c.get(url)
            except httpx.TransportError:
                return f"not running ({base})"
            if r.is_redirect:
                return f"REFUSED: {url} redirects elsewhere"
            if r.status_code < 400:
                return f"answers at {base}"
    return f"answers at {base} (HTTP {r.status_code} on GET; transcription not checked)"


class AudioTooLong(RuntimeError):
    """The speech service takes shorter audio than this. Nothing was sent."""

    def __init__(self, vendor_label: str, seconds: float, limit_s: float):
        super().__init__(
            f"{vendor_label} speech-to-text takes at most {limit_s:.0f} s at a time; "
            f"this was {math.ceil(seconds)} s, so nothing was sent"
        )
        self.vendor_label, self.seconds, self.limit_s = vendor_label, seconds, limit_s


def pcm_seconds(pcm: bytes, rate: int) -> float:
    """Length of 16-bit mono PCM."""
    return len(pcm) / (2 * rate) if rate > 0 else 0.0


class DeepSeekTranscription:
    """The endpoint has no model field and detects the language itself."""

    MAX_SECONDS = 120.0  # DeepSeek's per-request audio cap

    def __init__(self, api_key: str | None, base_url: str):
        self.name = "deepseek:asr"
        self._key = api_key
        self.base_url = base_url
        self.last_ms = 0.0

    @property
    def key_missing(self) -> bool:
        return not self._key

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        if self.key_missing:
            raise MissingSTTKey(self.name)
        # Checked before upload: a longer recording would only come back as an
        # error after leaving the Mac. (Push to talk can run past 2 minutes.)
        if (seconds := pcm_seconds(pcm, rate)) > self.MAX_SECONDS:
            raise AudioTooLong("DeepSeek", seconds, self.MAX_SECONDS)
        t0 = time.perf_counter()
        resp = await client(self.base_url).post(
            f"{self.base_url}/v1/tools/asr",
            headers={"authorization": f"Bearer {self._key}"},
            files={"file": ("audio.wav", pcm_to_wav(pcm, rate), "audio/wav")},
            timeout=httpx.Timeout(30.0),
        )
        self.last_ms = (time.perf_counter() - t0) * 1000
        if resp.status_code >= 400:
            raise RuntimeError(f"STT HTTP {resp.status_code}: {_safe_error_text(resp.content, 200)}")
        return (resp.json().get("text") or "").strip()


class SpeechOff(RuntimeError):
    """Push to talk is off: the planner runs on this computer and no speech
    model was picked for it (public #1220, safety/egress.keep_local)."""


class OffSTT:
    """stt = "off": refuses every utterance before any audio goes anywhere."""

    name = "off"

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        raise SpeechOff("push to talk is off: pick a speech model on this computer, or set stt")


class FakeSTT:
    def __init__(self, text: str = ""):
        self.text = text
        self.name = "fake"
        self.calls = 0

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        self.calls += 1
        # Partial transcripts grow with audio length, like a real recognizer.
        words = self.text.split()
        secs = len(pcm) / 2 / rate
        n = max(1, min(len(words), int(secs * 3)))
        return " ".join(words[:n])


def voice_stays_local(config: Config) -> bool:
    """True when speech-to-text is the loopback Whisper server or a speech
    model the brain runs itself ("Voice stays on this Mac"). Live mode, which
    streams the mic to its model, is refused then."""
    return split_spec(config.stt)[0] == LOCAL_VENDOR or is_local(config.stt)


def make_stt(spec: str, config: Config, context_provider=None) -> STT:
    vendor, model = split_spec(spec)
    language = "" if is_mimo_model(model) else getattr(config, "stt_language", "")
    if vendor == "fake":
        return FakeSTT(model)
    if vendor == "off":
        return OffSTT()
    if vendor == LOCAL_VENDOR:
        client = LocalWhisper(model, config.base_url_unchecked(LOCAL_VENDOR), language)
        if context_provider is not None:
            client.context_provider = context_provider
        return client
    if vendor in {"openai", "groq", "openai-compatible"}:
        return OpenAITranscription(model, config.api_key(vendor), config.base_url(vendor), vendor, language)
    if vendor == "deepseek":
        return DeepSeekTranscription(config.api_key("deepseek"), config.base_url("deepseek"))
    if is_local(spec):
        return LocalTranscription(spec, normalize_language(language))
    if vendor == "gemini":
        return GeminiTranscription(model, config.api_key("gemini"), config.base_url("gemini"), language)
    raise ValueError(f"unknown STT {spec!r}")
