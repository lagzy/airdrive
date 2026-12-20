"""AirDrive local services (loopback only):

1. STT server 127.0.0.1:8178 — OpenAI-compatible POST /v1/audio/transcriptions
   backed by sherpa-onnx / onnxruntime (AirDrive `--stt whisper-local` contract:
   multipart file/model/language/response_format -> {"text": ...}).
   Engines: Parakeet TDT 0.6B v2 int8 (AIRDRIVE_STT_ENGINE=parakeet, default);
   Cohere Transcribe 2.0 full int8 (AIRDRIVE_STT_ENGINE=cohere);
   GigaAM-v4 RNN-T e2e int8, ru+en (AIRDRIVE_STT_ENGINE=gigaam, onnxruntime);
   MiMo v2.6 Pro audio-native chat model via OpenCode Go cloud
   (AIRDRIVE_STT_ENGINE=mimo; uses request language hint or auto, no local weights).
2. OpenCode Go proxy 127.0.0.1:8179 — forwards /v1/chat/completions to
   https://opencode.ai/inference/go/openai/v1 injecting the Authorization
   header, a stable x-opencode-session id and our own User-Agent, which the
   Go subscription requires on chat traffic (docs/console/go). The API key
   is read from the OPENCODE_GO_API_KEY environment variable at boot and
   never logged.

All endpoints require `Authorization: Bearer <token>` (AIRDRIVE_SERVICE_TOKEN, else
~/.airdrive/service_token, generated with mode 0600) and answer 401 otherwise.
Env knobs: AIRDRIVE_STT_ENGINE (parakeet|cohere|gigaam|mimo), AIRDRIVE_STT_MODEL (label),
AIRDRIVE_STT_THREADS (4), AIRDRIVE_STT_LANGUAGE (en), AIRDRIVE_STT_PORT (8178), AIRDRIVE_PROXY_PORT (8179),
AIRDRIVE_GIGAAM_DIR (package dir, default models/gigaam-v4-rnnt-int8/rnnt),
AIRDRIVE_MIMO_BASE_URL (default GO_BASE), OPENCODE_GO_API_KEY (for mimo).
"""
import hmac, io, json, os, secrets, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
STT_PORT = int(os.environ.get("AIRDRIVE_STT_PORT", "8178"))
PROXY_PORT = int(os.environ.get("AIRDRIVE_PROXY_PORT", "8179"))
GO_BASE = "https://opencode.ai/inference/go/openai/v1"
TOKEN_PATH = Path.home() / ".airdrive" / "service_token"
_TOKEN_LOCK = threading.Lock()
MAX_PROXY_CONCURRENCY = 8
SESSION_ID = "airdrive-" + uuid.uuid4().hex[:32]
# MiMo's audio-native chat model transcribes most accurately with explicit
# verbatim rules and the desktop/technical vocabulary this assistant hears.
# A compact vocabulary list fixes capitalization/spelling (AirDrive, Paint,
# GitHub, PyTest, MiMo) without the over-biasing seen when chain-of-thought is
# enabled. Language hints are appended only when the request names one
# (LocalWhisper sends config.toml's stt_language, "en" by default; an empty
# value stays auto-detect).
MIMO_PROMPT = (
    "You are a precise speech-to-text engine for a desktop voice assistant. "
    "Transcribe the audio verbatim in the language actually spoken; never translate or transliterate. "
    "Preserve technical terms, product names, code identifiers, and commands exactly as said. "
    "Vocabulary: AirDrive, OpenCode Go, Jev, Freefall, MiMo, Parakeet, GitHub, Chrome, "
    "Microsoft Paint, Krita, Python, pytest, API key, MCP, CUDA. "
    "Do not add, omit, summarize, or correct words. Output only the transcript with no quotes, labels, or commentary."
)
_MIMO_LANGUAGE_NAMES = {
    "en": "English", "ru": "Russian", "de": "German", "fr": "French", "es": "Spanish",
    "it": "Italian", "pt": "Portuguese", "uk": "Ukrainian", "pl": "Polish", "tr": "Turkish",
    "zh": "Chinese", "ja": "Japanese", "ko": "Korean", "ar": "Arabic", "hi": "Hindi", "nl": "Dutch",
}


def mimo_prompt(language: str = "") -> str:
    """Base MiMo transcription prompt plus a language hint when known."""
    raw = str(language or "").strip().lower().replace("_", "-").split("-", 1)[0]
    if raw in ("", "auto", "detect") or raw not in _MIMO_LANGUAGE_NAMES:
        return MIMO_PROMPT
    name = _MIMO_LANGUAGE_NAMES[raw]
    if raw == "en":
        hint = " The spoken language is English; transcribe the English speech in English."
    elif raw == "ru":
        hint = " The spoken language is Russian; transcribe the Russian speech in Cyrillic Russian."
    else:
        hint = f" The spoken language is {name}; transcribe the {name} speech in {name}."
    return MIMO_PROMPT + hint
_MIMO_CLIENT = None
_MIMO_CLIENT_LOCK = threading.Lock()
_PROXY_CLIENT = None
_PROXY_CLIENT_LOCK = threading.Lock()

# Request body caps read from Content-Length before touching the socket.
MAX_STT_BODY = 32 * 1024 * 1024
MAX_PROXY_BODY = 16 * 1024 * 1024
_PROXY_SEMAPHORE = threading.BoundedSemaphore(MAX_PROXY_CONCURRENCY)


def _mimo_client():
    """Persistent HTTP client for MiMo calls (keep-alive like the demo's
    requests.Session, instead of a new TCP/TLS handshake per request)."""
    global _MIMO_CLIENT
    with _MIMO_CLIENT_LOCK:
        if _MIMO_CLIENT is None:
            import httpx
            _MIMO_CLIENT = httpx.Client(
                timeout=httpx.Timeout(90.0, connect=10.0),
                limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
            )
        return _MIMO_CLIENT


def _proxy_client():
    """Persistent threaded client for planner proxy turns: keeps the TLS
    connection to OpenCode Go warm across turns instead of handshaking again."""
    global _PROXY_CLIENT
    with _PROXY_CLIENT_LOCK:
        if _PROXY_CLIENT is None or _PROXY_CLIENT.is_closed:
            import httpx
            _PROXY_CLIENT = httpx.Client(
                timeout=httpx.Timeout(300.0, connect=15.0),
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            )
        return _PROXY_CLIENT


class BodySizeError(ValueError):
    """The request body has no usable Content-Length or is over the limit."""


def checked_content_length(headers, limit: int) -> int:
    """Validated Content-Length, or BodySizeError when missing/invalid/oversized.

    Callers answer 413 without reading, so a huge or chunked upload cannot make
    the server buffer an unbounded body."""
    raw = headers.get("Content-Length")
    text = str(raw).strip() if raw is not None else ""
    if not text:
        raise BodySizeError("missing Content-Length")
    if not text.isascii() or not text.isdigit():
        raise BodySizeError("invalid Content-Length")
    try:
        length = int(text)
    except ValueError:
        raise BodySizeError("invalid Content-Length") from None
    if length > limit:
        raise BodySizeError("request body too large")
    return length


def read_request_body(handler, limit: int) -> bytes | None:
    """Read a bounded request body, or reply 413 JSON and return None."""
    try:
        length = checked_content_length(handler.headers, limit)
    except BodySizeError as exc:
        handler.close_connection = True
        handler._json(413, {"error": str(exc)})
        return None
    return handler.rfile.read(length) if length else b""


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def _service_token() -> str:
    """Bearer token for loopback requests: env or ~/.airdrive/service_token."""
    env_token = os.environ.get("AIRDRIVE_SERVICE_TOKEN", "").strip()
    if env_token:
        return env_token
    with _TOKEN_LOCK:
        try:
            existing = TOKEN_PATH.read_text(encoding="utf-8").strip()
            if existing:
                return existing
        except OSError:
            pass
        token = secrets.token_urlsafe(32)
        try:
            TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(TOKEN_PATH.parent, 0o700)
            except OSError:
                pass
            fd = os.open(TOKEN_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(token + "\n")
            try:
                os.chmod(TOKEN_PATH, 0o600)
            except OSError:
                pass
            return token
        except OSError as exc:
            log(f"auth token unavailable: {type(exc).__name__}")
            return ""


def _authorized(headers) -> bool:
    token = _service_token()
    if not token:
        return False
    raw = headers.get("Authorization") or ""
    if not isinstance(raw, str):
        return False
    scheme, _, value = raw.partition(" ")
    if scheme.lower() != "bearer":
        return False
    candidate = value.strip()
    if not candidate:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), token.encode("utf-8"))


class _AuthHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60

    def _require_auth(self) -> bool:
        if _authorized(self.headers):
            return True
        self.close_connection = True
        data = json.dumps({"error": "unauthorized"}).encode()
        try:
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Bearer realm="airdrive"')
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception:
            pass
        return False


# ---------------- STT (sherpa-onnx, model kept loaded) ----------------
class STTEngine:
    def __init__(self):
        self.lock = threading.Lock()
        self.engine = os.environ.get("AIRDRIVE_STT_ENGINE", "parakeet").lower()
        default_model = {
            "cohere": "cohere-transcribe-2.0-int8",
            "parakeet": "parakeet-tdt-0.6b-v2-int8",
            "gigaam": "gigaam-v4-rnnt-int8",
            "mimo": "mimo-v2.6-pro",
        }.get(self.engine, "parakeet-tdt-0.6b-v2-int8")
        self.model_name = os.environ.get("AIRDRIVE_STT_MODEL", default_model)
        self.device = "cpu"
        self.compute = "int8"
        self.recognizer = None
        if self.engine == "cohere":
            self._load_cohere()
        elif self.engine in ("parakeet", "sherpa"):
            self._load_parakeet()
        elif self.engine == "gigaam":
            self._load_gigaam()
        elif self.engine == "mimo":
            self._load_mimo()
        else:
            raise RuntimeError(f"unknown AIRDRIVE_STT_ENGINE={self.engine!r} (want parakeet|cohere|gigaam|mimo)")

    def _load_cohere(self):
        """Cohere Transcribe 2.0 (2B, int8) via sherpa-onnx 2.0.4, CPU.

        Uses the sakurasui sherpa-onnx int8 export (external .data files next
        to the .onnx graphs). ~2.15 GB on disk; load takes ~15-20 s on this
        laptop, short commands ~0.5 s, 11 s clips ~2.5 s."""
        import sherpa_onnx
        d = os.environ.get("AIRDRIVE_COHERE_DIR") or os.path.join(
            HERE, "models", "cohere-transcribe-2.0-int8")
        t0 = time.perf_counter()
        threads = int(os.environ.get("AIRDRIVE_STT_THREADS", "4"))
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_cohere_transcribe(
            encoder=os.path.join(d, "encoder.onnx"),
            decoder=os.path.join(d, "decoder.onnx"),
            tokens=os.path.join(d, "tokens.txt"),
            num_threads=threads,
            language=os.environ.get("AIRDRIVE_STT_LANGUAGE", "en"),
            provider="cpu")
        self.device, self.compute = "cpu", "int8"
        log(f"STT loaded {self.model_name} via sherpa-onnx (cohere) threads={threads} "
            f"in {time.perf_counter()-t0:.1f}s")

    def _load_parakeet(self):
        """NVIDIA Parakeet TDT 0.6B v2 (int8) via sherpa-onnx, CPU."""
        import sherpa_onnx
        d = os.environ.get("AIRDRIVE_PARAKEET_DIR") or os.path.join(
            HERE, "models", "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8")
        t0 = time.perf_counter()
        threads = int(os.environ.get("AIRDRIVE_STT_THREADS", "4"))
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=os.path.join(d, "encoder.int8.onnx"),
            decoder=os.path.join(d, "decoder.int8.onnx"),
            joiner=os.path.join(d, "joiner.int8.onnx"),
            tokens=os.path.join(d, "tokens.txt"),
            model_type="nemo_transducer", num_threads=threads, provider="cpu")
        self.device, self.compute = "cpu", "int8"
        log(f"STT loaded {self.model_name} via sherpa-onnx threads={threads} "
            f"in {time.perf_counter()-t0:.1f}s")

    def _load_gigaam(self):
        """ai-sage/GigaAM-v4 RNN-T e2e (int8 ONNX, ru+en) via onnxruntime.

        Package: ai-babai/gigaam-v4-onnx `rnnt/` (v4_rnnt_encoder.int8.onnx +
        v4_rnnt_advance.onnx + mel.npz + e2e/raw tokenizers). Full-context
        greedy RNN-T, SentencePiece e2e head (formatted text); numpy +
        onnxruntime + sentencepiece only, no PyTorch."""
        import numpy as np
        import onnxruntime as ort
        import sentencepiece as spm
        d = os.environ.get("AIRDRIVE_GIGAAM_DIR") or os.path.join(
            HERE, "models", "gigaam-v4-rnnt-int8", "rnnt")
        t0 = time.perf_counter()
        threads = int(os.environ.get("AIRDRIVE_STT_THREADS", "4"))
        with open(os.path.join(d, "manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        prefix = manifest["model_name"]  # "v4_rnnt"
        self.giga_pre = manifest["preprocessor"]
        self.giga_heads = list(manifest["head_order"])
        self.giga_e2e_index = self.giga_heads.index("e2e")
        with np.load(os.path.join(d, f"{prefix}_mel.npz")) as mel:
            self.giga_window = mel["window"]
            self.giga_filterbank = mel["filterbank"]
        self.giga_tok = spm.SentencePieceProcessor(
            model_file=os.path.join(d, f"{prefix}_e2e_tokenizer.model"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        except Exception:
            pass
        self.giga_encoder = ort.InferenceSession(
            os.path.join(d, f"{prefix}_encoder.int8.onnx"), sess_options=opts,
            providers=["CPUExecutionProvider"])
        self.giga_advance = ort.InferenceSession(
            os.path.join(d, f"{prefix}_advance.onnx"), sess_options=opts,
            providers=["CPUExecutionProvider"])
        self.giga_encoder_inputs = [n.name for n in self.giga_encoder.get_inputs()]
        if len(self.giga_encoder_inputs) != 2:
            raise RuntimeError("GigaAM encoder: expected 2 inputs (features, lengths)")
        self.device, self.compute = "cpu", "int8"
        log(f"STT loaded {self.model_name} via onnxruntime (GigaAM-v4 RNN-T int8) "
            f"threads={threads} in {time.perf_counter()-t0:.1f}s")

    def _load_mimo(self):
        """MiMo v2.6 Pro (audio-native chat model) via OpenCode Go cloud.

        No local weights: each transcription is a chat-completions request
        with the WAV as an input_audio data URL and reasoning disabled (the
        same call as the standalone MiMo transcription demo). Needs OPENCODE_GO_API_KEY in
        this process's environment (ensure_services forwards it)."""
        key = os.environ.get("OPENCODE_GO_API_KEY", "").strip()
        if not key:
            raise RuntimeError("mimo STT needs OPENCODE_GO_API_KEY (OpenCode Go key)")
        self.device, self.compute = "cloud", "mimo"
        log(f"STT loaded {self.model_name} via OpenCode Go (mimo, cloud)")
        # Warm the connection like the demo (GET /models) so the first
        # utterance does not pay the TCP/TLS setup.
        try:
            base = (os.environ.get("AIRDRIVE_MIMO_BASE_URL") or GO_BASE).rstrip("/")
            _mimo_client().get(
                f"{base}/models",
                headers={"Authorization": f"Bearer {key}", "User-Agent": "airdrive-stt/1.0"},
                timeout=8.0,
            )
        except Exception:
            pass

    def _transcribe_mimo(self, wav_bytes: bytes, language: str = "") -> tuple[str, float]:
        """Full-context transcription by mimo-v2.6-pro on OpenCode Go.

        Uses the domain/literal prompt plus a language hint when `language` is
        known; empty means auto-detect. Reasoning stays off: on OpenCode Go,
        thinking-enabled streams were slower and sometimes empty/runaway, and
        reasoning_effort added 2-10 s without improving WER in evaluation."""
        import base64
        import httpx
        key = os.environ.get("OPENCODE_GO_API_KEY", "").strip()
        if not key:
            raise RuntimeError("mimo STT needs OPENCODE_GO_API_KEY")
        base = (os.environ.get("AIRDRIVE_MIMO_BASE_URL") or GO_BASE).rstrip("/")
        # Same cleanup and silence gate as local recognizers: silent audio
        # (e.g. a dead Bluetooth mic endpoint) must not be sent to the cloud,
        # where audio models hallucinate random text from pure silence.
        try:
            import wave

            import numpy as np

            samples = self._wav_to_16k(wav_bytes)
            x, info = self._preprocess(samples)
            self.last_stats = info
            if x is None:
                return "", 0.0
            pcm16 = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
            out_wav = io.BytesIO()
            with wave.open(out_wav, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(pcm16)
            wav_bytes = out_wav.getvalue()
        except Exception as exc:
            self.last_stats = {"dur": 0.0, "rms": 0.0, "gain": 0.0, "trim": 0.0}
            log(f"STT mimo audio prep failed: {type(exc).__name__}")
            return "", 0.0
        data_url = "data:audio/wav;base64," + base64.b64encode(wav_bytes).decode("ascii")
        # Reasoning is deliberately off: verified on OpenCode Go that
        # thinking-enabled streams could burn tokens and return empty, and
        # effort-based runs added seconds (sometimes extra words) without
        # improving transcription accuracy.
        payload = {
            "model": self.model_name or "mimo-v2.6-pro",
            "stream": True,
            "temperature": 0,
            "max_completion_tokens": 2048,
            "thinking": {"type": "disabled"},
            "reasoning_effort": "none",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "input_audio",
                     "input_audio": {"data": data_url, "format": "wav"}},
                    {"type": "text", "text": mimo_prompt(language)},
                ],
            }],
        }
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "airdrive-stt/1.0",
            "x-opencode-session": SESSION_ID,
        }
        t0 = time.perf_counter()
        parts: list[str] = []
        with _mimo_client().stream("POST", f"{base}/chat/completions",
                                   json=payload, headers=headers) as r:
            if r.status_code != 200:
                raise RuntimeError(f"mimo HTTP {r.status_code}")
            for raw in r.iter_lines():
                line = raw.strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except Exception:
                    continue
                if chunk.get("error"):
                    err = chunk["error"]
                    raise RuntimeError(
                        err.get("message") if isinstance(err, dict) else str(err))
                choices = chunk.get("choices") or []
                if choices:
                    delta = (choices[0].get("delta") or {}).get("content") or ""
                    if delta:
                        parts.append(delta)
        return "".join(parts).strip(), time.perf_counter() - t0

    @staticmethod
    def _preprocess(samples):
        """Real-mic cleanup before decoding (numpy only, ~10 ms):

        DC removal + 70 Hz high-pass (rumble/hum -> prevents hallucinated
        fillers on noisy Bluetooth/laptop mics), trim leading/trailing
        silence (VAD pre-roll + hangover) leaving a short pad, normalize RMS
        to about -20 dBFS instead of peak-only scaling (a click no longer
        leaves speech quiet), trailing 0.16 s pad. Returns (samples, info);
        samples None means "silence, skip decoding"."""
        import numpy as np
        if len(samples) < 800:  # < 50 ms
            return None, {"dur": len(samples) / 16000.0, "rms": 0.0, "peak": 0.0, "gain": 0.0, "trim": 0.0}
        x = samples.astype(np.float32)
        x = x - float(np.mean(x))
        # FFT high-pass at 70 Hz (DC + hum/rumble).
        spec = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(len(x), d=1.0 / 16000.0)
        spec[freqs < 70.0] = 0.0
        x = np.fft.irfft(spec, n=len(x)).astype(np.float32)
        peak0 = float(np.max(np.abs(x)))
        if peak0 < 0.002:  # essentially silent (< -54 dBFS)
            return None, {"dur": len(x) / 16000.0, "rms": 0.0, "peak": peak0, "gain": 0.0, "trim": 0.0}
        # Trim leading/trailing silence in 20 ms windows.
        win = 320
        nwin = len(x) // win
        if nwin >= 2:
            rms_w = np.sqrt(np.mean(x[: nwin * win].reshape(nwin, win) ** 2, axis=1))
            thr = max(0.0035, peak0 * 0.03)
            voiced = np.nonzero(rms_w > thr)[0]
            if len(voiced):
                first = max(0, int(voiced[0]) * win - 1600)   # keep 100 ms before
                last = min(len(x), (int(voiced[-1]) + 1) * win + 1600)  # and after
                if last - first >= 800:
                    x = x[first:last]
        rms = float(np.sqrt(np.mean(x * x)))
        if rms < 0.0025:  # < -52 dBFS: nothing but room noise, do not amplify it
            return None, {"dur": len(x) / 16000.0, "rms": round(rms, 4), "peak": round(peak0, 4),
                          "gain": 0.0, "trim": round((len(samples) - len(x)) / 16000.0, 2)}
        target = 10.0 ** (-20.0 / 20.0)  # ~0.1
        gain = target / rms if rms > 1e-6 else 0.0
        peak = float(np.max(np.abs(x))) or 1e-9
        if peak * gain > 0.98:
            gain = 0.98 / peak
        x = (x * gain).astype(np.float32)
        x = np.concatenate([x, np.zeros(2560, dtype=np.float32)])  # 160 ms tail pad
        info = {"dur": len(x) / 16000.0, "rms": round(float(np.sqrt(np.mean(x[:len(x) - 2560] ** 2))), 4),
                "peak": round(float(np.max(np.abs(x))), 3), "gain": round(gain, 2),
                "trim": round(max(0.0, (len(samples) - (len(x) - 2560)) / 16000.0), 2)}
        return x, info

    def _transcribe_sherpa(self, wav_bytes: bytes) -> tuple[str, float]:
        import numpy as np

        samples = self._wav_to_16k(wav_bytes)
        x, info = self._preprocess(samples)
        self.last_stats = info
        if x is None:
            return "", 0.0
        t0 = time.perf_counter()
        stream = self.recognizer.create_stream()
        stream.accept_waveform(16000, np.ascontiguousarray(x, dtype=np.float32))
        self.recognizer.decode_stream(stream)
        return stream.result.text.strip(), time.perf_counter() - t0

    @staticmethod
    def _wav_to_16k(wav_bytes: bytes):
        """Decode WAV bytes (16/32/8-bit PCM, any rate, mono/stereo) to mono
        16 kHz float32 numpy samples."""
        import io, wave
        import numpy as np
        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            sr, n, ch, sw = (w.getframerate(), w.getnframes(),
                             w.getnchannels(), w.getsampwidth())
            raw = w.readframes(n)
        if sw == 2:
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            samples = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        if ch > 1:
            samples = samples.reshape(-1, ch).mean(axis=1)
        if sr != 16000 and len(samples):
            n_out = max(1, int(round(len(samples) * 16000 / sr)))
            samples = np.interp(np.linspace(0, len(samples) - 1, n_out),
                                np.arange(len(samples)), samples).astype(np.float32)
        return samples

    def _transcribe_gigaam(self, wav_bytes: bytes) -> tuple[str, float]:
        """GigaAM-v4 RNN-T e2e (int8 ONNX): full-context encoder + greedy
        advance graph; e2e SentencePiece head (formatted text)."""
        import numpy as np
        samples = self._wav_to_16k(wav_bytes)
        x, info = self._preprocess(samples)
        self.last_stats = info
        if x is None:
            return "", 0.0
        t0 = time.perf_counter()
        sr = int(self.giga_pre.get("sample_rate", 16000))
        audio = np.ascontiguousarray(x, dtype=np.float32)
        if audio.size > 30 * sr:
            audio = audio[:30 * sr]  # the full-context graph takes up to 30 s
        win = int(self.giga_pre["win_length"])
        if audio.size < win:
            audio = np.pad(audio, (0, win - audio.size))
        frames = np.lib.stride_tricks.sliding_window_view(audio, win)[
            :: int(self.giga_pre["hop_length"])]
        spectrum = np.fft.rfft(frames * self.giga_window, n=int(self.giga_pre["n_fft"]))
        power = spectrum.real ** 2 + spectrum.imag ** 2
        mel = np.log(np.clip(power @ self.giga_filterbank, 1e-9, 1e9))
        features = mel.T[None, :, :]
        sizes = np.array([features.shape[-1]], dtype=np.int64)
        lengths, projected = self.giga_encoder.run(
            None, dict(zip(self.giga_encoder_inputs, (features, sizes))))
        (tokens,) = self.giga_advance.run(
            None, {"projected": projected, "lengths": lengths})
        rows = tokens.transpose(1, 2, 0)[:, 0, :]
        row = rows[self.giga_e2e_index]
        text = self.giga_tok.decode(row[row >= 0].tolist())
        return text.strip(), time.perf_counter() - t0

    def transcribe(self, wav_bytes: bytes, language: str) -> tuple[str, float]:
        raw = (language or "").strip()
        if self.engine == "mimo":
            # MiMo is a network-bound cloud call (~2-3 s): run it outside the
            # decode lock so a cancelled partial request cannot block the
            # utterance's final request (that doubled latency to ~4.6 s).
            # Pass the raw language ("" stays auto-detect).
            return self._transcribe_mimo(wav_bytes, raw)
        lang = raw or "en"
        with self.lock:
            if self.engine == "gigaam":
                return self._transcribe_gigaam(wav_bytes)
            return self._transcribe_sherpa(wav_bytes)


ENGINE: STTEngine | None = None


def parse_multipart(body: bytes, content_type: str) -> dict[str, bytes]:
    """Minimal multipart/form-data parser for the fields AirDrive sends."""
    marker = None
    for part in content_type.split(";"):
        part = part.strip()
        if part.startswith("boundary="):
            marker = part[len("boundary="):].strip().strip('"')
    if not marker:
        return {}
    delim = b"--" + marker.encode()
    out: dict[str, bytes] = {}
    for chunk in body.split(delim):
        if b"\r\n\r\n" not in chunk:
            continue
        head, data = chunk.split(b"\r\n\r\n", 1)
        if data.endswith(b"\r\n"):
            data = data[:-2]
        name = None
        for line in head.decode("utf-8", "replace").split("\r\n"):
            if line.lower().startswith("content-disposition:") and 'name="' in line:
                name = line.split('name="', 1)[1].split('"', 1)[0]
        if name:
            out[name] = data
    return out


class STTHandler(_AuthHandler):
    timeout = 60

    def log_message(self, fmt, *args):  # keep logs ours, sans bodies
        log("stt", fmt % args)

    def _json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self._require_auth():
            return
        if urlsplit(self.path).path in ("/health", "/v1/models", "/v1"):
            eng = ENGINE
            engine_name = getattr(eng, "engine", "") or ""
            compute = getattr(eng, "compute", "") or ""
            self._json(200, {"object": "list", "data": [],
                             "model": getattr(eng, "model_name", None),
                             "device": getattr(eng, "device", None),
                             "compute": compute, "engine": engine_name,
                             "cloud": compute == "cloud" or engine_name == "mimo",
                             "ok": True})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self._require_auth():
            return
        if self.path.rstrip("/") not in ("/v1/audio/transcriptions", "/audio/transcriptions"):
            return self._json(404, {"error": "not found"})
        body = read_request_body(self, MAX_STT_BODY)
        if body is None:
            return
        fields = parse_multipart(body, self.headers.get("Content-Type", ""))
        wav = fields.get("file")
        if not wav:
            return self._json(400, {"error": "missing file field"})
        language = fields.get("language", b"").decode("utf-8", "replace")
        try:
            text, secs = ENGINE.transcribe(wav, language)
        except Exception as e:
            log(f"STT error: {type(e).__name__}")
            return self._json(500, {"error": "transcription failed"})
        st = getattr(ENGINE, "last_stats", None) or {}
        log(f"STT {len(wav)//1024}KiB {st.get('dur', 0):.2f}s rms={st.get('rms', 0):.3f} "
            f"gain={st.get('gain', 0):.2f} lang={language} -> {secs:.2f}s {stt_log_summary(text)}")
        self._json(200, {"text": text})


def stt_log_summary(text: str) -> str:
    """Transcripts stay out of logs: record only whether text came back and its size."""
    return f"chars={len(text)}" if text else "empty"


# ---------------- OpenCode Go header-injecting proxy ----------------
FORMAT_LAW = (
    "\n\nFORMAT LAW (overrides any style guidance): Reply with COMMAND LINES ONLY, "
    "exactly one command per line, nothing else. No prose, no narration, no explanations, "
    "no markdown, no code fences. Begin immediately with a command verb (click, type, "
    "press, wait, inspect, scroll, done). Never write a sentence before a command. "
    "If unsure where something is, the first line is an inspect command."
)


def _has_airdrive_pi_system(req: dict) -> bool:
    msgs = req.get("messages")
    if not isinstance(msgs, list):
        return False
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") != "system":
            continue
        content = m.get("content")
        texts: list[str] = []
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    texts.append(part["text"])
        if any("airdrive-pi" in text.casefold() for text in texts):
            return True
    return False


def reinforce_chat_body(body: bytes) -> bytes:
    """Append FORMAT_LAW to the planner's system message. muse-ember-1.1 via the
    Go chat-completions translation sometimes narrates ('...find its icon.inspect
    300 670 680 50'), gluing the command onto a prose line that AirDrive's parser
    then ignores entirely -> empty turns -> needs_replan cancel loop.

    Requests with tools/tool_choice or the AirDrive-Pi system marker are left
    byte-for-byte untouched: the Pi agent owns its own prompt and tool loop."""
    try:
        req = json.loads(body)
    except Exception:
        return body
    if not isinstance(req, dict):
        return body
    if any(k in req for k in ("tools", "tool_choice", "functions", "function_call")):
        return body
    if _has_airdrive_pi_system(req):
        return body
    msgs = req.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return body
    for m in msgs:
        if not isinstance(m, dict):
            continue
        if m.get("role") == "system" and isinstance(m.get("content"), str):
            if "FORMAT LAW" not in m["content"]:
                m["content"] += FORMAT_LAW
            break
    else:
        msgs.insert(0, {"role": "system", "content": FORMAT_LAW.strip()})
    return json.dumps(req).encode()


def go_key() -> str:
    return os.environ.get("OPENCODE_GO_API_KEY", "").strip()


def _redacted_error(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    key = go_key()
    if key:
        text = text.replace(key, "[redacted]")
    return text[:240]


class ProxyHandler(_AuthHandler):
    timeout = 300

    def log_message(self, fmt, *args):
        log("proxy", fmt % args)

    def _json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _busy(self):
        self.close_connection = True
        self._json(503, {"error": "proxy busy"})

    def do_GET(self):
        if not self._require_auth():
            return
        path = urlsplit(self.path).path
        if path == "/health":
            return self._json(200, {"ok": True, "service": "proxy"})
        if path != "/v1/models":
            return self._json(404, {"error": "not found"})
        if not _PROXY_SEMAPHORE.acquire(blocking=False):
            return self._busy()
        try:
            self._forward("GET", b"")
        finally:
            _PROXY_SEMAPHORE.release()

    def do_POST(self):
        if not self._require_auth():
            return
        path = urlsplit(self.path).path
        if path != "/v1/chat/completions":
            return self._json(404, {"error": "not found"})
        if not _PROXY_SEMAPHORE.acquire(blocking=False):
            return self._busy()
        try:
            body = read_request_body(self, MAX_PROXY_BODY)
            if body is None:
                return
            self._forward("POST", body)
        finally:
            _PROXY_SEMAPHORE.release()

    def _forward(self, method, body):
        if method == "POST":
            body = reinforce_chat_body(body)
        key = go_key()
        if not key:
            log("proxy unavailable: OPENCODE_GO_API_KEY not set")
            return self._json(500, {"error": "proxy unavailable"})
        suffix = self.path
        if suffix.startswith("/v1"):
            suffix = suffix[len("/v1"):] or "/"
        url = GO_BASE + suffix
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "x-opencode-session": SESSION_ID,
            "User-Agent": "AirDrive/1.0 (coding-agent; opencode-go)",
        }
        t0 = time.perf_counter()
        sent = False
        terminal = False
        try:
            client = _proxy_client()
            with client.stream(method, url, content=body or None, headers=headers) as r:
                self.send_response(r.status_code)
                self.send_header("Content-Type", r.headers.get("content-type", "application/json"))
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                sent = True
                for chunk in r.iter_bytes():
                    if chunk:
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.write(b"0\r\n\r\n")
                try:
                    self.wfile.flush()
                except Exception:
                    pass
                terminal = True
            log(f"proxy {method} {suffix} -> {r.status_code} in {time.perf_counter()-t0:.2f}s")
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            log(f"proxy {method} {suffix}: client disconnected after {time.perf_counter()-t0:.2f}s (normal on stop)")
            self.close_connection = True
        except Exception as e:
            log(f"proxy error {method} {suffix}: {_redacted_error(e)}")
            if sent:
                if not terminal:
                    try:
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except Exception:
                        pass
                self.close_connection = True
            else:
                try:
                    self._json(502, {"error": "proxy upstream error"})
                except Exception:
                    pass


def main():
    global ENGINE
    if not _service_token():
        log("WARNING: service auth token unavailable; all requests will be refused")
    if not go_key():
        log("WARNING: OPENCODE_GO_API_KEY not set; proxy will return 500 (STT unaffected)")
    ENGINE = STTEngine()  # load BEFORE binding, so an open STT port means ready
    stt = ThreadingHTTPServer(("127.0.0.1", STT_PORT), STTHandler)
    proxy = ThreadingHTTPServer(("127.0.0.1", PROXY_PORT), ProxyHandler)
    threading.Thread(target=stt.serve_forever, daemon=True).start()
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    log(f"listening stt=127.0.0.1:{STT_PORT} proxy=127.0.0.1:{PROXY_PORT} session={SESSION_ID[:20]}...")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
