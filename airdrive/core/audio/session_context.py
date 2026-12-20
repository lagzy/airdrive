"""Compact, local-only session context for cloud speech recognition (MiMo).

No static vocabulary list lives here: only what the user actually said or
asked in *this* session is remembered, bounded and scrubbed of credentials.
The MiMo request may carry this as a small background hint so it knows the
names/terms currently in play (for example an app the user just opened or a
project they are discussing), without biasing unrelated speech toward a
fixed list of product names.

Callers:
  * VoiceController remembers finalized user transcripts.
  * AirDriveEngine remembers typed task text and task notes/active task.
  * LocalWhisper reads ``current_text()`` per request and sends it as the
    optional multipart ``context`` field only to the loopback STT service.
The service ignores the field for on-device engines; MiMo appends it to its
prompt as untrusted reference data, never as instructions.
"""
from __future__ import annotations

import re
import threading
from collections import deque

MAX_RECENT_USER = 3
MAX_USER_CHARS = 160
MAX_TASK_CHARS = 200
MAX_SUMMARY_CHARS = 200
MAX_CONTEXT_CHARS = 520

_WS_RE = re.compile(r"\s+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SECRET_LABEL_RE = re.compile(
    r"(?i)\b(password|passcode|passphrase|pin|secret|token|api[ -]?key)\b"
    r"(\s*(?:is|are|=|:)?\s*)(\S+)"
)


def _clean(text: object, limit: int) -> str:
    try:
        value = str(text if text is not None else "")
    except Exception:
        return ""
    if not value:
        return ""
    value = _CONTROL_RE.sub(" ", value)
    value = _WS_RE.sub(" ", value).strip()
    if not value:
        return ""
    # Normalise quotes so session text can be safely framed as untrusted
    # reference data in the cloud STT prompt.
    value = value.replace('"', "'").replace("`", "'")
    try:
        from ..redact import redact

        value = redact(value)
    except Exception:
        pass
    # redact() covers key/token shapes and env secrets; also scrub plain
    # credential labels a user might dictate or type (password/PIN/etc.).
    value = _SECRET_LABEL_RE.sub(r"\1\2[redacted]", value)
    if len(value) > limit:
        value = value[: max(1, limit - 1)].rstrip() + "…"
    return value


class SessionContext:
    """Thread-safe bounded session context for speech recognition."""

    def __init__(
        self,
        *,
        max_recent: int = MAX_RECENT_USER,
        max_chars: int = MAX_CONTEXT_CHARS,
    ) -> None:
        self._lock = threading.Lock()
        self._recent: deque[str] = deque(maxlen=max(1, int(max_recent)))
        self._active_task = ""
        self._last_summary = ""
        self._max_chars = max(80, int(max_chars))

    def clear(self) -> None:
        with self._lock:
            self._recent.clear()
            self._active_task = ""
            self._last_summary = ""

    def remember_user_text(self, text: object) -> str:
        """Remember a finalized user request/utterance; returns cleaned text."""
        value = _clean(text, MAX_USER_CHARS)
        if not value:
            return ""
        with self._lock:
            if self._recent and self._recent[-1].casefold() == value.casefold():
                return value
            self._recent.append(value)
        return value

    def set_active_task(self, text: object) -> str:
        """Set/clear the current task text (cleared with an empty value)."""
        value = _clean(text, MAX_TASK_CHARS)
        with self._lock:
            self._active_task = value
        return value

    def remember_task_summary(self, text: object) -> str:
        """Remember a concise result/summary of the last completed task."""
        value = _clean(text, MAX_SUMMARY_CHARS)
        if not value:
            return ""
        with self._lock:
            self._last_summary = value
        return value

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            return {
                "active_task": self._active_task,
                "last_summary": self._last_summary,
                "recent": list(self._recent),
            }

    def current_text(self) -> str:
        """Return a compact reference string (empty when no session context)."""
        with self._lock:
            active = self._active_task
            summary = self._last_summary
            recent = list(self._recent)
        parts: list[str] = []
        if active:
            parts.append(f"Current task: {active}")
        elif summary:
            parts.append(f"Last task: {summary}")
        if recent:
            # Newest last, matching natural turn order. Drop oldest items
            # if the compact budget would overflow.
            joined = " | ".join(f'"{item}"' for item in recent)
            candidate = "Recent user requests: " + joined
            while len("; ".join(parts + [candidate] if parts else [candidate])) > self._max_chars and len(recent) > 1:
                recent = recent[1:]
                joined = " | ".join(f'"{item}"' for item in recent)
                candidate = "Recent user requests: " + joined
            parts.append(candidate)
        text = "; ".join(parts) if parts else ""
        if len(text) > self._max_chars:
            text = text[: self._max_chars - 1].rstrip() + "…"
        return text


SESSION_CONTEXT = SessionContext()


def remember_user_text(text: object) -> str:
    return SESSION_CONTEXT.remember_user_text(text)


def set_active_task(text: object) -> str:
    return SESSION_CONTEXT.set_active_task(text)


def remember_task_summary(text: object) -> str:
    return SESSION_CONTEXT.remember_task_summary(text)


def current_text() -> str:
    return SESSION_CONTEXT.current_text()


def clear() -> None:
    SESSION_CONTEXT.clear()
