"""Local-only JSONL log of timings and events. Nothing ever leaves the machine.

Modes (`mode` / `level`; `AIRDRIVE_TELEMETRY` supplies the default):

  * ``off``      Nothing is written and no runs directory is created.
  * ``metrics``  Default. Only operational data is kept: timings, counts,
                 booleans and short allowlisted identifiers/statuses. User
                 content (typed text, OCR text, prompts/replies, summaries,
                 app names, errors) is replaced by ``[redacted]`` until it is
                 an allowlisted metric, so logs are safe to retain.
  * ``debug``    Content is retained for explicit local debugging, with
                 secrets, tokens, keys, JWTs, emails, OTPs and credential
                 labels scrubbed by ``redact_provider_text``.

Files live under a private ``runs/`` directory, are owner-only (0600 on
POSIX), rotate atomically at ``max_bytes`` keeping ``keep`` backups, and old
session logs beyond ``max_runs`` are pruned.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from codecs import BOM_UTF8
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .clock import SessionClock
from .redact import MARK, redact_provider_text

MODE_OFF = "off"
MODE_METRICS = "metrics"
MODE_DEBUG = "debug"
MODES = (MODE_OFF, MODE_METRICS, MODE_DEBUG)
DEFAULT_MODE = MODE_METRICS

# Per-session file cap and number of rotated backups kept. Older session logs
# in the runs directory are pruned to this many active files.
DEFAULT_MAX_BYTES = 2 * 1024 * 1024
DEFAULT_KEEP = 3
DEFAULT_MAX_RUNS = 20

_MODE_ALIASES = {
    "off": MODE_OFF,
    "none": MODE_OFF,
    "disabled": MODE_OFF,
    "0": MODE_OFF,
    "false": MODE_OFF,
    "metrics": MODE_METRICS,
    "metric": MODE_METRICS,
    "default": MODE_METRICS,
    "on": MODE_METRICS,
    "true": MODE_METRICS,
    "1": MODE_METRICS,
    "debug": MODE_DEBUG,
    "full": MODE_DEBUG,
    "verbose": MODE_DEBUG,
}

# Allowlist: short enum/identifier strings that are operational, never user
# content. Anything else that is a string is scrubbed in metrics mode.
_SAFE_STRING_KEYS = frozenset(
    {
        "status",
        "mode",
        "provider",
        "decider",
        "version",
        "kind",
        "instant",
        "task_id",
        "result",
        "via",
        "verdict",
        "action",
        "backend",
        "risk_backend",
        "stage",
        "source",
        "skipped",
    }
)

# Denylist: fields known to carry user or model text. Replaced wholesale by
# the marker in metrics mode, even when nested.
_CONTENT_KEYS = frozenset(
    {
        "text",
        "context",
        "raw",
        "line",
        "said",
        "summary",
        "error",
        "detail",
        "instruction",
        "prose",
        "bundle",
        "command",
        "questions",
        "answers",
        "typed",
        "ocr",
        "prompt",
        "task",
        "title",
        "transcript",
        "message",
        "content",
        "input",
        "output",
        "reply",
        "reason",
        "why",
        "notes",
        "config",
        "elements",
        "lines",
    }
)

# A sanitized allowlisted string or a redacted marker (brackets/space fail).
_SAFE_STRING_RE = re.compile(r"^[A-Za-z0-9_.:/@+-]{0,120}$")


def normalize_mode(mode: str) -> str:
    """Map a mode name/alias to ``off``, ``metrics`` or ``debug``."""
    key = str(mode or "").strip().lower()
    try:
        return _MODE_ALIASES[key]
    except KeyError:
        raise ValueError(f"unknown telemetry mode {mode!r}; expected off, metrics or debug") from None


def _write_all(fd: int, data: bytes) -> None:
    """Append one complete record (a single write unless the OS is short)."""
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise OSError("short write to run log")
        view = view[written:]


def _redact_deep(value: Any, depth: int = 0) -> Any:
    """Recursively scrub a debug payload; content stays, secrets/PII do not."""
    if depth > 10:
        return MARK
    if isinstance(value, str):
        return redact_provider_text(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, Mapping):
        return {k: _redact_deep(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_redact_deep(v, depth + 1) for v in value]
    return redact_provider_text(str(value))


def _metric_value(value: Any, key: str, depth: int = 0) -> Any:
    """Metrics-mode allowlist: numbers/bools stay, content strings become MARK."""
    if key in _SAFE_STRING_KEYS and isinstance(value, str):
        cleaned = redact_provider_text(value)
        return cleaned if _SAFE_STRING_RE.match(cleaned) else MARK
    if key in _CONTENT_KEYS:
        # Numbers/bools carry no typed text (e.g. elements=12, lines=4).
        if value is None or isinstance(value, (bool, int, float)):
            return value
        if value == "":
            return ""
        return MARK
    if depth > 6:
        return MARK
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return MARK
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            sk = k if isinstance(k, str) else str(k)
            out[sk] = _metric_value(v, sk, depth + 1)
        return out
    if isinstance(value, (list, tuple, set)):
        return [_metric_value(item, "", depth + 1) for item in value]
    return MARK


class Telemetry:
    def __init__(
        self,
        runs_dir: str | Path,
        clock: SessionClock,
        session_id: str | None = None,
        enabled: bool = True,
        *,
        mode: str | None = None,
        level: str | None = None,
        max_bytes: int = DEFAULT_MAX_BYTES,
        keep: int = DEFAULT_KEEP,
        max_runs: int = DEFAULT_MAX_RUNS,
    ):
        self.clock = clock
        self.session_id = session_id or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        chosen = mode if mode is not None else level
        if not enabled:
            chosen = MODE_OFF
        elif chosen is None:
            env_mode = os.environ.get("AIRDRIVE_TELEMETRY", "").strip()
            chosen = env_mode or DEFAULT_MODE
        self.mode = normalize_mode(chosen)
        self.level = self.mode
        self.enabled = self.mode != MODE_OFF
        self.max_bytes = max(0, int(max_bytes))
        self.keep = max(0, int(keep))
        self.max_runs = max(0, int(max_runs))
        self.path: Path | None = None
        self._fd: int | None = None
        self._size = 0
        if not self.enabled:
            return
        d = Path(runs_dir)
        existed = d.exists()
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not existed and os.name != "nt":
            try:
                os.chmod(d, 0o700)
            except OSError:
                pass
        self._prune(d)
        self.path = d / f"{self.session_id}.jsonl"
        self._open()

    def _prune(self, d: Path) -> None:
        """Keep the newest ``max_runs`` session logs (with their backups)."""
        if self.max_runs <= 0:
            return
        current = f"{self.session_id}.jsonl"
        others: list[tuple[int, str, Path]] = []
        try:
            entries = list(d.iterdir())
        except OSError:
            return
        for entry in entries:
            if entry.name == current or not entry.name.endswith(".jsonl"):
                continue
            try:
                if not entry.is_file():
                    continue
                mtime = entry.stat().st_mtime_ns
            except OSError:
                continue
            others.append((mtime, entry.name, entry))
        if len(others) + 1 <= self.max_runs:
            return
        others.sort(key=lambda item: (item[0], item[1]), reverse=True)
        for _, name, old in others[self.max_runs - 1 :]:
            try:
                old.unlink()
            except OSError:
                pass
            prefix = name + "."
            for backup in entries:
                if backup.name.startswith(prefix) and backup.is_file():
                    try:
                        backup.unlink()
                    except OSError:
                        pass

    def _open(self) -> None:
        assert self.path is not None
        fd = os.open(self.path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
        try:
            if hasattr(os, "fchmod"):
                try:
                    os.fchmod(fd, 0o600)
                except OSError:
                    pass
            self._fd = fd
            self._size = os.fstat(fd).st_size
        except Exception:
            os.close(fd)
            raise

    def _close_fd(self) -> None:
        if self._fd is not None:
            fd, self._fd = self._fd, None
            try:
                os.close(fd)
            except OSError:
                pass
        self._size = 0

    def _rotate(self) -> None:
        """Move the active file to ``.1`` (atomic replace), keeping ``keep``."""
        self._close_fd()
        assert self.path is not None
        p = self.path
        d = p.parent
        base = p.name
        if self.keep > 0:
            for idx in range(self.keep, 0, -1):
                src = p if idx == 1 else d / f"{base}.{idx - 1}"
                dst = d / f"{base}.{idx}"
                try:
                    if src.exists():
                        os.replace(src, dst)
                except OSError:
                    pass
        else:
            try:
                p.unlink()
            except OSError:
                pass
        # Drop stray backups from an earlier run with a larger keep.
        prefix = base + "."
        try:
            for entry in d.iterdir():
                if not entry.name.startswith(prefix) or not entry.is_file():
                    continue
                suffix = entry.name[len(prefix) :]
                if suffix.isdigit() and int(suffix) > self.keep:
                    try:
                        entry.unlink()
                    except OSError:
                        pass
        except OSError:
            pass
        self._open()

    def event(self, type_: str, **fields: Any) -> None:
        if self._fd is None:
            return
        rec: dict[str, Any] = {"t": round(self.clock.now(), 4), "type": type_}
        if self.mode == MODE_DEBUG:
            for key, value in fields.items():
                rec[key] = _redact_deep(value)
        else:
            for key, value in fields.items():
                rec[key] = _metric_value(value, key)
        data = (json.dumps(rec, default=str) + "\n").encode("utf-8")
        if self.max_bytes and self._size > 0 and self._size + len(data) > self.max_bytes:
            self._rotate()
        if self._fd is None:
            return
        _write_all(self._fd, data)
        self._size += len(data)

    def close(self) -> None:
        self._close_fd()

    def __enter__(self) -> Telemetry:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class RunRecordError(ValueError):
    def __init__(self, line: int, message: str, *, unterminated: bool = False) -> None:
        super().__init__(f"line {line}: {message}")
        self.unterminated = unterminated


def iter_run(path: str | Path) -> Iterator[dict[str, Any]]:
    """Read events in order, identifying a possibly interrupted final write."""
    path = Path(path)
    if path.exists() and not path.is_file():
        # A device such as /dev/zero, or a FIFO: reading it never ends, so it
        # is not a run log. Reported like any other unreadable record.
        raise RunRecordError(0, "not a regular file")
    with path.open("rb") as fh:
        for lineno, row in enumerate(fh, 1):
            # Windows PowerShell may prepend a BOM to the file, never to each record.
            if lineno == 1:
                row = row.removeprefix(BOM_UTF8)
            if not row.strip():
                continue
            unterminated = not row.endswith(b"\n")
            # Decode each record separately so a partial UTF-8 sequence at EOF
            # does not prevent earlier records from being read.
            try:
                line = row.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise RunRecordError(
                    lineno,
                    "invalid UTF-8",
                    unterminated=unterminated and exc.reason == "unexpected end of data",
                ) from None
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                raise RunRecordError(lineno, "invalid JSON record", unterminated=unterminated) from None
            if not isinstance(record, dict) or not isinstance(record.get("type"), str):
                raise RunRecordError(lineno, "expected an event object with a string type")
            yield record


def read_run(path: str | Path) -> list[dict[str, Any]]:
    return list(iter_run(path))
