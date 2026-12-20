"""Persistent local-only task history (bounded JSON, atomic writes)."""
from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

try:
    from airdrive.core.redact import redact as _redact
except Exception:  # pragma: no cover - redact is always present in-tree
    def _redact(text: str, *_a: Any, **_k: Any) -> str:
        return str(text)

HISTORY_CAP = 50


def _clean_text(value: Any, limit: int) -> str:
    try:
        text = str(value if value is not None else "")
    except Exception:
        return ""
    try:
        text = _redact(text)
    except Exception:
        pass
    return text[:limit]


def _atomic_write(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        last_exc: Exception | None = None
        for delay in (0.0, 0.005, 0.02, 0.05):
            if delay:
                time.sleep(delay)
            try:
                os.replace(tmp_name, path)
                tmp_name = ""
                return
            except PermissionError as exc:
                last_exc = exc
        if last_exc is not None:
            raise last_exc
    finally:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _read_json(path: Path) -> Any:
    try:
        if not path.is_file() or path.stat().st_size > 8 * 1024 * 1024:
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _finite(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number or number in (float("inf"), float("-inf")):
        return default
    return number


class TaskHistory:
    """Bounded persistent task history (newest first), thread-safe."""

    def __init__(self, path: str | Path | None = None, *, cap: int = HISTORY_CAP):
        try:
            self.cap = max(1, int(cap))
        except (TypeError, ValueError):
            self.cap = HISTORY_CAP
        self.path = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self._items: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self.path is None:
            return
        data = _read_json(self.path)
        rows = data.get("tasks") if isinstance(data, dict) else data
        if not isinstance(rows, list):
            rows = []
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row in rows:
            if not isinstance(row, dict):
                continue
            tid = _clean_text(row.get("id"), 80).strip()
            task = _clean_text(row.get("task"), 4000).strip()
            if not tid or not task or tid in seen:
                continue
            seen.add(tid)
            started = _finite(row.get("started_at"), 0.0)
            duration = max(0.0, _finite(row.get("duration"), 0.0))
            item = {
                "id": tid,
                "task": task,
                "mode": _clean_text(row.get("mode"), 24).strip().lower() or "drive",
                "status": _clean_text(row.get("status"), 40).strip().lower() or "done",
                "summary": _clean_text(row.get("summary"), 500).strip(),
                "started_at": started,
                "duration": duration,
                "created_at": _finite(row.get("created_at"), started or time.time()),
            }
            out.append(item)
        out.sort(key=lambda r: float(r.get("created_at") or r.get("started_at") or 0.0), reverse=True)
        self._items = out[: self.cap]

    def _persist(self, items: list[dict[str, Any]]) -> None:
        if self.path is None:
            return
        _atomic_write(self.path, {"version": 1, "tasks": items})

    def add(
        self,
        task: str,
        mode: str,
        status: str,
        summary: str,
        started_at: float = 0.0,
        duration: float = 0.0,
    ) -> str:
        """Record a finished task; returns its id. Empty task text raises."""
        task_text = _clean_text(task, 4000).strip()
        if not task_text:
            raise ValueError("task text is required")
        item = {
            "id": "hist-" + uuid.uuid4().hex[:12],
            "task": task_text,
            "mode": _clean_text(mode, 24).strip().lower() or "drive",
            "status": _clean_text(status, 40).strip().lower() or "done",
            "summary": _clean_text(summary, 500).strip(),
            "started_at": _finite(started_at, time.time()),
            "duration": max(0.0, _finite(duration, 0.0)),
            "created_at": time.time(),
        }
        with self._lock:
            items = [item] + list(self._items)
            items = items[: self.cap]
            self._persist(items)
            self._items = items
            return item["id"]

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._items)

    def get(self, task_id: str) -> dict[str, Any] | None:
        tid = str(task_id or "").strip()
        if not tid:
            return None
        with self._lock:
            for row in self._items:
                if row.get("id") == tid:
                    return copy.deepcopy(row)
            return None

    def clear(self) -> None:
        with self._lock:
            self._persist([])
            self._items = []
