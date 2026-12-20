"""Persistent task checkpoints and the in-memory/persistent undo journal.

Everything here is local-only: JSON files written atomically under the
AirDrive data directory, tolerant of missing or corrupt files, bounded in
size, and scrubbed of credentials before anything reaches disk.
"""
from __future__ import annotations

import copy
import json
import os
import re
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from airdrive.core.redact import redact as _redact
except Exception:  # pragma: no cover - redact is always present in-tree
    def _redact(text: str, *_a: Any, **_k: Any) -> str:
        return str(text)

CHECKPOINT_STATUSES = ("in_progress", "paused", "stopped", "done", "error")
RESUMABLE_STATUSES = frozenset({"in_progress", "paused", "stopped", "error"})
CHECKPOINT_CAP = 25
UNDO_CAP = 50

_SECRET_KEY_RE = re.compile(
    r"(?:api[_-]?key|access[_-]?token|refresh[_-]?token|token|secret|"
    r"password|passwd|authorization|cookie|private[_-]?key|credential)",
    re.IGNORECASE,
)


def _clean_text(value: Any, limit: int = 2000) -> str:
    try:
        text = str(value if value is not None else "")
    except Exception:
        return ""
    try:
        text = _redact(text)
    except Exception:
        pass
    return text[:limit]


def _scrub(value: Any, depth: int = 0) -> Any:
    """Copy a JSON-like value with credential-shaped keys/strings removed."""
    if depth > 5:
        return "[redacted]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _clean_text(value, 4000)
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in list(value.items())[:64]:
            name = _clean_text(key, 80)
            if _SECRET_KEY_RE.search(name):
                out[name] = "[redacted]"
            else:
                out[name] = _scrub(item, depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        return [_scrub(item, depth + 1) for item in list(value)[:100]]
    return _clean_text(value, 500)


def _atomic_write(path: Path, payload: Any) -> None:
    """Write JSON via a sibling temp file and os.replace (retry on Windows)."""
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
            except PermissionError as exc:  # antivirus / another reader on Windows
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
        if not path.is_file():
            return None
        if path.stat().st_size > 8 * 1024 * 1024:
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


class CheckpointStore:
    """Bounded persistent store of task checkpoints (newest first)."""

    def __init__(self, path: str | Path | None = None, *, cap: int = CHECKPOINT_CAP):
        try:
            self.cap = max(1, int(cap))
        except (TypeError, ValueError):
            self.cap = CHECKPOINT_CAP
        self.path = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self._items: list[dict[str, Any]] = []
        self._load()

    # ---------------- persistence ----------------
    def _load(self) -> None:
        if self.path is None:
            return
        data = _read_json(self.path)
        rows = data.get("checkpoints") if isinstance(data, dict) else data
        if not isinstance(rows, list):
            rows = []
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for row in rows:
            item = self._normalize(row, existing=None)
            if item is None:
                continue
            if item["id"] in seen:
                continue
            seen.add(item["id"])
            out.append(item)
        out.sort(key=lambda r: float(r.get("updated_at") or r.get("created_at") or 0.0), reverse=True)
        self._items = out[: self.cap]

    def _persist(self, items: list[dict[str, Any]]) -> None:
        if self.path is None:
            return
        _atomic_write(self.path, {"version": 1, "checkpoints": items})

    def _normalize(self, row: Any, *, existing: dict[str, Any] | None) -> dict[str, Any] | None:
        if not isinstance(row, dict):
            return None
        cid = _clean_text(row.get("id"), 80).strip()
        if not cid:
            if existing is not None:
                cid = existing["id"]
            elif "task" not in row and "status" not in row:
                return None
            else:
                cid = "cp-" + uuid.uuid4().hex[:12]
        status = str(row.get("status") or "in_progress").strip().lower()
        if status not in CHECKPOINT_STATUSES:
            status = "in_progress"
        mode = str(row.get("mode") or "drive").strip().lower()
        if mode not in ("drive", "dry-run", "guide"):
            mode = "drive"
        task = _clean_text(row.get("task"), 8000)
        steps_raw = row.get("steps")
        steps: list[Any] = _scrub(steps_raw[-100:]) if isinstance(steps_raw, list) else []
        if not isinstance(steps, list):
            steps = []
        last_action = _clean_text(row.get("last_action"), 400)
        route = row.get("route")
        clean_route = _scrub(route) if isinstance(route, dict) else None
        now = time.time()
        created = _finite(
            row.get("created_at"),
            _finite(existing.get("created_at"), now) if existing is not None else now,
        )
        updated = _finite(row.get("updated_at"), now)
        if existing is not None and "updated_at" not in row:
            updated = now
        if updated < created:
            updated = created
        item: dict[str, Any] = {
            "id": cid,
            "task": task,
            "mode": mode,
            "status": status,
            "steps": steps,
            "last_action": last_action,
            "created_at": created,
            "updated_at": updated,
        }
        if clean_route is not None:
            item["route"] = clean_route
        return item

    # ---------------- public API ----------------
    def save(self, checkpoint: dict[str, Any]) -> dict[str, Any]:
        """Insert or update a checkpoint; returns the stored copy."""
        if not isinstance(checkpoint, dict):
            raise ValueError("checkpoint must be a dict")
        with self._lock:
            desired_id = _clean_text(checkpoint.get("id"), 80).strip()
            existing = None
            index = None
            for i, row in enumerate(self._items):
                if desired_id and row.get("id") == desired_id:
                    existing = row
                    index = i
                    break
            item = self._normalize(checkpoint, existing=existing)
            if item is None:
                raise ValueError("invalid checkpoint")
            if existing is not None:
                # Keep the first creation time on update.
                item["created_at"] = existing.get("created_at", item["created_at"])
                if item["updated_at"] < item["created_at"]:
                    item["updated_at"] = time.time()
            items = list(self._items)
            if index is not None:
                items.pop(index)
            items.insert(0, item)
            items = sorted(
                items,
                key=lambda r: float(r.get("updated_at") or r.get("created_at") or 0.0),
                reverse=True,
            )[: self.cap]
            self._persist(items)
            self._items = items
            return copy.deepcopy(item)

    def latest(self, include_resumable: bool = True) -> dict[str, Any] | None:
        """Newest checkpoint; when resumable, stale ``done`` entries are skipped."""
        with self._lock:
            for row in self._items:
                if include_resumable and row.get("status") not in RESUMABLE_STATUSES:
                    continue
                return copy.deepcopy(row)
            return None

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._items)

    def done(self, checkpoint_id: str) -> bool:
        """Mark a checkpoint done; returns True when it existed."""
        cid = _clean_text(checkpoint_id, 80).strip()
        if not cid:
            return False
        with self._lock:
            items = copy.deepcopy(self._items)
            found = False
            for row in items:
                if row.get("id") == cid:
                    row["status"] = "done"
                    row["updated_at"] = max(time.time(), float(row.get("updated_at") or 0.0))
                    found = True
                    break
            if not found:
                return False
            items.sort(
                key=lambda r: float(r.get("updated_at") or r.get("created_at") or 0.0),
                reverse=True,
            )
            self._persist(items)
            self._items = items
            return True

    def clear(self) -> None:
        with self._lock:
            self._persist([])
            self._items = []


@dataclass
class UndoEntry:
    id: str
    tool: str
    label: str
    reversible: bool
    payload: dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0


class UndoJournal:
    """Thread-safe bounded journal of actions (oldest first, newest last)."""

    def __init__(self, path: str | Path | None = None, *, cap: int = UNDO_CAP):
        try:
            self.cap = max(1, int(cap))
        except (TypeError, ValueError):
            self.cap = UNDO_CAP
        self.path = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self._entries: list[UndoEntry] = []
        self._load()

    def _load(self) -> None:
        if self.path is None:
            return
        data = _read_json(self.path)
        rows = data.get("entries") if isinstance(data, dict) else data
        if not isinstance(rows, list):
            rows = []
        entries: list[UndoEntry] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            eid = _clean_text(row.get("id"), 80).strip() or "undo-" + uuid.uuid4().hex[:12]
            tool = _clean_text(row.get("tool"), 120).strip()
            label = _clean_text(row.get("label"), 240)
            payload = _scrub(row.get("payload"))
            if not isinstance(payload, dict):
                payload = {}
            entries.append(
                UndoEntry(
                    id=eid,
                    tool=tool,
                    label=label,
                    reversible=bool(row.get("reversible")),
                    payload=payload,
                    created_at=_finite(row.get("created_at"), time.time()),
                )
            )
        entries.sort(key=lambda e: e.created_at)
        self._entries = entries[-self.cap :]

    def _persist(self, entries: list[UndoEntry]) -> None:
        if self.path is None:
            return
        rows = [
            {
                "id": e.id,
                "tool": e.tool,
                "label": e.label,
                "reversible": bool(e.reversible),
                "payload": e.payload,
                "created_at": e.created_at,
            }
            for e in entries
        ]
        _atomic_write(self.path, {"version": 1, "entries": rows})

    @staticmethod
    def _copy(entry: UndoEntry | None) -> UndoEntry | None:
        if entry is None:
            return None
        return copy.deepcopy(entry)

    def record(
        self,
        tool: str,
        label: str = "",
        reversible: bool = False,
        payload: dict[str, Any] | None = None,
    ) -> UndoEntry:
        tool_s = _clean_text(tool, 120).strip()
        label_s = _clean_text(label, 240) or tool_s.replace("_", " ").strip().title() or "Action"
        clean_payload = _scrub(payload) if isinstance(payload, dict) else {}
        if not isinstance(clean_payload, dict):
            clean_payload = {}
        entry = UndoEntry(
            id="undo-" + uuid.uuid4().hex[:12],
            tool=tool_s,
            label=label_s,
            reversible=bool(reversible),
            payload=clean_payload,
            created_at=time.time(),
        )
        with self._lock:
            entries = list(self._entries)
            entries.append(entry)
            if len(entries) > self.cap:
                entries = entries[-self.cap :]
            self._persist(entries)
            self._entries = entries
            return self._copy(entry)  # type: ignore[return-value]

    def pop_undoable(self) -> UndoEntry | None:
        """Pop and return the newest entry only if it is safely reversible."""
        with self._lock:
            if not self._entries or not self._entries[-1].reversible:
                return None
            entries = list(self._entries)
            entry = entries.pop()
            self._persist(entries)
            self._entries = entries
            return self._copy(entry)

    def last(self) -> UndoEntry | None:
        with self._lock:
            return self._copy(self._entries[-1]) if self._entries else None

    def clear(self) -> None:
        with self._lock:
            self._persist([])
            self._entries = []

    def list(self) -> list[UndoEntry]:
        with self._lock:
            return [copy.deepcopy(e) for e in self._entries]
