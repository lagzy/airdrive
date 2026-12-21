"""Persistent sandboxed controller worker for AirDrive's desktop_controller.

The worker is a long-lived, windowless child process that keeps the allowed
scientific/image stack, capture reader and input backend warm across controller
calls. It speaks a minimal JSONL protocol over stdin/stdout:

  parent -> worker: {"op": "run", "id": "...", "code": "...", "config": {...}}
                    {"op": "stop", "reason": "..."}
                    {"op": "shutdown"}
  worker -> parent: {"type": "ready", ...}
                    {"type": "log", "id": ..., "line": ...}
                    {"type": "progress", "id": ..., ...stats...}
                    {"type": "result", "id": ..., ...outcome...}

Controller code still runs under the same AST/import/builtin sandbox as the
one-shot runner; the worker only owns infrastructure (process, imports,
heartbeat, protocol). No app/game-specific knowledge lives here.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
import traceback
from typing import Any

# Allow running both as ``python -m airdrive.controller_worker`` and as a
# script path (tests use -m).
if __name__ == "__main__" and __package__ in (None, ""):
    sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from . import script_runner  # noqa: E402
from .script_runner import (  # noqa: E402
    ControllerAPI,
    ControllerFinished,
    ControllerStopped,
    ControllerValidationError,
    _safe_builtins,
    validate_controller_code,
)

_SEND_LOCK = threading.Lock()
_PROTO_OUT = None
_PROGRESS_KEYS = (
    "frames",
    "fps",
    "grab_ms_p50",
    "grab_ms_p95",
    "inputs",
    "keys",
    "mouse",
    "elapsed_s",
    "backend",
    "screen_changes",
    "held_keys",
    "held_buttons",
    "ocr_calls",
    "ocr_ms",
    "ocr_available",
)
MAX_STATE_KEYS = 128
MAX_STATE_KEY_LEN = 128
MAX_STATE_KEYS_REPORTED = 32


def _setup_protocol_io() -> None:
    """Move the JSONL protocol to a private fd and silence fd 1/sys.stdout.

    Controller code (even if a future sandbox hole let it print or touch
    sys.stdout) can never inject protocol records or corrupt a record line.
    """
    global _PROTO_OUT
    try:
        sys.stdout.flush()
        dup_fd = os.dup(1)
        _PROTO_OUT = os.fdopen(dup_fd, "w", encoding="utf-8", newline="\n", buffering=1)
    except Exception:
        _PROTO_OUT = sys.stdout
        return
    try:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull_fd, 1)
        finally:
            os.close(devnull_fd)
    except Exception:
        pass
    try:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    except Exception:
        pass


def _send(record: dict[str, Any]) -> None:
    try:
        data = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    except Exception:
        return
    with _SEND_LOCK:
        try:
            stream = _PROTO_OUT if _PROTO_OUT is not None else sys.stdout
            stream.write(data)
            stream.flush()
        except Exception:
            pass


def _safe_progress(rid: str, stats: Any) -> dict[str, Any]:
    record: dict[str, Any] = {"type": "progress", "id": rid}
    if not isinstance(stats, dict):
        return record
    for key in _PROGRESS_KEYS:
        val = stats.get(key)
        if val is None or isinstance(val, (int, float, str, bool)):
            record[key] = val
    return record


def _safe_stats(stats: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not isinstance(stats, dict):
        return out
    for key in _PROGRESS_KEYS:
        val = stats.get(key)
        if val is None or isinstance(val, (int, float, str, bool)):
            out[key] = val
    return out


def _copy_readonly_views(value: Any, depth: int = 0) -> Any:
    """Copy read-only numpy views so a shared-memory mapping can detach."""
    if depth > 6:
        return value
    try:
        import numpy as np

        if isinstance(value, np.ndarray) and not value.flags.writeable:
            return np.array(value, copy=True)
    except Exception:
        pass
    if isinstance(value, dict):
        return {k: _copy_readonly_views(v, depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy_readonly_views(v, depth + 1) for v in value]
    if isinstance(value, tuple):
        return tuple(_copy_readonly_views(v, depth + 1) for v in value)
    return value


class ControllerWorker:
    def __init__(self) -> None:
        self.commands: "queue.Queue[dict[str, Any]]" = queue.Queue()
        self.current_api: ControllerAPI | None = None
        self.current_id: str = ""
        self._current_lock = threading.Lock()
        self.state: dict[str, Any] = {}
        self._stdin_closed = threading.Event()
        self._heartbeat_stop = threading.Event()
        self._shutdown = False
        self._pre_stopped: set[str] = set()
        self._ocr_service: Any = None

    # ------------------------------------------------------------ threads
    def _read_commands(self) -> None:
        try:
            for raw in sys.stdin:
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except Exception:
                    continue
                if not isinstance(msg, dict):
                    continue
                op = str(msg.get("op") or "")
                if op == "stop":
                    rid = str(msg.get("id") or "")
                    with self._current_lock:
                        api = self.current_api
                        current_id = self.current_id
                    if api is not None and (not rid or rid == current_id):
                        api.request_stop(str(msg.get("reason") or "stopped by user"))
                    elif rid and rid != current_id:
                        # A stop raced ahead of the worker main thread picking
                        # up the run; latch it so _run_one reports stopped.
                        self._pre_stopped.add(rid)
                elif op == "shutdown":
                    self._shutdown = True
                    with self._current_lock:
                        api = self.current_api
                    if api is not None:
                        api.request_stop("shutdown")
                    self.commands.put({"_sentinel": True})
                    return
                elif op == "run":
                    self.commands.put(msg)
        finally:
            # Parent vanished or closed stdin: stop an active run promptly so
            # the worker can exit instead of outliving AirDrive.
            self._stdin_closed.set()
            with self._current_lock:
                api = self.current_api
            if api is not None:
                api.request_stop("parent disconnected")
            self.commands.put({"_sentinel": True})
            # If controller code is wedged in pure Python computation it never
            # polls request_stop; force-exit after a short grace so the worker
            # cannot outlive AirDrive spinning at 100% CPU.
            threading.Thread(
                target=self._exit_if_stuck, args=(1.5,), name="controller-eof-watchdog", daemon=True
            ).start()

    def _heartbeat(self) -> None:
        while not self._heartbeat_stop.wait(0.35):
            with self._current_lock:
                api = self.current_api
                rid = self.current_id
            if api is None:
                continue
            try:
                stats = api.stats()
            except Exception:
                stats = {}
            _send(_safe_progress(rid, stats))

    @staticmethod
    def _exit_if_stuck(delay_s: float) -> None:
        time.sleep(max(0.0, float(delay_s)))
        os._exit(3)

    # ------------------------------------------------------------ one run
    def _run_one(self, msg: dict[str, Any]) -> None:
        rid = str(msg.get("id") or "")
        code = msg.get("code")
        config = msg.get("config") if isinstance(msg.get("config"), dict) else {}
        config = dict(config)
        if config.get("reset_state"):
            self.state.clear()
        try:
            code = validate_controller_code(code)
        except ControllerValidationError as exc:
            _send(
                {
                    "type": "result",
                    "id": rid,
                    "ok": False,
                    "status": "error",
                    "result": "",
                    "error": str(exc),
                    "logs": [],
                    "counts": {},
                    "stats": {},
                    "state_snapshot": {},
                    "checkpoints": [],
                    "visible_text": [],
                    "target_lost": False,
                    "exit_code": 1,
                    "duration_ms": 0.0,
                    "timed_out": False,
                    "result_success": False,
                }
            )
            return

        started = time.monotonic()
        if rid in self._pre_stopped:
            self._pre_stopped.discard(rid)
            _send(
                {
                    "type": "result",
                    "id": rid,
                    "ok": False,
                    "status": "stopped",
                    "result": "",
                    "error": "stopped before run",
                    "logs": [],
                    "counts": {},
                    "stats": {},
                    "state_snapshot": {},
                    "checkpoints": [],
                    "visible_text": [],
                    "target_lost": False,
                    "exit_code": 1,
                    "duration_ms": 0.0,
                    "timed_out": False,
                    "result_success": False,
                }
            )
            return

        def event_cb(event: dict[str, Any]) -> None:
            if event.get("type") == "log":
                _send(
                    {
                        "type": "log",
                        "id": rid,
                        "line": str(event.get("line") or ""),
                        "elapsed_s": event.get("elapsed_s"),
                    }
                )

        api = ControllerAPI(
            config,
            state=self.state,
            event_cb=event_cb,
            ocr_service=self._ocr_service,
        )
        with self._current_lock:
            self.current_api = api
            self.current_id = rid
            pre_stopped = rid in self._pre_stopped
            self._pre_stopped.discard(rid)
        if pre_stopped:
            api.request_stop("stopped before run")

        def print_fn(*args: Any, sep: str = " ", end: str = "\n", **_kwargs: Any) -> None:
            text = sep.join(str(a) for a in args)
            if end and end != "\n":
                text += str(end)
            api.log(text.rstrip("\n"))

        safe_builtins = _safe_builtins(print_fn)
        namespace: dict[str, Any] = {
            "__builtins__": safe_builtins,
            "__name__": "airdrive_controller",
        }
        status = "done"
        result_text = ""
        error_text = ""
        ok = False
        try:
            if pre_stopped:
                raise ControllerStopped("stopped before run")
            compiled = compile(code, "<controller>", "exec")
            exec(compiled, namespace, namespace)  # noqa: S102 - AST validated
            run = namespace.get("run")
            if not callable(run):
                raise ControllerValidationError("controller source must define def run(api):")
            returned = run(script_runner._ControllerFacade(api))
            if returned is not None:
                result_text = str(returned)[:2_000]
            ok = True
        except ControllerFinished as exc:
            ok = True
            status = "finished"
            result_text = api.finished_message or str(exc) or result_text
        except ControllerStopped as exc:
            status = "stopped"
            error_text = str(exc)
        except ControllerValidationError as exc:
            status = "error"
            error_text = str(exc)
        except BaseException:
            status = "error"
            error_text = traceback.format_exc(limit=12)
        finally:
            try:
                api._release_all_input()
            except Exception:
                pass
            with self._current_lock:
                self.current_api = None
                self.current_id = ""
            try:
                stats = api.stats()
            except Exception:
                stats = {}
            stats = _safe_stats(stats)
            duration_ms = round((time.monotonic() - started) * 1000.0, 1)
            try:
                logs = [str(line)[:2000] for line in list(api.logs[-80:])]
                raw_counts = api.counts if isinstance(api.counts, dict) else {}
                counts = {
                    key: int(raw_counts.get(key, 0) or 0)
                    for key in (
                        "frames",
                        "keys",
                        "mouse",
                        "mouse_relative",
                        "typed_chars",
                        "scrolls",
                    )
                }
                input_events = []
                for ev in list(api._input_events)[-40:]:
                    if isinstance(ev, dict):
                        input_events.append(
                            {
                                "t": float(ev.get("t") or 0.0),
                                "kind": str(ev.get("kind") or "")[:24],
                                "detail": str(ev.get("detail") or "")[:80],
                            }
                        )
            except Exception:
                logs, counts, input_events = [], {}, []
            # Drop controller-local frame arrays before closing the shared
            # reader so any copy=False view releases its exported pointer.
            try:
                namespace.clear()
            except Exception:
                pass
            # api.state persists across calls; replace any read-only shared
            # frame views with standalone copies so the reader can detach.
            try:
                # Bound persistent state so one run cannot grow the worker or
                # protocol result without limit.
                for key in list(self.state.keys()):
                    if len(str(key)) > MAX_STATE_KEY_LEN:
                        self.state.pop(key, None)
                while len(self.state) > MAX_STATE_KEYS:
                    self.state.pop(next(iter(self.state)), None)
                for key in list(self.state.keys()):
                    self.state[key] = _copy_readonly_views(self.state[key])
            except Exception:
                pass
            visible_text: list[str] = []
            try:
                if status == "stopped" and bool(getattr(api, "_abnormal_stop", False)):
                    collect = getattr(api, "_visible_text_diagnostics", None)
                    if callable(collect):
                        visible_text = script_runner._clean_visible_text(collect())
            except Exception:
                visible_text = []
            target_lost = bool(getattr(api, "_target_lost", False))
            try:
                api.close()
            except Exception:
                pass
            try:
                state_keys = [
                    str(k)[:80] for k in list(self.state.keys())[:MAX_STATE_KEYS_REPORTED]
                ]
            except Exception:
                state_keys = []
            try:
                state_snapshot = script_runner._state_snapshot(self.state)
            except Exception:
                state_snapshot = {}
            try:
                checkpoints = script_runner._checkpoint_snapshot(
                    getattr(api, "_checkpoints", []) or []
                )
            except Exception:
                checkpoints = []
            _send(
                {
                    "type": "result",
                    "id": rid,
                    "ok": ok,
                    "status": status,
                    "result": result_text,
                    "error": error_text[:4_000],
                    "logs": logs,
                    "counts": counts,
                    "stats": stats,
                    "input_events": input_events,
                    "state_keys": state_keys,
                    "state_snapshot": state_snapshot,
                    "checkpoints": checkpoints,
                    "visible_text": visible_text,
                    "target_lost": target_lost,
                    "result_success": bool(
                        ok
                        and status == "finished"
                        and getattr(api, "result_success", False) is True
                    ),
                    "exit_code": 0 if ok else 1,
                    "duration_ms": duration_ms,
                    "timed_out": False,
                }
            )

    # ------------------------------------------------------------ main
    def serve(self) -> int:
        _setup_protocol_io()
        if sys.platform == "win32":
            try:
                from .core._win32 import ensure_dpi_aware

                ensure_dpi_aware()
            except Exception:
                pass
        # Warm the allowed heavy imports before advertising readiness so the
        # first controller call does not pay numpy/PIL import cost.
        try:
            import numpy  # noqa: F401
            import PIL  # noqa: F401
            from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps, ImageStat  # noqa: F401
        except Exception:
            pass
        # Warm the OCR engine before advertising readiness so the first
        # controller OCR call does not pay engine startup; the worker owns
        # and closes this instance.
        try:
            from . import ocr as _ocr

            service = _ocr.make_ocr()
            self._ocr_service = service
            starter = getattr(service, "start", None)
            if callable(starter):
                try:
                    starter()
                except Exception:
                    pass
        except Exception:
            self._ocr_service = None
        _send({"type": "ready", "pid": os.getpid(), "protocol": 1})
        reader = threading.Thread(target=self._read_commands, name="controller-stdin", daemon=True)
        reader.start()
        beat = threading.Thread(target=self._heartbeat, name="controller-heartbeat", daemon=True)
        beat.start()
        try:
            while True:
                try:
                    msg = self.commands.get(timeout=0.5)
                except queue.Empty:
                    if self._stdin_closed.is_set():
                        break
                    continue
                if not isinstance(msg, dict) or msg.get("_sentinel"):
                    if self._shutdown or self._stdin_closed.is_set():
                        # Drain nothing further; active run already got a stop.
                        if self.current_api is None:
                            break
                    continue
                if str(msg.get("op") or "run") == "run":
                    self._run_one(msg)
                    if self._stdin_closed.is_set() and self.current_api is None:
                        break
        finally:
            self._heartbeat_stop.set()
            try:
                beat.join(timeout=0.5)
            except Exception:
                pass
            service = self._ocr_service
            self._ocr_service = None
            if service is not None:
                stopper = getattr(service, "stop", None) or getattr(service, "close", None)
                if callable(stopper):
                    try:
                        stopper()
                    except Exception:
                        pass
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AirDrive persistent controller worker")
    parser.parse_args(argv)
    worker = ControllerWorker()
    try:
        return worker.serve()
    except KeyboardInterrupt:
        return 0
    except Exception:
        try:
            sys.stderr.write(traceback.format_exc())
            sys.stderr.flush()
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
