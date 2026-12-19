"""Desktop tools exposed to AirDrive's Pi harness.

Pi (Node sidecar) owns the model loop and native tool calling. This module is
the Python "hands" side of each custom tool: it observes the screen, grounds
controls through WinRT OCR + UIA on Windows (Tesseract + AT-SPI on Linux), and
executes validated AirDrive commands through the existing ``AirDriveExecutor``
and ``SafetyGate``.
"""
from __future__ import annotations

import asyncio
import base64
import ctypes
import difflib
import math
import re
import sys
import time
from dataclasses import dataclass
from typing import Any

from airdrive.core.commands import Command, parse_line, quote

from . import ocr, open_targets


class ToolError(RuntimeError):
    """A model-visible tool failure (returned with isError=True)."""


@dataclass
class ControlRef:
    id: str
    text: str
    x: float
    y: float
    w: float
    h: float
    source: str  # uia | ocr | coords
    automation_id: str = ""
    control_type: str = ""
    score: float = 0.0

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2.0, self.y + self.h / 2.0


def _short(text: str, n: int = 36) -> str:
    t = " ".join(str(text or "").split())
    return t if len(t) <= n else t[: max(1, n - 1)] + "…"


def _linux_window_title() -> str:
    """Title of the active X11 window (`_NET_WM_NAME`, then WM_NAME)."""
    try:
        from Xlib import X, display as xdisplay

        disp = xdisplay.Display()
        try:
            root = disp.screen().root
            prop = root.get_full_property(disp.intern_atom("_NET_ACTIVE_WINDOW"), X.AnyPropertyType)
            wid = int(prop.value[0]) if prop is not None and prop.value else 0
            if not wid:
                return ""
            win = disp.create_resource_object("window", wid)
            name_prop = win.get_full_property(disp.intern_atom("_NET_WM_NAME"), X.AnyPropertyType)
            if name_prop is not None and name_prop.value:
                val = name_prop.value
                if isinstance(val, bytes):
                    return val.decode("utf-8", "replace")
                return str(val)
            wm_name = win.get_wm_name()
            if isinstance(wm_name, bytes):
                return wm_name.decode("utf-8", "replace")
            return str(wm_name or "")
        finally:
            try:
                disp.close()
            except Exception:
                pass
    except Exception:
        return ""


def foreground_window_info() -> dict[str, Any]:
    """Foreground app process name and window title (best effort)."""
    app = None
    title = ""
    try:
        app = open_targets.foreground_app_name()
    except Exception:
        pass
    if sys.platform.startswith("linux"):
        title = _linux_window_title()
    if sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32
            user32.GetForegroundWindow.restype = ctypes.c_void_p
            hwnd = user32.GetForegroundWindow()
            if hwnd:
                buf = ctypes.create_unicode_buffer(512)
                user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
                user32.GetWindowTextW(hwnd, buf, 512)
                title = buf.value or ""
        except Exception:
            pass
    return {"app": app, "title": title}


def _overlaps(a: ControlRef, b: ControlRef) -> bool:
    ax1, ay1 = a.x, a.y
    ax2, ay2 = a.x + a.w, a.y + a.h
    bx1, by1 = b.x, b.y
    bx2, by2 = b.x + b.w, b.y + b.h
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    if inter <= 0:
        return False
    smaller = min(max(1.0, a.w * a.h), max(1.0, b.w * b.h))
    return inter / smaller >= 0.5


def _pretty_type(control_type: str) -> str:
    t = str(control_type or "").strip()
    if t.endswith("Control"):
        t = t[:-7]
    return t or "control"


def ocr_candidates(result: ocr.OcrResult | None, query: str, *, limit: int = 8) -> list[tuple[float, ocr.OcrTarget]]:
    """Rank OCR lines/word spans against ``query`` for generic grounding."""
    if result is None or not result.lines:
        return []
    qn = ocr.norm_label(query)
    if not qn:
        return []
    q_tokens = [t for t in qn.split() if t]
    names = ocr.target_names(query)
    width = float(result.width or 0)
    height = float(result.height or 0)
    found: dict[tuple[int, int, int, int], tuple[float, ocr.OcrTarget]] = {}

    def add(text: str, x: float, y: float, w: float, h: float, score: float) -> None:
        if w <= 1.0 or h <= 1.0:
            return
        if width > 0 and height > 0:
            x = min(max(0.0, x), width)
            y = min(max(0.0, y), height)
            w = min(w, width - x)
            h = min(h, height - y)
        if w <= 1.0 or h <= 1.0:
            return
        key = (int(round(x / 2.0)), int(round(y / 2.0)), int(round(w / 2.0)), int(round(h / 2.0)))
        prev = found.get(key)
        if prev is not None and prev[0] >= score:
            return
        found[key] = (score, ocr.OcrTarget(text=text or query, x=x, y=y, w=w, h=h))

    for line in result.lines:
        text = " ".join(line.text.split())
        ln = ocr.norm_label(text)
        if not ln:
            continue
        if ln in names:
            score = 100.0
        elif q_tokens and all(t in ln.split() for t in q_tokens):
            ltoks = ln.split()
            score = 78.0 + 8.0 * (len(q_tokens) / max(1, len(ltoks)))
        elif qn in ln:
            score = 86.0 + 8.0 * (len(qn) / max(1, len(ln)))
        else:
            ratio = difflib.SequenceMatcher(None, qn, ln).ratio()
            if len(qn) < 3 or ratio < 0.56:
                continue
            score = 50.0 + 30.0 * ratio
        x, y, w, h = line.rect
        add(text, x, y, w, h, score)

        # Interior word spans for queries like "Save" in a longer toolbar line.
        words = list(line.words)
        if len(words) > 1 and len(words) <= 18 and q_tokens:
            normalized = [ocr.norm_label(word.text) for word in words]
            for n in range(1, min(4, len(q_tokens), len(words)) + 1):
                for i in range(0, len(words) - n + 1):
                    joined = " ".join(t for t in normalized[i : i + n] if t)
                    if joined and (joined in names or joined == qn):
                        span = words[i : i + n]
                        x1 = min(w.x for w in span)
                        y1 = min(w.y for w in span)
                        x2 = max(w.x + w.w for w in span)
                        y2 = max(w.y + w.h for w in span)
                        add(
                            " ".join(w.text for w in span),
                            x1,
                            y1,
                            max(0.0, x2 - x1),
                            max(0.0, y2 - y1),
                            98.0 if joined in names else 94.0,
                        )
    ranked = sorted(found.values(), key=lambda pair: pair[0], reverse=True)
    return ranked[:limit]


class PiToolHost:
    """Executes one desktop tool call from Pi and returns AgentToolResult fields."""

    def __init__(self, engine, *, executor, killswitch, gate, mode: str, task_text: str):
        self.engine = engine
        self.executor = executor
        self.killswitch = killswitch
        self.gate = gate
        self.mode = mode
        self.task_text = task_text or ""
        self.guide = mode == "guide"
        self.dry_run = mode == "dry-run"
        self.live = mode == "drive" and not self.guide
        self.display = getattr(engine, "display", None)
        self.bridge = engine.bridge
        self._refs: dict[str, ControlRef] = {}
        self._ref_order: list[str] = []
        self._ref_seq = 0
        self.tool_calls = 0
        self.last_summary = ""
        self._dispatch = {
            "desktop_observe": self.desktop_observe,
            "desktop_find_control": self.desktop_find_control,
            "desktop_point": self.desktop_point,
            "desktop_click": self.desktop_click,
            "desktop_drag": self.desktop_drag,
            "desktop_scroll": self.desktop_scroll,
            "desktop_type": self.desktop_type,
            "desktop_keys": self.desktop_keys,
            "desktop_open": self.desktop_open,
            "desktop_draw": self.desktop_draw,
            "desktop_answer": self.desktop_answer,
            "desktop_wait": self.desktop_wait,
            "desktop_screenshot": self.desktop_screenshot,
        }

    # ---------------- dispatch ----------------
    async def call(self, name: str, args: Any, tool_call_id: str = "") -> dict[str, Any]:
        self.tool_calls += 1
        args = args if isinstance(args, dict) else {}
        try:
            self._check_alive()
            fn = self._dispatch.get(str(name))
            if fn is None:
                raise ToolError(f"Unknown tool: {name}")
            result = await fn(args)
            if not isinstance(result, dict):
                result = {"text": str(result)}
            result.setdefault("text", "ok")
            result.setdefault("details", {})
            result.setdefault("isError", False)
            return result
        except ToolError as exc:
            return {"text": f"Error: {exc}", "details": {"ok": False, "error": str(exc)}, "isError": True}
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return {
                "text": f"Error: {type(exc).__name__}: {exc}",
                "details": {"ok": False, "error": str(exc)},
                "isError": True,
            }

    def _check_alive(self) -> None:
        if getattr(self.engine, "_shutdown_requested", False) or self.killswitch.stopped:
            raise ToolError("Task was stopped.")

    def _ensure_mutating(self) -> None:
        if self.guide:
            raise ToolError(
                "Guide mode only observes, answers and annotates; it never clicks, types, presses keys, "
                "scrolls, drags, opens apps or copies the screen."
            )

    async def _fresh_frame(self):
        frame = await self.engine._fresh_frame(1.0)
        if frame is None:
            raise ToolError("No screen frame is available yet. Wait briefly and call desktop_observe again.")
        return frame

    def _display_tuple(self) -> tuple[float, float, float, float]:
        disp = self.display
        if disp is None:
            return (0.0, 0.0, 0.0, 0.0)
        return (float(disp.x), float(disp.y), float(disp.width_pt), float(disp.height_pt))

    def _register(self, ref: ControlRef) -> ControlRef:
        self._ref_seq += 1
        ref.id = f"c{self._ref_seq}"
        self._refs[ref.id] = ref
        self._ref_order.append(ref.id)
        while len(self._ref_order) > 400:
            old = self._ref_order.pop(0)
            self._refs.pop(old, None)
        return ref

    def _from_uia(self, target, *, source: str = "uia") -> ControlRef:
        return self._register(
            ControlRef(
                id="",
                text=str(getattr(target, "text", "") or ""),
                x=float(getattr(target, "x", 0.0)),
                y=float(getattr(target, "y", 0.0)),
                w=float(getattr(target, "w", 0.0)),
                h=float(getattr(target, "h", 0.0)),
                source=source,
                automation_id=str(getattr(target, "automation_id", "") or ""),
                control_type=str(getattr(target, "control_type", "") or ""),
                score=float(getattr(target, "score", 0.0) or 0.0),
            )
        )

    def _from_ocr(self, target: ocr.OcrTarget, score: float = 90.0) -> ControlRef:
        return self._register(
            ControlRef(
                id="",
                text=str(getattr(target, "text", "") or ""),
                x=float(target.x),
                y=float(target.y),
                w=float(target.w),
                h=float(target.h),
                source="ocr",
                control_type="Text",
                score=float(score),
            )
        )

    def _as_details(self, ref: ControlRef) -> dict[str, Any]:
        cx, cy = ref.center
        return {
            "id": ref.id,
            "source": ref.source,
            "text": ref.text,
            "control_type": ref.control_type,
            "automation_id": ref.automation_id,
            "rect": [round(ref.x, 1), round(ref.y, 1), round(ref.w, 1), round(ref.h, 1)],
            "center": [round(cx, 1), round(cy, 1)],
            "score": round(ref.score, 1),
        }

    def _as_line(self, ref: ControlRef) -> str:
        cx, cy = ref.center
        kind = _pretty_type(ref.control_type)
        extra = f' auto_id={ref.automation_id!r}' if ref.automation_id else ""
        if ref.source == "uia":
            extra += f" score={ref.score:.0f}"
        return (
            f"[{ref.id}] {ref.source} {kind} {_short(ref.text, 70)!r} "
            f"center=({cx:.0f},{cy:.0f}) rect=({ref.x:.0f},{ref.y:.0f},{ref.w:.0f},{ref.h:.0f}){extra}"
        )

    # ---------------- grounding ----------------
    async def _revalidate(self, ref: ControlRef, frame) -> ControlRef:
        if ref.source == "coords":
            return ref
        cx, cy = ref.center
        if ref.source == "ocr":
            res = await self.engine._read_ocr(frame)
            hit = ocr.find_label(res, ref.text, near=(cx, cy), max_dist=95.0) if not res.empty else None
            if hit is not None:
                return ControlRef(
                    id=ref.id,
                    text=ref.text,
                    x=float(hit.x),
                    y=float(hit.y),
                    w=float(hit.w),
                    h=float(hit.h),
                    source="ocr",
                    control_type=ref.control_type or "Text",
                    score=95.0,
                )
        else:
            query = ref.automation_id or ref.text
            cur = await self.engine._read_uia(query, frame)
            if cur is None and ref.automation_id and ref.text:
                cur = await self.engine._read_uia(ref.text, frame)
            if cur is not None:
                tcx, tcy = float(cur.x + cur.w / 2.0), float(cur.y + cur.h / 2.0)
                if math.hypot(tcx - cx, tcy - cy) <= 110.0:
                    return ControlRef(
                        id=ref.id,
                        text=ref.text or str(cur.text or ""),
                        x=float(cur.x),
                        y=float(cur.y),
                        w=float(cur.w),
                        h=float(cur.h),
                        source="uia",
                        automation_id=ref.automation_id or str(cur.automation_id or ""),
                        control_type=ref.control_type or str(cur.control_type or ""),
                        score=float(cur.score or ref.score),
                    )
        raise ToolError(
            f"Control {ref.id or 'target'} ({_short(ref.text, 40)!r}) moved or is no longer visible. "
            "Call desktop_observe or desktop_find_control again."
        )

    async def _resolve_label(self, query: str, frame, *, role: str = "") -> ControlRef:
        query = query.strip()
        if not query:
            raise ToolError("Target label is empty.")
        role_norm = role.strip().lower().replace("control", "")
        allow_ocr = not role_norm or role_norm in ("text", "ocr", "label", "any")
        if allow_ocr:
            res = await self.engine._read_ocr(frame)
            if not res.empty:
                hit = ocr.find_label(res, query)
                if hit is not None:
                    return self._from_ocr(hit, score=100.0)
        if not role_norm or role_norm not in ("text", "ocr", "label"):
            target = await self.engine._read_uia(query, frame)
            if target is not None:
                if not role_norm or role_norm in (target.control_type or "").lower():
                    return self._from_uia(target)
        # Ambiguity/fuzzy fallback: collect candidates and only take a clear winner.
        uia_cands = await self.engine._uia_service().candidates(
            query,
            display=self._display_tuple(),
            frame_w=frame.width,
            frame_h=frame.height,
        )
        ocr_cands: list[tuple[float, ocr.OcrTarget]] = []
        if allow_ocr:
            ocr_cands = ocr_candidates(await self.engine._read_ocr(frame), query, limit=10)
        merged: list[tuple[float, str, Any]] = []
        for t in uia_cands:
            if role_norm and role_norm not in (t.control_type or "").lower():
                continue
            merged.append((float(t.score or 0.0), "uia", t))
        for score, t in ocr_cands:
            merged.append((float(score), "ocr", t))
        merged.sort(key=lambda item: item[0], reverse=True)
        if merged:
            top_score, top_source, top_obj = merged[0]
            second = merged[1][0] if len(merged) > 1 else 0.0
            if top_score >= 85.0 and (len(merged) == 1 or top_score - second >= 10.0):
                return self._from_uia(top_obj) if top_source == "uia" else self._from_ocr(top_obj, top_score)
        raise ToolError(
            f"I couldn't uniquely locate {query!r}. Call desktop_find_control to get a control_id, "
            "or pass x/y coordinates from the current screenshot."
        )

    async def _resolve_ref(self, args: dict[str, Any], frame, *, role: str = "") -> ControlRef:
        cid = str(args.get("control_id") or "").strip()
        target = args.get("target")
        if not cid and isinstance(target, str) and re.fullmatch(r"c\d+", target.strip()):
            cid = target.strip()
        if cid:
            ref = self._refs.get(cid)
            if ref is None:
                raise ToolError(f"Unknown control_id {cid!r}. Call desktop_find_control first; ids expire with the screen.")
            return await self._revalidate(ref, frame)
        x = args.get("x")
        y = args.get("y")
        if x is not None or y is not None:
            if x is None or y is None:
                raise ToolError("Provide both x and y coordinates.")
            try:
                fx, fy = float(x), float(y)
            except (TypeError, ValueError):
                raise ToolError("x and y must be numbers.") from None
            ix, iy = int(round(fx)), int(round(fy))
            if not (0 <= ix < int(frame.width) and 0 <= iy < int(frame.height)):
                raise ToolError(f"Point ({ix},{iy}) is outside the screenshot ({frame.width}x{frame.height}).")
            return ControlRef(
                id="",
                text=f"({ix},{iy})",
                x=ix,
                y=iy,
                w=1.0,
                h=1.0,
                source="coords",
            )
        if isinstance(target, str) and target.strip():
            return await self._resolve_label(target, frame, role=role)
        raise ToolError("Provide control_id, target label, or x/y coordinates.")

    # ---------------- commands / safety ----------------
    def _parse(self, line: str, frame) -> Command:
        parsed = parse_line(line, width=int(frame.width), height=int(frame.height))
        if not isinstance(parsed, Command):
            reason = getattr(parsed, "reason", None) or getattr(parsed, "error", None)
            raise ToolError(str(reason or f"Could not parse command: {line[:120]}"))
        return parsed

    async def _gate(self, cmd: Command, frame, ref: ControlRef | None = None) -> None:
        gate = self.gate
        if gate is None:
            return
        under = ""
        if ref is not None and ref.source != "coords":
            under = f'{_pretty_type(ref.control_type)} "{ref.text}"'
        try:
            app = open_targets.foreground_app_name()
        except Exception:
            app = None
        try:
            if (not gate.confirmations) or (not self.live):
                # YOLO/dry-run never asks for confirmations, so the expensive
                # risk model cannot change the outcome. ``finalize`` still
                # re-runs the deny/close/typed-line rules through
                # ``ordered_verdict`` and asks for quit/close shortcuts in
                # live YOLO mode; deny rules remain enforced.
                from airdrive.core.safety.gate import Verdict

                verdict = await gate.finalize(cmd, Verdict("allow", "", None, 0.0, "rules-only"))
            else:
                assessed = await gate.assess(cmd, frame, self.task_text, under=under, app=app)
                verdict = await gate.finalize(cmd, assessed)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise ToolError(f"Safety check failed: {type(exc).__name__}: {exc}") from None
        if verdict.action == "deny":
            raise ToolError(f"Blocked by safety: {verdict.reason or 'not allowed'}")
        if verdict.action == "confirm" and self.live:
            raise ToolError(f"Confirmation required but not granted: {verdict.reason or 'confirmation declined'}")

    async def _execute(self, cmd: Command, frame):
        res = await self.executor.execute(cmd, frame)
        if res.error:
            raise ToolError(str(res.error))
        if cmd.verb == "scroll":
            try:
                dx = int(cmd.args.get("dx", 0) or 0)
                dy = int(cmd.args.get("dy", 0) or 0)
                if dx or dy:
                    self.engine._last_scroll = (time.monotonic(), dx, dy)
            except Exception:
                pass
        return res

    async def _mutate(self, cmd: Command, frame, ref: ControlRef | None = None):
        self._check_alive()
        self._ensure_mutating()
        await self._gate(cmd, frame, ref)
        self._check_alive()
        return await self._execute(cmd, frame)

    def _dry_text(self, text: str) -> str:
        return f"Dry-run (simulated, nothing posted): {text}" if self.dry_run else text

    # ---------------- tools ----------------
    async def desktop_observe(self, args: dict[str, Any]) -> dict[str, Any]:
        frame = await self._fresh_frame()
        include_image = args.get("include_image", True)
        if not isinstance(include_image, bool):
            include_image = True
        res = await self.engine._read_ocr(frame)
        win = foreground_window_info()
        ptr = self.engine._pointer_frame(frame)
        lines: list[str] = []
        seen: set[str] = set()
        for line in (res.lines if not res.empty else ()):
            text = " ".join(line.text.split())
            if not text or len(text) > 120:
                continue
            key = text.casefold()
            if key in seen:
                continue
            seen.add(key)
            x, y, w, h = line.rect
            lines.append(f'  "{text}" center=({x + w / 2.0:.0f},{y + h / 2.0:.0f})')
            if len(lines) >= 60:
                break
        total = len(res.lines) if not res.empty else 0
        head = (
            f"Frame {frame.width}x{frame.height}; active app: {win.get('app') or 'unknown'}; "
            f"window: {win.get('title') or 'unknown'}; cursor: {ptr if ptr else 'unknown'}.\n"
        )
        body = "Visible OCR lines (screenshot pixels):\n" + ("\n".join(lines) if lines else "  (none)")
        if total > len(lines):
            body += f"\n  … {total - len(lines)} more lines; use desktop_find_control for a specific target."
        result: dict[str, Any] = {
            "text": head + body,
            "details": {
                "width": int(frame.width),
                "height": int(frame.height),
                "active_app": win.get("app"),
                "window_title": win.get("title"),
                "cursor": list(ptr) if ptr else None,
                "ocr_lines": total,
                "image": bool(include_image),
            },
            "isError": False,
        }
        if include_image:
            data = base64.b64encode(bytes(frame.jpeg)).decode("ascii")
            result["images"] = [{"data": data, "mimeType": "image/jpeg"}]
        return result

    async def desktop_find_control(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        if not query:
            raise ToolError("query is required.")
        role = str(args.get("role") or "").strip()
        try:
            limit = int(float(args.get("max_results", 8)))
        except (TypeError, ValueError):
            limit = 8
        limit = max(1, min(12, limit))
        frame = await self._fresh_frame()
        role_norm = role.lower().replace("control", "")
        uia_cands = await self.engine._uia_service().candidates(
            query,
            display=self._display_tuple(),
            frame_w=int(frame.width),
            frame_h=int(frame.height),
        )
        if role_norm:
            uia_cands = [t for t in uia_cands if role_norm in (t.control_type or "").lower()]
        ocr_cands: list[tuple[float, ocr.OcrTarget]] = []
        if not role_norm or role_norm in ("text", "ocr", "label", "any"):
            res = await self.engine._read_ocr(frame)
            ocr_cands = ocr_candidates(res, query, limit=limit * 2)

        refs: list[ControlRef] = []
        for target in uia_cands:
            refs.append(self._from_uia(target))
            if len(refs) >= limit:
                break
        for score, target in ocr_cands:
            if len(refs) >= limit:
                break
            trial = ControlRef(
                id="",
                text=str(target.text or query),
                x=float(target.x),
                y=float(target.y),
                w=float(target.w),
                h=float(target.h),
                source="ocr",
                control_type="Text",
                score=float(score),
            )
            if any(_overlaps(trial, existing) for existing in refs):
                continue
            refs.append(self._from_ocr(target, score))

        head = f"Frame {frame.width}x{frame.height}; query={query!r}; {len(refs)} candidate(s) (prefer UIA ids over OCR duplicates)."
        if refs:
            text = head + "\n" + "\n".join(self._as_line(ref) for ref in refs)
            text += "\nPass a control_id to desktop_click/desktop_point/desktop_scroll/desktop_drag, or use x/y from the screenshot."
        else:
            win = foreground_window_info()
            text = (
                f"No matching controls for {query!r}. Active app: {win.get('app') or 'unknown'}, "
                f"window: {win.get('title') or 'unknown'}. Call desktop_observe and use x/y from the screenshot."
            )
        return {
            "text": text,
            "details": {"query": query, "role": role, "frame": [int(frame.width), int(frame.height)],
                        "candidates": [self._as_details(ref) for ref in refs]},
            "isError": False,
        }

    async def desktop_point(self, args: dict[str, Any]) -> dict[str, Any]:
        frame = await self._fresh_frame()
        ref = await self._resolve_ref(args, frame)
        style = str(args.get("style") or "arrow").strip().lower()
        if style not in ("arrow", "highlight"):
            raise ToolError("style must be 'arrow' or 'highlight'.")
        label = str(args.get("label") or "").strip()
        if len(label) > 120:
            label = label[:120]
        cx, cy = ref.center
        highlight = style == "highlight"
        target_text = ref.text if ref.source != "coords" else f"({cx:.0f},{cy:.0f})"
        step_label = ("Highlight " if highlight else "Point to ") + _short(target_text, 24)
        self.engine._step_start(step_label)
        t0 = time.monotonic()
        ok = False
        try:
            try:
                self.bridge.pointer.emit(float(cx), float(cy), int(frame.width), int(frame.height))
            except Exception:
                pass
            try:
                if hasattr(self.bridge, "agent_action"):
                    self.bridge.agent_action.emit("Point", float(cx), float(cy), int(frame.width), int(frame.height))
            except Exception:
                pass
            line: str | None = None
            if highlight:
                if ref.source == "coords":
                    # Raw points have no control rectangle: box a small area
                    # around the point so the highlight is visible.
                    box_w = min(64, int(frame.width))
                    box_h = min(40, int(frame.height))
                    x = max(0, min(int(round(cx)) - box_w // 2, int(frame.width) - box_w))
                    y = max(0, min(int(round(cy)) - box_h // 2, int(frame.height) - box_h))
                    w, h = box_w, box_h
                else:
                    x = max(0, min(int(round(ref.x)), int(frame.width) - 1))
                    y = max(0, min(int(round(ref.y)), int(frame.height) - 1))
                    w = max(1, min(int(round(ref.w)), int(frame.width) - x))
                    h = max(1, min(int(round(ref.h)), int(frame.height) - y))
                line = f"highlight {x} {y} {w} {h}" + (f" {quote(label)}" if label else "")
            else:
                # Target rects use AirDrive's edge-aware arrow; raw points get a
                # small synthetic rect so the tip lands on the point.
                arrow = self.engine._point_arrow(ref, int(frame.width), int(frame.height), label or "point")
                if not label and arrow:
                    arrow = arrow[: -len(" " + quote("point"))]
                line = arrow
                if not line:
                    r = max(10, int(round(min(max(ref.w, ref.h) / 2.0 + 8.0, 80.0))))
                    line = f"circle {int(round(cx))} {int(round(cy))} {r}" + (f" {quote(label)}" if label else "")
            cmd = self._parse(line, frame)
            res = await self.executor.execute(cmd, frame)
            if res.error:
                raise ToolError(str(res.error))
            summary = f"{'Highlighted' if highlight else 'Pointed to'} {_short(target_text, 30)}"
            self.last_summary = summary
            ok = True
            details = {"target": self._as_details(ref), "style": style, "overlay": True}
            return {
                "text": f"{summary} (screenshot center {cx:.0f},{cy:.0f}; overlay drawn, nothing was clicked).",
                "details": details,
                "isError": False,
            }
        finally:
            self.engine._step_end(ok, time.monotonic() - t0)

    async def desktop_click(self, args: dict[str, Any]) -> dict[str, Any]:
        frame = await self._fresh_frame()
        ref = await self._resolve_ref(args, frame)
        button = str(args.get("button") or "left").strip().lower()
        if button not in ("left", "right", "middle"):
            raise ToolError("button must be 'left', 'right', or 'middle'.")
        try:
            count = int(float(args.get("count", 1)))
        except (TypeError, ValueError):
            count = 1
        if count not in (1, 2, 3):
            raise ToolError("count must be 1, 2, or 3.")
        cx, cy = ref.center
        ix, iy = int(round(cx)), int(round(cy))
        line = f"click {ix} {iy}"
        if button != "left":
            line += f" {button}"
        if count > 1:
            line += f" x{count}"
        cmd = self._parse(line, frame)
        await self._mutate(cmd, frame, ref)
        noun = "Right-clicked" if button == "right" else ("Double-clicked" if count == 2 else "Clicked")
        target_text = ref.text if ref.source != "coords" else f"({ix},{iy})"
        summary = f"{noun} {_short(target_text, 30)}"
        self.last_summary = summary
        return {
            "text": self._dry_text(f"{summary} at ({ix},{iy})."),
            "details": {"target": self._as_details(ref), "button": button, "count": count, "live": self.live},
            "isError": False,
        }

    async def desktop_drag(self, args: dict[str, Any]) -> dict[str, Any]:
        frame = await self._fresh_frame()

        def side(prefix: str) -> dict[str, Any]:
            return {
                "control_id": args.get(f"{prefix}_control_id"),
                "target": args.get(f"{prefix}_target"),
                "x": args.get(f"{prefix}_x"),
                "y": args.get(f"{prefix}_y"),
            }

        start = await self._resolve_ref(side("from"), frame)
        end = await self._resolve_ref(side("to"), frame)
        x1, y1 = start.center
        x2, y2 = end.center
        line = (
            f"drag {int(round(x1))} {int(round(y1))} "
            f"{int(round(x2))} {int(round(y2))}"
        )
        cmd = self._parse(line, frame)
        await self._mutate(cmd, frame, start)
        summary = f"Dragged from {_short(start.text, 20)} to {_short(end.text, 20)}"
        self.last_summary = summary
        return {
            "text": self._dry_text(summary + "."),
            "details": {"from": self._as_details(start), "to": self._as_details(end), "live": self.live},
            "isError": False,
        }

    async def desktop_scroll(self, args: dict[str, Any]) -> dict[str, Any]:
        self._ensure_mutating()
        frame = await self._fresh_frame()
        anchor_args: dict[str, Any] = {
            "control_id": args.get("control_id"),
            "target": args.get("target"),
            "x": args.get("x"),
            "y": args.get("y"),
        }
        has_anchor = any(v is not None and v != "" for v in anchor_args.values())
        if has_anchor:
            anchor = await self._resolve_ref(anchor_args, frame)
        else:
            ptr = self.engine._pointer_frame(frame)
            if ptr is None:
                ix, iy = int(frame.width / 2), int(frame.height / 2)
            else:
                ix, iy = int(ptr[0]), int(ptr[1])
            anchor = ControlRef(id="", text="pointer", x=ix, y=iy, w=1.0, h=1.0, source="coords")

        dx_in, dy_in = args.get("dx"), args.get("dy")
        direction = str(args.get("direction") or "").strip().lower()
        if dx_in is not None or dy_in is not None:
            try:
                dx = int(round(float(dx_in or 0)))
                dy = int(round(float(dy_in or 0)))
            except (TypeError, ValueError):
                raise ToolError("dx and dy must be numbers.") from None
        else:
            if direction not in ("up", "down", "left", "right"):
                raise ToolError("Provide direction ('up'|'down'|'left'|'right') with optional amount, or dx/dy.")
            try:
                amount = float(args.get("amount", 3))
            except (TypeError, ValueError):
                amount = 3.0
            amount = max(1.0, min(50.0, amount))
            px = int(round(amount * 40.0))
            dx, dy = {
                "down": (0, px),
                "up": (0, -px),
                "right": (px, 0),
                "left": (-px, 0),
            }[direction]
        if dx == 0 and dy == 0:
            raise ToolError("Scroll delta cannot be zero.")
        ax, ay = anchor.center
        ix, iy = int(round(ax)), int(round(ay))
        cmd = self._parse(f"scroll {ix} {iy} {dx} {dy}", frame)
        await self._mutate(cmd, frame, None if not has_anchor else anchor)
        what = direction or f"dx={dx},dy={dy}"
        summary = f"Scrolled {what}"
        self.last_summary = summary
        return {
            "text": self._dry_text(f"{summary} at ({ix},{iy})."),
            "details": {"anchor": self._as_details(anchor), "dx": dx, "dy": dy, "live": self.live},
            "isError": False,
        }

    async def desktop_type(self, args: dict[str, Any]) -> dict[str, Any]:
        text = args.get("text")
        if not isinstance(text, str) or not text:
            raise ToolError("text is required.")
        if len(text) > 2000:
            raise ToolError("Text is too long (2000 characters max). Split it into smaller calls.")
        frame = await self._fresh_frame()
        cmd = self._parse(f"type {quote(text)}", frame)
        await self._mutate(cmd, frame, None)
        summary = f"Typed {len(text)} character{'s' if len(text) != 1 else ''}"
        self.last_summary = summary
        return {
            "text": self._dry_text(summary + "."),
            "details": {"length": len(text), "live": self.live},
            "isError": False,
        }

    async def desktop_keys(self, args: dict[str, Any]) -> dict[str, Any]:
        raw = str(args.get("keys") or "").strip()
        keys = re.sub(r"\s+", "", raw)
        if not keys or not re.fullmatch(r"[A-Za-z0-9_+\-]+", keys):
            raise ToolError("keys must be a key or chord like 'return', 'tab', 'ctrl+l' or 'alt+tab'.")
        frame = await self._fresh_frame()
        parsed = parse_line(f"press {keys}", width=int(frame.width), height=int(frame.height))
        if not isinstance(parsed, Command) and keys.lower() in ("enter", "esc"):
            keys = "return" if keys.lower() == "enter" else "escape"
            parsed = parse_line(f"press {keys}", width=int(frame.width), height=int(frame.height))
        if not isinstance(parsed, Command):
            reason = getattr(parsed, "reason", None) or f"unknown key in {raw!r}"
            raise ToolError(str(reason))
        await self._mutate(parsed, frame, None)
        summary = f"Pressed {keys}"
        self.last_summary = summary
        return {
            "text": self._dry_text(summary + "."),
            "details": {"keys": keys, "live": self.live},
            "isError": False,
        }

    async def desktop_open(self, args: dict[str, Any]) -> dict[str, Any]:
        target = str(args.get("target") or "").strip()
        if not target:
            raise ToolError("target is required.")
        if len(target) > 200:
            raise ToolError("target is too long (200 characters max).")
        frame = await self._fresh_frame()
        cmd = self._parse(f"open {quote(target)}", frame)
        await self._mutate(cmd, frame, None)
        if self.live:
            # Let the shell/app register its window before reporting state.
            deadline = time.monotonic() + 0.45
            while time.monotonic() < deadline:
                self._check_alive()
                await asyncio.sleep(0.08)
            win = foreground_window_info()
            extra = f" Foreground now: {win.get('app') or 'unknown'} ({win.get('title') or 'no title'})."
        else:
            extra = ""
        summary = f"Opened {_short(target, 30)}"
        self.last_summary = summary
        return {
            "text": self._dry_text(summary + "." + extra),
            "details": {"target": target, "live": self.live},
            "isError": False,
        }

    async def desktop_draw(self, args: dict[str, Any]) -> dict[str, Any]:
        frame = await self._fresh_frame()
        kind = str(args.get("kind") or "").strip().lower()
        kinds = {"arrow", "line", "box", "highlight", "circle", "ellipse", "label", "text", "card", "answer", "step"}
        if kind not in kinds:
            raise ToolError(f"kind must be one of: {', '.join(sorted(kinds))}.")

        ref: ControlRef | None = None
        if args.get("control_id") or (isinstance(args.get("target"), str) and args.get("target", "").strip()):
            ref = await self._resolve_ref(args, frame)

        def num(name: str, default: float | None = None) -> float | None:
            value = args.get(name)
            if value is None:
                return default
            try:
                return float(value)
            except (TypeError, ValueError):
                raise ToolError(f"{name} must be a number.") from None

        def need_num(name: str, value: float | None) -> int:
            if value is None:
                raise ToolError(f"{kind} needs {name}.")
            return int(round(value))

        label = str(args.get("label") or "").strip()
        text = str(args.get("text") or "").strip()
        if len(label) > 120:
            label = label[:120]
        if len(text) > 4000:
            raise ToolError("text is too long (4000 characters max).")

        suffix_parts: list[str] = []
        color = str(args.get("color") or "").strip()
        if color:
            if not re.fullmatch(r"[A-Za-z]+|#[0-9A-Fa-f]{3,8}", color):
                raise ToolError("color must be a color name or #RRGGBB.")
            suffix_parts.append(f"color={color}")
        if args.get("keep") is True:
            suffix_parts.append("keep")
        draw_id = str(args.get("id") or "").strip()
        if draw_id:
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", draw_id):
                raise ToolError("id must be 1-40 letters, digits, '_' or '-'.")
            suffix_parts.append(f"id={draw_id}")
        suffix = (" " + " ".join(suffix_parts)) if suffix_parts else ""

        x, y = num("x"), num("y")
        x2, y2 = num("x2"), num("y2")
        w, h, r = num("w"), num("h"), num("r")
        line: str

        if kind in ("box", "highlight", "ellipse"):
            if ref is not None and x is None and y is None and w is None and h is None:
                x, y, w, h = ref.x, ref.y, ref.w, ref.h
            ix, iy = need_num("x", x), need_num("y", y)
            iw, ih = need_num("w", w), need_num("h", h)
            geom = f"{ix} {iy} {iw} {ih}"
            line = f"{kind} {geom}" + (f" {quote(label)}" if label else "") + suffix
        elif kind == "circle":
            if ref is not None and x is None and y is None and r is None:
                cx0, cy0 = ref.center
                x, y = cx0, cy0
                r = max(ref.w, ref.h) / 2.0 + 6.0
            ix, iy, ir = need_num("x", x), need_num("y", y), need_num("r", r)
            line = f"circle {ix} {iy} {ir}" + (f" {quote(label)}" if label else "") + suffix
        elif kind in ("arrow", "line"):
            if ref is not None and x is None and y is None and x2 is None and y2 is None:
                if kind == "arrow":
                    arrow = self.engine._point_arrow(
                        ref, int(frame.width), int(frame.height), label or _short(ref.text, 24) or "point"
                    )
                    if not arrow:
                        cx0, cy0 = ref.center
                        r0 = max(10, int(round(min(max(ref.w, ref.h) / 2.0 + 8.0, 80.0))))
                        line = f"circle {int(round(cx0))} {int(round(cy0))} {r0}" + (
                            f" {quote(label)}" if label else ""
                        ) + suffix
                    else:
                        line = arrow + suffix
                else:
                    raise ToolError("line needs x, y, x2 and y2.")
            else:
                ix, iy = need_num("x", x), need_num("y", y)
                ix2, iy2 = need_num("x2", x2), need_num("y2", y2)
                line = f"{kind} {ix} {iy} {ix2} {iy2}" + (f" {quote(label)}" if label else "") + suffix
        elif kind in ("label", "text", "card"):
            body = text or label
            if not body:
                raise ToolError(f"{kind} needs text.")
            if x is None or y is None:
                if ref is not None:
                    x, y = ref.x + ref.w / 2.0, ref.y + ref.h / 2.0
                else:
                    x, y = frame.width / 2.0, frame.height * 0.42
            ix, iy = need_num("x", x), need_num("y", y)
            line = f"{kind} {ix} {iy} {quote(body[:600] if kind == 'card' else body)}" + suffix
        elif kind == "answer":
            if not text:
                raise ToolError("answer needs text.")
            if x is not None and y is not None:
                ix, iy = need_num("x", x), need_num("y", y)
                line = f"answer {ix} {iy} {quote(text)}" + suffix
            else:
                line = f"answer {quote(text)}" + suffix
        else:  # step
            if x is None or y is None:
                if ref is not None:
                    x, y = ref.x + ref.w / 2.0, ref.y + ref.h / 2.0
                else:
                    raise ToolError("step needs x and y.")
            ix, iy = need_num("x", x), need_num("y", y)
            try:
                n = int(float(args.get("n", args.get("number", 1))))
            except (TypeError, ValueError):
                n = 1
            n = max(1, min(99, n))
            line = f"step {n} {ix} {iy}" + (f" {quote(label)}" if label else "") + suffix

        cmd = self._parse(line, frame)
        self._check_alive()
        res = await self.executor.execute(cmd, frame)
        if res.error:
            raise ToolError(str(res.error))
        summary = f"Drew {kind}" + (f" ({_short(text or label, 24)})" if (text or label) else "")
        self.last_summary = summary
        return {
            "text": f"{summary} on the overlay, nothing was clicked.",
            "details": {"kind": kind, "command": cmd.raw, "overlay": True},
            "isError": False,
        }

    async def desktop_answer(self, args: dict[str, Any]) -> dict[str, Any]:
        text = str(args.get("text") or "").strip()
        if not text:
            raise ToolError("text is required.")
        if len(text) > 4000:
            raise ToolError("Answer is too long (4000 characters max).")
        frame = await self._fresh_frame()
        x, y = args.get("x"), args.get("y")
        if x is not None and y is not None:
            try:
                ix, iy = int(round(float(x))), int(round(float(y)))
            except (TypeError, ValueError):
                raise ToolError("x and y must be numbers.") from None
            line = f"answer {ix} {iy} {quote(text)}"
        else:
            line = f"answer {quote(text)}"
        cmd = self._parse(line, frame)
        self.engine._step_start("Show answer")
        t0 = time.monotonic()
        ok = False
        try:
            res = await self.executor.execute(cmd, frame)
            if res.error:
                raise ToolError(str(res.error))
            ok = True
            summary = "Shown answer"
            self.last_summary = summary
            return {
                "text": "Answer card is now visible on screen.",
                "details": {"answer_chars": len(text), "overlay": True},
                "isError": False,
            }
        finally:
            self.engine._step_end(ok, time.monotonic() - t0)

    async def desktop_wait(self, args: dict[str, Any]) -> dict[str, Any]:
        try:
            ms = int(float(args.get("ms", 500)))
        except (TypeError, ValueError):
            ms = 500
        ms = max(0, min(10000, ms))
        frame = await self._fresh_frame()
        cmd = self._parse(f"wait {ms}", frame)
        res = await self.executor.execute(cmd, frame)
        if res.error:
            raise ToolError(str(res.error))
        return {
            "text": f"Waited {ms} ms.",
            "details": {"ms": ms},
            "isError": False,
        }

    async def desktop_screenshot(self, args: dict[str, Any]) -> dict[str, Any]:
        self._ensure_mutating()
        frame = await self._fresh_frame()
        cmd = self._parse(f"copy 0 0 {int(frame.width)} {int(frame.height)}", frame)
        await self._mutate(cmd, frame, None)
        summary = "Copied screenshot to clipboard"
        self.last_summary = summary
        return {
            "text": self._dry_text(summary + "."),
            "details": {"width": int(frame.width), "height": int(frame.height), "live": self.live},
            "isError": False,
        }
