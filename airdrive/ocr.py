"""On-device OCR target grounding for AirDrive on Windows and Linux.

Windows uses the built-in WinRT OCR engine (`Windows.Media.Ocr`) on a dedicated
worker thread (5-30 ms warm per 1280px frame). Linux uses the local Tesseract
CLI (`tesseract-ocr` + language pack), returning the same word/line geometry.
No cloud call is made on either platform.

Ported concepts from OpenSky's local pointing/numbers stack:
  * exact, complete, unambiguous label matching (duplicate names are never
    guessed),
  * word-sequence matching inside short UI lines,
  * numbered-control layout that avoids overlapping badges and skips
    ambiguous overlapping controls,
  * revalidation near the originally numbered control before a click.
"""
from __future__ import annotations

import asyncio
import math
import os
import re
import shutil
import sys
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Iterable

__all__ = [
    "OcrWord",
    "OcrLine",
    "OcrResult",
    "OcrTarget",
    "WinOcr",
    "LinuxOcr",
    "parse_tesseract_tsv",
    "tesseract_language",
    "make_ocr",
    "norm_label",
    "target_names",
    "find_label",
    "number_controls",
    "layout_numbers",
]

_SENSITIVE = re.compile(
    r"@|://|www\.|\b(?:password|passcode|secret|token|api[\s_-]?key|verification code|otp)\b"
    r"|(?:\d[\s-]?){8,}",
    re.I,
)


@dataclass(frozen=True)
class OcrWord:
    text: str
    x: float
    y: float
    w: float
    h: float
    line: int = 0
    last: bool = False

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2.0, self.y + self.h / 2.0


@dataclass(frozen=True)
class OcrLine:
    words: tuple[OcrWord, ...]

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words if w.text).strip()

    @property
    def rect(self) -> tuple[float, float, float, float]:
        if not self.words:
            return 0.0, 0.0, 0.0, 0.0
        x1 = min(w.x for w in self.words)
        y1 = min(w.y for w in self.words)
        x2 = max(w.x + w.w for w in self.words)
        y2 = max(w.y + w.h for w in self.words)
        return x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)


@dataclass
class OcrResult:
    lines: tuple[OcrLine, ...] = ()
    width: int = 0
    height: int = 0

    @property
    def empty(self) -> bool:
        return not self.lines


@dataclass(frozen=True)
class OcrTarget:
    """A located text/control in screenshot-pixel coordinates."""

    text: str
    x: float
    y: float
    w: float
    h: float
    number: int = 0
    badge_x: float = 0.0
    badge_y: float = 0.0

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2.0, self.y + self.h / 2.0

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def bottom(self) -> float:
        return self.y + self.h


def norm_label(text: str) -> str:
    """Lowercase, punctuation-stripped, single-spaced label."""
    s = str(text or "").casefold()
    out = "".join(ch if ch.isalnum() else " " for ch in s)
    return " ".join(out.split())


def target_names(target: str) -> set[str]:
    """Accepted normalized names: exact label, optional leading `the`, optional
    trailing role word (button/tab/link)."""
    full = norm_label(target)
    if full.startswith("the "):
        full = full[4:].strip()
    names = {full} if full else set()
    short = re.sub(r" (?:button|tab|link)$", "", full).strip()
    if len(short) >= 2:
        names.add(short)
    return names


def _union(words: Iterable[OcrWord]) -> tuple[float, float, float, float]:
    items = list(words)
    if not items:
        return 0.0, 0.0, 0.0, 0.0
    x1 = min(w.x for w in items)
    y1 = min(w.y for w in items)
    x2 = max(w.x + w.w for w in items)
    y2 = max(w.y + w.h for w in items)
    return x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)


def find_label(
    result: OcrResult | None,
    target: str,
    *,
    near: tuple[float, float] | None = None,
    max_dist: float | None = None,
) -> OcrTarget | None:
    """Find one unambiguous visible label, optionally only near `near`.

    Matches whole short UI lines, or contiguous word sequences within a short
    line (<= 6 words). Long prose lines are ignored for interior words so a
    word inside a sentence is not mistaken for a button. Duplicate matches
    return None unless `near` narrows them to exactly one.
    """
    if result is None or not result.lines:
        return None
    names = target_names(target)
    if not names:
        return None
    max_tokens = max(len(n.split()) for n in names)
    width = float(result.width or 0)
    height = float(result.height or 0)
    found: dict[tuple[int, int, int, int], OcrTarget] = {}

    def add(text: str, x: float, y: float, w: float, h: float) -> None:
        if w <= 0.5 or h <= 0.5:
            return
        if width > 0 and height > 0:
            x = min(max(0.0, x), width)
            y = min(max(0.0, y), height)
            w = min(w, width - x)
            h = min(h, height - y)
        if w <= 0.5 or h <= 0.5:
            return
        key = (int(round(x / 2.0)), int(round(y / 2.0)), int(round(w / 2.0)), int(round(h / 2.0)))
        found.setdefault(key, OcrTarget(text=text or target, x=x, y=y, w=w, h=h))

    for line in result.lines:
        words = list(line.words)
        if not words:
            continue
        full = norm_label(line.text)
        if full in names:
            add(line.text, *line.rect)
        if len(words) <= 6:
            tokens = [norm_label(w.text) for w in words]
            for i in range(len(words)):
                if not tokens[i]:
                    continue
                for j in range(i, min(len(words), i + max_tokens)):
                    if not tokens[j]:
                        break
                    joined = " ".join(t for t in tokens[i : j + 1] if t)
                    if joined in names:
                        span = words[i : j + 1]
                        add(" ".join(w.text for w in span), *_union(span))

    if not found:
        return None
    cands = list(found.values())
    if near is not None:
        nx, ny = float(near[0]), float(near[1])
        limit = float(max_dist if max_dist is not None else 90.0)
        cands = [
            c for c in cands
            if math.hypot(c.center[0] - nx, c.center[1] - ny) <= limit
        ]
        if len(cands) != 1:
            return None
        return cands[0]
    if len(cands) != 1:
        return None
    return cands[0]


def number_controls(result: OcrResult | None, *, limit: int = 64) -> list[OcrTarget]:
    """Readable control-like lines that are safe to badge with numbers."""
    if result is None or not result.lines:
        return []
    width = max(1.0, float(result.width or 0))
    height = max(1.0, float(result.height or 0))
    out: list[OcrTarget] = []
    for line in result.lines:
        words = list(line.words)
        if not words or len(words) > 5:
            continue
        text = " ".join(w.text for w in words).strip()
        text = re.sub(r"\s+", " ", text)
        if len(text) < 2 or len(text) > 48:
            continue
        if _SENSITIVE.search(text):
            continue
        x, y, w, h = line.rect
        if w < 14 or h < 10:
            continue
        if w > width * 0.72 or h > height * 0.2:
            continue
        # Skip a line that is essentially only punctuation/digits of a long number.
        if not norm_label(text):
            continue
        cand = OcrTarget(text=text, x=x, y=y, w=w, h=h)
        keep = True
        for other in out:
            ix1 = max(cand.x, other.x)
            iy1 = max(cand.y, other.y)
            ix2 = min(cand.right, other.right)
            iy2 = min(cand.bottom, other.bottom)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = cand.w * cand.h + other.w * other.h - inter
            if union > 0 and inter / union > 0.72:
                keep = False
                break
        if keep:
            out.append(cand)
            if len(out) >= limit:
                break
    return out


def layout_numbers(
    items: list[OcrTarget],
    width: int,
    height: int,
    *,
    limit: int = 48,
) -> list[OcrTarget]:
    """Assign 1..N badges and non-overlapping badge positions (pixels).

    Mirrors OpenSky's placement rules: skip controls whose centre is covered
    by another control (ambiguous hit), place badges beside the control when
    free, otherwise on its corner; skip crowded positions rather than draw a
    confusing pile.
    """
    if width <= 0 or height <= 0 or not items:
        return []
    ordered = sorted(items, key=lambda c: (c.y, c.x))
    half = 14.0
    points: list[tuple[float, float]] = []
    rects = [(c.x, c.y, c.right, c.bottom) for c in ordered]

    def hit_unique(item: OcrTarget) -> bool:
        cx, cy = item.center
        hits = 0
        for r in rects:
            if r[0] <= cx < r[2] and r[1] <= cy < r[3]:
                hits += 1
        return hits == 1

    def crowded(x: float, y: float) -> bool:
        return any(abs(px - x) < 33.0 and abs(py - y) < 32.0 for px, py in points)

    def free(x: float, y: float) -> bool:
        if x < half + 2 or y < half + 2 or x > width - half - 2 or y > height - half - 2:
            return False
        if crowded(x, y):
            return False
        for left, top, right, bottom in rects:
            if x + half > left and x - half < right and y + half > top and y - half < bottom:
                return False
        return True

    out: list[OcrTarget] = []
    for item in ordered:
        if not hit_unique(item):
            continue
        left, top, right, bottom = item.x, item.y, item.right, item.bottom
        mid_y = (top + bottom) / 2.0
        mid_x = (left + right) / 2.0
        beside = [
            (left - half - 5.0, mid_y),
            (right + half + 5.0, mid_y),
            (mid_x, bottom + half + 3.0),
            (mid_x, top - half - 3.0),
        ]
        pos = next(((x, y) for x, y in beside if free(x, y)), None)
        if pos is None:
            pos = (
                max(half + 2.0, min(width - half - 2.0, left)),
                max(half + 2.0, min(height - half - 2.0, top)),
            )
            if crowded(*pos):
                continue
        points.append(pos)
        out.append(replace(item, number=len(out) + 1, badge_x=pos[0], badge_y=pos[1]))
        if len(out) >= limit:
            break
    return out


class WinOcr:
    """Persistent WinRT OCR worker (dedicated thread + asyncio loop)."""

    def __init__(self, *, language: str = "en-US", timeout: float = 2.5) -> None:
        self.language = language
        self.timeout = float(timeout)
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ready = threading.Event()
        self._engine = None
        self._engines: list[Any] = []
        self._error: str | None = None
        self._lock = threading.Lock()
        self._closed = False

    @property
    def available(self) -> bool:
        return self._engine is not None and self._error is None

    @property
    def error(self) -> str | None:
        return self._error

    def start(self, timeout: float = 4.0) -> None:
        with self._lock:
            if self._thread is None:
                self._ready.clear()
                self._thread = threading.Thread(
                    target=self._run, daemon=True, name="airdrive-ocr"
                )
                self._thread.start()
        self._ready.wait(timeout)

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            from winrt.windows.globalization import Language
            from winrt.windows.media.ocr import OcrEngine

            engines: list[Any] = []
            seen_tags: set[str] = set()

            def _add_engine(eng) -> None:
                if eng is None:
                    return
                try:
                    tag = str(getattr(eng, "recognizer_language", None).language_tag or "")
                except Exception:
                    tag = ""
                key = tag.strip().lower() or f"engine-{len(engines)}"
                if key in seen_tags:
                    return
                seen_tags.add(key)
                engines.append(eng)

            if self.language:
                try:
                    _add_engine(OcrEngine.try_create_from_language(Language(self.language)))
                except Exception:
                    pass
            # Also load the user's system/profile language so non-English UI
            # labels (for example Cyrillic menus) are readable alongside
            # English.  Typical systems have en-US + a local language pack.
            try:
                _add_engine(OcrEngine.try_create_from_user_profile_languages())
            except Exception:
                pass
            if not engines:
                self._error = "Windows OCR has no installed language pack."
                return
            self._engines = engines
            self._engine = engines[0]
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            return
        finally:
            self._ready.set()

        try:
            loop.run_forever()
        finally:
            try:
                pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                for t in pending:
                    t.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                loop.close()
            except Exception:
                pass
            self._loop = None

    def stop(self) -> None:
        self._closed = True
        loop = self._loop
        if loop is not None and loop.is_running():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)

    async def _recognize_bytes(self, data: bytes):
        from winrt.windows.graphics.imaging import BitmapDecoder
        from winrt.windows.storage.streams import DataWriter, InMemoryRandomAccessStream

        stream = InMemoryRandomAccessStream()
        writer = DataWriter(stream)
        writer.write_bytes(data)
        await writer.store_async()
        await writer.flush_async()
        stream.seek(0)
        decoder = await BitmapDecoder.create_async(stream)
        bitmap = await decoder.get_software_bitmap_async()
        results = []
        for engine in self._engines or ([self._engine] if self._engine is not None else []):
            try:
                results.append(await engine.recognize_async(bitmap))
            except Exception:
                continue
        return results

    async def _recognize_raw(self, data: bytes):
        if not data:
            return None
        self.start()
        loop = self._loop
        if self._closed or self._error is not None or self._engine is None or loop is None:
            return None
        try:
            fut = asyncio.run_coroutine_threadsafe(self._recognize_bytes(data), loop)
            return await asyncio.wait_for(asyncio.wrap_future(fut), timeout=self.timeout)
        except Exception:
            return None

    async def read(self, jpeg: bytes, width: int, height: int) -> OcrResult:
        """Recognize a JPEG frame into lines/words (pixel coordinates)."""
        if not jpeg:
            return OcrResult(width=width, height=height)
        raws = await self._recognize_raw(jpeg)
        if not raws:
            return OcrResult(width=width, height=height)
        return _merge_language_results(raws, width, height)

    def read_sync(
        self,
        jpeg: bytes,
        width: int,
        height: int,
        timeout: float | None = None,
    ) -> OcrResult:
        """Blocking OCR bridge for synchronous controller scripts.

        Submits :meth:`read` to the worker's own asyncio loop and waits. Never
        raises and never hangs the caller: unavailable/failed/timed-out OCR
        returns an empty :class:`OcrResult` with the requested dimensions.
        """
        try:
            empty = OcrResult(width=int(width), height=int(height))
        except Exception:
            empty = OcrResult()
        try:
            if not jpeg:
                return empty
            self.start()
            loop = self._loop
            if (
                self._closed
                or self._error is not None
                or self._engine is None
                or loop is None
                or not loop.is_running()
                or (self._thread is not None and threading.current_thread() is self._thread)
            ):
                return empty
            limit = self.timeout if timeout is None else float(timeout)
            if not math.isfinite(limit) or limit <= 0:
                limit = self.timeout
            coro = self.read(jpeg, width, height)
            try:
                fut = asyncio.run_coroutine_threadsafe(coro, loop)
            except Exception:
                try:
                    coro.close()
                except Exception:
                    pass
                return empty
            try:
                result = fut.result(timeout=max(0.05, limit) + 0.25)
            except Exception:
                try:
                    fut.cancel()
                except Exception:
                    pass
                return empty
            if isinstance(result, OcrResult):
                return result
            return empty
        except BaseException:
            return empty

    async def read_native(
        self,
        png: bytes,
        png_w: int,
        png_h: int,
        width: int,
        height: int,
    ) -> OcrResult:
        """Recognize a native-resolution PNG, scaling into (width, height)."""
        png_w, png_h = int(png_w), int(png_h)
        width, height = int(width), int(height)
        empty = OcrResult(width=width, height=height)
        if not png or png_w <= 0 or png_h <= 0 or width <= 0 or height <= 0:
            return empty
        raws = await self._recognize_raw(png)
        if not raws:
            return empty
        native = _merge_language_results(raws, png_w, png_h)
        return _scale_result(native, png_w, png_h, width, height)


def _merge_language_results(raws, width: int, height: int) -> OcrResult:
    """Merge OCR lines from multiple language engines without duplicates."""
    if raws is None:
        raw_list = []
    elif isinstance(raws, (list, tuple)):
        raw_list = list(raws)
    else:
        raw_list = [raws]
    results = [_extract(raw, width, height) for raw in raw_list]
    lines: list[OcrLine] = []
    seen: list[tuple[str, float, float, float, float]] = []
    for result in results:
        for line in result.lines:
            text = norm_label(line.text)
            if not text:
                continue
            x, y, w, h = line.rect
            duplicate = False
            for prev_text, px, py, pw, ph in seen:
                if prev_text != text:
                    continue
                ix0, iy0 = max(x, px), max(y, py)
                ix1, iy1 = min(x + w, px + pw), min(y + h, py + ph)
                if ix1 > ix0 and iy1 > iy0:
                    inter = (ix1 - ix0) * (iy1 - iy0)
                    union = max(1.0, w * h + pw * ph - inter)
                    if inter / union >= 0.4:
                        duplicate = True
                        break
            if duplicate:
                continue
            seen.append((text, x, y, w, h))
            lines.append(line)
    if len(results) > 1:
        lines.sort(key=lambda ln: (round(ln.rect[1], 1), round(ln.rect[0], 1)))
    return OcrResult(lines=tuple(lines), width=int(width), height=int(height))


def _scale_result(
    result: OcrResult | None,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> OcrResult:
    """Scale OCR word boxes from source-native pixels into the target frame."""
    if result is None:
        return OcrResult(width=int(dst_w), height=int(dst_h))
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        return result
    sx = float(dst_w) / float(src_w)
    sy = float(dst_h) / float(src_h)
    if abs(sx - 1.0) < 1e-9 and abs(sy - 1.0) < 1e-9:
        return OcrResult(lines=result.lines, width=int(dst_w), height=int(dst_h))
    lines: list[OcrLine] = []
    for line in result.lines:
        words = tuple(
            replace(
                word,
                x=word.x * sx,
                y=word.y * sy,
                w=word.w * sx,
                h=word.h * sy,
            )
            for word in line.words
        )
        lines.append(OcrLine(words))
    return OcrResult(lines=tuple(lines), width=int(dst_w), height=int(dst_h))


def _extract(raw, width: int, height: int) -> OcrResult:
    lines: list[OcrLine] = []
    try:
        raw_lines = list(raw.lines) if raw is not None else []
    except Exception:
        return OcrResult(width=width, height=height)
    for li, line in enumerate(raw_lines):
        try:
            raw_words = list(line.words)
        except Exception:
            continue
        words: list[OcrWord] = []
        for w in raw_words:
            try:
                text = str(w.text or "").strip()
                if not text:
                    continue
                r = w.bounding_rect
                words.append(
                    OcrWord(
                        text=text,
                        x=float(r.x),
                        y=float(r.y),
                        w=float(r.width),
                        h=float(r.height),
                        line=li,
                        last=False,
                    )
                )
            except Exception:
                continue
        if not words:
            continue
        words[-1] = replace(words[-1], last=True)
        lines.append(OcrLine(tuple(words)))
    return OcrResult(lines=tuple(lines), width=int(width), height=int(height))


# ---------------------------------------------------------------------------
# Linux (Tesseract CLI)
# ---------------------------------------------------------------------------
_TESSERACT_LANGS = {
    "en": "eng",
    "en-us": "eng",
    "en-gb": "eng",
    "ru": "rus",
    "ru-ru": "rus",
    "de": "deu",
    "fr": "fra",
    "es": "spa",
    "it": "ita",
    "pt": "por",
    "nl": "nld",
    "pl": "pol",
    "uk": "ukr",
    "tr": "tur",
}


def tesseract_language(language: str = "en-US") -> str:
    """Map AirDrive's BCP-47 language tag to a Tesseract traineddata code."""
    override = os.environ.get("AIRDRIVE_TESSERACT_LANG")
    if override and override.strip():
        return override.strip()
    low = str(language or "en").strip().lower()
    if low in _TESSERACT_LANGS:
        return _TESSERACT_LANGS[low]
    base = low.split("-", 1)[0]
    return _TESSERACT_LANGS.get(base, "eng")


def parse_tesseract_tsv(tsv: str, width: int, height: int) -> OcrResult:
    """Parse `tesseract ... tsv` output into AirDrive OCR lines/words."""
    lines: list[OcrLine] = []
    words: list[OcrWord] = []
    current_key: tuple[str, str, str] | None = None

    def flush() -> None:
        nonlocal words
        if words:
            words[-1] = replace(words[-1], last=True)
            lines.append(OcrLine(tuple(words)))
            words = []

    for raw_line in str(tsv or "").splitlines():
        parts = raw_line.split("\t")
        if len(parts) < 12 or parts[0] == "level":
            continue
        try:
            level = int(parts[0])
            left = float(parts[6])
            top = float(parts[7])
            word_w = float(parts[8])
            word_h = float(parts[9])
            conf = float(parts[10])
        except (TypeError, ValueError):
            continue
        if level != 5 or conf < 0:
            continue
        text = parts[11].strip()
        if not text:
            continue
        key = (parts[2], parts[3], parts[4])
        if current_key is not None and key != current_key:
            flush()
        current_key = key
        words.append(
            OcrWord(
                text=text,
                x=left,
                y=top,
                w=word_w,
                h=word_h,
                line=len(lines),
                last=False,
            )
        )
    flush()
    return OcrResult(lines=tuple(lines), width=int(width), height=int(height))


class LinuxOcr:
    """Local Tesseract OCR for Linux X11; same async interface as WinOcr."""

    def __init__(self, *, language: str = "en-US", timeout: float = 2.5) -> None:
        self.language = language
        self.timeout = float(timeout)
        self._tesseract: str | None = None
        self._error: str | None = None
        self._started = False
        self.last_error: str | None = None

    @property
    def available(self) -> bool:
        return bool(self._tesseract and self._error is None)

    @property
    def error(self) -> str | None:
        return self._error

    def start(self, timeout: float = 4.0) -> None:
        if self._started:
            return
        self._started = True
        exe = os.environ.get("AIRDRIVE_TESSERACT") or shutil.which("tesseract")
        if not exe:
            self._error = (
                "Tesseract OCR was not found. Install tesseract-ocr (and the "
                "English language pack) to enable Linux OCR grounding."
            )
            return
        self._tesseract = exe

    def stop(self) -> None:
        return

    async def _run(self, data: bytes, width: int, height: int, *, psm: int = 3) -> OcrResult:
        empty = OcrResult(width=int(width), height=int(height))
        if not data:
            return empty
        self.start()
        if not self.available or not self._tesseract:
            return empty
        lang = tesseract_language(self.language)
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                self._tesseract,
                "stdin",
                "stdout",
                "-l",
                lang,
                "--psm",
                str(int(psm)),
                "tsv",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out, err = await asyncio.wait_for(proc.communicate(data), timeout=self.timeout)
        except asyncio.TimeoutError:
            if proc is not None:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    await proc.wait()
                except Exception:
                    pass
            return empty
        except FileNotFoundError:
            self._error = "Tesseract executable was not found (install tesseract-ocr)."
            return empty
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return empty
        if proc.returncode != 0:
            self.last_error = (err or b"").decode("utf-8", "replace").strip()[:300]
            return empty
        return parse_tesseract_tsv((out or b"").decode("utf-8", "replace"), width, height)

    async def read(self, jpeg: bytes, width: int, height: int) -> OcrResult:
        return await self._run(jpeg, width, height, psm=3)

    async def read_native(
        self,
        png: bytes,
        png_w: int,
        png_h: int,
        width: int,
        height: int,
    ) -> OcrResult:
        """Recognize a native-resolution PNG (sparse PSM), scaled to target."""
        png_w, png_h = int(png_w), int(png_h)
        width, height = int(width), int(height)
        empty = OcrResult(width=width, height=height)
        if not png or png_w <= 0 or png_h <= 0 or width <= 0 or height <= 0:
            return empty
        native = await self._run(png, png_w, png_h, psm=11)
        if native.empty:
            return empty
        return _scale_result(native, png_w, png_h, width, height)

    def read_sync(
        self,
        jpeg: bytes,
        width: int,
        height: int,
        timeout: float | None = None,
    ) -> OcrResult:
        """Blocking OCR bridge for synchronous controller scripts.

        Runs :meth:`read` on a private event loop (or a short-lived helper
        thread when the caller already has a running loop). Never raises;
        unavailable/failed/timed-out OCR returns an empty result.
        """
        try:
            empty = OcrResult(width=int(width), height=int(height))
        except Exception:
            empty = OcrResult()
        try:
            if not jpeg:
                return empty
            limit = self.timeout if timeout is None else float(timeout)
            if not math.isfinite(limit) or limit <= 0:
                limit = self.timeout

            async def _bounded() -> OcrResult:
                return await asyncio.wait_for(
                    self.read(jpeg, width, height), timeout=max(0.05, limit)
                )

            try:
                asyncio.get_running_loop()
                running = True
            except RuntimeError:
                running = False
            if not running:
                result = asyncio.run(_bounded())
                return result if isinstance(result, OcrResult) else empty
            box: dict[str, Any] = {}

            def _worker() -> None:
                try:
                    box["result"] = asyncio.run(_bounded())
                except BaseException:
                    pass

            helper = threading.Thread(target=_worker, name="airdrive-linux-ocr-sync", daemon=True)
            helper.start()
            helper.join(max(0.05, limit) + 0.5)
            result = box.get("result")
            return result if isinstance(result, OcrResult) else empty
        except BaseException:
            return empty


def make_ocr(*, language: str = "en-US", timeout: float = 2.5):
    """Create the platform OCR worker (WinRT on Windows, Tesseract on Linux)."""
    if sys.platform == "win32":
        return WinOcr(language=language, timeout=timeout)
    return LinuxOcr(language=language, timeout=timeout)
