"""Outcome verification helpers for Pi desktop tools.

Pure/offline-testable: frame comparison uses Pillow when available and falls
back to SHA-256 of the encoded bytes for non-image/undecodable frames. Nothing
here logs user-typed text.
"""
from __future__ import annotations

import hashlib
import io
from collections.abc import Mapping
from typing import Any

DIFF_THRESHOLD = 1.5
TILE_THRESHOLD = 6.0
TILE_GRID = (12, 10)
THUMB_SIZE = (96, 60)


def _normalize_ws(value: Any) -> str:
    return " ".join(str(value or "").split())


def _frame_bytes(frame: Any) -> bytes:
    if frame is None:
        return b""
    if isinstance(frame, (bytes, bytearray, memoryview)):
        return bytes(frame)
    jpeg = getattr(frame, "jpeg", b"")
    if isinstance(jpeg, (bytes, bytearray, memoryview)):
        return bytes(jpeg)
    return b""


def compare_frames(before_frame: Any, after_frame: Any) -> dict[str, Any]:
    """Compare two frames, returning ``{changed, diff, method}``.

    ``diff`` is the mean absolute grayscale difference (0..255) on downscaled
    thumbnails. Never raises: missing/undecodable frames fall back to a byte
    hash comparison or ``unavailable``.
    """
    try:
        before = _frame_bytes(before_frame)
        after = _frame_bytes(after_frame)
        if not before or not after:
            return {"changed": False, "diff": 0.0, "method": "unavailable"}
        if before == after and before.startswith(b"\xff\xd8"):
            return {"changed": False, "diff": 0.0, "method": "pixels"}
        try:
            from PIL import Image, ImageChops, ImageStat

            with Image.open(io.BytesIO(before)) as img:
                img.load()
                a = img.convert("RGB").resize(THUMB_SIZE, Image.Resampling.BILINEAR).convert("L")
            with Image.open(io.BytesIO(after)) as img:
                img.load()
                b = img.convert("RGB").resize(THUMB_SIZE, Image.Resampling.BILINEAR).convert("L")
            diff_img = ImageChops.difference(a, b)
            score = float(ImageStat.Stat(diff_img).mean[0])
            tiles = diff_img.resize(TILE_GRID, Image.Resampling.BOX)
            peak = float(max(tiles.tobytes() or b"\x00"))
            changed = score >= DIFF_THRESHOLD or peak >= TILE_THRESHOLD
            return {"changed": bool(changed), "diff": round(score, 3), "method": "pixels"}
        except Exception:
            # Non-image or undecodable bytes: fall back to content hash.
            same = hashlib.sha256(before).digest() == hashlib.sha256(after).digest()
            if same:
                return {"changed": False, "diff": 0.0, "method": "hash"}
            return {"changed": True, "diff": 1.0, "method": "hash"}
    except Exception:
        return {"changed": False, "diff": 0.0, "method": "unavailable"}


def _line_text(line: Any) -> str:
    if isinstance(line, str):
        return line
    text = getattr(line, "text", None)
    if callable(text):
        try:
            text = text()
        except Exception:
            text = ""
    if text is None:
        return str(line)
    return str(text)


def _ocr_lines(value: Any) -> list[Any]:
    if value is None:
        return []
    lines = getattr(value, "lines", None)
    if lines is not None:
        value = lines
    if isinstance(value, (list, tuple, set)):
        return list(value)
    if isinstance(value, str):
        return [part for part in value.splitlines() if part.strip()]
    return [value]


def _ocr_text_of(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    lines = _ocr_lines(value)
    if lines:
        return "\n".join(_line_text(line) for line in lines)
    text = getattr(value, "text", None)
    if callable(text):
        try:
            text = text()
        except Exception:
            text = None
    return str(text) if text is not None else str(value)


def _extra_first(extra: Mapping[str, Any], *keys: str) -> str:
    for key in keys:
        if key in extra and extra.get(key) is not None:
            value = _ocr_text_of(extra.get(key))
            if value:
                return value
    return ""


def _extra_lines(extra: Mapping[str, Any], *keys: str) -> list[Any]:
    for key in keys:
        if key in extra and extra.get(key) is not None:
            return _ocr_lines(extra.get(key))
    return []


def _contains(haystack: str, needle: str) -> bool:
    if not needle:
        return False
    h = str(haystack or "").casefold()
    n = str(needle or "").casefold()
    if not n:
        return False
    if n in h:
        return True
    return bool(_normalize_ws(n)) and _normalize_ws(n) in _normalize_ws(h)


def _foreground(info: Any) -> tuple[str, str]:
    if not isinstance(info, Mapping):
        return "", ""
    app = info.get("app")
    if app is None:
        app = info.get("active_app")
    title = info.get("title")
    if title is None:
        title = info.get("window_title")
    return _normalize_ws(app).casefold(), _normalize_ws(title).casefold()


def _result(
    status: str,
    method: str,
    changed: bool,
    diff: float,
    hint: str,
) -> dict[str, Any]:
    return {
        "status": status,
        "method": method,
        "changed": bool(changed),
        "diff": round(float(diff or 0.0), 3),
        "hint": hint,
    }


def _unverified_hint(method: str) -> str:
    if method == "unavailable":
        return "screen comparison unavailable — call desktop_verify or desktop_observe before retrying."
    if method == "foreground":
        return "foreground window did not change — call desktop_verify or desktop_observe before retrying."
    if method == "ocr":
        return "expected text was not detected on screen — call desktop_verify or desktop_observe before retrying."
    return "no visible change detected — call desktop_verify or desktop_observe before retrying."


def verify_action(
    tool: str,
    args: Any,
    before_frame: Any,
    after_frame: Any,
    before_info: Any,
    after_info: Any,
    *,
    dry_run: bool = False,
    extra: Any = None,
) -> dict[str, Any]:
    """Verify the visible outcome of one desktop action.

    Returns ``{status, method, changed, diff, hint}`` and never raises.
    ``tool`` is a tool name such as ``desktop_click``; ``args`` is inspected
    only for the typed text in ``desktop_type`` and is never logged.
    """
    try:
        name = str(tool or "").strip().lower()
        if dry_run:
            return _result(
                "unverified",
                "dry-run",
                False,
                0.0,
                "dry-run only — no real input was sent; call desktop_verify or desktop_observe to confirm expected state.",
            )
        args_map = args if isinstance(args, Mapping) else {}
        extra_map = extra if isinstance(extra, Mapping) else {}
        cmp = compare_frames(before_frame, after_frame)
        changed = bool(cmp.get("changed"))
        diff = float(cmp.get("diff") or 0.0)
        frame_method = str(cmp.get("method") or "unavailable")

        b_app, b_title = _foreground(before_info)
        a_app, a_title = _foreground(after_info)
        fg_changed = bool((a_app and a_app != b_app) or (a_title and a_title != b_title))

        pre_ocr = _extra_first(extra_map, "pre_ocr_text", "pre_ocr", "before_ocr_text", "before_ocr")
        post_ocr = _extra_first(extra_map, "post_ocr_text", "post_ocr", "after_ocr_text", "after_ocr", "ocr_text")
        if not pre_ocr:
            pre_lines = _extra_lines(extra_map, "pre_ocr_lines", "pre_lines")
            if pre_lines:
                pre_ocr = "\n".join(_line_text(line) for line in pre_lines)
        if not post_ocr:
            post_lines = _extra_lines(extra_map, "post_ocr_lines", "post_lines")
            if post_lines:
                post_ocr = "\n".join(_line_text(line) for line in post_lines)

        if name in ("desktop_open", "desktop_open_app"):
            if fg_changed:
                hint = "Foreground window changed."
                if a_app and a_app != b_app:
                    hint = "Foreground app changed."
                elif a_title and a_title != b_title:
                    hint = "Foreground window title changed."
                return _result("verified", "foreground", changed, diff, hint)
            if changed:
                return _result("verified", "pixels", changed, diff, "Visible change detected.")
        elif name == "desktop_type":
            typed = args_map.get("text")
            typed_text = str(typed) if isinstance(typed, str) else ""
            # The word must have appeared *after* typing; text already on screen
            # before the action (a heading, window title, "yes") never proves the
            # keystrokes landed.
            if _contains(post_ocr, typed_text) and not _contains(pre_ocr, typed_text):
                return _result("verified", "ocr", changed, diff, "Typed text appeared in OCR.")
            if changed:
                return _result("verified", "pixels", changed, diff, "Visible change detected.")
        elif name == "desktop_hover":
            tooltip = _extra_first(extra_map, "tooltip", "new_tooltip", "new_tooltip_text", "tooltip_text")
            if not tooltip:
                pre_set = {_normalize_ws(_line_text(line)).casefold() for line in _extra_lines(extra_map, "pre_ocr_lines", "pre_lines")}
                for line in _extra_lines(extra_map, "post_ocr_lines", "post_lines"):
                    text = _normalize_ws(_line_text(line)).casefold()
                    if text and text not in pre_set:
                        tooltip = text
                        break
            if not tooltip and post_ocr and _normalize_ws(post_ocr).casefold() != _normalize_ws(pre_ocr).casefold():
                tooltip = _normalize_ws(post_ocr)
            if tooltip:
                return _result("verified", "ocr", changed, diff, "Tooltip or new text appeared.")
            if changed:
                return _result("verified", "pixels", changed, diff, "Visible change detected.")
        else:
            # click / drag / scroll / keys / any other mutating action.
            if changed:
                return _result("verified", "pixels", changed, diff, "Visible change detected.")

        if frame_method == "pixels":
            method = "pixels"
        elif name == "desktop_open" and (b_app or a_app or b_title or a_title):
            method = "foreground"
        elif post_ocr:
            method = "ocr"
        else:
            method = "unavailable"
        return _result("unverified", method, changed, diff, _unverified_hint(method))
    except Exception:
        return _result(
            "unverified",
            "unavailable",
            False,
            0.0,
            "screen comparison unavailable — call desktop_verify or desktop_observe before retrying.",
        )


def _expectation_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def verify_expectations(
    expect_text: Any = None,
    expect_absent_text: Any = None,
    expect_app: Any = None,
    expect_title: Any = None,
    *,
    ocr_text: Any = None,
    ocr_lines: Any = None,
    active_app: Any = None,
    window_title: Any = None,
    ocr_count: int | None = None,
    ocr: Any = None,
    app: Any = None,
    title: Any = None,
) -> dict[str, Any]:
    """Check explicit expectations against OCR text and foreground info.

    Never raises. Returns ``{verified, status, matches, missing, active_app,
    window_title, ocr_count, hint}`` where ``status`` is ``verified`` or
    ``failed``.
    """
    try:
        if isinstance(expect_text, Mapping):
            spec = expect_text
            expect_text = spec.get("expect_text")
            if expect_absent_text is None:
                expect_absent_text = spec.get("expect_absent_text")
            if expect_app is None:
                expect_app = spec.get("expect_app")
            if expect_title is None:
                expect_title = spec.get("expect_title")
            if ocr_text is None:
                ocr_text = spec.get("ocr_text")
            if active_app is None:
                active_app = spec.get("active_app")
            if window_title is None:
                window_title = spec.get("window_title")
        if ocr_text is None and ocr is not None:
            ocr_text = ocr
        if active_app is None and app is not None:
            active_app = app
        if window_title is None and title is not None:
            window_title = title
        lines = _ocr_lines(ocr_lines)
        if lines:
            lines_text = "\n".join(_line_text(line) for line in lines)
        else:
            lines_text = ""
        text_parts = [part for part in (_ocr_text_of(ocr_text), lines_text) if part]
        combined_text = "\n".join(text_parts)
        if ocr_count is None:
            if lines:
                count = len(lines)
            else:
                count = len([line for line in combined_text.splitlines() if line.strip()])
        else:
            try:
                count = int(ocr_count)
            except (TypeError, ValueError):
                count = len(lines)

        checks: list[tuple[str, bool]] = []
        text_val = _expectation_value(expect_text).strip()
        if text_val:
            checks.append(("expect_text", _contains(combined_text, expect_text)))
        absent_val = _expectation_value(expect_absent_text).strip()
        if absent_val:
            # Absence is only provable when OCR actually read something; an
            # empty/unreadable screen must not report "Error is absent" as a pass.
            checks.append((
                "expect_absent_text",
                bool(combined_text.strip()) and not _contains(combined_text, expect_absent_text),
            ))
        app_val = _expectation_value(expect_app).strip()
        if app_val:
            checks.append(("expect_app", _contains(_expectation_value(active_app), expect_app)))
        title_val = _expectation_value(expect_title).strip()
        if title_val:
            checks.append(("expect_title", _contains(_expectation_value(window_title), expect_title)))

        matches = [name for name, ok in checks if ok]
        missing = [name for name, ok in checks if not ok]
        verified = bool(checks) and not missing
        if not checks:
            hint = "no expectations provided."
        elif verified:
            hint = "all expectations matched."
        else:
            hint = "missing: " + ", ".join(missing) + "."
        return {
            "verified": verified,
            "status": "verified" if verified else "failed",
            "matches": matches,
            "missing": missing,
            "active_app": active_app,
            "window_title": window_title,
            "ocr_count": count,
            "ocr_lines": count,
            "hint": hint,
        }
    except Exception:
        return {
            "verified": False,
            "status": "failed",
            "matches": [],
            "missing": [],
            "active_app": active_app,
            "window_title": window_title,
            "ocr_count": 0,
            "ocr_lines": 0,
            "hint": "verification failed.",
        }
