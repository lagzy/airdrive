"""Zero-AI local command parser for AirDrive.

Sits in front of the planner for exact, whole-phrase commands adapted from
OpenSky's `commands.js` / `shortcuts.js` and AirDrive's `instant.py`:

  scroll down / page down / again / a little more
  open <app, folder or link>          press <key chord> / type "literal"
  click / double click / right click  (at the pointer)
  show numbers / click 3 / hide numbers
  point to <control> / highlight <control>
  label <text> / screenshot
  save | list | delete | run workflow ...

Anything compound, ambiguous, or not exactly recognized returns None and
goes to the normal planner with no behavior change.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from airdrive.core import instant
from airdrive.core.act.keys import parse_combo
from airdrive.core.instant import Intent

from . import workflows

__all__ = [
    "ParsedLocal",
    "parse_local",
    "strip_prefixes",
    "clean_spoken",
    "parse_selection",
    "EXTRA_SHORTCUTS",
]

_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9,
}
_TEENS = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_NUMBER_WORDS = set(_ONES) | set(_TEENS) | set(_TENS)

# Extra natural phrases not covered by AirDrive's instant.py. All are exact
# whole-phrase matches so longer requests stay with the planner.
EXTRA_SHORTCUTS: dict[str, str] = {
    "reopen closed tab": "ctrl+shift+t",
    "reopen the last tab": "ctrl+shift+t",
    "address bar": "ctrl+l",
    "select the address bar": "ctrl+l",
    "focus the address bar": "ctrl+l",
    "reset zoom": "ctrl+0",
    "actual size": "ctrl+0",
    "select all": "ctrl+a",
    "copy selection": "ctrl+c",
    "copy the selection": "ctrl+c",
    "copy selected text": "ctrl+c",
    "cut selection": "ctrl+x",
    "cut the selection": "ctrl+x",
    "cut selected text": "ctrl+x",
    "paste": "ctrl+v",
    "save": "ctrl+s",
    "print": "ctrl+p",
    "close tab": "ctrl+w",
    "new window": "ctrl+n",
    "bold the selection": "ctrl+b",
    "bold selected text": "ctrl+b",
    "italicize the selection": "ctrl+i",
    "italicize selected text": "ctrl+i",
    "underline the selection": "ctrl+u",
    "underline selected text": "ctrl+u",
    "switch apps": "alt+tab",
    "scroll to the top": "ctrl+home",
    "scroll to the bottom": "ctrl+end",
    "start of line": "home",
    "end of line": "end",
    "select to the start of the line": "ctrl+shift+left",
    "select to the end of the line": "ctrl+shift+right",
    "select previous word": "ctrl+shift+left",
    "select next word": "ctrl+shift+right",
}

_AIRDRIVE_PREFIX = re.compile(
    r"^(?:(?:hey|ok|okay)[,\s]+)?(?:airdrive|air\s+drive|sky\s*drive|airdrive)[,:\s]+",
    re.I,
)
_POLITE_PREFIX = re.compile(
    r"^(?:please[,\s]+|(?:(?:can|could|would)\s+you\s+)(?:please\s+)?)+",
    re.I,
)
_POINT_RE = re.compile(
    # "now at edge" is a common STT near-miss for "point at edge".
    r"^(?:point\s+(?:to|at)|now\s+(?:at|to)|highlight)\s+(?:the\s+)?(.+)$",
    re.I | re.S,
)
_LABEL_RE = re.compile(r"^label\s+(.+)$", re.I | re.S)
_SCREENSHOT_RE = re.compile(r"^(?:(?:take|copy)\s+(?:a\s+)?)?screenshot$", re.I)
_CLICK_SELECTION_RE = re.compile(r"^click(?:\s+number)?(?:\s+(.+))?$", re.I)


@dataclass
class ParsedLocal:
    kind: str  # instant | numbers | point | label | screenshot | workflow
    raw: str = ""
    intent: Intent | None = None
    number: int | None = None
    action: str = ""  # numbers: show|hide|click; point/highlight target stored in text
    text: str = ""
    workflow_req: workflows.WorkflowRequest | None = None
    meta: dict[str, Any] | None = None


def strip_prefixes(text: str) -> str:
    """Strip wake-word/polite prefixes without touching the payload."""
    s = " ".join(str(text or "").strip().split())
    for _ in range(4):
        new = _AIRDRIVE_PREFIX.sub("", s, count=1)
        new = _POLITE_PREFIX.sub("", new, count=1)
        if new == s:
            break
        s = new
    return s.strip()


def clean_spoken(text: str) -> str:
    """Lowercase, prefix-stripped, punctuation-free form for exact matching."""
    s = strip_prefixes(text).lower().replace("\u2019", "'")
    s = re.sub(r"[.!?。！？]+$", "", s)
    s = re.sub(r"[,]?\s+please$", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _word_number(text: str) -> int | None:
    words = [w for w in re.split(r"[\s-]+", text.strip().lower()) if w]
    if not words or len(words) > 2:
        return None
    if len(words) == 1:
        w = words[0]
        if w in _ONES:
            return _ONES[w]
        if w in _TEENS:
            return _TEENS[w]
        if w in _TENS:
            return _TENS[w]
        return None
    a, b = words
    if a == "twenty" and b in ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine"):
        return 20 + _ONES[b]
    if a in _TENS and a != "twenty" and b in ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine"):
        return _TENS[a] + _ONES[b]
    return None


def parse_selection(text: str, *, limit: int = 48) -> int | None:
    """Parse a number selection. 1..limit valid; numeric out of range -> 0;
    non-numeric text -> None (not a numbered command)."""
    raw = str(text or "").strip().lower().replace("-", " ")
    raw = re.sub(r"\s+", " ", raw).strip()
    if not raw:
        return None
    if re.fullmatch(r"[+-]?\d{1,4}", raw):
        v = int(raw)
        return v if 1 <= v <= limit else 0
    v = _word_number(raw)
    if v is not None:
        return v if 1 <= v <= limit else 0
    return None


def _intent_press(chord: str) -> Intent | None:
    keys = parse_combo(chord)
    if not keys:
        return None
    return Intent("press", keys=tuple(keys))


def _app_name(app: str | None) -> str | None:
    if app is not None:
        return app
    try:
        from .open_targets import foreground_app_name

        return foreground_app_name()
    except Exception:
        return None


@lru_cache(maxsize=1)
def _quick_commands() -> dict[str, Intent]:
    """Whole-phrase scroll/open commands from OpenSky's 67-language table.

    English is handled first by AirDrive's instant parser; these exact phrases
    let AirDrive recognize the same basic commands in any supported language
    without a language setting.
    """
    path = Path(__file__).with_name("phrases.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: dict[str, Intent] = {}
    for row in data.values():
        if not isinstance(row, dict):
            continue
        for command in ("down", "up", "calculator", "browser"):
            values = row.get(command)
            if isinstance(values, str):
                values = [values]
            if not isinstance(values, list):
                continue
            for text in values:
                if not isinstance(text, str) or not text.strip():
                    continue
                key = _phrase_norm(text)
                if not key:
                    continue
                if command == "down":
                    intent = Intent("scroll", dy=600)
                elif command == "up":
                    intent = Intent("scroll", dy=-600)
                elif command == "calculator":
                    intent = Intent("open", text="calculator")
                else:
                    intent = Intent("open", text="browser")
                out.setdefault(key, intent)
    return out


def _phrase_norm(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text or "")).lower().replace("\u2019", "'")
    s = re.sub(r"[\u064B-\u0652\u0640]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"[。.!！?？؟۔।ᢂ]+$", "", s).strip()


def parse_local(
    text: str,
    *,
    mode: str = "drive",
    voice: bool = False,
    platform: str = "windows",
    app: str | None = None,
    last_scroll: tuple[float, int, int] | None = None,
    now: float | None = None,
    numbers_active: bool = False,
) -> ParsedLocal | None:
    cleaned = strip_prefixes(text)
    if not cleaned or len(cleaned) > 4000:
        return None

    # 1. Workflows reserve their prefixes even when malformed.
    wf_text = cleaned
    if voice:
        wf_text = re.sub(r"[.?!。]+$", "", wf_text).rstrip()
    req = workflows.parse_request(wf_text)
    if req is not None:
        return ParsedLocal("workflow", raw=cleaned, workflow_req=req)

    spoken = clean_spoken(cleaned)

    # 2. Numbers overlay commands.
    if re.fullmatch(r"show (?:the )?numbers", spoken):
        return ParsedLocal("numbers", raw=cleaned, action="show")
    if re.fullmatch(r"hide (?:the )?numbers", spoken):
        return ParsedLocal("numbers", raw=cleaned, action="hide")
    m = _CLICK_SELECTION_RE.fullmatch(spoken)
    if m:
        arg = (m.group(1) or "").strip()
        if not arg:
            if numbers_active:
                return ParsedLocal("numbers", raw=cleaned, action="click", number=0)
        else:
            sel = parse_selection(arg)
            if sel is not None:
                return ParsedLocal("numbers", raw=cleaned, action="click", number=sel)

    # 3. Deterministic pointing / highlighting by on-screen label.
    m = _POINT_RE.match(cleaned)
    if m:
        # "point at the terminal, it's half far." -> target "the terminal"
        label = re.split(r"[,;]", m.group(1), maxsplit=1)[0].strip().rstrip(" .!?")
        if 0 < len(label) <= 120:
            action = "highlight" if m.group(0).lower().startswith("highlight") else "point"
            return ParsedLocal("point", raw=cleaned, action=action, text=label)

    # 4. Local label drawing.
    m = _LABEL_RE.match(cleaned)
    if m:
        body = m.group(1).strip()
        if 0 < len(body) <= 120:
            return ParsedLocal("label", raw=cleaned, text=body)

    # 5. Screenshot to clipboard.
    if _SCREENSHOT_RE.fullmatch(spoken):
        return ParsedLocal("screenshot", raw=cleaned)

    # 6. Extra whole-phrase shortcuts not in AirDrive's instant.py.
    chord = EXTRA_SHORTCUTS.get(spoken)
    if chord:
        intent = _intent_press(chord)
        if intent is not None:
            return ParsedLocal("instant", raw=cleaned, intent=intent)
    m = re.fullmatch(r"(?:go to |switch to )?tab ([1-9])", spoken)
    if m:
        intent = _intent_press("ctrl+" + m.group(1))
        if intent is not None:
            return ParsedLocal("instant", raw=cleaned, intent=intent)
    if spoken == "last tab":
        intent = _intent_press("ctrl+9")
        if intent is not None:
            return ParsedLocal("instant", raw=cleaned, intent=intent)

    # 7. AirDrive instant parser: open, scroll, pages, tabs, zoom, find/back/
    # forward/reload/new tab/undo, press, click, type, repeat.
    front = _app_name(app)
    intent = instant.match(
        cleaned,
        last_scroll=last_scroll,
        now=now,
        platform=platform,
        app=front,
    )
    if intent is None:
        # 7b. OpenSky's 67-language quick command table (scroll/open basic apps).
        quick = _quick_commands().get(_phrase_norm(spoken))
        if quick is not None:
            intent = quick
        
    if intent is not None:
        if intent.kind == "open":
            name = str(intent.text or "").strip()
            if name and not re.match(r"^[a-z][a-z0-9+.-]*://", name, re.I):
                if name.endswith((".", "!", "?")) and not name.lower().endswith(
                    (".com", ".org", ".net", ".io", ".app", ".exe")
                ):
                    intent = replace(intent, text=name.rstrip(" .!?"))
        return ParsedLocal("instant", raw=cleaned, intent=intent)

    # 8. Last chance: trailing punctuation can defeat instant.match on simple
    # app/server names; retry without it (still exact, whole-phrase).
    trimmed = re.sub(r"[.!?]+$", "", cleaned).rstrip()
    if trimmed and trimmed != cleaned:
        intent = instant.match(
            trimmed,
            last_scroll=last_scroll,
            now=now,
            platform=platform,
            app=front,
        )
        if intent is not None:
            if intent.kind == "open":
                name = str(intent.text or "").strip().rstrip(" .!?")
                intent = replace(intent, text=name)
            return ParsedLocal("instant", raw=cleaned, intent=intent)
    return None
