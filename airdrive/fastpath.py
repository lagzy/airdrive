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

from . import game_launcher, workflows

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

# Natural label clicks: "click the Save button", "double-click X",
# "right-click X". Bare clicks, numbered selections and coordinate clicks are
# matched/excluded above and never reach this pattern.
_CLICK_LABEL_RE = re.compile(
    r"^(?:(?P<modifier>double|right)[\s-]+)?click(?:\s+on)?\s+(?P<label>.+)$",
    re.I | re.S,
)
_CLICK_LABEL_STOPWORDS = frozenset({"here", "there", "it", "that", "this", "them", "those"})
_ORDINAL_SELECTION = frozenset(
    {
        "first",
        "second",
        "third",
        "fourth",
        "fifth",
        "sixth",
        "seventh",
        "eighth",
        "ninth",
        "tenth",
    }
)

# Whole-phrase system commands (F4). Kept exact so longer requests stay tasks.
_SYS_VOLUME_RE = re.compile(
    r"^(?:"
    r"(?:(?:turn|crank|bring|bump)\s+)?(?:the\s+)?(?:volume|sound)\s+(up|down)"
    r"(?:\s+(?:by\s+)?(\d{1,2}))?"
    r"|(?:turn|crank|bring|bump)\s+(?:the\s+)?(up|down)\s+(?:the\s+)?(?:volume|sound)"
    r"(?:\s+(?:by\s+)?(\d{1,2}))?"
    r")$"
)
_SYS_VOLUME_VERB_RE = re.compile(
    r"^(increase|raise|boost|lower|decrease|reduce)\s+(?:the\s+)?(?:volume|sound)"
    r"(?:\s+(?:by\s+)?(\d{1,2}))?$"
)
_SYS_MUTE_RE = re.compile(r"^mute(?:\s+(?:the\s+)?(?:volume|sound|audio|everything|it))?$")
_SYS_LOCK_RE = re.compile(
    r"^(?:lock|lock\s+(?:the\s+|my\s+|this\s+)?"
    r"(?:screen|computer|pc|desktop|workstation|machine|system|windows))$"
)
_SYS_BATTERY_RE = re.compile(
    r"^(?:"
    r"battery(?:\s+(?:status|level|percentage|percent|charge))?"
    r"|(?:check|show|read|tell\s+me)\s+(?:the\s+)?battery"
    r"(?:\s+(?:status|level|percentage|percent|charge))?"
    r"|(?:what(?:'s|s)?|what\s+is|how(?:'s|s)?|how\s+is)\s+(?:the\s+)?battery"
    r"(?:\s+(?:status|level|percentage|percent|charge))?"
    r"|how\s+much\s+battery(?:\s+(?:is\s+)?(?:left|remaining|do\s+(?:i|we)\s+have))?"
    r")$"
)
_SYS_SWITCH_RE = re.compile(
    r"^(?:"
    r"(?:switch|cycle)\s+(?:(?:to|between|through)\s+)?(?:the\s+)?(?:next\s+)?windows?"
    r"|(?:switch|cycle)\s+(?:(?:to|between|through)\s+)?(?:the\s+)?"
    r"(next|previous|prev|other|another)\s+window"
    r"|(?:go\s+to\s+)?(?:the\s+)?(next|previous|prev)\s+window"
    r")$"
)
_SYS_MOVE_TO_MONITOR_RE = re.compile(
    r"^(?:"
    r"move\s+(?:(?:the|this|that|current|active)\s+)*window\s+(?:to|onto)\s+(?:the\s+)?"
    r"(?P<before>.+?)\s+(?:monitor|screen|display)"
    r"|move\s+(?:(?:the|this|that|current|active)\s+)*window\s+(?:to|onto)\s+(?:the\s+)?"
    r"(?:monitor|screen|display)\s+(?P<after>.+)"
    r")$"
)
_SYS_MOVE_WINDOW_RE = re.compile(
    r"^(?:move|snap)\s+(?:(?:the|this|that|current|active)\s+)*window"
    r"(?:\s+(?:to|onto|into))?\s+(?:the\s+)?(left|right|top|bottom)"
    r"(?:\s+(?:half|side|edge))?$"
)
_SYS_WINDOW_ACTION_RE = re.compile(
    r"^(minimize|maximize|restore)(?:\s+(?:(?:the|this|that|current|active)\s+)*"
    r"(?:window|app|application|it))?$"
)
_SYS_WINDOW_NAMED_RE = re.compile(
    r"^(minimize|maximize|restore)\s+(?:the\s+)?(.+?)\s+(?:window|app|application)$"
)
_MONITOR_SPEC_ALIASES = {
    "primary": "primary",
    "main": "primary",
    "next": "next",
    "other": "next",
    "another": "next",
    "previous": "previous",
    "prev": "previous",
    "last": "previous",
    "left": "left",
    "right": "right",
}
_MONITOR_SPEC_NUMBERS = {
    "first": "1",
    "1st": "1",
    "second": "2",
    "2nd": "2",
    "third": "3",
    "3rd": "3",
    "fourth": "4",
    "4th": "4",
    "fifth": "5",
    "5th": "5",
    "sixth": "6",
    "6th": "6",
    "seventh": "7",
    "7th": "7",
    "eighth": "8",
    "8th": "8",
    "ninth": "9",
    "9th": "9",
    "tenth": "10",
    "10th": "10",
}
_GENERIC_WINDOW_TARGETS = frozenset(
    {"", "window", "app", "application", "active", "current", "this", "that", "it"}
)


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
    target_score: int | None = None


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


def _parse_monitor_spec(raw: str) -> str | None:
    s = " ".join(str(raw or "").lower().replace("-", " ").split())
    s = re.sub(r"^(?:the\s+|monitor\s+|screen\s+|display\s+)+", "", s).strip()
    s = re.sub(r"\s+(?:monitor|screen|display)$", "", s).strip()
    if s in _MONITOR_SPEC_ALIASES:
        return _MONITOR_SPEC_ALIASES[s]
    if s in _MONITOR_SPEC_NUMBERS:
        return _MONITOR_SPEC_NUMBERS[s]
    if re.fullmatch(r"\d{1,2}", s):
        n = int(s)
        return str(n) if 1 <= n <= 16 else None
    v = _word_number(s)
    if v is not None and 1 <= v <= 16:
        return str(v)
    return None


def _parse_system_command(spoken: str) -> ParsedLocal | None:
    def make(action: str, target: str = "") -> ParsedLocal:
        return ParsedLocal("system", raw=spoken, action=action, text=target)

    m = _SYS_VOLUME_RE.fullmatch(spoken)
    if m:
        direction = m.group(1) or m.group(3)
        amount = m.group(2) or m.group(4)
        if amount is not None:
            steps = int(amount)
            if not 1 <= steps <= 50:
                return None
            target = str(steps)
        else:
            target = ""
        return make("volume_up" if direction == "up" else "volume_down", target)
    m = _SYS_VOLUME_VERB_RE.fullmatch(spoken)
    if m:
        verb = m.group(1)
        amount = m.group(2)
        if amount is not None:
            steps = int(amount)
            if not 1 <= steps <= 50:
                return None
            target = str(steps)
        else:
            target = ""
        action = "volume_up" if verb in ("increase", "raise", "boost") else "volume_down"
        return make(action, target)
    if _SYS_MUTE_RE.fullmatch(spoken):
        return make("mute")
    if _SYS_LOCK_RE.fullmatch(spoken):
        return make("lock")
    if _SYS_BATTERY_RE.fullmatch(spoken):
        return make("battery")
    m = _SYS_SWITCH_RE.fullmatch(spoken)
    if m:
        direction = (m.group(1) or m.group(2) or "").strip()
        return make("switch_window", "previous" if direction in ("previous", "prev") else "next")
    m = _SYS_MOVE_TO_MONITOR_RE.fullmatch(spoken)
    if m:
        spec = _parse_monitor_spec(m.group("before") or m.group("after") or "")
        return make("move_to_monitor", spec) if spec else None
    m = _SYS_MOVE_WINDOW_RE.fullmatch(spoken)
    if m:
        return make("move_window", m.group(1))
    m = _SYS_WINDOW_ACTION_RE.fullmatch(spoken)
    if m:
        return make(m.group(1))
    m = _SYS_WINDOW_NAMED_RE.fullmatch(spoken)
    if m:
        action = m.group(1)
        target = m.group(2).strip()
        if target.casefold() in _GENERIC_WINDOW_TARGETS:
            return make(action)
        if 0 < len(target) <= 120:
            return make(action, target)
    return None


def _parse_click_label(cleaned: str, spoken: str) -> ParsedLocal | None:
    m = _CLICK_LABEL_RE.match(cleaned)
    if not m:
        return None
    modifier = (m.group("modifier") or "").lower()
    action = {"": "click", "double": "double", "right": "right"}[modifier]
    label = re.sub(r"[.!?。！？]+$", "", m.group("label").strip()).strip()
    label = re.sub(r"[,]?\s+please$", "", label, flags=re.I).strip()
    label = re.sub(r"[.!?。！？]+$", "", label).strip()
    if re.match(r"^(?:in|inside|within)\s+", label, re.I):
        label = re.sub(r"^(?:in|inside|within)\s+", "", label, flags=re.I).strip()
    if label.lower().startswith("the "):
        label = label[4:].strip()
    if not label or len(label) > 80:
        return None
    low = label.casefold()
    if low in _CLICK_LABEL_STOPWORDS:
        return None
    # Pointer/coordinate expressions are never label clicks.
    if re.match(r"^(?:at\s+|in\s+)?(?:[-+]?\d+\s*,\s*[-+]?\d+|[-+]?\d+\s+[-+]?\d+)(?:\s|$)", low):
        return None
    if re.match(r"^(?:at\s+)?(?:coordinates?|coords?|x\s*,?\s*y|position|point)\b", low):
        return None
    if re.match(r"^at\s+", low):
        return None
    if re.fullmatch(r"\d+", low):
        return None
    if re.match(r"^(?:number|no\.?|#)\s*\d+\b", low):
        return None
    core = re.sub(
        r"\s+(?:button|tab|link|icon|checkbox|check\s*box|menu|item|field|option|radio|box)$",
        "",
        low,
    ).strip()
    if not core:
        return None
    if re.fullmatch(r"\d+", core) or re.match(r"^\d+(?:st|nd|rd|th)\b", core):
        return None
    if core in _ORDINAL_SELECTION or parse_selection(core) is not None:
        return None
    # Compound requests stay with the planner.
    if re.search(r"[,;:!?]", core) or re.search(r"\b(?:and|then)\b", core):
        return None
    if not re.search(r"[a-z0-9]", core):
        return None
    return ParsedLocal("clicklabel", raw=spoken, action=action, text=label)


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




# ------------------------------------------------------------------ web game commands
_RU_NUM_ONES = {
    "ноль": 0, "один": 1, "одна": 1, "два": 2, "две": 2, "три": 3,
    "четыре": 4, "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9,
}
_RU_NUM_TEENS = {
    "десять": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13,
    "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16,
    "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
}
_RU_NUM_TENS = {
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
    "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
}
_RU_NUM_HUNDREDS = {
    "сто": 100, "двести": 200, "триста": 300, "четыреста": 400,
    "пятьсот": 500, "шестьсот": 600, "семьсот": 700, "восемьсот": 800,
    "девятьсот": 900,
}


def _ru_word_number(text: str) -> int | None:
    words = [w for w in re.split(r"[\s-]+", text.strip().lower()) if w]
    if not words or len(words) > 4:
        return None
    total = 0
    for w in words:
        if w in _RU_NUM_ONES:
            total += _RU_NUM_ONES[w]
        elif w in _RU_NUM_TEENS:
            total += _RU_NUM_TEENS[w]
        elif w in _RU_NUM_TENS:
            total += _RU_NUM_TENS[w]
        elif w in _RU_NUM_HUNDREDS:
            total += _RU_NUM_HUNDREDS[w]
        else:
            return None
    return total


def _parse_game_number(raw: str) -> int | None:
    s = str(raw or "").strip().lower().replace("ё", "е")
    if not s:
        return None
    if re.fullmatch(r"\d{1,4}", s):
        return int(s)
    v = _word_number(s)
    if v is None:
        v = _ru_word_number(s)
    return v


_GAME_POLITE_RE = re.compile(
    r"^(?:(?:эй|окей|ок|аирдрайв|airdrive|пожалуйста|давай|можешь|можно|"
    r"please|hey|ok|okay|can\s+you|could\s+you|would\s+you)[\s,]+)+",
    re.I,
)
_GAME_PLAY_EN_RE = re.compile(
    r"^(?:let'?s\s+|lets\s+)?(?:play|start\s+playing|i\s+want\s+to\s+play|i\s+wanna\s+play|"
    r"clear|win|beat|finish|complete)\b\s*(.*)$",
    re.I,
)
_GAME_PLAY_INTENT_RE = re.compile(
    r"\b(?:clear|win|beat|finish|complete|play|level\s*clear)\b|"
    r"(?:пройди|пройти|победи|выиграй|выиграть|до\s+конца|сыграй|поиграй|играй)",
    re.I,
)
_GAME_PLAY_RU_RE = re.compile(
    r"^(?:давай\s+)?(?:поиграй|играй|сыграй|играть|поиграем|сыграем|"
    r"победи|пройди|выиграй|очисти)\b\s*(.*)$",
    re.I,
)
_GAME_OPEN_EN_RE = re.compile(
    r"^(?:open|launch|start|load|bring\s+up|go\s+to)\s+(.+)$",
    re.I,
)
_GAME_OPEN_RU_RE = re.compile(
    r"^(?:открой|открыть|открывай|запусти|запустить|запускай|включи|включай|давай\s+откроем)\b\s*(.+)$",
    re.I,
)
_GAME_SCORE_EN_RE = re.compile(
    r"(?:\s|^)(?:until|till|up\s+to|to|reach(?:ing)?|get\s+to|get|for|scoring?)\s+"
    r"(?:(?:a|the)\s+)?(?:(?:score|points?|pts?)\s+)?"
    r"(?:(?:of|is|to|reaches?|reach|will\s+be|at)\s+)?"
    r"(?P<num>\d{1,4}|[a-z]+(?:[\s-][a-z]+){0,2}?)"
    r"(?:\s+(?:points?|pts?))?"
    r"\s*$",
    re.I,
)
_GAME_SCORE_RU_RE = re.compile(
    r"(?:\s|^)(?:пока|до|наберешь|набери|набрать|достигни|достичь|играй\s+до|пока\s+не)\s+"
    r"(?:(?:счет|счета|счету|очки|очков|очка|очко)\s+)?"
    r"(?:(?:не\s+)?(?:будет|станет|достигнет|наберет|наберешь|наберу|наберем|"
    r"набери|набрать|набрал|равен|равно|составит)\s+)?(?:не\s+)?"
    r"(?P<num>\d{1,4}|[а-я]+(?:[\s-][а-я]+){0,2}?)"
    r"(?:\s+(?:очки|очков|очка|очко|счет))?"
    r"\s*$",
    re.I,
)
_GAME_IT_RE = re.compile(
    r"^(?:it|this|that|the\s+game|this\s+game|that\s+game|game|"
    r"it\s+again|again|once\s+more|"
    r"(?:в\s+)?(?:нее|ее|это|эту)(?:\s+игру)?|игру|"
    r"снова|еще\s+раз|еще|заново|давай\s+еще)(?:\s+(?:again|now|снова|еще\s+раз))?$",
    re.I,
)
_GAME_IT_PREFIX_RE = re.compile(
    r"^(?:it|this|that|the\s+game|this\s+game|that\s+game|game|"
    r"(?:в\s+)?(?:нее|ее|это|эту)(?:\s+игру)?|игру)(?:\b.*)?$",
    re.I,
)
_GAME_MARKER_RE = re.compile(
    r"\b(?:game|games|browser|web|online)\b|\b(?:игр[а-я]*|браузер[а-я]*|онлайн)\b",
    re.I,
)
_GAME_MEDIA_WORDS = frozenset(
    {
        "music", "song", "songs", "video", "videos", "movie", "movies",
        "film", "films", "playlist", "album", "spotify", "youtube",
        "netflix", "radio", "podcast", "audio", "sound", "pause",
        "resume", "next", "previous", "track", "media",
        "музыку", "музыка", "песню", "песня", "видео", "фильм", "фильмы",
        "плейлист", "радио", "подкаст", "трек", "альбом", "пауза",
    }
)


def _game_norm(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or "")).lower().replace("ё", "е")
    s = s.replace("\u2019", "'")
    s = re.sub(r"[^0-9a-zа-я'+\s]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    for _ in range(3):
        new = _GAME_POLITE_RE.sub("", s, count=1).strip()
        if new == s:
            break
        s = new
    s = re.sub(r"\s+(?:пожалуйста|please)$", "", s).strip()
    return s


def _strip_game_score(text: str) -> tuple[str, int | None]:
    for rx in (_GAME_SCORE_EN_RE, _GAME_SCORE_RU_RE):
        m = rx.search(text)
        if m is None:
            continue
        value = _parse_game_number(m.group("num"))
        if value is None or not 0 <= value <= 100000:
            continue
        return text[: m.start()].strip(), value
    return text, None


def _known_game_in_text(text: str) -> str:
    """Find a catalog/alias game name inside a longer phrase.

    Handles natural compound requests such as "play pacman and clear the
    level", "clear pacman level" or "open doom e1m1" without forcing the
    whole phrase to equal an alias. Prefers the earliest, then longest,
    known phrase; returns "" when nothing matches.
    """
    toks = str(text or "").split()
    best: tuple[int, int, str] | None = None
    for n in (4, 3, 2, 1):
        for i in range(0, max(0, len(toks) - n + 1)):
            phrase = " ".join(toks[i : i + n])
            key = game_launcher.GAME_ALIASES.get(phrase)
            if not key:
                canon = game_launcher.canonical_game(phrase)
                if canon and game_launcher.is_known_game(canon):
                    key = canon
            if not key:
                continue
            cand = (i, -n, key)
            if best is None or cand < best:
                best = cand
    return best[2] if best is not None else ""


def _parse_game_command(cleaned: str, *, last_game: str | None = None) -> ParsedLocal | None:
    """Parse a web-game open/play request (English or Russian)."""
    s = _game_norm(cleaned)
    if not s:
        return None
    action = ""
    rest = ""
    m = _GAME_PLAY_EN_RE.match(s) or _GAME_PLAY_RU_RE.match(s)
    if m is not None:
        action = "play"
        rest = m.group(1).strip()
    else:
        m = _GAME_OPEN_EN_RE.match(s) or _GAME_OPEN_RU_RE.match(s)
        if m is not None:
            action = "open"
            rest = m.group(1).strip()
            # "open doom and clear level 1" is a play request, not just a
            # page open: hand it to the gameplay agent.
            if _GAME_PLAY_INTENT_RE.search(rest):
                action = "play"
    if not action:
        rest = s
        # Bare known catalog game names ("pong", "2048", "змейка") are
        # unambiguous play requests: open the page and play it. Unknown bare
        # words still fall through to the regular parser/planner.
        bare_name = game_launcher.canonical_game(rest)
        if bare_name and game_launcher.is_known_game(bare_name):
            return ParsedLocal(
                "game", raw=cleaned, action="play", text=bare_name, target_score=None
            )
        return None

    rest, target_score = _strip_game_score(rest)

    remembered = game_launcher.canonical_game(last_game) if last_game else ""

    if action == "play":
        if not rest:
            if target_score is not None or last_game:
                return ParsedLocal(
                    "game", raw=cleaned, action="play", text=remembered,
                    target_score=target_score,
                )
            return None
        if _GAME_IT_RE.fullmatch(rest) or (
            remembered and _GAME_IT_PREFIX_RE.fullmatch(rest)
        ):
            return ParsedLocal(
                "game", raw=cleaned, action="play", text=remembered,
                target_score=target_score,
            )

    name = game_launcher.canonical_game(rest)
    if not name:
        return None
    known = game_launcher.is_known_game(name)
    if not known:
        # Compound commands: "play pacman and clear the level", "clear pacman
        # level", "open doom e1m1". Match a known catalog alias anywhere in
        # the phrase instead of requiring the whole phrase to be the name.
        embedded = _known_game_in_text(rest)
        if embedded:
            name = embedded
            known = True
    marked = bool(_GAME_MARKER_RE.search(rest))
    if not (known or marked):
        return None
    if not known and set(name.split()) & _GAME_MEDIA_WORDS:
        return None
    return ParsedLocal(
        "game", raw=cleaned, action=action, text=name, target_score=target_score
    )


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
    last_game: str | None = None,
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

    # 1b. Local web-game commands ("play snake", "открой игру змейку в браузере",
    # "play it until score 20") run before the generic open/instant parser so
    # "open browser snake game" is never mistaken for an app named "browser
    # snake game".
    game = _parse_game_command(cleaned, last_game=last_game)
    if game is not None:
        return game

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

    # 9. Local system commands (volume/mute/lock/battery/window management).
    system = _parse_system_command(spoken)
    if system is not None:
        return system

    # 10. Natural label clicks handled by the engine on a fresh frame.
    click_label = _parse_click_label(cleaned, spoken)
    if click_label is not None:
        return click_label
    return None
