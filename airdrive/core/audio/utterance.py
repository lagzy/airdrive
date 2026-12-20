"""What a push-to-talk recording asks for, before anything is planned.

  heard_speech(pcm, rate)   False for silence: nothing is transcribed (or sent
                            to a cloud speech service) for a recording without
                            a single loud enough moment
  clean_transcript(text)    drops the non-speech tags speech-to-text writes for
                            noise ("[BLANK_AUDIO]", "(coughing)", "[gunshot]", "♪")
  is_stop(text)             True when the whole utterance is a stop word
                            ("stop", "arrête", "توقف" ...): the session stops
                            the running task instead of starting a new one
  ends_with_repair_cue(text)
                            True when a transcript trails off on a correction
                            cue ("actually", "wait", "I mean", ...)
  dangling_tail(text)       non-empty when a transcript ends on an open word,
                            phrase or transitive verb ("open the", "open")
  transcript_looks_incomplete(text)
                            ends_with_repair_cue or dangling_tail: auto-talk
                            should keep listening instead of dispatching it

Stop words are whole utterances only, so "stop the timer" stays a task.
"""

from __future__ import annotations

import re
import unicodedata

from .vad import rms_dbfs

# Quieter than this in every 30 ms window: digital or near silence. Far below
# speech from any microphone (about -40 to -15 dBFS), so a quiet speaker
# still gets through; a noisy room does too and is left to the transcript check.
SILENCE_DBFS = -55.0
_WINDOW_S = 0.03


def heard_speech(pcm: bytes, rate: int) -> bool:
    step = max(2, int(rate * _WINDOW_S) * 2)
    return any(rms_dbfs(pcm[i : i + step]) > SILENCE_DBFS for i in range(0, len(pcm), step))


# [BLANK_AUDIO], [ Silence ], (coughs), (music), *laughs*, ♪ ... ♪
_TAGS = re.compile(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*|[♪♫]+")


def clean_transcript(text: str) -> str:
    """The spoken words only; "" when the transcript holds nothing but noise tags."""
    words = _TAGS.sub(" ", text or "")
    if not any(unicodedata.category(ch)[0] in "LN" for ch in words):
        return ""
    return " ".join(words.split())


def _norm(text: str) -> str:
    """Lower case, no punctuation except ' and -, no combining marks (Arabic
    short vowels, decomposed accents), single spaces."""
    s = unicodedata.normalize("NFD", text.replace("’", "'").lower())
    s = "".join(
        " " if unicodedata.category(ch)[0] == "P" and ch not in "'-" else ch
        for ch in s
        if unicodedata.category(ch) != "Mn"
    )
    return " ".join(s.split()).strip(" '-")


# ---- dangling / repair tails (auto-talk endpointing) -----------------------
# Deliberately conservative: only a *tail* matters, never a word in the middle
# ("actually open chrome" and "open the door" are complete commands). Words
# that are commonly complete commands on their own ("stop", "undo", "pause",
# "copy", ...) are intentionally absent from the transitive-verb set.
_DANGLING_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "so", "then", "to", "of", "for",
    "with", "from", "about", "into", "onto", "on", "in", "at", "by", "as",
    "like", "than", "my", "your", "our", "their", "his", "her", "its",
    "this", "that", "these", "those", "some", "any", "um", "uh", "uhh",
    "hmm", "er", "erm", "maybe",
})
_DANGLING_PHRASES = (
    "to the", "in the", "on the", "of the", "for the", "with the", "from the",
    "at the", "into the", "onto the", "about the", "as the", "and the",
    "or the", "but the", "go to", "want to", "need to", "have to", "going to",
    "trying to", "like to", "i want to", "i need to", "i'd like to",
    "would like to", "can you", "could you", "would you", "will you",
    "let me", "show me", "tell me about", "help me with", "search for",
    "look for", "click on", "tap on", "type in", "fill in", "write in",
    "switch to", "move to", "take me to", "log in to",
)
# Transitive verbs/verbs that need an object when they are the whole command
# (after optional preambles): "open", "please open", "can you draw".
_DANGLING_VERBS = frozenset({
    "open", "close", "click", "type", "write", "draw", "paint", "make",
    "create", "add", "remove", "delete", "search", "find", "show", "set",
    "turn", "go", "navigate", "switch", "launch", "run", "press", "select",
    "zoom", "scroll", "save", "download", "upload", "install", "refresh",
    "reload", "move", "drag", "drop", "take", "focus", "maximize", "minimize",
    "resize", "send", "call", "text", "email", "schedule", "remind", "record",
    "read", "translate", "explain", "tell", "ask", "fix", "change", "check",
    "put", "place", "bring", "get", "use", "say", "speak", "print", "scan",
    "format", "rename", "replace", "append", "insert", "edit", "update",
    "configure", "enable", "disable", "toggle", "lock", "unlock", "mute",
    "unmute", "increase", "decrease", "raise", "lower", "adjust", "rotate",
    "flip", "crop",
})
_PREAMBLES = frozenset({
    "hey", "hi", "ok", "okay", "now", "just", "please", "airdrive", "can",
    "could", "would", "will", "you", "i", "want", "need", "to", "like", "let",
    "let's", "lets", "me", "go", "ahead", "and", "then", "um", "uh", "uhh",
    "hmm", "maybe", "sorry",
})
# A transcript that ends on one of these is a correction/continuation cue.
_REPAIR_CUES = (
    "actually", "wait", "hold on", "hold up", "i mean", "i meant", "sorry",
    "make that", "scratch that", "rather", "i'd rather", "wait a second",
    "wait a minute", "one second", "one sec", "you know", "kind of",
    "sort of", "let me think", "let me see", "no wait", "wait no",
    "actually wait", "wait actually",
)
_REPAIR_CUE_WORDS = tuple(tuple(_norm(c).split()) for c in _REPAIR_CUES)
_DANGLING_PHRASE_WORDS = tuple(tuple(_norm(p).split()) for p in _DANGLING_PHRASES)
_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)


def _words(text: str) -> list[str]:
    s = _norm(clean_transcript(text))
    return _WORD_RE.findall(s)


def _suffix_matches(words: list[str], phrases: tuple[tuple[str, ...], ...]) -> str:
    joined = words
    best = ""
    for phrase in phrases:
        n = len(phrase)
        if n and len(joined) >= n and tuple(joined[-n:]) == phrase:
            if n > len(best.split()):
                best = " ".join(phrase)
    return best


def ends_with_repair_cue(text: str) -> bool:
    """True when the transcript stops on a correction cue ("actually", "wait",
    "I mean", "sorry", ...), not merely contains one mid-sentence."""
    words = _words(text)
    return bool(words) and bool(_suffix_matches(words, _REPAIR_CUE_WORDS))


def dangling_tail(text: str) -> str:
    """The open word, phrase or transitive verb a transcript ends on, or "".

    "open the" -> "to the" is matched as "the"; "open the door" -> "";
    "open" / "please open" -> "open"; "the door is open" -> "" (not a request
    fragment); "Now draw" -> "draw"; "wait 5 seconds" -> "".
    """
    words = _words(text)
    if not words:
        return ""
    phrase = _suffix_matches(words, _DANGLING_PHRASE_WORDS)
    if phrase:
        return phrase
    last = words[-1]
    if last in _DANGLING_WORDS:
        return last
    if last in _DANGLING_VERBS and all(w in _PREAMBLES for w in words[:-1]):
        return last
    return ""


def transcript_looks_incomplete(text: str) -> bool:
    """True when a transcript ends on a repair cue or a dangling open tail."""
    return ends_with_repair_cue(text) or bool(dangling_tail(text))


def repair_cue_only(text: str) -> bool:
    """True when the whole transcript is just repair cue(s), e.g. "wait"."""
    words = _words(text)
    if not words:
        return False
    # Peel one repair cue from the end repeatedly; true only if nothing else
    # remains ("wait", "actually wait", "I mean").
    remaining = list(words)
    while remaining:
        matched = None
        for cue in _REPAIR_CUE_WORDS:
            n = len(cue)
            if n and len(remaining) >= n and tuple(remaining[-n:]) == cue:
                matched = n
                break
        if not matched:
            return False
        del remaining[-matched:]
    return True


_STOP_WORDS = {
    # English
    "stop",
    "stop it",
    "stop now",
    "stop that",
    "stop stop",
    "cancel",
    "cancel that",
    "cancel it",
    "abort",
    "halt",
    "never mind",
    "nevermind",
    "freeze",
    # French
    "arrête",
    "arrete",
    "arrêtez",
    "arretez",
    "arrête-toi",
    "arrête toi",
    "arrête ça",
    "stoppe",
    "annule",
    "annuler",
    # Spanish, Portuguese
    "para",
    "pare",
    "detente",
    "alto",
    "cancela",
    "basta",
    "parar",
    # German
    "stopp",
    "abbrechen",
    "aufhören",
    "hör auf",
    # Arabic (with and without the article and hamza forms)
    "توقف",
    "وقف",
    "قف",
    "أوقف",
    "اوقف",
    "كفى",
    "إلغاء",
    "الغاء",
    "ألغ",
    "الغ",
    # Hindi, Chinese, Japanese, Korean, Russian
    "रुको",
    "बंद करो",
    "रुक जाओ",
    "停",
    "停止",
    "停下",
    "别动",
    "取消",
    "止めて",
    "やめて",
    "ストップ",
    "止まれ",
    "멈춰",
    "그만",
    "정지",
    "стоп",
    "остановись",
    "хватит",
    "отмена",
}
_STOP_WORDS = {_norm(w) for w in _STOP_WORDS}
_POLITE = r"hey|ok|okay|please|airdrive|s'il te plait|por favor|bitte|من فضلك"
_LEAD = re.compile(rf"^(?:(?:{_POLITE})\s+)+")
_TRAIL = re.compile(rf"(?:\s+(?:{_POLITE}))+$")


def is_stop(text: str) -> bool:
    s = _norm(clean_transcript(text))
    s = _TRAIL.sub("", _LEAD.sub("", s)).strip()
    if s in _STOP_WORDS:
        return True
    # "stop, stop" / "arrête arrête"
    parts = s.split()
    return len(parts) in (2, 3) and len(set(parts)) == 1 and parts[0] in _STOP_WORDS
