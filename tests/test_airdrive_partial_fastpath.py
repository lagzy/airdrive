"""Tier-0 partial fast path: strict local commands act before the decider/final."""
from __future__ import annotations

import asyncio
import math
import struct
import time
from types import SimpleNamespace

import pytest

import airdrive.engine as engine_mod
from airdrive import fastpath
from airdrive.core.audio.voice import VoicePipeline
from airdrive.core.decide import base as dq
from airdrive.core.instant import Intent
from airdrive.core.platforms import local_platform
from airdrive.engine import AirDriveEngine
from airdrive.voice import VoiceController

RATE = 16000


def _chunk(seconds: float, *, amp: int = 8000, freq: float = 220.0) -> bytes:
    n = max(1, int(RATE * seconds))
    out = bytearray()
    for i in range(n):
        value = int(amp * math.sin(2.0 * math.pi * freq * i / RATE))
        out.extend(struct.pack("<h", value))
    return bytes(out)


class FakeSTT:
    name = "fake:fastpath"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[str] = []

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        self.calls.append(self.reply)
        return self.reply


class RaisingDecider:
    name = "fake:raising-decider"

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def decide(self, questions, *, text: str = "", images=(), state=None):
        self.calls.append(text)
        raise AssertionError("fast path must not call the decider")


class RecordingDecider:
    name = "fake:recording-decider"

    def __init__(self, *, addressed: float = 0.9, complete: float = 0.9) -> None:
        self.addressed = addressed
        self.complete = complete
        self.calls: list[str] = []

    async def decide(self, questions, *, text: str = "", images=(), state=None):
        from airdrive.core.decide.base import Answer

        self.calls.append(text)
        out = []
        for q in questions:
            p = self.addressed if q.name == dq.addressed_to_agent().name else self.complete
            out.append(Answer(name=q.name, kind=q.kind, probability=p))
        return out


def _manual_source():
    async def source():
        yield _chunk(0.15), RATE
        await asyncio.sleep(0.01)
        yield _chunk(0.15), RATE
        await asyncio.sleep(0.05)
        yield _chunk(0.15), RATE
        await asyncio.sleep(0.01)
        yield b"", RATE

    return source()


def _run_pipeline(pipe: VoicePipeline) -> list:
    return asyncio.run(pipe.run(_manual_source()))


@pytest.mark.parametrize("reply", ["open chrome", "scroll down"])
def test_first_partial_fast_intent_fires_without_decider(reply):
    stt = FakeSTT(reply)
    decider = RaisingDecider()
    intents: list[str] = []
    finals: list[str] = []
    fast_seen: list[str] = []

    def fast_intent(text: str) -> bool:
        fast_seen.append(text)
        return text == reply

    pipe = VoicePipeline(
        stt,
        decider,
        partial_every_s=0.0001,
        early=False,
        manual=lambda: True,
        min_words_for_intent=4,
        fast_intent=fast_intent,
        on_intent=lambda text: intents.append(text),
        on_final=lambda text: finals.append(text),
    )
    events = _run_pipeline(pipe)
    assert intents == [reply]
    assert finals == [reply]
    assert fast_seen == [reply], "fast callback must run once per utterance"
    assert decider.calls == [], "decider must not be called after fast fire"
    kinds = [e.kind for e in events if e.kind in {"partial", "intent", "final"}]
    assert kinds[:2] == ["partial", "intent"]
    assert kinds[-1] == "final"
    assert kinds.count("intent") == 1
    intent_ev = next(e for e in events if e.kind == "intent")
    assert intent_ev.text == reply and intent_ev.probability in (None, 1.0)


def test_very_short_or_empty_partial_never_calls_fast_intent():
    for reply in ("", "x"):
        seen: list[str] = []
        intents: list[str] = []
        decider = RaisingDecider()
        pipe = VoicePipeline(
            FakeSTT(reply),
            decider,
            partial_every_s=0.0001,
            early=False,
            manual=lambda: True,
            min_words_for_intent=1,
            fast_intent=lambda text: seen.append(text) or True,
            on_intent=lambda text: intents.append(text),
        )
        events = _run_pipeline(pipe)
        assert seen == []
        assert intents == []
        assert not any(e.kind == "intent" for e in events)
        if reply == "":
            assert events and all(e.kind == "partial" for e in events)
            assert decider.calls == []
        else:
            # The normal decider path saw it; the fast path did not.
            assert decider.calls and all(c == "x" for c in decider.calls)


def test_callback_false_or_raising_falls_back_to_normal_decider():
    def returns_false(text: str) -> bool:
        return False

    def raises(text: str) -> bool:
        raise RuntimeError("parser down")

    for fast_intent in (returns_false, raises):
        decider = RecordingDecider()
        intents: list[str] = []
        finals: list[str] = []
        seen: list[str] = []

        def callback(text: str) -> bool:
            seen.append(text)
            return fast_intent(text)

        pipe = VoicePipeline(
            FakeSTT("open chrome"),
            decider,
            partial_every_s=0.0001,
            early=False,
            manual=lambda: True,
            min_words_for_intent=1,
            fast_intent=callback,
            on_intent=lambda text: intents.append(text),
            on_final=lambda text: finals.append(text),
        )
        _run_pipeline(pipe)
        assert seen and seen[0] == "open chrome"
        assert decider.calls and decider.calls[0] == "open chrome"
        assert intents == ["open chrome"]
        assert finals == ["open chrome"]


@pytest.mark.parametrize("reply", ["click 2", "open chrome and search weather"])
def test_non_whitelisted_local_commands_use_normal_decider_path(reply):
    engine = _engine()
    engine._shutdown_requested = False
    decider = RecordingDecider()
    intents: list[str] = []
    seen: list[str] = []
    real_fast = engine._voice_fast_intent

    def spy(text: str) -> bool:
        seen.append(text)
        return real_fast(text)

    engine._voice_fast_intent = spy
    pipe = VoicePipeline(
        FakeSTT(reply),
        decider,
        partial_every_s=0.0001,
        early=False,
        manual=lambda: True,
        min_words_for_intent=1,
        fast_intent=engine._voice_fast_intent,
        on_intent=lambda text: intents.append(text),
    )
    _run_pipeline(pipe)
    assert seen == [reply], "pipeline must consult the engine whitelist callback"
    assert decider.calls == [reply], "non-whitelisted commands keep the decider path"
    assert intents == [reply]


def test_voice_controller_forwards_fast_intent():
    called = lambda text: True  # noqa: E731
    cfg = SimpleNamespace(stt="fake:test", stt_early="off", partial_every_s=1.0)
    ctl = VoiceController(
        cfg,
        None,
        on_intent=lambda text: None,
        on_final=lambda text: None,
        fast_intent=called,
    )
    pipe = ctl._make_pipeline(FakeSTT("open chrome"))
    assert pipe.fast_intent is called


# ------------------------------------------------------------------ engine
class _Signal:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def emit(self, *args) -> None:
        self.calls.append(args)


class _FakeBridge:
    def __init__(self) -> None:
        for name in (
            "transcript",
            "log",
            "level",
            "task_changed",
            "state_changed",
            "steps_changed",
            "elapsed",
            "error",
            "say_text",
            "numbers",
            "pointer",
            "draw_cmd",
            "agent_action",
        ):
            setattr(self, name, _Signal())


def _engine() -> AirDriveEngine:
    return AirDriveEngine(_FakeBridge())


def test_engine_voice_fast_intent_whitelist(monkeypatch):
    engine = _engine()
    engine._shutdown_requested = False
    engine.mode = "drive"
    result = {"parsed": None}

    def fake_parse(text, **kwargs):
        if text == "boom":
            raise RuntimeError("parser exception")
        return result["parsed"]

    monkeypatch.setattr(engine_mod.fastpath, "parse_local", fake_parse)

    # Reversible scroll fires on the first partial.
    result["parsed"] = fastpath.ParsedLocal("instant", intent=Intent("scroll", dy=600))
    assert engine._voice_fast_intent("whatever") is True
    # Consequential point/open require two consecutive identical partials.
    for parsed in (
        fastpath.ParsedLocal("point", raw="point to Save", action="point", text="Save"),
        fastpath.ParsedLocal("instant", intent=Intent("open", text="chrome")),
    ):
        result["parsed"] = parsed
        assert engine._voice_fast_intent("whatever") is False, parsed
        assert engine._voice_fast_intent("whatever") is True, parsed

    rejected = [
        None,
        fastpath.ParsedLocal("instant", intent=Intent("click")),
        fastpath.ParsedLocal("instant", intent=Intent("type", text="hello")),
        fastpath.ParsedLocal("instant", intent=Intent("repeat", dx=0, dy=600)),
        fastpath.ParsedLocal("instant", intent=Intent("press", keys=("control", "l"))),
        fastpath.ParsedLocal("instant", intent=None),
        fastpath.ParsedLocal("numbers", action="show"),
        fastpath.ParsedLocal("label", text="Hi"),
        fastpath.ParsedLocal("screenshot"),
        fastpath.ParsedLocal("workflow"),
    ]
    for parsed in rejected:
        result["parsed"] = parsed
        assert engine._voice_fast_intent("whatever") is False, parsed

    result["parsed"] = None
    assert engine._voice_fast_intent("boom") is False

    # Guide mode never fast-fires instant commands (planner teaches instead),
    # while pointing stays local.
    engine.mode = "guide"
    result["parsed"] = fastpath.ParsedLocal("instant", intent=Intent("open", text="chrome"))
    assert engine._voice_fast_intent("open chrome") is False
    assert engine._voice_fast_intent("open chrome") is False
    result["parsed"] = fastpath.ParsedLocal("point", raw="point at Save", text="Save")
    assert engine._voice_fast_intent("point at Save") is False
    assert engine._voice_fast_intent("point at Save") is True

    engine.mode = "drive"
    engine._shutdown_requested = True
    result["parsed"] = fastpath.ParsedLocal("instant", intent=Intent("scroll", dy=600))
    assert engine._voice_fast_intent("scroll down") is False


def test_engine_voice_fast_intent_passes_round_local_parser_args(monkeypatch):
    engine = _engine()
    engine._shutdown_requested = False
    engine.mode = "dry-run"
    engine._last_scroll = (123.0, 4, -600)
    engine._numbers_targets = [object()]
    engine._numbers_expires = time.monotonic() + 60.0
    captured: list[tuple] = []

    def fake_parse(text, **kwargs):
        captured.append((text, kwargs))
        return fastpath.ParsedLocal("instant", raw=text, intent=Intent("scroll", dy=600))

    monkeypatch.setattr(engine_mod.fastpath, "parse_local", fake_parse)
    t0 = time.monotonic()
    assert engine._voice_fast_intent("scroll down") is True
    t1 = time.monotonic()
    assert len(captured) == 1
    text, kwargs = captured[0]
    assert text == "scroll down"
    assert kwargs["mode"] == "dry-run"
    assert kwargs["voice"] is True
    assert kwargs["platform"] == local_platform()
    assert kwargs["last_scroll"] == (123.0, 4, -600)
    assert t0 <= kwargs["now"] <= t1
    assert kwargs["numbers_active"] is True


def test_engine_voice_fast_intent_real_parser_whitelist():
    engine = _engine()
    engine._shutdown_requested = False
    engine.mode = "drive"
    engine._numbers_targets = []
    engine._numbers_expires = 0.0
    engine._last_scroll = None
    assert engine._voice_fast_intent("scroll down") is True
    for text in ("open chrome", "point at Save"):
        assert engine._voice_fast_intent(text) is False, text
        assert engine._voice_fast_intent(text) is True, text
    for text in (
        "click 2",
        "click",
        "press ctrl+l",
        "show numbers",
        "label hello",
        "take a screenshot",
        "type hello",
        "open chrome and search weather",
        "click the Save button",
        "double-click the Save button",
        "right-click the Save button",
    ):
        assert engine._voice_fast_intent(text) is False, text


def test_fast_partial_and_matching_final_start_local_task_once():
    engine = _engine()
    engine._shutdown_requested = False
    engine._task_active = False
    engine._partial_started = None
    engine._pending_inputs = []
    calls: list[tuple[str, bool]] = []

    async def go():
        async def try_local(text, *, from_voice):
            calls.append((text, from_voice))
            return True

        engine._try_local_task = try_local

        # Final arrives after the fast local task already finished.
        await engine._voice_intent("open chrome")
        assert engine._task_active is True
        await engine._task_handle
        assert engine._task_active is False
        await engine._voice_final("Open Chrome.")
        assert calls == [("open chrome", True)]
        assert engine._task_active is False

    asyncio.run(go())


def test_fast_partial_final_while_local_task_active_does_not_double_run():
    engine = _engine()
    engine._shutdown_requested = False
    engine._task_active = False
    engine._partial_started = None
    engine._pending_inputs = []
    calls: list[tuple[str, bool]] = []
    started = asyncio.Event()
    release = asyncio.Event()

    async def go():
        async def try_local(text, *, from_voice):
            calls.append((text, from_voice))
            started.set()
            await release.wait()
            return True

        engine._try_local_task = try_local

        await engine._voice_intent("scroll down")
        await started.wait()
        await engine._voice_final("scroll down")
        assert engine._pending_input_texts() == ["scroll down"]
        release.set()
        await engine._task_handle
        assert calls == [("scroll down", True)]
        assert engine._pending_inputs == []
        assert engine._task_active is False

        # A later final for the same utterance is still deduped, but the
        # engine is not wedged: a new command can start.
        await engine._voice_final("scroll down please")
        assert calls == [("scroll down", True)]
        assert engine._task_active is False
        engine._partial_started = None
        await engine._voice_intent("open chrome")
        assert engine._task_active is True
        await engine._task_handle
        assert calls == [("scroll down", True), ("open chrome", True)]
        assert engine._task_active is False

    asyncio.run(go())


def test_fast_partial_final_before_task_body_merges_once():
    engine = _engine()
    engine._shutdown_requested = False
    engine._task_active = False
    engine._partial_started = None
    engine._pending_inputs = []
    calls: list[tuple[str, bool]] = []

    async def go():
        async def try_local(text, *, from_voice):
            calls.append((text, from_voice))
            return True

        engine._try_local_task = try_local
        await engine._voice_intent("open chrome")
        await engine._voice_final("open chrome")
        await engine._task_handle
        assert calls == [("open chrome", True)]
        assert engine._pending_inputs == []
        assert engine._task_active is False

    asyncio.run(go())
