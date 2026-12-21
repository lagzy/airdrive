"""Jev spend guards: shared rate limit, result cache, image cap, safe fallbacks."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from airdrive.core.audio.voice import VoicePipeline
from airdrive.core.commands import parse_line
from airdrive.core.decide import base as dq
from airdrive.core.decide import jev
from airdrive.core.decide.jev import JevBudgetExceeded, JevDecider
from airdrive.core.safety.gate import SafetyGate
from airdrive.core.types import Frame


class _Reply:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class _FakeClient:
    calls: list[dict] = []
    delay: float = 0.0

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, json=None, headers=None):
        type(self).calls.append({"url": url, "json": json, "headers": headers})
        if type(self).delay:
            await asyncio.sleep(type(self).delay)
        answers = {}
        for name, item in (json or {}).get("questions", {}).items():
            if item.get("type") == "noul":
                answers[name] = {"type": "noul", "noul": 0.2}
            elif item.get("type") == "score":
                answers[name] = {"score": 0.0}
            else:
                answers[name] = {"probability": 0.2}
        return _Reply({"answers": answers})


@pytest.fixture(autouse=True)
def _budget_env(monkeypatch):
    jev.reset_budget_state()
    _FakeClient.calls = []
    _FakeClient.delay = 0.0
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.delenv("AIRDRIVE_JEV_MAX_FPS", raising=False)
    monkeypatch.delenv("AIRDRIVE_JEV_CACHE_TTL_S", raising=False)
    monkeypatch.delenv("AIRDRIVE_JEV_MAX_IMAGES", raising=False)
    monkeypatch.setattr(jev.httpx, "AsyncClient", _FakeClient)
    yield
    jev.reset_budget_state()


def _decider() -> JevDecider:
    return JevDecider("jev-test", api_key="test-key")


def test_default_budget_is_ten_calls_per_second(monkeypatch):
    assert jev.DEFAULT_MAX_FPS == 10
    assert jev.max_fps() == 10
    assert jev.DEFAULT_CACHE_TTL_S == 2.0
    assert jev.DEFAULT_MAX_IMAGES == 1


def test_concurrent_callers_never_exceed_rate_limit(monkeypatch):
    monkeypatch.setenv("AIRDRIVE_JEV_MAX_FPS", "10")
    monkeypatch.setenv("AIRDRIVE_JEV_CACHE_TTL_S", "0")
    now = [100.0]
    monkeypatch.setattr(jev, "monotonic", lambda: now[0])
    decider = _decider()

    async def run():
        tasks = [
            decider.decide([dq.addressed_to_agent()], text=f"unique {i}")
            for i in range(25)
        ]
        return await asyncio.gather(*tasks, return_exceptions=True)

    results = asyncio.run(run())
    ok = [r for r in results if isinstance(r, list)]
    failed = [r for r in results if isinstance(r, JevBudgetExceeded)]
    assert len(ok) == 10
    assert len(failed) == 15
    assert len(_FakeClient.calls) == 10
    assert jev.budget_stats()["api_calls"] == 10
    assert jev.budget_stats()["rate_limited"] == 15
    assert "max 10 calls/second" in str(failed[0])

    # Once the rolling second rolls over, calls are allowed again.
    now[0] += 1.0
    result = asyncio.run(decider.decide([dq.addressed_to_agent()], text="after window"))
    assert isinstance(result, list)
    assert len(_FakeClient.calls) == 11


def test_custom_fps_window_edge(monkeypatch):
    monkeypatch.setenv("AIRDRIVE_JEV_MAX_FPS", "3")
    monkeypatch.setenv("AIRDRIVE_JEV_CACHE_TTL_S", "0")
    now = [10.0]
    monkeypatch.setattr(jev, "monotonic", lambda: now[0])
    decider = _decider()
    for i in range(3):
        now[0] += 0.1
        asyncio.run(decider.decide([dq.addressed_to_agent()], text=f"u{i}"))
    with pytest.raises(JevBudgetExceeded):
        asyncio.run(decider.decide([dq.addressed_to_agent()], text="blocked"))
    assert len(_FakeClient.calls) == 3


def test_zero_fps_disables_rate_limit_and_zero_ttl_disables_cache(monkeypatch):
    monkeypatch.setenv("AIRDRIVE_JEV_MAX_FPS", "0")
    monkeypatch.setenv("AIRDRIVE_JEV_CACHE_TTL_S", "0")
    assert jev.max_fps() == 0
    assert jev.cache_ttl_s() == 0.0
    decider = _decider()

    async def run():
        tasks = [
            decider.decide([dq.addressed_to_agent()], text=f"u{i}")
            for i in range(15)
        ]
        return await asyncio.gather(*tasks)

    results = asyncio.run(run())
    assert len(results) == 15
    assert len(_FakeClient.calls) == 15
    # Cache disabled: identical requests bill again.
    asyncio.run(decider.decide([dq.addressed_to_agent()], text="same"))
    asyncio.run(decider.decide([dq.addressed_to_agent()], text="same"))
    assert len(_FakeClient.calls) == 17
    assert jev.budget_stats()["cache_hits"] == 0


def test_invalid_env_falls_back_to_safe_defaults(monkeypatch):
    monkeypatch.setenv("AIRDRIVE_JEV_MAX_FPS", "not-a-number")
    monkeypatch.setenv("AIRDRIVE_JEV_CACHE_TTL_S", "bogus")
    monkeypatch.setenv("AIRDRIVE_JEV_MAX_IMAGES", "nope")
    assert jev.max_fps() == 10
    assert jev.cache_ttl_s() == 2.0
    assert jev.max_images() == 1


def test_identical_requests_hit_cache_and_avoid_duplicate_billing(monkeypatch):
    monkeypatch.setenv("AIRDRIVE_JEV_MAX_FPS", "0")
    now = [50.0]
    monkeypatch.setattr(jev, "monotonic", lambda: now[0])
    decider = _decider()
    q = [dq.addressed_to_agent()]

    first = asyncio.run(decider.decide(q, text="click the button", state={"a": 1}))
    second = asyncio.run(decider.decide(q, text="click the button", state={"a": 1}))
    assert [a.probability for a in first] == [a.probability for a in second]
    assert len(_FakeClient.calls) == 1
    assert jev.budget_stats()["api_calls"] == 1
    assert jev.budget_stats()["cache_hits"] == 1

    # Different question/text/state is a new request.
    asyncio.run(decider.decide(q, text="click another", state={"a": 1}))
    asyncio.run(decider.decide(q, text="click the button", state={"a": 2}))
    assert len(_FakeClient.calls) == 3

    # Short TTL expiry bills again.
    now[0] += jev.DEFAULT_CACHE_TTL_S + 0.1
    asyncio.run(decider.decide(q, text="click the button", state={"a": 1}))
    assert len(_FakeClient.calls) == 4


def test_concurrent_identical_requests_are_coalesced(monkeypatch):
    monkeypatch.setenv("AIRDRIVE_JEV_MAX_FPS", "0")
    _FakeClient.delay = 0.02
    decider = _decider()
    q = [dq.addressed_to_agent()]

    async def run():
        return await asyncio.gather(
            *(decider.decide(q, text="same phrase") for _ in range(6))
        )

    results = asyncio.run(run())
    assert len(results) == 6
    assert len(_FakeClient.calls) == 1
    assert jev.budget_stats()["api_calls"] == 1


def test_image_cache_key_and_one_frame_cap(monkeypatch):
    monkeypatch.setenv("AIRDRIVE_JEV_MAX_FPS", "0")
    decider = _decider()
    q = [dq.addressed_to_agent()]
    f1 = Frame(jpeg=b"frame-one", width=8, height=8, t=1.0)
    f2 = Frame(jpeg=b"frame-two", width=8, height=8, t=2.0)
    f3 = Frame(jpeg=b"frame-three", width=8, height=8, t=3.0)

    asyncio.run(decider.decide(q, text="look", images=[f1, f2, f3]))
    assert len(_FakeClient.calls) == 1
    body = _FakeClient.calls[0]["json"]
    assert len(body["assets"]) == 1
    assert _FakeClient.calls[0]["headers"]["TypeSafe-Danger-Zone-Images"] == "true"
    assert jev.budget_stats()["images_dropped"] == 2

    # Same capped image hits cache; a different image misses.
    asyncio.run(decider.decide(q, text="look", images=[f1]))
    assert len(_FakeClient.calls) == 1
    asyncio.run(decider.decide(q, text="look", images=[f2]))
    assert len(_FakeClient.calls) == 2


def test_zero_image_cap_sends_no_images(monkeypatch):
    monkeypatch.setenv("AIRDRIVE_JEV_MAX_FPS", "0")
    monkeypatch.setenv("AIRDRIVE_JEV_MAX_IMAGES", "0")
    decider = _decider()
    f = Frame(jpeg=b"frame-one", width=8, height=8, t=1.0)
    asyncio.run(decider.decide([dq.addressed_to_agent()], text="look", images=[f]))
    body = _FakeClient.calls[0]["json"]
    assert "assets" not in body
    assert "TypeSafe-Danger-Zone-Images" not in _FakeClient.calls[0]["headers"]
    assert jev.budget_stats()["images_dropped"] == 1


def test_safety_gate_falls_back_to_local_heuristic_on_budget_exceeded(monkeypatch):
    class ExhaustedDecider:
        name = "jev:exhausted"

        async def decide(self, questions, *, text="", images=(), state=None):
            raise JevBudgetExceeded("Jev budget exceeded: max 10 calls/second")

    gate = SafetyGate(ExhaustedDecider(), mode="mutating", confirmations=False, platform="linux")
    cmd = parse_line("click 10 20", width=1280, height=720)
    assert cmd is not None
    score, ms, backend = asyncio.run(gate.risk(cmd, None, ""))
    assert "local (decider failed: JevBudgetExceeded)" in backend
    assert score is not None and 0.0 <= score <= 1.0
    assert ms >= 0.0


def test_gate_repeated_identical_checks_bill_once(monkeypatch):
    monkeypatch.setenv("AIRDRIVE_JEV_MAX_FPS", "10")
    decider = _decider()
    gate = SafetyGate(decider, mode="mutating", confirmations=False, platform="linux")
    cmd = parse_line("click 10 20", width=1280, height=720)
    assert cmd is not None

    first = asyncio.run(gate.risk(cmd, None, "same task context"))
    second = asyncio.run(gate.risk(cmd, None, "same task context"))
    assert first[2] == "typesafe:jev-test"
    assert second[0] == first[0]
    assert len(_FakeClient.calls) == 1
    assert jev.budget_stats()["api_calls"] == 1
    assert jev.budget_stats()["cache_hits"] == 1


def test_voice_partial_verdict_catches_budget_exceeded():
    class ExhaustedDecider:
        name = "jev:exhausted"

        async def decide(self, questions, *, text="", images=(), state=None):
            raise JevBudgetExceeded("over budget")

    pipe = VoicePipeline(stt=SimpleNamespace(), decider=ExhaustedDecider())
    p_addressed, p_complete, _ = asyncio.run(pipe._partial_verdict("open chrome"))
    assert p_addressed is None and p_complete is None
    addressed, _ = asyncio.run(pipe._addressed("open chrome"))
    assert addressed is None


def test_voice_partial_verdict_dedupes_unchanged_transcript():
    class CountingDecider:
        name = "fake:counting"

        def __init__(self):
            self.calls: list[str] = []

        async def decide(self, questions, *, text="", images=(), state=None):
            from airdrive.core.decide.base import Answer

            self.calls.append(text)
            return [Answer(name=q.name, kind=q.kind, probability=0.9) for q in questions]

    decider = CountingDecider()
    pipe = VoicePipeline(stt=SimpleNamespace(), decider=decider)

    async def run():
        a = await pipe._partial_verdict("open chrome")
        b = await pipe._partial_verdict("open chrome")
        # A changed transcript inside the minimum interval reuses the last verdict.
        c = await pipe._partial_verdict("open chrome now")
        return a, b, c

    a, b, c = asyncio.run(run())
    assert len(decider.calls) == 1
    assert a[:2] == b[:2] == c[:2] == (0.9, 0.9)
    assert b[2] == 0.0 and c[2] == 0.0

    # After the interval, a changed transcript is judged; a new utterance
    # clears the cache so the same words can be judged again.
    pipe._partial_verdict_at = 0.0
    asyncio.run(pipe._partial_verdict("open chrome now please"))
    assert len(decider.calls) == 2
    pipe._reset_partial_verdict_cache()
    asyncio.run(pipe._partial_verdict("open chrome"))
    assert len(decider.calls) == 3
