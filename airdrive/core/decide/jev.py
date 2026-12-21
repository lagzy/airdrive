"""Opt-in TypeSafe System One adapter. No network access until decide().

Talks to TypeSafe directly (`jev[:<model>]`, POST /systemone) or to the same
model through OpenRouter's Decisions API (`jev:openrouter:typesafe/jev-1.14`,
POST /decisions), so one OpenRouter key covers planner and decider.

Spend guards: a process-wide rolling rate limit (AIRDRIVE_JEV_MAX_FPS, default
10 calls/second; 0 disables), a short-TTL cache of identical requests
(AIRDRIVE_JEV_CACHE_TTL_S, default 2 s; 0 disables), and an image cap per call
(AIRDRIVE_JEV_MAX_IMAGES, default 1). Games are sampled at <= 10 fps; no
game/controller input loop should call Jev per event. Exceeding the rate limit
raises JevBudgetExceeded without calling the API.
"""

import asyncio
import base64
import hashlib
import json
import os
import weakref
from collections import deque
from dataclasses import replace
from time import monotonic, perf_counter
from uuid import uuid4

import httpx

from .structured import answers, levels, validate

# Default Jev budget: at most 10 billed calls per rolling second, and frame
# evidence is capped at one image per call (games are sampled at <= 10 fps by
# the caller; no game/controller loop should ask Jev per input event).
DEFAULT_MAX_FPS = 10
DEFAULT_CACHE_TTL_S = 2.0
DEFAULT_MAX_IMAGES = 1
_RATE_WINDOW_S = 1.0
_CACHE_MAX_ENTRIES = 256


class JevBudgetExceeded(RuntimeError):
    """The shared Jev rate limit for the current second is exhausted.

    Raised instead of making the billed API call. Callers degrade to local
    heuristics (safety gate) or no verdict (voice partials), never retry in a
    tight loop.
    """


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def max_fps() -> int:
    """Configured global Jev calls/second cap; 0 disables limiting."""
    return max(0, _env_int("AIRDRIVE_JEV_MAX_FPS", DEFAULT_MAX_FPS))


def cache_ttl_s() -> float:
    """Short result-cache lifetime; 0 disables caching."""
    return max(0.0, _env_float("AIRDRIVE_JEV_CACHE_TTL_S", DEFAULT_CACHE_TTL_S))


def max_images() -> int:
    """Most frame images sent with one Jev call (default 1)."""
    return max(0, _env_int("AIRDRIVE_JEV_MAX_IMAGES", DEFAULT_MAX_IMAGES))


# Shared across every JevDecider instance: concurrent callers (safety gate,
# voice partials, gameplay vision) draw from one budget.
_STATS = {"api_calls": 0, "cache_hits": 0, "rate_limited": 0, "images_dropped": 0}
_CACHE: dict[tuple, tuple[float, list]] = {}
_INFLIGHT: dict[tuple, asyncio.Lock] = weakref.WeakValueDictionary()
_LIMITERS: dict[int, "_RateLimiter"] = {}


def budget_stats() -> dict[str, int]:
    """Process-wide counters (api_calls, cache_hits, rate_limited, images_dropped)."""
    return dict(_STATS)


def reset_budget_state() -> None:
    """Clear shared limiter/cache/counters (tests and session reset)."""
    _CACHE.clear()
    _LIMITERS.clear()
    _STATS.update(api_calls=0, cache_hits=0, rate_limited=0, images_dropped=0)


class _RateLimiter:
    """Rolling one-second window shared by all Jev callers.

    A slot is reserved before the HTTP request, under a lock, so concurrent
    callers can never start more than max_fps calls in any rolling second.
    """

    def __init__(self, fps: int):
        self.fps = fps
        self._times: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = monotonic()
            while self._times and now - self._times[0] >= _RATE_WINDOW_S:
                self._times.popleft()
            if len(self._times) >= self.fps:
                _STATS["rate_limited"] += 1
                raise JevBudgetExceeded(
                    f"Jev budget exceeded: max {self.fps} calls/second "
                    "(AIRDRIVE_JEV_MAX_FPS); no API call made"
                )
            self._times.append(now)


def _limiter() -> _RateLimiter | None:
    fps = max_fps()
    if fps <= 0:
        return None
    limiter = _LIMITERS.get(fps)
    if limiter is None:
        limiter = _LIMITERS[fps] = _RateLimiter(fps)
    return limiter


def _cache_get(key: tuple) -> list | None:
    ttl = cache_ttl_s()
    if ttl <= 0:
        return None
    hit = _CACHE.get(key)
    if hit is None:
        return None
    at, value = hit
    if monotonic() - at >= ttl:
        _CACHE.pop(key, None)
        return None
    return value


def _cache_put(key: tuple, value: list) -> None:
    ttl = cache_ttl_s()
    if ttl <= 0:
        return
    if len(_CACHE) >= _CACHE_MAX_ENTRIES:
        now = monotonic()
        for old in [k for k, (at, _) in _CACHE.items() if now - at >= ttl]:
            _CACHE.pop(old, None)
        if len(_CACHE) >= _CACHE_MAX_ENTRIES:
            _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = (monotonic(), value)


def _question_key(questions) -> tuple:
    return tuple(
        (q.name, q.kind, q.instructions, tuple(q.options) if q.options else None, q.levels)
        for q in questions
    )


def _image_hash(frame) -> str:
    return hashlib.sha256(frame.jpeg).hexdigest()


def systemone_questions(questions):
    items = {}
    for q in questions:
        item = {"instructions": q.instructions, "type": q.kind}
        if q.kind == "predicate":
            item["type"] = "noul"
        elif q.kind == "choice":
            item["criteria"] = {option: option for option in q.options}
        else:
            item["criteria"] = levels(q)
        items[q.name] = item
    return items


def systemone_answers(questions, reply, backend, start):
    """Answers from a System One reply; ValueError when it is malformed."""
    table = reply.get("answers") if isinstance(reply, dict) else None
    if not isinstance(table, dict):
        raise ValueError("System One reply has no answers object")
    rows = []
    for name, row in table.items():
        if not isinstance(row, dict):
            raise ValueError("Invalid decision answer")
        if row.get("type") == "noul":
            if "noul" not in row:
                raise ValueError("Missing noul in decision answer")
            row = {"type": "predicate", "probability": row["noul"]}
        rows.append(dict(row, name=name))
    return answers(questions, rows, backend, start)


class JevDecider:
    def __init__(self, model="jev-latest", *, api_key=None, base_url="https://api.typesafe.ai/v1", openrouter=False):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        # OpenRouter serves Jev as "typesafe/jev-x.y" on POST /decisions.
        self.openrouter = openrouter
        self.name = f"openrouter:{model}" if openrouter else f"typesafe:{model}"

    async def decide(self, questions, *, text="", images=(), state=None):
        if not questions:
            return []
        validate(questions)
        images = tuple(images)
        limit = max_images()
        if len(images) > limit:
            _STATS["images_dropped"] += len(images) - limit
            images = images[:limit]
        cache_key = (
            self.openrouter,
            self.base_url,
            self.model,
            _question_key(questions),
            text,
            tuple(_image_hash(f) for f in images),
            json.dumps(state or {}, sort_keys=True, default=str),
        )
        cached = _cache_get(cache_key)
        if cached is not None:
            _STATS["cache_hits"] += 1
            return [replace(a) for a in cached]
        # Coalesce identical concurrent requests: one billed call, waiters read
        # the cached result (when caching is enabled).
        lock = _INFLIGHT.get(cache_key)
        if lock is None:
            lock = _INFLIGHT[cache_key] = asyncio.Lock()
        async with lock:
            cached = _cache_get(cache_key)
            if cached is not None:
                _STATS["cache_hits"] += 1
                return [replace(a) for a in cached]
            key = self.api_key or os.environ["OPENROUTER_API_KEY" if self.openrouter else "TYPESAFE_API_KEY"]
            limiter = _limiter()
            if limiter is not None:
                await limiter.acquire()
            start = perf_counter()
            evidence = {"text": text, "context": state or {}}
            body = {"model": self.model, "state": evidence, "questions": systemone_questions(questions)}
            path = "systemone"
            if self.openrouter:
                # OpenRouter takes inline image parts in a `state` array.
                path = "decisions"
                body["state"] = [json.dumps(evidence)] + [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(f.jpeg).decode("ascii")},
                    }
                    for f in images
                ]
            elif images:
                assets = {
                    str(uuid4()): {
                        "type": "image",
                        "format": "jpg",
                        "data_base64": base64.b64encode(f.jpeg).decode("ascii"),
                    }
                    for f in images
                }
                evidence["frames"] = list(assets)
                body["assets"] = assets
            headers = {"Authorization": f"Bearer {key}"}
            if images and not self.openrouter:
                headers["TypeSafe-Danger-Zone-Images"] = "true"
            _STATS["api_calls"] += 1
            async with httpx.AsyncClient(timeout=30) as client:
                response = await client.post(
                    f"{self.base_url}/{path}",
                    json=body,
                    headers=headers,
                )
                response.raise_for_status()
                result = systemone_answers(questions, response.json(), self.name, start)
            _cache_put(cache_key, result)
            return result


def create(model, config):
    if model and model.startswith("openrouter:"):
        # jev:openrouter:typesafe/jev-1.14 -> OpenRouter Decisions API
        return JevDecider(
            model.split(":", 1)[1],
            api_key=config.api_key("openrouter"),
            base_url=config.base_url("openrouter") or "https://openrouter.ai/api/v1",
            openrouter=True,
        )
    return JevDecider(
        model or "jev-latest",
        api_key=config.api_key("typesafe"),
        base_url=config.base_url("typesafe") or "https://api.typesafe.ai/v1",
    )
