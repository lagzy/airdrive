"""Adaptive model routing for AirDrive Pi tasks (pure; no I/O).

Simple, short, single-intent requests go to a fast model with low effort.
Complex, long, ambiguous, corrected or Guide-mode requests keep the user's
primary model and effort. The user's Settings choice (``planner_model`` /
``reasoning_effort``) is never modified; this only decides the model/effort
used for one task.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

from .llm import PLANNER_MODELS, normalize_effort, normalize_planner_model

FAST_MODEL = "deepseek-v4.1-flash-fast"
KIMI_FAST_MODEL = "glm-5.3-flash"
# Fast model/effort for game play tasks (browser page already opened, no
# reasoning vision + tool calls). User Settings are never mutated.
# Medium effort produces a complete one-shot controller with self/tail safety
# in ~21s (activity ~15s); low wrote brittle scripts that died early, while
# high spent >30s in hidden reasoning and could hit the output cap before the
# tool call completed, tripping the first-tool watchdog.
GAME_MODEL = "muse-ember-1.1"
GAME_EFFORT = "medium"
# Optional fallback if the primary game route fails at the API layer (never
# the default, and never overrides an explicit env/config choice).
GAME_FALLBACK_MODEL = "hy4-flash"
GAME_FALLBACK_EFFORT = "none"
# Models that are already fast enough to keep for simple tasks.
FLASH_MODELS = frozenset(
    {
        "deepseek-v4.1-flash-fast",
        "glm-5.3-flash",
        "claude-haiku-5-5",
    }
)
_SIMPLE_MAX_WORDS = 9
_SIMPLE_MAX_CHARS = 90

# Cues that need the primary model. Matched case-insensitively on word
# boundaries; reasons returned by route_for_task never echo the task text.
_COMPLEX_RE = re.compile(
    r"\b(?:"
    r"compare|comparison|comparing|versus|vs\.?|"
    r"research|investigate|analy[sz]e|analysis|"
    r"plan|planning|explain|explaining|explanation|"
    r"debug|debugging|script|scripting|program|programming|"
    r"code|coding|refactor|implement|implementation|"
    r"design|architect|summari[sz]e|summary|translate|translation|"
    r"draft|rewrite|compose|create|build|develop|"
    r"troubleshoot|diagnose|optimi[sz]e|review|audit|"
    r"evaluate|assess|recommend|suggest|brainstorm|outline|"
    r"strategy|trade-?offs?|pros\s+and\s+cons|why|how|"
    r"delete|remove|send|submit|pay|purchase|buy|install|uninstall|format|"
    r"overwrite|empty|trash|erase|wipe|shutdown|restart|close|quit|"
    r"confirm|approve|share|upload|publish|cancel"
    r")\b",
    re.IGNORECASE,
)
_MULTI_STEP_RE = re.compile(
    r"(?:"
    r"\bthen\b|\bafter\s+that\b|\bafterwards?\b|\bfollowed\s+by\b|"
    r"\bfinally\b|\bnext\b|\balso\b|\bfirst\b.*\b(?:second|next|then)\b|"
    r"\bstep\s*\d|\band\b|[;\n]|\.\s+[A-Za-z]"
    r")",
    re.IGNORECASE,
)
_AMBIGUOUS_RE = re.compile(
    r"\b(?:something|somehow|whatever|anything|somewhere|not\s+sure|"
    r"maybe|it\s+depends|sort\s+of|kind\s+of|it|that|this|them|those|these|"
    r"thing|stuff)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RouteDecision:
    model: str
    effort: str
    tier: str  # "fast" | "game" | "primary"
    reason: str


def _game_route(
    model: str | None = None,
    effort: str | None = None,
    *,
    fallback: bool = False,
) -> RouteDecision:
    """Explicit fast route for game tasks (env/config override supported).

    An explicit model/effort wins even on retry; ``fallback`` only selects the
    optional Claude fallback when no explicit game override is configured.
    """
    explicit_model = str(model or os.environ.get("AIRDRIVE_GAME_MODEL") or "").strip()
    explicit_effort = str(effort or os.environ.get("AIRDRIVE_GAME_EFFORT") or "").strip().lower()
    if explicit_model:
        resolved = normalize_planner_model(explicit_model)
    elif fallback:
        resolved = normalize_planner_model(GAME_FALLBACK_MODEL)
    else:
        resolved = normalize_planner_model(GAME_MODEL)
    if explicit_effort:
        default_effort = explicit_effort
    elif fallback and not explicit_model:
        default_effort = GAME_FALLBACK_EFFORT
    else:
        default_effort = GAME_EFFORT
    chosen_effort = normalize_effort(resolved, default_effort)
    return RouteDecision(
        model=resolved,
        effort=chosen_effort,
        tier="game",
        reason="game task fast route",
    )


def route_for_game(
    model: str | None = None,
    effort: str | None = None,
    *,
    fallback: bool = False,
) -> RouteDecision:
    """Public game route helper (config/env overrides, no Settings mutation)."""
    return _game_route(model, effort, fallback=fallback)


def _fast_effort(model: str) -> str:
    """Lowest supported fast effort for ``model`` (catalog-driven)."""
    spec = PLANNER_MODELS.get(model) or {}
    efforts = [str(e).strip().lower() for e in (spec.get("efforts") or [])]
    for preferred in ("low", "minimal"):
        if preferred in efforts:
            return normalize_effort(model, preferred)
    return normalize_effort(model, "low")


def _is_simple(text: str) -> tuple[bool, str]:
    words = len(text.split())
    if words > _SIMPLE_MAX_WORDS or len(text) > _SIMPLE_MAX_CHARS:
        return False, "long task needs the primary model"
    if _MULTI_STEP_RE.search(text):
        return False, "multi-step task needs the primary model"
    if _COMPLEX_RE.search(text):
        return False, "task needs primary reasoning"
    if _AMBIGUOUS_RE.search(text):
        return False, "ambiguous task needs the primary model"
    return True, "short single-intent task routed to a fast model"


def route_for_task(
    task_text: str,
    *,
    base_model: str,
    base_effort: str,
    mode: str = "drive",
    adaptive: bool = True,
    corrections: int = 0,
    game: bool = False,
    game_model: str | None = None,
    game_effort: str | None = None,
    game_fallback: bool = False,
) -> RouteDecision:
    """Pick the model/effort for one task without changing the user setting.

    ``game`` requests always use the fast game route regardless of the
    adaptive setting/mode/corrections; ``game_model``/``game_effort`` allow
    explicit overrides (env ``AIRDRIVE_GAME_MODEL``/``AIRDRIVE_GAME_EFFORT``
    apply when these are empty).
    """
    if game:
        return _game_route(game_model, game_effort, fallback=game_fallback)
    model = normalize_planner_model(base_model)
    effort = normalize_effort(model, base_effort)

    def primary(reason: str) -> RouteDecision:
        return RouteDecision(model=model, effort=effort, tier="primary", reason=reason)

    if not adaptive:
        return primary("adaptive routing disabled")
    if str(mode or "").strip().lower() == "guide":
        return primary("guide mode keeps the primary model")
    try:
        corrections_n = int(corrections or 0)
    except (TypeError, ValueError):
        corrections_n = 0
    if corrections_n > 0:
        return primary("corrections require the primary model")

    text = " ".join(str(task_text or "").split()).strip()
    if not text:
        return primary("empty task needs the primary model")
    simple, reason = _is_simple(text)
    if not simple:
        return primary(reason)

    if model in FLASH_MODELS:
        fast_model = model
    elif model == "kimi-k3.1-pro":
        fast_model = KIMI_FAST_MODEL
    else:
        fast_model = FAST_MODEL
    return RouteDecision(
        model=fast_model,
        effort=_fast_effort(fast_model),
        tier="fast",
        reason=reason,
    )
