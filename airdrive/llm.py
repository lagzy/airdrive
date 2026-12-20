"""LLM planner choices for AirDrive Settings (OpenCode Go catalog).

The planner runs through the local OpenCode Go proxy (openai-compatible
chat-completions). Every model listed here was probed against
https://opencode.ai/inference/go/openai/v1/chat/completions with an image
input and returned HTTP 200; the effort values come from the catalog's
``capabilities.reasoning.effort`` list for that model ("" means "don't send
reasoning_effort: the model's own default").
"""
from __future__ import annotations

from typing import Any

DEFAULT_PLANNER_MODEL = "muse-ember-1.1"
DEFAULT_EFFORT = "low"

# Order matters: first is the Settings default / recommended.
PLANNER_MODELS: dict[str, dict[str, Any]] = {
    "muse-ember-1.1": {
        "label": "Muse Ember 1.1 · default, best all-round",
        "efforts": ["minimal", "low", "medium", "high", "xhigh", "max"],
        "default_effort": "low",
    },
    "hy4-flash": {
        "label": "Hy4 Flash · cheapest fast",
        "efforts": ["none", "high"],
        "default_effort": "none",
    },
    "deepseek-v4.1-flash": {
        "label": "DeepSeek V4.1 Flash · cheap all-round",
        "efforts": ["low", "high", "max"],
        "default_effort": "low",
    },
    "deepseek-v4.1-flash-fast": {
        "label": "DeepSeek V4.1 Flash Fast · quick vision",
        "efforts": ["low", "high", "max"],
        "default_effort": "low",
    },
    "glm-5.3-flash": {
        "label": "GLM-5.3 Flash · fast vision",
        "efforts": ["low", "high", "max"],
        "default_effort": "low",
    },
    "gpt-6-luna": {
        "label": "GPT-6 Luna · strong all-round",
        "efforts": ["none", "low", "medium", "high", "xhigh", "max"],
        "default_effort": "low",
    },
    "claude-haiku-5-5": {
        "label": "Claude Haiku 5.5 · fast frontier",
        "efforts": ["low", "medium", "high", "xhigh", "max"],
        "default_effort": "low",
    },
    "gemini-4-argon": {
        "label": "Gemini 4 Argon · multimodal",
        "efforts": ["low", "medium", "high"],
        "default_effort": "low",
    },
    "kimi-k3.1-pro": {
        "label": "Kimi K3.1 Pro · deep reasoning",
        "efforts": ["low", "high", "max"],
        "default_effort": "high",
    },
}

EFFORT_LABELS: dict[str, str] = {
    "": "Model default",
    "none": "None · fastest",
    "minimal": "Minimal",
    "low": "Low · fast",
    "medium": "Medium",
    "high": "High",
    "xhigh": "Extra high",
    "max": "Max · deepest",
}

_MODEL_ALIASES = {
    "muse": "muse-ember-1.1",
    "muse ember": "muse-ember-1.1",
    "muse-ember": "muse-ember-1.1",
    "deepseek": "deepseek-v4.1-flash",
    "deepseek-flash": "deepseek-v4.1-flash-fast",
    "deepseek-fast": "deepseek-v4.1-flash-fast",
    "deepseek-cheap": "deepseek-v4.1-flash",
    "deepseek-v4.1": "deepseek-v4.1-flash",
    "hy4": "hy4-flash",
    "hy 4": "hy4-flash",
    "hy4 flash": "hy4-flash",
    "glm": "glm-5.3-flash",
    "glm-5.3": "glm-5.3-flash",
    "gpt-6": "gpt-6-luna",
    "gpt6": "gpt-6-luna",
    "claude": "claude-haiku-5-5",
    "haiku": "claude-haiku-5-5",
    "gemini": "gemini-4-argon",
    "kimi": "kimi-k3.1-pro",
}


def normalize_planner_model(value: Any) -> str:
    v = str(value or "").strip().lower()
    if v in PLANNER_MODELS:
        return v
    if v in _MODEL_ALIASES:
        return _MODEL_ALIASES[v]
    return DEFAULT_PLANNER_MODEL


def planner_model_choices() -> list[tuple[str, str]]:
    """(label, value) pairs for the Settings model combo."""
    return [(spec["label"], mid) for mid, spec in PLANNER_MODELS.items()]


def effort_choices(model: Any) -> list[tuple[str, str]]:
    """(label, value) pairs for the effort combo of ``model``.

    Always starts with ("Model default", "") (do not send reasoning_effort),
    followed by the catalog's supported effort values, marking the model's
    recommended default.
    """
    mid = normalize_planner_model(model)
    spec = PLANNER_MODELS[mid]
    default = str(spec.get("default_effort") or "")
    out: list[tuple[str, str]] = [("Model default", "")]
    for v in spec["efforts"]:
        label = EFFORT_LABELS.get(v, v.title())
        if v == default:
            label = f"{label} · recommended"
        out.append((label, v))
    return out


def normalize_effort(model: Any, value: Any, *, allow_empty: bool = True) -> str:
    """Clamp an effort value to what ``model`` supports.

    "" is valid when allow_empty (keep the model default). Unknown values fall
    back to the catalog's default effort for the model.
    """
    mid = normalize_planner_model(model)
    spec = PLANNER_MODELS[mid]
    v = str(value if value is not None else "").strip().lower()
    if v == "" and allow_empty:
        return ""
    if v in spec["efforts"]:
        return v
    return str(spec.get("default_effort") or "")
