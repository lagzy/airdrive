"""Saved local workflows for AirDrive (port of OpenSky's workflow rules).

Commands (typed in the panel, or spoken for list/run):
  save workflow NAME ["step", "step", ...]
  list workflows
  delete workflow NAME
  run workflow NAME
  run workflow NAME with {"field": "value"}
  run workflow NAME with single value        # one {{field}} in the workflow

Steps are 1-8 local commands that never call the model:
  open ..., scroll ..., press ..., type "literal", wait [ms],
  click {{label}}, wait for LABEL, expect LABEL, screenshot

A placeholder must be a separate input such as `type {{query}}` (or a
target step `click {{button}}`). Input values fill only their designated
field: typed text is quoted literally and cannot become another command.
Saving/deleting is typed-only, like OpenSky; voice may list and run.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from airdrive.core import instant
from airdrive.core.commands import quote

__all__ = [
    "MAX_STEPS",
    "WorkflowError",
    "WorkflowRequest",
    "WorkflowOutcome",
    "parse_request",
    "compile_lines",
    "bind",
    "execute_request",
    "load_store",
    "save_store",
    "default_path",
]

MAX_STEPS = 8
_WAIT_RE = re.compile(r"^wait(?:\s+(\d{1,5}))?$", re.I)
_TARGET_RE = re.compile(r"^(click|wait for|expect)\s+(.+)$", re.I | re.S)
_FIELD_RE = re.compile(r"^\{\{([a-z][a-z0-9_]{0,31})\}\}$", re.I)
_TYPE_FIELD_RE = re.compile(r"^type\s+\{\{([a-z][a-z0-9_]{0,31})\}\}$", re.I)
_ANY_BRACE_RE = re.compile(r"[{}]")
_SCREENSHOT_RE = re.compile(r"^(?:(?:take|copy)\s+(?:a\s+)?)?screenshot$", re.I)
_WORKFLOW_PREFIX_RE = re.compile(
    r"^(?:(?:save|delete)\s+workflow|list\s+workflows|run\s+workflow)\b",
    re.I,
)


class WorkflowError(ValueError):
    """A plain-language workflow error."""


@dataclass(frozen=True)
class WorkflowRequest:
    op: str  # list | save | delete | run | error
    name: str = ""
    argument: str | None = None
    raw: str = ""
    error: str = ""


@dataclass
class WorkflowOutcome:
    kind: str  # message | run
    message: str = ""
    name: str = ""
    steps: list[dict[str, Any]] = field(default_factory=list)


def default_path() -> Path:
    base = Path(os.environ.get("AIRDRIVE_CONFIG_DIR", Path.home() / ".config" / "airdrive"))
    return base / "airdrive_workflows.json"


def is_workflow_text(text: str) -> bool:
    return bool(_WORKFLOW_PREFIX_RE.match(str(text or "").strip()))


def parse_request(text: str) -> WorkflowRequest | None:
    """Parse a workflow management/run command; None when it is not one.

    Malformed commands with a workflow prefix return an `error` request so
    they are reserved locally and never forwarded to the planner.
    """
    raw = str(text or "").strip()
    if not raw or not _WORKFLOW_PREFIX_RE.match(raw):
        return None
    if re.fullmatch(r"list\s+workflows(?:\s+please)?[.!?]?", raw, re.I):
        return WorkflowRequest("list", raw=raw)

    # save/delete/run workflow <name> [with <arg> | <json>]
    m = re.match(r"^(save|delete|run)\s+workflow\s+(.+)$", raw, re.I | re.S)
    if not m:
        return WorkflowRequest("error", raw=raw, error="Check the workflow name and arguments.")
    op = m.group(1).lower()
    rest = m.group(2).strip()
    if not rest:
        return WorkflowRequest("error", raw=raw, error="Check the workflow name and arguments.")

    argument: str | None = None
    name_part = rest
    # A JSON/array argument can follow the name directly (OpenSky's save form).
    if op in ("save", "run"):
        with_pos = re.search(r"\s+with\s+", rest, flags=re.I)
        if with_pos is not None:
            name_part = rest[: with_pos.start()].strip()
            argument = rest[with_pos.end() :].strip()
        else:
            bracket = re.search(r"\s+([\[{].*)$", rest, flags=re.S)
            if bracket is not None:
                name_part = rest[: bracket.start()].strip()
                argument = bracket.group(1).strip()
    else:
        # delete workflow NAME (never an argument)
        name_part = rest

    if not name_part:
        return WorkflowRequest("error", raw=raw, error="Check the workflow name and arguments.")
    name = re.sub(r"\s+", "-", name_part.strip().lower())
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", name):
        return WorkflowRequest(
            "error",
            raw=raw,
            error="Use a short workflow name with letters, numbers or hyphens.",
        )
    if op in ("save", "run") and argument is not None and not argument.strip():
        return WorkflowRequest("error", raw=raw, name=name,
                               error="Check the workflow name and arguments.")
    return WorkflowRequest(op, name=name, argument=argument, raw=raw)


def _validate_local_step(line: str) -> None:
    if is_workflow_text(line):
        raise WorkflowError("A workflow cannot contain another workflow command.")
    if _SCREENSHOT_RE.fullmatch(line.strip()):
        return
    intent = instant.match(line, platform="windows")
    if intent is None:
        raise WorkflowError(f'Unknown workflow step: "{line[:80]}".')
    return


def compile_lines(lines: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate a workflow definition from step strings.

    Returns `(compiled_steps, fields)`; raises WorkflowError with a plain
    reason. Steps are compiled fresh so saved files stay human-readable.
    """
    if not isinstance(lines, list) or not lines or len(lines) > MAX_STEPS:
        raise WorkflowError(f"Expected 1-{MAX_STEPS} workflow steps.")
    fields: list[str] = []
    steps: list[dict[str, Any]] = []

    def add_field(name: str) -> str:
        low = name.lower()
        if low not in fields:
            fields.append(low)
        return low

    for item in lines:
        if not isinstance(item, str) or not item.strip() or len(item) > 5000:
            raise WorkflowError("Expected a local command.")
        line = item.strip()
        if m := _WAIT_RE.fullmatch(line):
            ms = int(m.group(1)) if m.group(1) else 400
            if not 0 <= ms <= 10000:
                raise WorkflowError("wait must be 0-10000 ms.")
            steps.append({"kind": "wait", "ms": ms, "raw": line})
            continue
        if m := _TARGET_RE.fullmatch(line):
            action = m.group(1).lower()
            target = m.group(2).strip()
            field_match = _FIELD_RE.fullmatch(target)
            if field_match:
                fld = add_field(field_match.group(1))
                steps.append({"kind": "target", "action": action, "field": fld, "raw": line})
                continue
            if not target or len(target) > 96 or _ANY_BRACE_RE.search(target):
                raise WorkflowError("Expected a control name up to 96 characters.")
            steps.append({"kind": "target", "action": action, "text": target, "raw": line})
            continue
        if _SCREENSHOT_RE.fullmatch(line):
            steps.append({"kind": "screenshot", "raw": line})
            continue
        if m := _TYPE_FIELD_RE.fullmatch(line):
            fld = add_field(m.group(1))
            steps.append({"kind": "type_field", "field": fld, "raw": line})
            continue
        if _ANY_BRACE_RE.search(line):
            raise WorkflowError("Use a separate input such as type {{query}}.")
        _validate_local_step(line)
        steps.append({"kind": "instant", "line": line, "raw": line})
    return steps, fields


def _bind_inputs(fields: list[str], argument: str | None) -> dict[str, str]:
    if not fields:
        if argument is not None and str(argument).strip():
            raise WorkflowError("This workflow takes no inputs.")
        return {}
    if argument is None or not str(argument).strip():
        raise WorkflowError("Expected inputs · " + ", ".join(fields))
    arg = str(argument).strip()
    if len(fields) == 1 and not arg.startswith(("{", "[")):
        inputs: Any = {fields[0]: arg}
    else:
        try:
            inputs = json.loads(arg)
        except Exception:
            raise WorkflowError("Expected inputs · " + ", ".join(fields)) from None
    if not isinstance(inputs, dict):
        raise WorkflowError("Expected inputs · " + ", ".join(fields))
    if set(inputs.keys()) != set(fields):
        raise WorkflowError("Expected inputs · " + ", ".join(fields))
    clean: dict[str, str] = {}
    for key in fields:
        value = inputs.get(key)
        if not isinstance(value, str) or not value.strip() or len(value) > 5000:
            raise WorkflowError(f'Input "{key}" must be text.')
        clean[key] = value
    return clean


def bind(
    steps: list[dict[str, Any]],
    fields: list[str],
    argument: str | None,
) -> list[dict[str, Any]]:
    """Resolve placeholders into concrete executable steps."""
    inputs = _bind_inputs(fields, argument)
    out: list[dict[str, Any]] = []
    for step in steps:
        kind = step["kind"]
        if kind == "target":
            if "field" in step:
                value = inputs[step["field"]]
                text = value.strip()
                if not text or len(text) > 96:
                    raise WorkflowError("Expected a control name up to 96 characters.")
                out.append({"kind": "target", "action": step["action"], "text": text, "raw": step["raw"]})
            else:
                out.append(dict(step))
        elif kind == "type_field":
            value = inputs[step["field"]]
            out.append({"kind": "instant", "line": "type " + quote(value), "raw": step["raw"]})
        else:
            out.append(dict(step))
    return out


def load_store(path: Path | str) -> dict[str, list[str]]:
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        raise WorkflowError("Check the saved workflows file.") from None
    if not isinstance(raw, dict):
        raise WorkflowError("Check the saved workflows file.")
    out: dict[str, list[str]] = {}
    for name, lines in raw.items():
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", name):
            raise WorkflowError("Check the saved workflows file.")
        if not isinstance(lines, list) or not all(isinstance(x, str) for x in lines):
            raise WorkflowError("Check the saved workflows file.")
        out[name] = list(lines)
    return out


def save_store(path: Path | str, workflows: dict[str, list[str]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(workflows, indent=2, ensure_ascii=False)
    fd, tmp = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, p)
    finally:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass


def execute_request(
    req: WorkflowRequest,
    path: Path | str,
    *,
    voice: bool = False,
) -> WorkflowOutcome:
    """Perform list/save/delete or bind a run request into replay steps."""
    if req.error:
        raise WorkflowError(req.error)
    p = Path(path)
    if req.op == "list":
        workflows = load_store(p)
        return WorkflowOutcome("message", message=", ".join(sorted(workflows)) or "No saved workflows.")
    if voice and req.op in ("save", "delete"):
        raise WorkflowError("Type changes to saved workflows in the panel.")
    workflows = load_store(p)
    exists = req.name in workflows
    if req.op == "save":
        if exists:
            raise WorkflowError("This workflow already exists.")
        if req.argument is None:
            raise WorkflowError("Include the workflow steps as a JSON list.")
        try:
            lines = json.loads(req.argument)
        except Exception:
            raise WorkflowError("Check the workflow JSON.") from None
        _, fields = compile_lines(lines)
        workflows[req.name] = [str(x) for x in lines]
        save_store(p, workflows)
        suffix = " · " + ", ".join(fields) if fields else ""
        return WorkflowOutcome("message", message="Saved " + req.name + suffix, name=req.name)
    if not exists:
        raise WorkflowError("Workflow not found.")
    if req.op == "delete":
        if req.argument is not None:
            raise WorkflowError("Specify only a workflow name.")
        del workflows[req.name]
        save_store(p, workflows)
        return WorkflowOutcome("message", message="Deleted " + req.name, name=req.name)
    if req.op == "run":
        steps, fields = compile_lines(workflows[req.name])
        bound = bind(steps, fields, req.argument)
        return WorkflowOutcome("run", name=req.name, steps=bound)
    raise WorkflowError("Check the workflow name and arguments.")
