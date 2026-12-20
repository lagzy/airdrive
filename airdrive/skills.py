"""On-demand skills (playbooks) loader for AirDrive.

A skill is a small markdown playbook stored as a ``*.md`` file (or
``<name>/SKILL.md``) with a restricted ``key: value`` front matter block::

    ---
    name: web-research
    description: Research a question on the web and report sourced findings.
    triggers: research, look up, search the web
    tools: desktop_browser, desktop_observe, desktop_answer
    ---
    # Web research
    ...

Bundled skills live in ``airdrive/skills/``. Users may add or override skills
by name in ``~/.config/airdrive/skills`` (override the directory with
``AIRDRIVE_SKILLS_DIR`` for tests or portable setups).

Only the index (name + description) goes into the prompt; full bodies are
loaded on demand with :func:`load_skill`. Untrusted files are skipped: unsafe
names/paths, symlinks, oversized files, invalid UTF-8, control or
bidirectional characters, malformed front matter, and unknown keys are
rejected. Counts and total bytes are capped.
"""

from __future__ import annotations

import os
import re
import stat
import unicodedata
from dataclasses import dataclass
from pathlib import Path

# Hard limits. A user skills folder is untrusted input, so discovery stops
# early and every read is bounded.
MAX_SKILLS = 32
MAX_SKILL_BYTES = 32 * 1024
MAX_TOTAL_BYTES = 256 * 1024
MAX_DESCRIPTION_CHARS = 300
MAX_LIST_ITEMS = 16
MAX_LIST_ITEM_CHARS = 80
MAX_FRONT_MATTER_CHARS = 4096
MAX_INDEX_CHARS = 2000
MAX_SCAN_ENTRIES = 128  # directory entries inspected per skills folder
MAX_CANDIDATES = 128  # candidate files read/parsed per skills folder

_NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
_KEY_RE = re.compile(r"[a-z][a-z0-9_]*\Z")
_TOOL_RE = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
_ALLOWED_KEYS = frozenset({"name", "description", "triggers", "tools"})
_BIDI_CHARS = frozenset(
    "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)


class SkillError(ValueError):
    """Raised when skill text fails validation."""


@dataclass(frozen=True)
class Skill:
    """One parsed skill: index metadata plus the on-demand markdown body."""

    name: str
    description: str
    body: str
    triggers: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()


def bundled_skills_dir() -> Path:
    """Directory holding the skills shipped with AirDrive."""

    return Path(__file__).resolve().parent / "skills"


def user_skills_dir() -> Path:
    """User skills directory (``AIRDRIVE_SKILLS_DIR`` overrides the default)."""

    raw = os.environ.get("AIRDRIVE_SKILLS_DIR", "").strip()
    if raw:
        try:
            return Path(raw).expanduser()
        except RuntimeError:
            return Path(raw)
    return Path.home() / ".config" / "airdrive" / "skills"


def _validate_text_safe(text: str) -> None:
    """Reject control, format, surrogate, line-separator and bidi characters."""

    for ch in text:
        if ch in ("\n", "\t"):
            continue
        if ch in _BIDI_CHARS:
            raise SkillError("bidirectional control characters are not allowed")
        category = unicodedata.category(ch)
        if category in ("Cc", "Cf", "Cs"):
            raise SkillError("control characters are not allowed")
        if category in ("Zl", "Zp"):
            raise SkillError("line separator characters are not allowed")


def _unquote(value: str, field: str) -> str:
    """Strip one matching pair of surrounding quotes; reject stray quotes."""

    text = value.strip()
    if not text:
        return ""
    if text[0] in "\"'":
        if len(text) < 2 or text[-1] != text[0]:
            raise SkillError(f"{field}: unclosed quote")
        return text[1:-1]
    if text[-1] in "\"'":
        raise SkillError(f"{field}: unmatched quote")
    return text


def _parse_items(raw: str, field: str) -> tuple[str, ...]:
    """Parse a comma-separated or ``[a, b]`` metadata list strictly."""

    text = raw.strip()
    if not text:
        raise SkillError(f"{field}: value is required")
    if text.startswith("[") or text.endswith("]"):
        if not (text.startswith("[") and text.endswith("]")):
            raise SkillError(f"{field}: unbalanced brackets")
        text = text[1:-1].strip()
        if not text:
            raise SkillError(f"{field}: empty list")

    # Split on commas outside quotes so quoted trigger phrases can contain
    # commas without accepting any real YAML syntax. A quote only opens an
    # item at its start, so apostrophes inside plain items ("won't open")
    # stay literal.
    parts: list[str] = []
    buf: list[str] = []
    quote = ""
    at_item_start = True
    for ch in text:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = ""
        elif ch in "\"'" and at_item_start:
            quote = ch
            at_item_start = False
            buf.append(ch)
        elif ch == ",":
            parts.append("".join(buf))
            buf = []
            at_item_start = True
        else:
            if not ch.isspace():
                at_item_start = False
            buf.append(ch)
    if quote:
        raise SkillError(f"{field}: unclosed quote")
    parts.append("".join(buf))

    items: list[str] = []
    for part in parts:
        value = _unquote(part, field).strip()
        if not value:
            raise SkillError(f"{field}: empty item")
        if len(value) > MAX_LIST_ITEM_CHARS:
            raise SkillError(f"{field}: item is too long")
        items.append(value)
    if len(items) > MAX_LIST_ITEMS:
        raise SkillError(f"{field}: too many items (max {MAX_LIST_ITEMS})")
    return tuple(items)


def parse_skill_text(raw: str) -> Skill:
    """Parse and validate one SKILL.md-style document.

    Front matter must be a leading ``---`` block of restricted single-line
    ``key: value`` entries using only ``name``, ``description`` and optional
    ``triggers``/``tools``. Multi-line YAML, nested values, comments,
    duplicate keys and unknown keys are rejected.
    """

    if not isinstance(raw, str):
        raise SkillError("skill text must be a string")
    if raw.startswith("\ufeff"):
        raw = raw[1:]
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    if len(text) > MAX_SKILL_BYTES:
        raise SkillError("skill file is too large")
    _validate_text_safe(text)
    try:
        encoded_size = len(text.encode("utf-8"))
    except UnicodeEncodeError:
        raise SkillError("skill file is not valid UTF-8") from None
    if encoded_size > MAX_SKILL_BYTES:
        raise SkillError("skill file is too large")

    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        raise SkillError("missing front matter")
    end = next(
        (index for index in range(1, len(lines)) if lines[index].strip() == "---"),
        None,
    )
    if end is None:
        raise SkillError("unterminated front matter")
    front_lines = lines[1:end]
    if sum(len(line) + 1 for line in front_lines) > MAX_FRONT_MATTER_CHARS:
        raise SkillError("front matter is too large")
    body = "\n".join(lines[end + 1 :]).strip()
    if not body:
        raise SkillError("skill body is empty")

    meta: dict[str, str] = {}
    for line in front_lines:
        if not line.strip():
            continue
        if line[:1].isspace():
            raise SkillError("indented or nested YAML is not supported")
        if ":" not in line:
            raise SkillError("front matter lines must be 'key: value'")
        key, value = line.split(":", 1)
        key = key.strip()
        if not _KEY_RE.fullmatch(key) or key not in _ALLOWED_KEYS:
            raise SkillError(f"unsupported front matter key {key!r}")
        if key in meta:
            raise SkillError(f"duplicate front matter key {key!r}")
        if not value.strip():
            raise SkillError(f"{key}: value is required")
        if key in ("name", "description"):
            meta[key] = _unquote(value, key).strip()
        else:
            meta[key] = value.strip()

    name = meta.get("name")
    if name is None:
        raise SkillError("missing required key 'name'")
    if not _NAME_RE.fullmatch(name):
        raise SkillError("invalid skill name")
    description = meta.get("description")
    if description is None:
        raise SkillError("missing required key 'description'")
    description = " ".join(description.split())
    if not description:
        raise SkillError("description is required")
    if len(description) > MAX_DESCRIPTION_CHARS:
        raise SkillError(
            f"description is too long (max {MAX_DESCRIPTION_CHARS} characters)"
        )

    triggers = _parse_items(meta["triggers"], "triggers") if "triggers" in meta else ()
    tools = _parse_items(meta["tools"], "tools") if "tools" in meta else ()
    for tool in tools:
        if not _TOOL_RE.fullmatch(tool):
            raise SkillError(f"invalid tool name {tool!r}")

    return Skill(
        name=name,
        description=description,
        body=body,
        triggers=triggers,
        tools=tools,
    )


def _is_link_like(target: object) -> bool:
    """True for symlinks and Windows junctions; fails closed on errors.

    Windows directory junctions are reparse points that ``is_symlink()`` does
    not report, and ``is_dir(follow_symlinks=False)`` still treats as
    directories, so callers must exclude them explicitly.
    """

    try:
        is_symlink = getattr(target, "is_symlink", None)
        if callable(is_symlink) and is_symlink():
            return True
        is_junction = getattr(target, "is_junction", None)
        if callable(is_junction):
            return bool(is_junction())
        path = target if isinstance(target, (str, os.PathLike)) else getattr(target, "path", target)
        os_isjunction = getattr(os.path, "isjunction", None)
        if os_isjunction is not None:
            return bool(os_isjunction(path))
        if os.name == "nt":
            st = os.lstat(path)
            attrs = getattr(st, "st_file_attributes", 0)
            reparse_point = 0x400  # FILE_ATTRIBUTE_REPARSE_POINT
            mount_tag = 0xA0000003  # IO_REPARSE_TAG_MOUNT_POINT
            tag = getattr(st, "st_reparse_tag", 0)
            if attrs & reparse_point and tag in (0, mount_tag):
                return True
    except (OSError, ValueError, TypeError):
        return True
    return False


def _iter_candidates(root: Path):
    """Yield ``(path, expected_name)`` pairs from one skills directory.

    Only regular, non-symlink ``*.md`` files and one level of
    ``<name>/SKILL.md`` are considered. All names must already be safe skill
    names; symlinked or junctioned roots, entries, files and subdirectories
    are ignored.
    """

    try:
        if _is_link_like(root) or not root.is_dir():
            return
        entries = []
        with os.scandir(root) as iterator:
            for entry in iterator:
                entries.append(entry)
                if len(entries) >= MAX_SCAN_ENTRIES:
                    break
    except (OSError, ValueError, RuntimeError):
        return

    entries.sort(key=lambda entry: entry.name.casefold())
    yielded = 0
    for entry in entries:
        if yielded >= MAX_CANDIDATES:
            break
        try:
            if _is_link_like(entry):
                continue
            name = entry.name
            if entry.is_file(follow_symlinks=False):
                if not name.lower().endswith(".md"):
                    continue
                stem = name[:-3]
                if not _NAME_RE.fullmatch(stem):
                    continue
                path = Path(entry.path)
                if path.parent != root:
                    continue
                yielded += 1
                yield path, stem
            elif entry.is_dir(follow_symlinks=False):
                if not _NAME_RE.fullmatch(name):
                    continue
                sub = Path(entry.path) / "SKILL.md"
                try:
                    st = os.lstat(sub)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode) or _is_link_like(sub):
                    continue
                yielded += 1
                yield sub, name
        except OSError:
            continue


def _read_skill(path: Path, expected_name: str) -> tuple[Skill, int]:
    """Read one bounded, regular skill file and validate it."""

    try:
        st = os.lstat(path)
    except OSError as exc:
        raise SkillError("cannot stat skill file") from exc
    if not stat.S_ISREG(st.st_mode):
        raise SkillError("skill file is not a regular file")
    if st.st_size > MAX_SKILL_BYTES:
        raise SkillError("skill file is too large")
    try:
        with open(path, "rb") as handle:
            data = handle.read(MAX_SKILL_BYTES + 1)
    except OSError as exc:
        raise SkillError("cannot read skill file") from exc
    if len(data) > MAX_SKILL_BYTES:
        raise SkillError("skill file is too large")
    try:
        raw = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SkillError("skill file is not valid UTF-8") from exc
    skill = parse_skill_text(raw)
    if skill.name != expected_name:
        raise SkillError("front matter name must match the file or directory name")
    return skill, len(data)


def _load_skills() -> dict[str, Skill]:
    """Discover bundled and user skills, with user files overriding by name."""

    try:
        roots = (bundled_skills_dir(), user_skills_dir())
    except (OSError, RuntimeError, ValueError):
        return {}
    loaded: dict[str, Skill] = {}
    sizes: dict[str, int] = {}
    total = 0
    for root in roots:
        for path, expected_name in _iter_candidates(root):
            # At the count cap, keep scanning so a user file can still
            # override an existing bundled skill by name.
            if expected_name not in loaded and len(loaded) >= MAX_SKILLS:
                continue
            try:
                skill, size = _read_skill(path, expected_name)
            except SkillError:
                continue
            old_size = sizes.get(skill.name, 0)
            projected = total - old_size + size
            if projected > MAX_TOTAL_BYTES:
                continue
            loaded[skill.name] = skill
            sizes[skill.name] = size
            total = projected
    return loaded


def _normalize_name(name: object) -> str | None:
    if not isinstance(name, str):
        return None
    key = name.strip().lower()
    if len(key) > 64 or not _NAME_RE.fullmatch(key):
        return None
    return key


def get_skill(name: str) -> Skill | None:
    """Return the parsed skill for ``name`` (including metadata) or ``None``."""

    key = _normalize_name(name)
    if key is None:
        return None
    return _load_skills().get(key)


def list_skills() -> list[dict[str, str]]:
    """Return the concise skill index: only ``name`` and ``description``."""

    skills = _load_skills()
    return [
        {"name": skill.name, "description": skill.description}
        for _, skill in sorted(skills.items())
    ]


def load_skill(name: str) -> str | None:
    """Return the markdown body for ``name``, or ``None`` if unknown/invalid."""

    skill = get_skill(name)
    return skill.body if skill is not None else None


def skills_prompt_index() -> str:
    """Return a concise prompt block listing available skills on demand."""

    items = list_skills()
    if not items:
        return ""
    header = "Skills (load on demand by name when a request matches one; skip ones that do not apply):"
    if len(header) > MAX_INDEX_CHARS:
        return header[:MAX_INDEX_CHARS]
    lines = [header]
    used = len(header)
    for item in items:
        line = f"- {item['name']}: {item['description']}"
        if used + 1 + len(line) <= MAX_INDEX_CHARS:
            lines.append(line)
            used += 1 + len(line)
            continue
        room = MAX_INDEX_CHARS - used - 1
        if room >= 24:
            clipped = line[: room - 1].rstrip()
            lines.append(clipped + "\u2026")
        break
    return "\n".join(lines)


__all__ = [
    "MAX_SKILLS",
    "MAX_SKILL_BYTES",
    "MAX_TOTAL_BYTES",
    "MAX_INDEX_CHARS",
    "Skill",
    "SkillError",
    "parse_skill_text",
    "bundled_skills_dir",
    "user_skills_dir",
    "get_skill",
    "list_skills",
    "load_skill",
    "skills_prompt_index",
]
