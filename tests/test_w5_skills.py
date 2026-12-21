"""Wave 5 skills/playbooks loader: parsing, discovery, safety and prompt index."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from airdrive import skills

BUNDLED_SKILLS = {
    "web-research",
    "window-triage",
    "file-organization",
    "form-filling",
    "table-extraction",
    "screenshot-annotation",
    "stuck-app",
    "gameplay",
}


@pytest.fixture(autouse=True)
def _isolated_user_skills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep tests away from the real ~/.config/airdrive/skills folder."""

    user_dir = tmp_path / "user-skills"
    monkeypatch.setenv("AIRDRIVE_SKILLS_DIR", str(user_dir))
    return user_dir


def _skill_text(
    name: str,
    *,
    description: str = "A practical test skill.",
    body: str = "# Test skill\n\nDo the thing.",
    front_name: str | None = None,
    extra_lines: list[str] | None = None,
) -> str:
    lines = [
        "---",
        f"name: {front_name if front_name is not None else name}",
        f"description: {description}",
    ]
    lines.extend(extra_lines or [])
    lines.extend(["---", body, ""])
    return "\n".join(lines)


def _write_skill(
    directory: Path,
    name: str,
    *,
    description: str = "A practical test skill.",
    body: str = "# Test skill\n\nDo the thing.",
    front_name: str | None = None,
    extra_lines: list[str] | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.md"
    path.write_text(
        _skill_text(
            name,
            description=description,
            body=body,
            front_name=front_name,
            extra_lines=extra_lines,
        ),
        encoding="utf-8",
    )
    return path


def _empty_bundled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bundled = tmp_path / "bundled-skills"
    bundled.mkdir()
    monkeypatch.setattr(skills, "bundled_skills_dir", lambda: bundled)
    return bundled


def _symlink(source: Path, link: Path) -> bool:
    try:
        os.symlink(source, link, target_is_directory=source.is_dir())
        return True
    except (OSError, NotImplementedError, AttributeError):
        return False


def _dir_link(source: Path, link: Path) -> bool:
    """Create a directory symlink, falling back to a Windows junction."""

    if _symlink(source, link):
        return True
    if os.name == "nt":
        try:
            result = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link), str(source)],
                capture_output=True,
            )
            return result.returncode == 0
        except OSError:
            return False
    return False


# ---------------------------------------------------------------------------
# Bundled skills and prompt index
# ---------------------------------------------------------------------------


def test_bundled_skills_discoverable_and_loaded_on_demand():
    items = skills.list_skills()
    names = [item["name"] for item in items]

    assert 6 <= len(names) <= 8
    assert names == sorted(names)
    assert set(names) == BUNDLED_SKILLS

    for item in items:
        assert set(item) == {"name", "description"}
        assert item["description"].strip()
        assert len(item["description"]) <= skills.MAX_DESCRIPTION_CHARS

        body = skills.load_skill(item["name"])
        assert isinstance(body, str) and body.strip()
        assert not body.startswith("---")
        assert body.startswith("# ")

        parsed = skills.get_skill(item["name"])
        assert parsed is not None
        assert parsed.name == item["name"]
        assert parsed.description == item["description"]
        assert parsed.tools
        assert all(tool.startswith("desktop_") for tool in parsed.tools)
        assert len(parsed.tools) == len(set(parsed.tools))

    # The skills cover the practical desktop scenarios requested.
    combined = skills.skills_prompt_index() + "\n" + "\n".join(
        skills.load_skill(name) or "" for name in names
    )
    for expected_theme in (
        "desktop_browser",
        "desktop_observe",
        "desktop_find_control",
        "desktop_sequence",
        "desktop_draw",
        "desktop_verify",
    ):
        assert expected_theme in combined

    assert skills.load_skill("does-not-exist") is None
    assert skills.get_skill("does-not-exist") is None


def test_skills_prompt_index_is_concise_and_lists_name_and_description():
    index = skills.skills_prompt_index()
    items = skills.list_skills()

    assert index
    assert len(index) <= skills.MAX_INDEX_CHARS
    assert len(index.splitlines()) == len(items) + 1
    for item in items:
        assert f"- {item['name']}: {item['description']}" in index
    assert index.startswith("Skills (")
    assert "---" not in index


def test_skills_prompt_index_respects_char_cap(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(skills, "MAX_INDEX_CHARS", 200)
    index = skills.skills_prompt_index()

    assert len(index) <= 200
    assert index.startswith("Skills (")
    assert index.endswith("\u2026")
    assert "file-organization" in index


def test_empty_index_and_list_when_no_skills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _empty_bundled(tmp_path, monkeypatch)

    assert skills.list_skills() == []
    assert skills.skills_prompt_index() == ""
    assert skills.load_skill("web-research") is None


# ---------------------------------------------------------------------------
# Front matter parsing
# ---------------------------------------------------------------------------


def test_parse_front_matter_metadata_and_markdown_body():
    raw = (
        "---\n"
        "name: demo-skill\n"
        'description: "Does a demo thing: safely"\n'
        'triggers: [look up, "compare, rank"]\n'
        "tools: desktop_observe, desktop_answer\n"
        "---\n"
        "# Heading\n"
        "\n"
        "- step one\n"
        "- step two\n"
    )
    skill = skills.parse_skill_text(raw)

    assert skill.name == "demo-skill"
    assert skill.description == "Does a demo thing: safely"
    assert skill.triggers == ("look up", "compare, rank")
    assert skill.tools == ("desktop_observe", "desktop_answer")
    assert skill.body == "# Heading\n\n- step one\n- step two"


def test_parse_optional_metadata_bom_and_crlf():
    minimal = ("---\nname: minimal\ndescription: Just a body.\n---\nBody only.\n")
    skill = skills.parse_skill_text(minimal)
    assert skill.triggers == ()
    assert skill.tools == ()
    assert skill.body == "Body only."

    crlf = "\ufeff" + minimal.replace("\n", "\r\n")
    normalized = skills.parse_skill_text(crlf)
    assert normalized == skill


@pytest.mark.parametrize(
    ("label", "raw"),
    [
        ("no-front-matter", "# Just markdown\n\nBody."),
        ("unterminated-front-matter", "---\nname: x\ndescription: d\nBody."),
        (
            "unknown-key",
            "---\nname: x\ndescription: d\ncategory: extra\n---\nBody.",
        ),
        (
            "duplicate-key",
            "---\nname: x\nname: y\ndescription: d\n---\nBody.",
        ),
        ("missing-name", "---\ndescription: d\n---\nBody."),
        ("missing-description", "---\nname: x\n---\nBody."),
        ("empty-body", "---\nname: x\ndescription: d\n---\n \n\t\n"),
        ("empty-name", "---\nname: \ndescription: d\n---\nBody."),
        (
            "long-description",
            "---\nname: x\ndescription: " + "a" * 400 + "\n---\nBody.",
        ),
        (
            "indented-yaml",
            "---\nname: x\ndescription: d\n  continued\n---\nBody.",
        ),
        (
            "unbalanced-brackets",
            "---\nname: x\ndescription: d\ntriggers: [a, b\n---\nBody.",
        ),
        (
            "empty-trigger-list",
            "---\nname: x\ndescription: d\ntriggers: []\n---\nBody.",
        ),
        (
            "empty-trigger-item",
            "---\nname: x\ndescription: d\ntriggers: a, , b\n---\nBody.",
        ),
        (
            "too-many-triggers",
            "---\nname: x\ndescription: d\ntriggers: "
            + ", ".join(f"t{i}" for i in range(20))
            + "\n---\nBody.",
        ),
        (
            "invalid-tool-name",
            "---\nname: x\ndescription: d\ntools: desktop_observe; rm\n---\nBody.",
        ),
        (
            "unclosed-quote-description",
            '---\nname: x\ndescription: "oops\n---\nBody.',
        ),
        (
            "unclosed-quote-trigger",
            '---\nname: x\ndescription: d\ntriggers: ["a, b]\n---\nBody.',
        ),
        (
            "missing-key-separator",
            "---\nname: x\ndescription d\n---\nBody.",
        ),
    ],
)
def test_parse_rejects_malformed_front_matter(label: str, raw: str):
    with pytest.raises(skills.SkillError):
        skills.parse_skill_text(raw)


@pytest.mark.parametrize(
    "bad_name",
    [
        "Upper",
        "has space",
        "../escape",
        "has/slash",
        "has.dot",
        "-leading",
        "_leading",
        "a" * 65,
        "",
        "tab\tname",
    ],
)
def test_parse_rejects_unsafe_or_invalid_names(bad_name: str):
    raw = f"---\nname: {bad_name}\ndescription: Fine.\n---\nBody."
    with pytest.raises(skills.SkillError):
        skills.parse_skill_text(raw)


@pytest.mark.parametrize(
    ("char", "where"),
    [
        ("\u202e", "description"),  # right-to-left override
        ("\u202a", "body"),  # left-to-right embedding
        ("\u2066", "description"),  # left-to-right isolate
        ("\u200f", "body"),  # right-to-left mark
        ("\u061c", "description"),  # Arabic letter mark
        ("\x00", "body"),
        ("\x07", "description"),
        ("\r", "body"),  # normalized to newline, so use a bare vertical tab
    ],
)
def test_parse_rejects_control_and_bidi_characters(char: str, where: str):
    if char == "\r":
        char = "\x0b"  # vertical tab is still a Cc control character
    if where == "description":
        raw = f"---\nname: demo\ndescription: bad{char}text\n---\nBody."
    else:
        raw = f"---\nname: demo\ndescription: fine\n---\nBody{char}text."
    with pytest.raises(skills.SkillError):
        skills.parse_skill_text(raw)


def test_parse_rejects_non_string_and_oversized_text():
    with pytest.raises(skills.SkillError):
        skills.parse_skill_text(None)  # type: ignore[arg-type]
    huge = "---\nname: demo\ndescription: fine\n---\n" + "a" * skills.MAX_SKILL_BYTES
    with pytest.raises(skills.SkillError):
        skills.parse_skill_text(huge)


# ---------------------------------------------------------------------------
# Discovery, user overrides and layout
# ---------------------------------------------------------------------------


def test_user_skills_override_bundled_and_add_new(_isolated_user_skills: Path):
    user_dir = _isolated_user_skills
    _write_skill(
        user_dir,
        "web-research",
        description="Custom web research override.",
        body="# Custom research\n\nUse only the custom body.",
    )
    _write_skill(
        user_dir,
        "my-new-skill",
        description="A user supplied skill.",
        body="# New skill\n\nCustom instructions.",
    )

    items = {item["name"]: item for item in skills.list_skills()}
    assert items["web-research"]["description"] == "Custom web research override."
    assert skills.load_skill("web-research") == (
        "# Custom research\n\nUse only the custom body."
    )
    assert items["my-new-skill"]["description"] == "A user supplied skill."
    assert skills.load_skill("my-new-skill") == "# New skill\n\nCustom instructions."
    # Other bundled skills are still present.
    assert "window-triage" in items
    # Loading normalizes case and surrounding whitespace.
    assert skills.load_skill("  WEB-RESEARCH ") == (
        "# Custom research\n\nUse only the custom body."
    )


def test_invalid_user_file_does_not_shadow_valid_bundled(_isolated_user_skills: Path):
    user_dir = _isolated_user_skills
    user_dir.mkdir(parents=True, exist_ok=True)
    bad = user_dir / "web-research.md"
    bad.write_text(
        "---\nname: web-research\ndescription: bad\u202eoverride\n---\n# Bad\n",
        encoding="utf-8",
    )

    items = {item["name"]: item for item in skills.list_skills()}
    assert "web-research" in items
    assert "\u202e" not in items["web-research"]["description"]
    body = skills.load_skill("web-research")
    assert body is not None and "bad" not in body.lower()


def test_user_skill_directory_layout_and_name_must_match(
    _isolated_user_skills: Path,
):
    user_dir = _isolated_user_skills
    user_dir.mkdir(parents=True, exist_ok=True)

    folder = user_dir / "folder-skill"
    folder.mkdir()
    (folder / "SKILL.md").write_text(
        _skill_text("folder-skill", body="# Folder skill\n\nLoaded from SKILL.md."),
        encoding="utf-8",
    )
    # Front matter name must match the file/directory name.
    _write_skill(user_dir, "alias-file", front_name="other-name")
    mismatch_folder = user_dir / "mismatch-folder"
    mismatch_folder.mkdir()
    (mismatch_folder / "SKILL.md").write_text(
        _skill_text("mismatch-folder", front_name="different-name"),
        encoding="utf-8",
    )
    # Unsafe file names are ignored even if their front matter is valid.
    for unsafe in ("has space.md", ".hidden.md", "..evil.md", "UPPER.md"):
        (user_dir / unsafe).write_text(
            _skill_text("has-space", front_name="has-space"), encoding="utf-8"
        )

    names = {item["name"] for item in skills.list_skills()}
    assert "folder-skill" in names
    assert skills.load_skill("folder-skill") == "# Folder skill\n\nLoaded from SKILL.md."
    assert "other-name" not in names
    assert "alias-file" not in names
    assert "different-name" not in names
    assert "mismatch-folder" not in names
    assert "has-space" not in names
    assert "hidden" not in names


# ---------------------------------------------------------------------------
# Caps: bytes, total size, counts
# ---------------------------------------------------------------------------


def test_oversized_and_invalid_utf8_skill_files_are_skipped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _isolated_user_skills: Path,
):
    _empty_bundled(tmp_path, monkeypatch)
    user_dir = _isolated_user_skills
    _write_skill(user_dir, "small", body="# Small\n\nFits.")
    big = user_dir / "too-big.md"
    big.write_text(
        _skill_text("too-big", body="# Big\n\n" + "a" * skills.MAX_SKILL_BYTES),
        encoding="utf-8",
    )
    assert big.stat().st_size > skills.MAX_SKILL_BYTES
    (user_dir / "bad-utf8.md").write_bytes(b"---\nname: bad-utf8\ndescription: \xff\n---\nBody")

    names = [item["name"] for item in skills.list_skills()]
    assert names == ["small"]
    assert skills.load_skill("too-big") is None
    assert skills.load_skill("bad-utf8") is None


def test_skill_count_cap_is_enforced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _isolated_user_skills: Path,
):
    _empty_bundled(tmp_path, monkeypatch)
    monkeypatch.setattr(skills, "MAX_SKILLS", 3)
    for index in range(6):
        _write_skill(_isolated_user_skills, f"skill-{index}", body=f"# Skill {index}\n\nBody.")

    names = [item["name"] for item in skills.list_skills()]
    assert names == ["skill-0", "skill-1", "skill-2"]


def test_total_size_cap_is_enforced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _isolated_user_skills: Path,
):
    _empty_bundled(tmp_path, monkeypatch)
    paths = [
        _write_skill(_isolated_user_skills, f"skill-{index}", body=f"# Skill {index}\n\nBody.")
        for index in range(4)
    ]
    sizes = [path.stat().st_size for path in paths]
    monkeypatch.setattr(skills, "MAX_TOTAL_BYTES", sizes[0] + sizes[1] + 5)

    names = [item["name"] for item in skills.list_skills()]
    assert names == ["skill-0", "skill-1"]
    assert skills.load_skill("skill-2") is None


# ---------------------------------------------------------------------------
# Traversal, unsafe names and symlinks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_name",
    [
        "../web-research",
        "..",
        "web-research/../../secret",
        "web-research\\secret",
        "web research",
        ".hidden",
        "UPPER*",
        "web\x00-research",
        "a" * 65,
        "",
    ],
)
def test_load_skill_rejects_traversal_and_unsafe_names(bad_name: str):
    assert skills.load_skill(bad_name) is None
    assert skills.get_skill(bad_name) is None


def test_load_skill_rejects_non_string_names():
    assert skills.load_skill(None) is None  # type: ignore[arg-type]
    assert skills.load_skill(123) is None  # type: ignore[arg-type]
    assert skills.get_skill(object()) is None  # type: ignore[arg-type]


def test_symlinked_skill_file_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _isolated_user_skills: Path,
):
    _empty_bundled(tmp_path, monkeypatch)
    user_dir = _isolated_user_skills
    user_dir.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir()

    # The target name matches the link name so following it would load.
    _write_skill(outside, "linked-file", body="# Linked file\n\nShould not load.")
    if not _symlink(outside / "linked-file.md", user_dir / "linked-file.md"):
        pytest.skip("symlink creation is not permitted on this system")

    assert skills.list_skills() == []
    assert skills.load_skill("linked-file") is None


def test_linked_skill_directory_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _isolated_user_skills: Path,
):
    _empty_bundled(tmp_path, monkeypatch)
    user_dir = _isolated_user_skills
    user_dir.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside"
    linked_dir = outside / "linked-dir"
    linked_dir.mkdir(parents=True)
    (linked_dir / "SKILL.md").write_text(
        _skill_text("linked-dir", body="# Linked dir\n\nShould not load."),
        encoding="utf-8",
    )

    if not _dir_link(linked_dir, user_dir / "linked-dir"):
        pytest.skip("directory link creation is not permitted on this system")

    assert skills.list_skills() == []
    assert skills.load_skill("linked-dir") is None


def test_linked_user_skills_root_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _empty_bundled(tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    outside.mkdir()
    _write_skill(outside, "linked-root-skill", body="# Outside\n\nShould not load.")
    root_link = tmp_path / "root-link"

    if not _dir_link(outside, root_link):
        pytest.skip("directory link creation is not permitted on this system")

    monkeypatch.setenv("AIRDRIVE_SKILLS_DIR", str(root_link))
    assert skills.list_skills() == []
    assert skills.load_skill("linked-root-skill") is None
