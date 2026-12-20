"""W5 integration tests: Pi skill/memory tools and prompt injection."""

from __future__ import annotations

import asyncio
import json

import pytest

from airdrive import pi_harness, pi_tools, skills, user_memory


def _host(tmp_path, *, mode="drive"):
    host = object.__new__(pi_tools.PiToolHost)
    host.mode = mode
    host.guide = mode == "guide"
    host.dry_run = mode == "dry-run"
    host.live = mode == "drive"
    host.mutated = False
    host._dry_text = lambda text: "(dry-run) " + text
    return host


def test_desktop_skill_lists_and_loads_bundled_skills():
    host = _host(None)
    listing = asyncio.run(host.desktop_skill({}))
    assert listing["isError"] is False
    assert "web-research" in listing["details"]["skills"]
    assert "desktop_skill(name=...)" in listing["text"]

    loaded = asyncio.run(host.desktop_skill({"name": "web-research"}))
    assert loaded["isError"] is False
    assert loaded["details"]["name"] == "web-research"
    assert loaded["details"]["chars"] > 50
    assert loaded["details"]["chars"] == len(skills.load_skill("web-research"))

    with pytest.raises(pi_tools.ToolError):
        asyncio.run(host.desktop_skill({"name": "../escape"}))


def test_desktop_memory_roundtrip_and_guards(tmp_path, monkeypatch):
    monkeypatch.setenv("AIRDRIVE_MEMORY_PATH", str(tmp_path / "memory.md"))
    host = _host(tmp_path)

    empty = asyncio.run(host.desktop_memory({"action": "list"}))
    assert "Memory is empty" in empty["text"]
    assert host.mutated is False

    added = asyncio.run(host.desktop_memory({"action": "add", "text": "Prefer concise answers"}))
    assert host.mutated is True
    assert "Prefer concise answers" in added["text"]
    assert user_memory.list_entries() == ["Prefer concise answers"]

    pinned = asyncio.run(
        host.desktop_memory({"action": "add", "text": "Always confirm sends", "pinned": True})
    )
    assert "Pinned anchors" in pinned["text"]
    assert pinned["details"]["pinned"] == ["Always confirm sends"]

    forgotten = asyncio.run(host.desktop_memory({"action": "forget", "target": "Prefer concise answers"}))
    assert user_memory.list_entries() == []
    assert "Always confirm sends" in forgotten["text"]

    with pytest.raises(pi_tools.ToolError):
        asyncio.run(host.desktop_memory({"action": "add", "text": "password=hunter2"}))
    with pytest.raises(pi_tools.ToolError):
        asyncio.run(host.desktop_memory({"action": "add"}))

    # Guide can read but never mutate; Dry-run simulates without writing.
    guide = _host(tmp_path, mode="guide")
    assert "Pinned anchors" in asyncio.run(guide.desktop_memory({"action": "list"}))["text"]
    with pytest.raises(pi_tools.ToolError):
        asyncio.run(guide.desktop_memory({"action": "add", "text": "x"}))
    dry = _host(tmp_path, mode="dry-run")
    dry_result = asyncio.run(dry.desktop_memory({"action": "add", "text": "dry only"}))
    assert "Would add" in dry_result["text"]
    assert user_memory.list_entries() == []


def test_pi_prompt_includes_skills_and_memory(tmp_path, monkeypatch):
    monkeypatch.setenv("AIRDRIVE_MEMORY_PATH", str(tmp_path / "memory.md"))
    user_memory.add_memory("User prefers metric units", pinned=True)
    harness = object.__new__(pi_harness.PiHarness)
    harness.mode = "drive"
    harness.max_seconds = 0
    harness.custom_instructions = ""
    harness.engine = type("E", (), {"_recent_tasks": []})()
    prompt = harness._compose_prompt("what is on screen?", None, scene_lines=[])
    assert "Skills (load on demand" in prompt
    assert "web-research" in prompt
    assert "Long-term user memory" in prompt
    assert "User prefers metric units" in prompt
    assert "non-authoritative reference data" in prompt
    assert "User request:" in prompt
