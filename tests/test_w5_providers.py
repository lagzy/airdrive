"""Tests for Windows CLI trust (SID/DACL) and the Claude Code CLI provider."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from airdrive.core import trust
from airdrive.core.config import Config, ConfigError
from airdrive.core.providers import VENDORS, get_provider
from airdrive.core.providers import chatgpt
from airdrive.core.providers import claude_code as cc
from airdrive.core.providers.base import ProviderError
from airdrive.core.types import Frame, Message

USER_SID = "S-1-5-21-1111111111-2222222222-3333333333-1001"
FOREIGN_SID = "S-1-5-21-9999999999-8888888888-7777777777-1001"
EVERYONE_SID = "S-1-1-0"


# ------------------------------------------------------------------ Win32 trust
def test_acl_policy_trusted_owners_and_principals():
    acl = trust.acl_trusted
    assert acl(USER_SID, USER_SID, True, []) is True
    assert acl("S-1-5-18", USER_SID, True, []) is True  # Local System
    assert acl("S-1-5-32-544", USER_SID, True, []) is True  # Administrators
    assert acl(FOREIGN_SID, USER_SID, True, []) is False
    assert acl(EVERYONE_SID, USER_SID, True, []) is False
    assert acl(None, USER_SID, True, []) is False
    assert acl("", USER_SID, True, []) is False


def test_acl_policy_fails_closed_on_null_dacl():
    assert trust.acl_trusted(USER_SID, USER_SID, False, []) is False
    # A missing DACL fails even with otherwise trusted entries.
    assert trust.acl_trusted(USER_SID, USER_SID, False, [(0, 0x0002, USER_SID)]) is False


def test_acl_policy_rejects_untrusted_write_and_accepts_read_or_deny():
    trusted_owner = USER_SID
    # Everyone may read but not write.
    assert trust.acl_trusted(trusted_owner, USER_SID, True, [(0, 0x00120089, EVERYONE_SID)]) is True
    for mask in (0x0002, 0x0004, 0x00010000, 0x00040000, 0x00080000, 0x10000000, 0x40000000):
        assert trust.acl_trusted(trusted_owner, USER_SID, True, [(0, mask, EVERYONE_SID)]) is False
        assert trust.acl_trusted(trusted_owner, USER_SID, True, [(0, mask, FOREIGN_SID)]) is False
        assert trust.acl_trusted(trusted_owner, USER_SID, True, [(0, mask, USER_SID)]) is True
        assert trust.acl_trusted(trusted_owner, USER_SID, True, [(0, mask, "S-1-5-18")]) is True
        assert trust.acl_trusted(trusted_owner, USER_SID, True, [(0, mask, "S-1-5-32-544")]) is True
    # A deny ACE is ignored (it cannot grant access), and audit/label ACEs are not access grants.
    assert trust.acl_trusted(trusted_owner, USER_SID, True, [(1, 0x40000000, EVERYONE_SID)]) is True
    assert trust.acl_trusted(trusted_owner, USER_SID, True, [(2, 0x40000000, EVERYONE_SID)]) is True
    # CREATOR OWNER (inherited from user folders) grants write to the object's
    # owner, which is already trusted here; it never rescues an untrusted owner.
    assert trust.acl_trusted(trusted_owner, USER_SID, True, [(0, 0x001F01FF, trust.CREATOR_OWNER_SID)]) is True
    assert trust.acl_trusted(FOREIGN_SID, USER_SID, True, [(0, 0x001F01FF, trust.CREATOR_OWNER_SID)]) is False
    # Malformed/unknown ACE types and a write ACE with no SID fail closed.
    assert trust.acl_trusted(trusted_owner, USER_SID, True, [(99, 0, USER_SID)]) is False
    assert trust.acl_trusted(trusted_owner, USER_SID, True, [(0, 0x0002, None)]) is False
    # One bad ACE among good ones still rejects.
    assert (
        trust.acl_trusted(
            trusted_owner,
            USER_SID,
            True,
            [(0, 0x0002, USER_SID), (0, 0x0004, FOREIGN_SID), (0, 0x00100000, EVERYONE_SID)],
        )
        is False
    )


def test_ace_sid_offsets():
    assert trust.ace_sid_offset(0) == 8
    assert trust.ace_sid_offset(5) == 12
    assert trust.ace_sid_offset(5, 1) == 28
    assert trust.ace_sid_offset(5, 2) == 28
    assert trust.ace_sid_offset(11, 3) == 44


def test_checks_available_can_fail_closed(monkeypatch):
    monkeypatch.setattr(trust, "_current_user_sid", lambda: USER_SID)
    assert trust.checks_available() is True
    monkeypatch.setattr(trust, "_current_user_sid", lambda: (_ for _ in ()).throw(OSError("no token")))
    assert trust.checks_available() is False


def test_safe_acl_fails_closed_when_apis_unavailable(monkeypatch, tmp_path):
    def boom():
        raise OSError("no advapi32")

    monkeypatch.setattr(trust, "_apis", boom)
    assert trust.safe_acl(tmp_path) is False
    assert trust.safe_acl(Path(tmp_path) / "missing") is False


def test_ownership_issue_windows_requires_acl_checks(monkeypatch):
    fake_os = SimpleNamespace(name="nt", path=os.path, pathsep=os.pathsep, environ={}, getcwd=os.getcwd)
    monkeypatch.setattr(chatgpt, "os", fake_os)
    monkeypatch.setattr(chatgpt.trust, "checks_available", lambda: False)
    issue = chatgpt.ownership_issue()
    assert issue and "ownership" in issue.lower()
    monkeypatch.setattr(chatgpt.trust, "checks_available", lambda: True)
    assert chatgpt.ownership_issue() is None


def test_find_codex_finds_exe_on_windows(monkeypatch, tmp_path):
    exe = tmp_path / "codex.exe"
    exe.write_bytes(b"")
    fake_os = SimpleNamespace(name="nt", path=os.path, pathsep=os.pathsep, environ={}, getcwd=os.getcwd)
    monkeypatch.setattr(chatgpt, "os", fake_os)
    monkeypatch.setattr(chatgpt, "ownership_issue", lambda: None)
    monkeypatch.setattr(chatgpt, "_candidate_dirs", lambda home, env=None: [str(tmp_path)])
    monkeypatch.setattr(chatgpt, "_safe_owner", lambda p: True)
    monkeypatch.setattr(
        chatgpt,
        "trusted_executable",
        lambda p: str(p) if str(p).endswith(".exe") and Path(p).exists() else None,
    )
    assert chatgpt.find_codex(None, env={"PATH": ""}, home=tmp_path) == str(exe)


def test_find_codex_prefers_trusted_install_dir_then_path(monkeypatch, tmp_path):
    home = tmp_path / "home"
    install = home / ".local/bin"
    install.mkdir(parents=True)
    installed = install / "codex"
    installed.write_bytes(b"")
    other_dir = tmp_path / "pathbin"
    other_dir.mkdir()
    other = other_dir / "codex"
    other.write_bytes(b"")
    fake_os = SimpleNamespace(name="posix", path=os.path, pathsep=os.pathsep, environ={}, getcwd=os.getcwd)
    monkeypatch.setattr(chatgpt, "os", fake_os)
    monkeypatch.setattr(chatgpt, "ownership_issue", lambda: None)
    monkeypatch.setattr(chatgpt, "_safe_owner", lambda p: True)
    monkeypatch.setattr(chatgpt, "trusted_executable", lambda p: str(p) if Path(p).exists() else None)
    assert chatgpt.find_codex(None, env={"PATH": str(other_dir)}, home=home) == str(installed)
    # An explicit relative path is never resolved, and an untrusted explicit path is not replaced.
    assert chatgpt.find_codex(SimpleNamespace(codex_bin="codex"), env={}, home=home) is None
    assert chatgpt.find_codex(None, env={"AIRDRIVE_CODEX_BIN": str(installed)}, home=home) == str(installed)


def test_windows_candidate_dirs_include_codex_native_bin(monkeypatch, tmp_path):
    fake_os = SimpleNamespace(name="nt", path=os.path, pathsep=os.pathsep, environ={}, getcwd=os.getcwd)
    monkeypatch.setattr(chatgpt, "os", fake_os)
    appdata = tmp_path / "Roaming"
    dirs = chatgpt._candidate_dirs(tmp_path, {"APPDATA": str(appdata)})
    expected = (
        appdata
        / "npm"
        / "node_modules"
        / "@openai"
        / "codex"
        / "node_modules"
        / "@openai"
        / "codex-win32-x64"
        / "vendor"
        / "x86_64-pc-windows-msvc"
        / "bin"
    )
    assert dirs[0] == str(expected)


def test_trusted_executable_requires_exe_suffix_on_windows(monkeypatch, tmp_path):
    fake_os = SimpleNamespace(name="nt", path=os.path, pathsep=os.pathsep, environ={}, getcwd=os.getcwd)
    monkeypatch.setattr(chatgpt, "os", fake_os)
    plain = tmp_path / "codex"
    plain.write_bytes(b"")
    assert chatgpt.trusted_executable(plain) is None
    # The absolute-only rule holds too.
    assert chatgpt.trusted_executable("relative/codex.exe") is None


# ------------------------------------------------------------------ Claude env/argv
def test_claude_child_env_scrubs_keys_and_keeps_paths():
    env = cc.child_env(
        {
            "PATH": "/bin",
            "HOME": "/h",
            "SYSTEMROOT": "C:" + "\\Windows",
            "USERPROFILE": "C:" + "\\Users" + "\\u",
            "CLAUDE_CONFIG_DIR": "/h/.claude",
            "ANTHROPIC_API_KEY": "sk-ant-secret",
            "ANTHROPIC_AUTH_TOKEN": "tok",
            "ANTHROPIC_BASE_URL": "https://evil.example",
            "OPENAI_API_KEY": "sk-openai",
            "GEMINI_API_KEY": "AIza-secret",
            "AWS_SECRET_ACCESS_KEY": "aws-secret",
            "FOO": "1",
        }
    )
    assert env["PATH"] == "/bin" and env["HOME"] == "/h"
    assert env["SYSTEMROOT"].endswith("Windows") and env["USERPROFILE"].endswith("u")
    assert env["CLAUDE_CONFIG_DIR"] == "/h/.claude"
    assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    for name in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "FOO",
    ):
        assert name not in env


def test_claude_find_executable_uses_explicit_and_candidate_folders(monkeypatch, tmp_path):
    monkeypatch.setattr(cc, "ownership_issue", lambda: None)
    monkeypatch.setattr(cc, "trusted_executable", lambda p: str(p) if Path(str(p)).is_absolute() else None)
    exe = tmp_path / "claude"
    config = SimpleNamespace(claude_bin=str(exe))
    assert cc.find_claude(config, env={}, home=tmp_path) == str(exe)
    assert cc.find_claude(SimpleNamespace(claude_bin="claude"), env={}, home=tmp_path) is None
    assert cc.find_claude(None, env={"AIRDRIVE_CLAUDE_BIN": str(exe)}, home=tmp_path) == str(exe)
    assert cc.find_claude(None, env={"AIRDRIVE_CLAUDE_BIN": "claude"}, home=tmp_path) is None

    # Windows installers name the binary claude.exe.
    win_exe = tmp_path / "claude.exe"
    win_exe.write_bytes(b"")
    fake_os = SimpleNamespace(name="nt", path=os.path, pathsep=os.pathsep, environ={}, getcwd=os.getcwd)
    monkeypatch.setattr(cc, "os", fake_os)
    monkeypatch.setattr(cc, "_candidate_dirs", lambda home: [str(tmp_path)])
    monkeypatch.setattr(
        cc,
        "trusted_executable",
        lambda p: str(p) if str(p).endswith(".exe") and Path(p).exists() else None,
    )
    assert cc.find_claude(None, env={"PATH": ""}, home=tmp_path) == str(win_exe)


def test_claude_provider_locate_uses_trusted_claude_bin(monkeypatch, tmp_path):
    exe = tmp_path / "claude"
    exe.write_bytes(b"")
    monkeypatch.setattr(cc, "trusted_executable", lambda p: str(p) if str(p) == str(exe) else None)
    prov = cc.ClaudeCodeProvider("sonnet", claude_bin=str(exe))
    assert prov._locate() == str(exe)
    assert cc.ClaudeCodeProvider("sonnet", claude_bin="relative/claude")._locate() is None


def test_claude_argv_is_locked_down():
    argv = cc.build_argv("/x/claude", "sonnet", "stay brief")
    assert argv[:2] == ["/x/claude", "-p"]
    assert "--tools" in argv and argv[argv.index("--tools") + 1] == ""
    assert "--strict-mcp-config" in argv
    assert "--disable-slash-commands" in argv
    assert "--no-session-persistence" in argv
    assert argv[argv.index("--model") + 1] == "sonnet"
    assert argv[argv.index("--system-prompt") + 1] == "stay brief"
    assert "--input-format" in argv and argv[argv.index("--input-format") + 1] == "stream-json"
    assert "--output-format" in argv and argv[argv.index("--output-format") + 1] == "stream-json"
    default = cc.build_argv("/x/claude", "", "")
    assert "--model" not in default and "--system-prompt" not in default


def test_claude_user_message_has_image_block_and_prompt_split():
    frame = Frame(jpeg=b"\xff\xd8abc", width=10, height=10, t=0.0)
    msg = json.loads(cc.user_message_line("look", [frame]))
    content = msg["message"]["content"]
    assert [b["type"] for b in content] == ["text", "image"]
    assert content[0]["text"] == "look"
    source = content[1]["source"]
    assert source["type"] == "base64" and source["media_type"] == "image/jpeg"
    assert base64.b64decode(source["data"]) == b"\xff\xd8abc"
    system, text = cc.build_prompt(
        [Message("system", "rules"), Message("user", "one"), Message("assistant", "two")]
    )
    assert system == "rules" and "[user]\none" in text and "[assistant]\ntwo" in text


def test_claude_delta_text_and_error_cleaning():
    ev = {
        "type": "stream_event",
        "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "click 1 2\n"}},
    }
    assert cc.delta_text(ev) == "click 1 2\n"
    assert cc.delta_text({"type": "assistant"}) == ""
    assert cc._clean_error({"error": {"message": "\x1b[31moops\x1b[0m\n again"}}) == "oops again"
    assert len(cc._clean_error("x" * 1000)) == cc._MAX_ERROR_CHARS
    hinted = cc._result_error({"type": "result", "is_error": True, "result": "not logged in"})
    assert "not logged in" in hinted and cc.SIGN_IN_HINT in hinted


def test_claude_vendor_registration_and_display():
    assert VENDORS["claudecode"] == "claude_code"
    assert VENDORS["claude-code"] == "claude_code"
    assert VENDORS["claude-plan"] == "claude_code"
    assert VENDORS["claude"] == "anthropic"  # API provider stays separate
    p = get_provider("claudecode:sonnet", Config())
    assert isinstance(p, cc.ClaudeCodeProvider)
    assert p.name == "claudecode:sonnet" and p.model == "sonnet"
    assert p.supports_images is True and p.supports_audio_in is False
    assert p.coordinate_space == "pixels"
    default = get_provider("claudecode:", Config())
    assert default.model == "" and default.name == "claudecode:default"
    with pytest.raises(ConfigError):
        get_provider("anthropic", Config())


# ------------------------------------------------------------------ fake CLI stream
def _write_fake(tmp_path: Path, body: str) -> Path:
    script = tmp_path / "claude_fake.py"
    script.write_text(body, encoding="utf-8")
    return script


def _provider_for(
    monkeypatch,
    script: Path,
    *args: str,
    timeout: float = 10.0,
    env: dict[str, str] | None = None,
) -> cc.ClaudeCodeProvider:
    monkeypatch.setattr(cc, "find_claude", lambda *a, **k: sys.executable)
    monkeypatch.setattr(
        cc,
        "build_argv",
        lambda _exe, _model, _system: [sys.executable, str(script), *args],
    )
    return cc.ClaudeCodeProvider("sonnet", turn_timeout_s=timeout, env=env)


async def _collect(provider: cc.ClaudeCodeProvider, images=(), messages=None) -> str:
    out: list[str] = []
    msgs = messages or [Message("system", "rules"), Message("user", "do the thing")]
    async for chunk in provider.stream(msgs, images=images):
        out.append(chunk)
    return "".join(out)


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        k.OpenProcess.restype = ctypes.c_void_p
        k.CloseHandle.argtypes = [ctypes.c_void_p]
        k.CloseHandle.restype = ctypes.c_int
        handle = k.OpenProcess(0x1000, 0, int(pid))
        if not handle:
            return False
        k.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_dead(pid: int, timeout: float = 2.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


def test_claude_streams_partial_deltas_and_scrubs_child_env(monkeypatch, tmp_path):
    record = tmp_path / "record.json"
    events = [
        {
            "type": "stream_event",
            "event": {
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": "click 5 6\n"},
            },
        },
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "click 5 6\n"}]}},
        {
            "type": "result",
            "is_error": False,
            "result": "click 5 6\n",
            "usage": {"input_tokens": 10, "output_tokens": 2},
        },
    ]
    script = _write_fake(
        tmp_path,
        "import json, os, sys\n"
        f"record = {str(record)!r}\n"
        "raw = sys.stdin.read()\n"
        "with open(record, 'w', encoding='utf-8') as f:\n"
        "    json.dump({'stdin': raw, 'cwd': os.getcwd(), 'env': dict(os.environ)}, f)\n"
        f"for event in {events!r}:\n"
        "    print(json.dumps(event), flush=True)\n",
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-supersecret123456")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-supersecret123456")
    prov = _provider_for(monkeypatch, script)
    frame = Frame(jpeg=b"\xff\xd8abc", width=10, height=10, t=0.0)
    out = asyncio.run(_collect(prov, images=[frame]))
    assert out == "click 5 6\n"  # result text was not duplicated after partial stream
    assert prov.timing.input_tokens == 10 and prov.timing.output_tokens == 2

    data = json.loads(record.read_text(encoding="utf-8"))
    sent = json.loads(data["stdin"])
    assert sent["message"]["role"] == "user"
    content = sent["message"]["content"]
    assert content[0] == {"type": "text", "text": "do the thing"}
    assert content[1]["type"] == "image"
    assert base64.b64decode(content[1]["source"]["data"]) == b"\xff\xd8abc"
    assert Path(data["cwd"]).name.startswith("airdrive-claude-")
    assert not Path(data["cwd"]).exists()  # empty per-turn folder is removed
    child = data["env"]
    assert "ANTHROPIC_API_KEY" not in child and "OPENAI_API_KEY" not in child
    assert "supersecret" not in json.dumps(child)
    assert child.get("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC") == "1"


def test_claude_streams_final_result_without_partial_events(monkeypatch, tmp_path):
    events = [
        {
            "type": "result",
            "is_error": False,
            "result": "press alt+f4\n",
            "usage": {"input_tokens": 3, "output_tokens": 4},
        }
    ]
    script = _write_fake(
        tmp_path,
        "import json, sys\nsys.stdin.read()\n"
        f"for event in {events!r}:\n    print(json.dumps(event), flush=True)\n",
    )
    prov = _provider_for(monkeypatch, script)
    assert asyncio.run(_collect(prov)) == "press alt+f4\n"
    assert prov.timing.input_tokens == 3 and prov.timing.output_tokens == 4


def test_claude_error_result_maps_safely(monkeypatch, tmp_path):
    script = _write_fake(
        tmp_path,
        "import json, sys\nsys.stdin.read()\n"
        "print(json.dumps({'type': 'result', 'is_error': True, "
        "'result': 'You are not logged in. Run /login.'}), flush=True)\n",
    )
    prov = _provider_for(monkeypatch, script)
    with pytest.raises(ProviderError) as exc:
        asyncio.run(_collect(prov))
    text = str(exc.value)
    assert "not logged in" in text and cc.SIGN_IN_HINT in text


def test_claude_error_event_maps_safely(monkeypatch, tmp_path):
    script = _write_fake(
        tmp_path,
        "import json, sys\nsys.stdin.read()\n"
        "print(json.dumps({'type': 'error', 'error': {'type': 'authentication_error', "
        "'message': 'OAuth token has expired'}}), flush=True)\n",
    )
    prov = _provider_for(monkeypatch, script)
    with pytest.raises(ProviderError) as exc:
        asyncio.run(_collect(prov))
    text = str(exc.value)
    assert "OAuth token has expired" in text and cc.SIGN_IN_HINT in text


def test_claude_nonzero_exit_reports_stderr_and_redacts_secrets(monkeypatch, tmp_path):
    script = _write_fake(
        tmp_path,
        "import sys\n"
        "sys.stderr.write('fatal: auth failed with key sk-ant-api03-abcdefghijk123456\\n')\n"
        "sys.exit(3)\n",
    )
    prov = _provider_for(monkeypatch, script)
    with pytest.raises(ProviderError) as exc:
        asyncio.run(_collect(prov))
    text = str(exc.value)
    assert "Claude CLI exited with 3" in text and "fatal" in text
    assert "abcdefghijk123456" not in text and "[redacted]" in text
    assert cc.SIGN_IN_HINT in text


def test_claude_missing_cli_reports_install_hint(monkeypatch):
    monkeypatch.setattr(cc, "ownership_issue", lambda: None)
    monkeypatch.setattr(cc, "find_claude", lambda *a, **k: None)
    prov = cc.ClaudeCodeProvider("sonnet")
    with pytest.raises(ProviderError) as exc:
        asyncio.run(_collect(prov))
    assert "trusted Claude Code CLI" in str(exc.value)


def test_claude_timeout_kills_child(monkeypatch, tmp_path):
    pid_file = tmp_path / "pid.txt"
    script = _write_fake(
        tmp_path,
        "import sys, time\n"
        "with open(sys.argv[1], 'w', encoding='utf-8') as f:\n"
        "    f.write(str(__import__('os').getpid()))\n"
        "time.sleep(5)\n",
    )
    prov = _provider_for(monkeypatch, script, str(pid_file), timeout=0.6)
    start = time.monotonic()
    with pytest.raises(ProviderError, match="took longer than"):
        asyncio.run(_collect(prov))
    elapsed = time.monotonic() - start
    assert elapsed < 3.5
    if pid_file.exists():
        assert _wait_dead(int(pid_file.read_text(encoding="utf-8").strip()))


def test_claude_cancel_kills_child(monkeypatch, tmp_path):
    pid_file = tmp_path / "pid.txt"
    event = {
        "type": "stream_event",
        "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "click 1 2\n"}},
    }
    script = _write_fake(
        tmp_path,
        "import json, os, sys, time\n"
        "with open(sys.argv[1], 'w', encoding='utf-8') as f:\n"
        "    f.write(str(os.getpid()))\n"
        f"print(json.dumps({event!r}), flush=True)\n"
        "time.sleep(5)\n",
    )
    prov = _provider_for(monkeypatch, script, str(pid_file), timeout=10.0)

    async def go():
        gen = prov.stream([Message("user", "go")])
        first = await gen.__anext__()
        await gen.aclose()
        return first

    start = time.monotonic()
    first = asyncio.run(go())
    elapsed = time.monotonic() - start
    assert first == "click 1 2\n"
    assert elapsed < 3.5
    assert pid_file.exists()
    assert _wait_dead(int(pid_file.read_text(encoding="utf-8").strip()))


def test_claude_task_cancellation_kills_child(monkeypatch, tmp_path):
    pid_file = tmp_path / "pid.txt"
    event = {
        "type": "stream_event",
        "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "click 1 2\n"}},
    }
    script = _write_fake(
        tmp_path,
        "import json, os, sys, time\n"
        "with open(sys.argv[1], 'w', encoding='utf-8') as f:\n"
        "    f.write(str(os.getpid()))\n"
        f"print(json.dumps({event!r}), flush=True)\n"
        "time.sleep(5)\n",
    )
    prov = _provider_for(monkeypatch, script, str(pid_file), timeout=10.0)

    async def go():
        task = asyncio.create_task(_collect(prov))
        for _ in range(200):
            if pid_file.exists():
                break
            await asyncio.sleep(0.01)
        assert pid_file.exists()
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        start = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return pid, time.monotonic() - start

    pid, elapsed = asyncio.run(go())
    assert elapsed < 3.5
    assert _wait_dead(pid)
