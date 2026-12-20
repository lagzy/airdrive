"""Claude plan provider: plans through the user's own Claude Code CLI.

`claudecode:` runs the Claude Code CLI the user already installed and signed in
with (`claude auth login`), so people with a Claude subscription can run
AirDrive without an API key. One non-interactive `claude -p` turn is driven
with stream-json input and output; the screenshot travels as a base64 image
block on stdin.

What AirDrive does and does not do here:

- It finds `claude` in the usual install folders, then absolute PATH folders
  (never empty, relative or current-folder entries), or takes an absolute
  `claude_bin` / AIRDRIVE_CLAUDE_BIN. The file and its folder must pass the
  same ownership/ACL trust check as the Codex provider. It never installs or
  downloads it.
- It never reads, copies or forwards Claude credentials. The CLI signs in by
  itself. The child gets a trimmed environment with no API keys: an
  ANTHROPIC_API_KEY in it would make the CLI bill the API instead of the plan.
- Locked down: no tools, no MCP servers, no slash commands, no saved session,
  an empty working folder. The model only writes command lines as text, which
  go through the same LineParser, safety gate and mode as every other provider.
- One process per `stream()` call; the brain sends the full context each turn.
  A turn has a deadline, and cancellation or an error kills the child process.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec
from .chatgpt import _candidate_dirs, _path_dirs, ownership_issue, trusted_executable

SIGN_IN_HINT = "Run `claude auth login` in Terminal and sign in with your Claude account."
INSTALL_HINT = (
    "AirDrive could not find a trusted Claude Code CLI. Install it yourself (see docs.claude.com/claude-code), "
    "run `claude auth login`, or set AIRDRIVE_CLAUDE_BIN to its absolute path."
)
# Nothing the model could use to act on the machine.
LOCKDOWN_ARGS = ["--tools", "", "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"]
_ENV_NAMES = {
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TERM",
    "LANG",
    "LANGUAGE",
    "TZ",
    "TMPDIR",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "NODE_EXTRA_CA_CERTS",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "all_proxy",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "CLAUDE_CONFIG_DIR",
    "__CF_USER_TEXT_ENCODING",
    # Native Windows process startup, networking (Bun needs SYSTEMROOT) and the
    # Claude account lookup need these. They hold paths, not credentials.
    "APPDATA",
    "LOCALAPPDATA",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "SYSTEMROOT",
    "WINDIR",
    "TEMP",
    "TMP",
}
_API_KEY_PREFIXES = ("ANTHROPIC_", "OPENAI_", "GEMINI_")
_DEFAULT_TIMEOUT_S = 120.0
_MAX_ERROR_CHARS = 300
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_AUTH_HINT_RE = re.compile(
    r"\b(?:log(?:ged)?\s?in|login|log(?:ged)?\s?out|auth(?:entication|orization)?|sign\s?in|oauth|"
    r"unauthori[sz]ed|api[\s_-]?key|credential|token expired|not authenticated)\b",
    re.I,
)


def find_claude(config: Any = None, env: dict[str, str] | None = None, home: Path | None = None) -> str | None:
    """Absolute path to the user's Claude Code CLI, or None. Looks only; never installs.

    An explicit `claude_bin` / AIRDRIVE_CLAUDE_BIN must be an absolute path to
    a trusted executable, and nothing else is tried. Otherwise the usual
    install folders come first, then absolute PATH folders. Every candidate
    must pass `trusted_executable`."""
    if ownership_issue():
        return None
    env = os.environ if env is None else env
    explicit = (getattr(config, "claude_bin", "") or env.get("AIRDRIVE_CLAUDE_BIN") or "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        return trusted_executable(p) if p.is_absolute() else None
    seen: set[str] = set()
    names = ("claude.exe", "claude") if os.name == "nt" else ("claude",)
    for folder in [*_candidate_dirs(home or Path.home()), *_path_dirs(env)]:
        if folder in seen:
            continue
        seen.add(folder)
        for name in names:
            found = trusted_executable(Path(folder) / name)
            if found:
                return found
    return None


def child_env(env: dict[str, str] | None = None, home: Path | None = None) -> dict[str, str]:
    """A trimmed environment for Claude Code: paths and locale only, never a
    model provider key (Anthropic's included: it would switch the CLI to
    API-key billing and expose the key to a child process)."""
    src = os.environ if env is None else env
    out = {
        k: v
        for k, v in src.items()
        if k in _ENV_NAMES and not k.upper().startswith(_API_KEY_PREFIXES)
    }
    out["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    return out


def user_message_line(text: str, images: Sequence[Frame]) -> str:
    """One stream-json user message: a text block plus one base64 image block per frame."""
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for f in images:
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": f.mime,
                    "data": base64.b64encode(f.jpeg).decode("ascii"),
                },
            }
        )
    return json.dumps({"type": "user", "message": {"role": "user", "content": content}}, ensure_ascii=False)


def build_argv(claude: str, model: str, system: str) -> list[str]:
    argv = [
        claude,
        "-p",
        "--verbose",
        "--include-partial-messages",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        *LOCKDOWN_ARGS,
    ]
    if model and model != "default":
        argv += ["--model", model]
    if system:
        argv += ["--system-prompt", system]
    return argv


def build_prompt(messages: Sequence[Message]) -> tuple[str, str]:
    """(system prompt, one user message text) from the brain's messages."""
    system = "\n\n".join(m.content for m in messages if m.role == "system" and m.content)
    convo = [m for m in messages if m.role != "system" and m.content]
    if len(convo) == 1:
        text = convo[0].content
    else:
        text = "\n\n".join(f"[{m.role}]\n{m.content}" for m in convo)
    return system, text or "Look at the screen and choose the next commands."


def delta_text(event: dict) -> str:
    """The text of a streamed delta event, else ''."""
    if event.get("type") != "stream_event":
        return ""
    ev = event.get("event") or {}
    if ev.get("type") == "content_block_delta":
        d = ev.get("delta") or {}
        if d.get("type") == "text_delta":
            text = d.get("text")
            return text if isinstance(text, str) else ""
    return ""


def _clean_error(value: Any) -> str:
    """A CLI error in one short line, without control/ANSI sequences. Secrets
    are scrubbed by ProviderError; callers still never pass env or credentials."""
    for _ in range(4):
        if not isinstance(value, dict):
            break
        value = next((value[k] for k in ("message", "error", "result", "type") if value.get(k)), "")
    text = _ANSI_RE.sub("", str(value or ""))
    text = " ".join(text.split())
    return text[:_MAX_ERROR_CHARS]


def _with_auth_hint(message: str) -> str:
    return f"{message} {SIGN_IN_HINT}" if _AUTH_HINT_RE.search(message) else message


def _result_error(event: dict) -> str:
    raw = event.get("result") or event.get("error") or event.get("message") or event.get("subtype")
    message = _clean_error(raw) or "the Claude CLI reported an error"
    return _with_auth_hint(message)


async def _drain_stderr(stream: Any, limit: int = 8192) -> bytes:
    """Read stderr to EOF, keeping only a bounded tail so a noisy CLI cannot
    fill the pipe or the brain's memory."""
    tail = bytearray()
    try:
        while True:
            chunk = await stream.read(4096)
            if not chunk:
                break
            tail.extend(chunk)
            if len(tail) > limit:
                del tail[:-limit]
    except (OSError, ValueError):
        pass
    return bytes(tail)


async def _terminate(proc: Any) -> None:
    """Stop the CLI and reap it, bounded so cancellation cannot hang."""
    if proc is None or proc.returncode is not None:
        return
    try:
        proc.terminate()
    except (ProcessLookupError, OSError):
        pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=1.5)
        return
    except (asyncio.TimeoutError, asyncio.CancelledError, ProcessLookupError, OSError):
        pass
    if proc.returncode is None:
        try:
            proc.kill()
        except (ProcessLookupError, OSError):
            pass
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except (asyncio.TimeoutError, asyncio.CancelledError, ProcessLookupError, OSError):
            pass


class ClaudeCodeProvider:
    """Plans with the user's Claude plan through their own Claude Code CLI."""

    supports_images = True
    supports_audio_in = False
    coordinate_space = "pixels"

    def __init__(
        self,
        model: str = "",
        config: Any = None,
        *,
        claude_bin: str | None = None,
        argv: list[str] | None = None,
        turn_timeout_s: float | None = None,
        env: dict[str, str] | None = None,
        home: Path | None = None,
    ) -> None:
        self.model = "" if model in ("", "default") else model
        self.name = f"claudecode:{self.model or 'default'}"
        self._config = config
        self.claude_bin = claude_bin
        self._argv = argv
        self.env = env
        self.home = home
        if turn_timeout_s is None:
            configured = getattr(config, "claude_timeout_s", _DEFAULT_TIMEOUT_S) if config is not None else None
            turn_timeout_s = configured if isinstance(configured, (int, float)) and configured > 0 else _DEFAULT_TIMEOUT_S
        self.turn_timeout_s = float(turn_timeout_s or _DEFAULT_TIMEOUT_S)
        self.timing = StreamTiming()

    def _locate(self) -> str | None:
        if self.claude_bin:
            p = Path(self.claude_bin)
            return trusted_executable(p) if p.is_absolute() else None
        if self.env is None and self.home is None and not getattr(self._config, "claude_bin", ""):
            return find_claude()
        return find_claude(self._config, self.env, self.home)

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        claude = self._locate()
        if not claude:
            raise ProviderError(ownership_issue() or INSTALL_HINT)
        system, text = build_prompt(messages)
        argv = list(self._argv) if self._argv is not None else build_argv(claude, self.model, system)
        payload = user_message_line(text, images) + "\n"
        timeout_s = self.turn_timeout_s
        timeout_msg = f"the Claude Code turn took longer than {timeout_s:g} s"

        with tempfile.TemporaryDirectory(prefix="airdrive-claude-") as cwd:
            proc: Any = None
            stderr_task: asyncio.Task[bytes] | None = None
            try:
                kwargs: dict[str, Any] = {}
                if os.name != "nt":
                    kwargs["start_new_session"] = True
                child = child_env() if self.env is None and self.home is None else child_env(self.env, self.home)
                proc = await asyncio.create_subprocess_exec(
                    *argv,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=cwd,
                    env=child,
                    limit=16 * 1024 * 1024,
                    **kwargs,
                )
                assert proc.stdin and proc.stdout and proc.stderr
                stderr_task = asyncio.create_task(_drain_stderr(proc.stderr))
                self.timing.mark_headers()
                loop = asyncio.get_running_loop()
                deadline = loop.time() + timeout_s
                try:
                    async with asyncio.timeout(max(0.1, min(10.0, deadline - loop.time()))):
                        proc.stdin.write(payload.encode("utf-8"))
                        await proc.stdin.drain()
                        proc.stdin.close()
                except TimeoutError as exc:
                    raise ProviderError(timeout_msg) from exc
                except (BrokenPipeError, ConnectionResetError, OSError):
                    # The CLI exited before reading its input; the exit code
                    # and stderr below give the useful error.
                    pass

                streamed = False
                final = ""
                saw_result = False
                while True:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        raise ProviderError(timeout_msg)
                    try:
                        async with asyncio.timeout(remaining):
                            raw = await proc.stdout.readline()
                    except TimeoutError as exc:
                        raise ProviderError(timeout_msg) from exc
                    except (ValueError, asyncio.LimitOverrunError) as exc:
                        raise ProviderError("the Claude CLI sent a reply line that is too large to read") from exc
                    if not raw:
                        break
                    try:
                        ev = json.loads(raw)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        continue
                    if not isinstance(ev, dict):
                        continue
                    kind = ev.get("type")
                    if kind == "stream_event":
                        chunk = delta_text(ev)
                        if chunk:
                            streamed = True
                            self.timing.mark_token()
                            yield chunk
                    elif kind == "result":
                        saw_result = True
                        if ev.get("is_error"):
                            raise ProviderError(_result_error(ev))
                        result_text = ev.get("result")
                        final = result_text if isinstance(result_text, str) else ""
                        usage = ev.get("usage") or {}
                        if isinstance(usage, dict):
                            self.timing.input_tokens = usage.get("input_tokens")
                            self.timing.output_tokens = usage.get("output_tokens")
                    elif kind == "error":
                        raise ProviderError(_result_error(ev))

                try:
                    async with asyncio.timeout(max(2.0, min(10.0, timeout_s))):
                        code = await proc.wait()
                except TimeoutError as exc:
                    raise ProviderError("the Claude CLI did not exit after its reply") from exc

                stderr_tail = b""
                if stderr_task is not None:
                    try:
                        stderr_tail = await asyncio.wait_for(stderr_task, timeout=2.0)
                    except (asyncio.TimeoutError, asyncio.CancelledError):
                        stderr_task.cancel()
                if code != 0:
                    detail = _clean_error(stderr_tail.decode("utf-8", "replace"))
                    message = f"Claude CLI exited with {code}" + (f". {detail}" if detail else "")
                    raise ProviderError(_with_auth_hint(message))
                if not streamed and final:
                    self.timing.mark_token()
                    yield final
                elif not streamed and not final and not saw_result:
                    detail = _clean_error(stderr_tail.decode("utf-8", "replace"))
                    message = "the Claude CLI returned no reply" + (f": {detail}" if detail else "")
                    raise ProviderError(_with_auth_hint(message))
            finally:
                try:
                    await _terminate(proc)
                finally:
                    if stderr_task is not None:
                        if not stderr_task.done():
                            stderr_task.cancel()
                        with suppress(asyncio.CancelledError, Exception):
                            await stderr_task
                    self.timing.mark_done()


def create(model: str, config: Any = None) -> ClaudeCodeProvider:
    return ClaudeCodeProvider(model, config)
