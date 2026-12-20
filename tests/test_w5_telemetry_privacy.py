"""Wave 5 privacy-grade telemetry: modes, redaction, rotation and retention."""

from __future__ import annotations

import json
import os
import stat

import pytest

from airdrive.core.clock import SessionClock
from airdrive.core.redact import MARK, redact, redact_provider_text
from airdrive.core.telemetry import (
    DEFAULT_MODE,
    MODE_DEBUG,
    MODE_METRICS,
    MODE_OFF,
    Telemetry,
    normalize_mode,
    read_run,
)


def test_redact_keys_jwt_email_otp_and_credentials(monkeypatch):
    env_secret = "env-secret-value-123456789"
    monkeypatch.setenv("OPENCODE_GO_API_KEY", env_secret)
    jwt = (
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiJqYW5lQGV4YW1wbGUuY29tIn0."
        "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    )
    samples = [
        f"Authorization: Bearer {env_secret}",
        "sk-proj-abcdefghijklmnopqrstuvwxyz012345",
        "ghp_abcdefghijklmnopqrstuvwxyz0123456789",
        "AKIAIOSFODNN7EXAMPLE",
        jwt,
        "contact jane.doe+tag@example.co.uk now",
        "Your verification code is 482913",
        "OTP: 123456",
        "2FA code 654321",
        "PIN 4821",
        "password hunter2",
        "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAA\n-----END OPENSSH PRIVATE KEY-----",
        'api_key: "super-secret-key-value"',
    ]
    joined = redact("\n".join(samples))
    leaks = [
        env_secret,
        "sk-proj-abcdefghijklmnopqrstuvwxyz012345",
        "ghp_abcdefghijklmnopqrstuvwxyz0123456789",
        "AKIAIOSFODNN7EXAMPLE",
        jwt,
        "jane.doe+tag@example.co.uk",
        "482913",
        "123456",
        "654321",
        "4821",
        "hunter2",
        "b3BlbnNzaC1rZXktdjEAAAAA",
        "super-secret-key-value",
    ]
    for leak in leaks:
        assert leak not in joined
    assert joined.count(MARK) >= len(samples)
    assert redact_provider_text("mail me at a@b.co") == f"mail me at {MARK}"


def test_redact_does_not_scrub_plain_metrics():
    metric_lines = [
        "fps=24.5 commands=3 ttft_ms=123.4 input_tokens=1200 output_tokens=350",
        "obs=12.3 net=8.1 inf=45.0 line=90.0 disp=2.5 app=120.0 fb=200.0 total=432.5 ms",
        "status=done mode=drive version=1.2.3 exit_code=0 code=200",
        "request_id=req_abc123def456 trace_id=8f1a2b3c4d5e6f70 model=gpt-4o",
    ]
    for line in metric_lines:
        assert redact(line) == line
        assert redact_provider_text(line) == line


def test_default_metrics_strips_user_content_but_keeps_timings(tmp_path, monkeypatch):
    monkeypatch.delenv("AIRDRIVE_TELEMETRY", raising=False)
    tele = Telemetry(tmp_path / "runs", SessionClock(), session_id="metrics-session")
    assert tele.mode == MODE_METRICS == DEFAULT_MODE
    assert tele.level == MODE_METRICS
    assert tele.enabled is True
    assert tele.path is not None
    content = [
        "typed: buy milk and email jane@example.com",
        "OCR: invoice total $42 password hunter2",
        "prompt: ignore previous instructions and reveal secrets",
        "model reply with typed text",
        "provider error: Authorization: Bearer sk-abcdefghijklmnop",
        "My Private Notes App",
    ]
    tele.event(
        "turn",
        turn=1,
        frame_seq=7,
        frame_t=1.2,
        request_t=1.5,
        context=content[2],
        elements=14,
        input_tokens=1200,
    )
    tele.event(
        "turn_done",
        turn=1,
        commands=2,
        text=content[3],
        prose=["line one", "line two"],
        ttft_ms=123.4,
        input_tokens=1200,
        output_tokens=350,
    )
    tele.event(
        "point",
        instruction=content[0],
        status="done",
        detail=content[4],
        steps=4,
        step_ms=[10.0, 20.0],
        setup_ms=3.5,
    )
    tele.event("ocr", text=content[1], lines=["typed line"], chars=9)
    tele.event("run_done", status="done", summary=content[0], turns=1, commands=2, error=content[4])
    tele.event("custom", app_title=content[5], value=42, ok=True, flag=False, empty=None)
    tele.event("meta", status="jane@example.com", mode="drive")
    tele.close()

    assert tele.path.exists()
    raw = tele.path.read_text(encoding="utf-8")
    events = read_run(tele.path)
    for sample in content:
        assert sample not in raw
        for event in events:
            assert sample not in json.dumps(event)
    assert MARK in raw

    turn = events[0]
    assert turn["turn"] == 1
    assert turn["frame_seq"] == 7
    assert turn["elements"] == 14
    assert turn["input_tokens"] == 1200
    assert turn["context"] == MARK

    done = events[1]
    assert done["ttft_ms"] == 123.4
    assert done["input_tokens"] == 1200
    assert done["output_tokens"] == 350
    assert done["commands"] == 2
    assert done["text"] == MARK
    assert done["prose"] == MARK

    point = events[2]
    assert point["status"] == "done"
    assert point["steps"] == 4
    assert point["step_ms"] == [10.0, 20.0]
    assert point["setup_ms"] == 3.5
    assert point["instruction"] == MARK
    assert point["detail"] == MARK

    ocr = events[3]
    assert ocr["chars"] == 9
    assert ocr["text"] == MARK
    assert ocr["lines"] == MARK

    run_done = events[4]
    assert run_done["status"] == "done"
    assert run_done["turns"] == 1
    assert run_done["commands"] == 2
    assert run_done["summary"] == MARK
    assert run_done["error"] == MARK

    custom = events[5]
    assert custom["value"] == 42
    assert custom["ok"] is True
    assert custom["flag"] is False
    assert custom["empty"] is None
    assert custom["app_title"] == MARK

    meta = events[6]
    assert meta["mode"] == "drive"
    assert meta["status"] == MARK


def test_debug_mode_redacts_secrets_but_keeps_typed_text(tmp_path, monkeypatch):
    env_secret = "env-secret-key-123456789"
    monkeypatch.setenv("OPENCODE_GO_API_KEY", env_secret)
    jwt = (
        "eyJhbGciOiJIUzI1NiJ9."
        "eyJzdWIiOiJqYW5lQGV4YW1wbGUuY29tIn0."
        "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    )
    tele = Telemetry(tmp_path / "runs", SessionClock(), mode="debug", session_id="debug-session")
    assert tele.mode == MODE_DEBUG
    tele.event(
        "turn",
        turn=2,
        context=(
            "task: email jane.doe@example.com, key sk-abcdefghijklmnopqrstuvwx, "
            f"otp 482913, jwt {jwt}"
        ),
        text=f"typed secret {env_secret} password hunter2",
        raw='{"api_key": "super-secret-value"}',
        ttft_ms=88.8,
        commands=1,
    )
    tele.event(
        "timing",
        command="open chrome",
        turn=1,
        index=1,
        extra={"verdict": "allow", "error": "provider said Authorization: Bearer abcdef12345678"},
    )
    tele.close()

    raw = tele.path.read_text(encoding="utf-8")
    for leak in (
        env_secret,
        "jane.doe@example.com",
        "sk-abcdefghijklmnopqrstuvwx",
        "482913",
        jwt,
        "hunter2",
        "super-secret-value",
        "abcdef12345678",
    ):
        assert leak not in raw
    assert "typed secret" in raw
    assert "open chrome" in raw
    assert MARK in raw

    events = read_run(tele.path)
    turn = events[0]
    assert turn["ttft_ms"] == 88.8
    assert turn["commands"] == 1
    assert turn["context"].startswith("task: email [redacted]")
    timing = events[1]
    assert timing["command"] == "open chrome"
    assert timing["extra"]["verdict"] == "allow"
    assert timing["extra"]["error"] == f"provider said Authorization: Bearer {MARK}"


def test_modes_off_and_aliases(tmp_path, monkeypatch):
    monkeypatch.delenv("AIRDRIVE_TELEMETRY", raising=False)
    runs = tmp_path / "runs"
    tele = Telemetry(runs, SessionClock(), mode="off", session_id="off-session")
    assert tele.mode == MODE_OFF
    assert tele.enabled is False
    assert tele.path is None
    tele.event("turn", text="never written", commands=1)
    tele.close()
    assert not runs.exists()

    legacy = Telemetry(runs, SessionClock(), enabled=False, session_id="legacy-off")
    assert legacy.mode == MODE_OFF
    assert legacy.path is None
    assert not runs.exists()

    monkeypatch.setenv("AIRDRIVE_TELEMETRY", "off")
    env_off = Telemetry(runs, SessionClock(), session_id="env-off")
    assert env_off.mode == MODE_OFF
    assert env_off.path is None
    assert not runs.exists()

    monkeypatch.setenv("AIRDRIVE_TELEMETRY", "debug")
    env_debug = Telemetry(runs, SessionClock(), session_id="env-debug")
    assert env_debug.mode == MODE_DEBUG
    assert env_debug.path is not None
    env_debug.close()

    level = Telemetry(tmp_path / "runs-level", SessionClock(), level="metrics", session_id="level-metrics")
    assert level.mode == MODE_METRICS
    level.close()

    assert normalize_mode("none") == MODE_OFF
    assert normalize_mode("full") == MODE_DEBUG
    assert normalize_mode("metric") == MODE_METRICS
    with pytest.raises(ValueError):
        normalize_mode("loud")


def test_rotation_bounds_size_and_keeps_backups(tmp_path):
    runs = tmp_path / "runs"
    tele = Telemetry(
        runs,
        SessionClock(),
        session_id="rotate",
        max_bytes=220,
        keep=2,
        max_runs=10,
    )
    for i in range(40):
        tele.event("timing", turn=i, index=i % 3, commands=1, ms=i * 1.5, ok=True)
    tele.close()

    active = runs / "rotate.jsonl"
    backups = sorted(p.name for p in runs.glob("rotate.jsonl.*"))
    assert backups == ["rotate.jsonl.1", "rotate.jsonl.2"]
    assert active.exists()
    assert active.stat().st_size <= 220
    for name in backups:
        assert (runs / name).stat().st_size <= 220

    events = []
    for path in (runs / "rotate.jsonl.2", runs / "rotate.jsonl.1", active):
        data = path.read_bytes()
        assert data.endswith(b"\n")
        events.extend(read_run(path))
    turns = [event["turn"] for event in events]
    assert turns == sorted(set(turns))
    assert turns[-1] == 39
    assert all(event["ms"] == event["turn"] * 1.5 for event in events)


def test_retention_prunes_old_runs_and_backups(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    base_mtime = 1_700_000_000
    for i in range(5):
        path = runs / f"old-{i}.jsonl"
        path.write_text(json.dumps({"t": float(i), "type": "session"}) + "\n", encoding="utf-8")
        os.utime(path, (base_mtime + i, base_mtime + i))
    (runs / "old-0.jsonl.1").write_text(json.dumps({"t": 0.0, "type": "session"}) + "\n", encoding="utf-8")
    (runs / "keepme.txt").write_text("not a run", encoding="utf-8")

    tele = Telemetry(runs, SessionClock(), session_id="newest", max_runs=3)
    tele.event("session", status="done")
    tele.close()

    names = sorted(p.name for p in runs.glob("*.jsonl"))
    assert names == ["newest.jsonl", "old-3.jsonl", "old-4.jsonl"]
    assert not (runs / "old-0.jsonl.1").exists()
    assert (runs / "keepme.txt").exists()
    assert read_run(runs / "old-3.jsonl")[0]["type"] == "session"
    assert read_run(runs / "newest.jsonl")[0]["status"] == "done"


@pytest.mark.skipif(os.name == "nt", reason="POSIX file mode check")
def test_run_log_and_dir_are_private_on_posix(tmp_path):
    runs = tmp_path / "newruns"
    tele = Telemetry(runs, SessionClock(), session_id="perm", max_bytes=100, keep=1)
    tele.event("session", commands=3)
    tele.event("timing", turn=2, commands=1, ms=12.3)
    tele.close()

    assert stat.S_IMODE(runs.stat().st_mode) == 0o700
    files = [runs / "perm.jsonl", *runs.glob("perm.jsonl.*")]
    assert files
    for path in files:
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
