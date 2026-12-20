"""Wave 2 offline desktop benchmark suite: catalog, runner, report and CLI."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from airdrive import benchmarks
from airdrive.core import cli

REQUIRED_CATEGORIES = {
    "browser",
    "explorer/files",
    "settings",
    "paint/drawing",
    "system commands",
    "voice/steering",
    "verification/recovery",
    "model routing",
    "checkpoints/undo",
    "multi-monitor/DPI",
    "safety",
}


def _failed_cases(result: dict) -> list[tuple[str, str | None]]:
    return [(case["id"], case.get("error")) for case in result["cases"] if not case["passed"]]


def test_catalog_size_uniqueness_and_categories():
    cases = benchmarks.catalog()
    assert len(cases) >= 24
    ids = [case.id for case in cases]
    assert len(ids) == len(set(ids)), "benchmark case ids must be unique"
    categories = {case.category for case in cases}
    assert len(categories) >= 8
    assert categories == REQUIRED_CATEGORIES
    assert cases == list(benchmarks.CATALOG)

    for case in cases:
        assert case.id.strip()
        assert case.title.strip()
        assert case.category in benchmarks.CATEGORIES
        assert case.app.strip()
        assert case.prompt.strip()
        assert case.mode in ("drive", "guide", "dry-run")
        assert case.budget_s > 0
        assert case.checks and all(isinstance(check, str) and check for check in case.checks)
        assert case.kind in benchmarks._HANDLERS, f"case {case.id} has unknown kind {case.kind!r}"
        assert isinstance(case.spec, dict) and case.spec, f"case {case.id} has no scripted spec"
        encoded = json.dumps(case.to_dict())
        assert json.loads(encoded)["id"] == case.id


def test_full_offline_run_passes():
    result = benchmarks.run_suite()
    assert result["suite"] == "wave2-offline-desktop"
    assert result["offline"] is True
    assert "offline regression" in result["label"].lower()
    failed = _failed_cases(result)
    assert not failed, f"offline benchmark failures: {failed}"

    summary = result["summary"]
    assert summary["total"] == len(benchmarks.CATALOG)
    assert summary["passed"] == summary["total"]
    assert summary["failed"] == 0
    assert summary["pass_rate"] == 1.0
    assert summary["p50_ms"] >= 0
    assert summary["p95_ms"] >= summary["p50_ms"]
    assert summary["total_model_calls"] == 0
    assert summary["estimated_cost_usd"] == 0.0

    for case in result["cases"]:
        assert case["passed"] is True
        assert case["error"] is None
        assert case["detail"], f"case {case['id']} produced no detail"
        assert case["duration_ms"] >= 0
        assert case["model_calls"] == 0
        assert case["estimated_cost_usd"] == 0.0

    assert set(result["categories"]) == REQUIRED_CATEGORIES
    for name, stats in result["categories"].items():
        assert stats["total"] == stats["passed"], name
        assert stats["failed"] == 0, name

    round_tripped = json.loads(json.dumps(result))
    assert round_tripped["summary"]["total"] == summary["total"]


def test_json_markdown_and_summary_shape():
    result = benchmarks.run_suite(case_ids=["browser-open-url", "verify-click-changes-screen"])
    assert [case["id"] for case in result["cases"]] == ["browser-open-url", "verify-click-changes-screen"]
    assert result["summary"]["total"] == 2
    assert result["summary"]["passed"] == 2
    assert result["summary"]["pass_rate"] == 1.0

    encoded = json.dumps(result)
    decoded = json.loads(encoded)
    for key in (
        "total",
        "passed",
        "failed",
        "pass_rate",
        "p50_ms",
        "p95_ms",
        "total_model_calls",
        "estimated_cost_usd",
    ):
        assert key in decoded["summary"], key

    markdown = benchmarks.render_markdown(result)
    assert markdown.startswith("# AirDrive Wave 2 offline desktop benchmark")
    assert "| Total cases | 2 |" in markdown
    assert "| Pass rate | 100.0% |" in markdown
    assert "## Categories" in markdown
    assert "## Cases" in markdown
    assert "| Case | Category | App | Mode | Result | Time (ms) | Detail |" in markdown
    assert "browser-open-url" in markdown
    assert "verify-click-changes-screen" in markdown
    assert "| PASS |" in markdown
    assert "Offline regression only" in markdown

    summary_text = benchmarks.format_summary(result)
    assert "2 cases" in summary_text
    assert "2 passed, 0 failed" in summary_text
    assert "pass rate 100.0%" in summary_text
    assert "model calls 0" in summary_text
    assert "failures: none" in summary_text

    with_markdown = benchmarks.run_suite(case_ids=["browser-open-url"], markdown=True)
    assert "markdown" in with_markdown
    assert "browser-open-url" in with_markdown["markdown"]
    assert "report_path" not in with_markdown


def test_out_path_writes_json_and_markdown(tmp_path):
    json_path = tmp_path / "reports" / "bench.json"
    result = benchmarks.run_suite(case_ids=["browser-open-url"], out_path=json_path)
    assert result["report_format"] == "json"
    assert result["report_path"] == str(json_path)
    assert json_path.is_file()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["summary"]["total"] == 1
    assert loaded["summary"]["passed"] == 1
    assert loaded["report_format"] == "json"
    assert loaded["cases"][0]["id"] == "browser-open-url"
    assert loaded == json.loads(json.dumps(result))

    md_path = tmp_path / "reports" / "bench.md"
    md_result = benchmarks.run_suite(case_ids=["browser-open-url"], out_path=md_path, markdown=True)
    assert md_result["report_format"] == "markdown"
    text = md_path.read_text(encoding="utf-8")
    assert text.startswith("# AirDrive Wave 2 offline desktop benchmark")
    assert "browser-open-url" in text
    assert "| PASS |" in text


def test_case_selection_duplicates_and_unknown():
    result = benchmarks.run_suite(case_ids=["safety-deny-rm-rf", "browser-open-url"])
    assert result["summary"]["total"] == 2
    # Selection follows catalog order, not the argument order.
    assert [case["id"] for case in result["cases"]] == ["browser-open-url", "safety-deny-rm-rf"]

    deduped = benchmarks.run_suite(case_ids=["browser-open-url", "browser-open-url"])
    assert deduped["summary"]["total"] == 1

    single = benchmarks.run_suite(case_ids="browser-open-url")
    assert single["summary"]["total"] == 1

    with pytest.raises(ValueError, match="no-such-case"):
        benchmarks.run_suite(case_ids=["browser-open-url", "no-such-case"])


def test_runner_error_handling_with_monkeypatched_case(monkeypatch, capsys):
    real_fastpath = benchmarks._HANDLERS["fastpath"]

    def failing_fastpath(case, spec):
        if case.id == "browser-open-url":
            raise RuntimeError("intentional benchmark failure")
        return real_fastpath(case, spec)

    monkeypatch.setitem(benchmarks._HANDLERS, "fastpath", failing_fastpath)
    result = benchmarks.run_suite(case_ids=["browser-open-url", "safety-deny-rm-rf"])
    assert result["summary"]["total"] == 2
    assert result["summary"]["passed"] == 1
    assert result["summary"]["failed"] == 1
    assert result["summary"]["pass_rate"] == 0.5
    failed = _failed_cases(result)
    assert failed == [("browser-open-url", "RuntimeError: intentional benchmark failure")]
    assert result["cases"][1]["passed"] is True
    assert result["cases"][1]["error"] is None

    markdown = benchmarks.render_markdown(result)
    assert "| FAIL |" in markdown
    assert "intentional benchmark failure" in markdown
    summary_text = benchmarks.format_summary(result)
    assert "failures (1):" in summary_text
    assert "browser-open-url" in summary_text

    # A failing case always exits 1, even when --fail-under is met.
    code = benchmarks.main(["--case", "browser-open-url", "--fail-under", "0.0"])
    captured = capsys.readouterr()
    assert code == 1
    assert "failures (1):" in captured.out
    assert "browser-open-url" in captured.out

    code = benchmarks.main(["--case", "browser-open-url", "--fail-under", "0.99"])
    capsys.readouterr()
    assert code == 1


def test_missing_peer_module_and_unknown_kind_fail_cleanly(monkeypatch):
    def missing_module(case, spec):
        raise ModuleNotFoundError(
            "No module named 'airdrive.model_routing'", name="airdrive.model_routing"
        )

    monkeypatch.setitem(benchmarks._HANDLERS, "routing", missing_module)
    result = benchmarks.run_suite(case_ids=["route-simple-task-goes-fast"])
    assert result["summary"]["failed"] == 1
    error = result["cases"][0]["error"]
    assert error is not None
    assert "airdrive.model_routing" in error
    assert "unavailable" in error

    base = benchmarks.get_case("browser-open-url")
    synthetic = replace(base, id="synthetic-unknown-kind", kind="nonexistent-kind")
    monkeypatch.setattr(benchmarks, "_select_cases", lambda case_ids: [synthetic])
    unknown_result = benchmarks.run_suite()
    assert unknown_result["summary"]["total"] == 1
    assert unknown_result["summary"]["failed"] == 1
    assert "unknown offline scenario kind" in (unknown_result["cases"][0]["error"] or "")


def test_fail_under_exit_semantics(capsys):
    # Passing thresholds: fraction and percent forms.
    assert benchmarks.main(["--case", "browser-open-url", "--fail-under", "0.5"]) == 0
    capsys.readouterr()
    assert benchmarks.main(["--case", "browser-open-url", "--fail-under", "1.0"]) == 0
    capsys.readouterr()
    assert benchmarks.main(["--case", "browser-open-url", "--fail-under", "100"]) == 0
    capsys.readouterr()
    # Impossible threshold always fails.
    assert benchmarks.main(["--case", "browser-open-url", "--fail-under", "101"]) == 1
    capsys.readouterr()
    # Invalid threshold is a usage error.
    assert benchmarks.main(["--case", "browser-open-url", "--fail-under", "-1"]) == 2
    captured = capsys.readouterr()
    assert "error:" in captured.err
    # Unknown case id is a usage error.
    assert benchmarks.main(["--case", "no-such-case"]) == 2
    captured = capsys.readouterr()
    assert "unknown case id" in captured.err

    assert benchmarks.normalize_fail_under(0.95) == pytest.approx(0.95)
    assert benchmarks.normalize_fail_under(95) == pytest.approx(0.95)
    assert benchmarks.normalize_fail_under(1.0) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        benchmarks.normalize_fail_under(float("nan"))


def test_live_task_prompts_separate_from_offline_catalog():
    prompts = benchmarks.live_task_prompts()
    assert isinstance(prompts, list)
    assert len(prompts) >= 4
    assert all(isinstance(prompt, str) and prompt.strip() for prompt in prompts)
    tasks = benchmarks.live_tasks()
    apps = {task["app"] for task in tasks}
    assert {"chrome", "explorer", "settings", "paint"} <= apps
    assert {"browser", "explorer/files", "settings", "paint/drawing"} <= {task["category"] for task in tasks}

    catalog_prompts = {case.prompt for case in benchmarks.CATALOG}
    assert not (set(prompts) & catalog_prompts)
    assert all("offline" not in prompt.lower() for prompt in prompts)

    # Returned copies do not mutate the exported live task catalog.
    tasks[0]["prompt"] = "mutated"
    assert benchmarks.live_tasks()[0]["prompt"] != "mutated"


def test_cli_parser_recognizes_bench_suite_and_alias(capsys):
    parser = cli.build_parser()
    parsed = parser.parse_args(
        ["bench-suite", "--json", "--out", "out.json", "--fail-under", "0.9", "--case", "a", "--case", "b"]
    )
    assert parsed.cmd == "bench-suite"
    assert parsed.json is True
    assert parsed.markdown is False
    assert parsed.out == "out.json"
    assert parsed.fail_under == pytest.approx(0.9)
    assert parsed.case == ["a", "b"]
    assert parsed.list_live is False
    assert callable(parsed.func)

    alias = parser.parse_args(["benchmark", "--markdown", "--list-live"])
    assert alias.cmd == "benchmark"
    assert alias.markdown is True
    assert alias.json is False
    assert alias.list_live is True
    assert callable(alias.func)

    with pytest.raises(SystemExit):
        parser.parse_args(["bench-suite", "--json", "--markdown"])


def test_cli_command_runs_suite_json_and_list_live(capsys):
    code = cli.main(["bench-suite", "--json", "--case", "browser-open-url"])
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["suite"] == "wave2-offline-desktop"
    assert payload["summary"]["total"] == 1
    assert payload["summary"]["passed"] == 1

    code = cli.main(["benchmark", "--markdown", "--case", "safety-deny-rm-rf"])
    captured = capsys.readouterr()
    assert code == 0
    assert captured.out.startswith("# AirDrive Wave 2 offline desktop benchmark")
    assert "safety-deny-rm-rf" in captured.out

    code = cli.main(["bench-suite", "--list-live"])
    captured = capsys.readouterr()
    assert code == 0
    assert "not part of the offline suite" in captured.out
    assert "Open Chrome" in captured.out

    code = cli.main(["bench-suite", "--json", "--case", "no-such-case"])
    captured = capsys.readouterr()
    assert code == 2
    assert "unknown case id" in captured.err
