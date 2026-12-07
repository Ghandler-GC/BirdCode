"""Offline tests for merging official SWE-bench grading into BirdCode run reports."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.coding import benchmark as bench
from evals.coding import report as rep

MODEL = "birdcode/vendor/model-x"
MODEL_DIR = "birdcode__vendor__model-x"
RUN_ID = "offline-01"


def _task(instance_id: str, split: str = "test") -> dict:
    return {
        "instance_id": instance_id,
        "repo": "example/repo",
        "base_commit": "a" * 40,
        "problem_statement": "Fix it.",
        "image": "docker.io/example/image:latest",
        "split": split,
    }


def _events(path: Path, events: list[dict]) -> None:
    path.write_text("".join(json.dumps(event) + "\n" for event in events))


def _usage(input_tokens=1000, cache_read=4000, cache_creation=0, output=200) -> dict:
    return {
        "input_tokens": input_tokens,
        "cache_read_tokens": cache_read,
        "cache_creation_tokens": cache_creation,
        "output_tokens": output,
        "prompt_tokens": input_tokens + cache_read + cache_creation,
    }


def _official(run_dir: Path, instance_id: str, **fields) -> None:
    directory = run_dir / "logs" / "run_evaluation" / RUN_ID / MODEL_DIR / instance_id
    directory.mkdir(parents=True)
    entry = {
        "patch_is_None": False,
        "patch_exists": True,
        "patch_successfully_applied": True,
        "resolved": False,
        "tests_status": {
            "FAIL_TO_PASS": {"success": [], "failure": []},
            "PASS_TO_PASS": {"success": [], "failure": []},
        },
    }
    entry.update(fields)
    (directory / "report.json").write_text(json.dumps({instance_id: entry}))


def _tests(f2p_fail=(), p2p_fail=()) -> dict:
    return {
        "FAIL_TO_PASS": {"success": ["t_new"] if not f2p_fail else [], "failure": list(f2p_fail)},
        "PASS_TO_PASS": {"success": ["t_old"], "failure": list(p2p_fail)},
    }


@pytest.fixture
def run_dir(tmp_path):
    """Four planned tasks: resolved, unresolved, timeout, never attempted."""
    run = tmp_path / "run"
    run.mkdir()
    ids = ["ex__repo-1", "ex__repo-2", "ex__repo-3", "ex__repo-4"]
    bench.write_json(
        run / "settings.json",
        {
            "manifest": {"tasks": [_task(i) for i in ids] + [_task("ex__repo-9", "debug")]},
            "split": "test",
            "planned_tasks": 4,
            "service": {"model": "vendor/model-x"},
        },
    )
    records = {
        "ex__repo-1": {"status": "completed", "patch": "diff-1", "agent_seconds": 100.0},
        "ex__repo-2": {"status": "completed", "patch": "diff-2", "agent_seconds": 300.0},
        "ex__repo-3": {"status": "timeout", "patch": "", "agent_seconds": 600.0},
    }
    for instance_id, record in records.items():
        directory = run / instance_id
        directory.mkdir()
        record = {"instance_id": instance_id, "usage": _usage(), **record}
        bench.write_json(directory / "record.json", record)
        _events(
            directory / "events.jsonl",
            [
                {"type": "tool_call", "tool_name": "ReadFile", "arguments": {"path": "a.py"}},
                {"type": "tool_result", "tool_name": "ReadFile", "is_error": False},
                {"type": "run_end", "status": "ok", "usage": _usage()},
            ],
        )
    (run / "predictions.jsonl").write_text(
        "".join(
            json.dumps(
                {"instance_id": i, "model_name_or_path": MODEL, "model_patch": r["patch"]}
            )
            + "\n"
            for i, r in records.items()
        )
    )
    _official(run, "ex__repo-1", resolved=True, tests_status=_tests())
    _official(run, "ex__repo-2", tests_status=_tests(f2p_fail=["t_new"]))
    return run


def test_report_merges_official_results_with_planned_denominator(run_dir):
    report = rep.build_report(run_dir, RUN_ID)
    summary = report["summary"]
    assert summary["planned_tasks"] == 4
    assert summary["resolved"] == 1
    assert summary["success_rate"] == pytest.approx(0.25)
    assert summary["categories"] == {
        "resolved": 1,
        "tests_failed": 1,
        "timeout": 1,
        "not_attempted": 1,
    }
    rows = {row["instance_id"]: row for row in report["tasks"]}
    assert set(rows) == {"ex__repo-1", "ex__repo-2", "ex__repo-3", "ex__repo-4"}
    assert rows["ex__repo-1"]["resolved"] is True
    assert rows["ex__repo-4"]["resolved"] is False
    assert summary["grading_complete"] is True


def test_missing_official_report_is_not_counted_as_resolved(run_dir):
    official = run_dir / "logs" / "run_evaluation" / RUN_ID / MODEL_DIR / "ex__repo-1"
    (official / "report.json").unlink()
    summary = rep.build_report(run_dir, RUN_ID)["summary"]
    assert summary["resolved"] == 0
    assert summary["categories"]["grading_missing"] == 1
    assert summary["grading_complete"] is False


def test_invalid_official_report_is_a_grading_error(run_dir):
    official = run_dir / "logs" / "run_evaluation" / RUN_ID / MODEL_DIR / "ex__repo-2"
    (official / "report.json").write_text("{not json")
    rows = {row["instance_id"]: row for row in rep.build_report(run_dir, RUN_ID)["tasks"]}
    assert rows["ex__repo-2"]["category"] == "grading_error"


@pytest.mark.parametrize(
    ("record", "official", "diagnostics", "expected"),
    [
        (None, None, {}, "not_attempted"),
        ({"status": "environment_error", "patch": ""}, None, {}, "environment_error"),
        ({"status": "event_log_error", "patch": "d"}, None, {}, "event_log_error"),
        ({"status": "cancelled", "patch": ""}, None, {}, "cancelled"),
        ({"status": "timeout", "patch": ""}, None, {}, "timeout"),
        (
            {"status": "agent_error", "patch": "d"},
            None,
            {"errors": ["Agent reached maximum iterations (50 model calls)"]},
            "model_call_limit",
        ),
        ({"status": "agent_error", "patch": "d"}, None, {"errors": ["boom"]}, "agent_error"),
        # The cap now ends the run normally with a stop report, not an error.
        (
            {"status": "completed", "patch": "d"},
            {"resolved": False, "patch_successfully_applied": True,
             "tests_status": _tests(f2p_fail=["t_new"])},
            {"stop_reasons": ["model_calls"]},
            "model_call_limit",
        ),
        ({"status": "agent_error", "patch": ""}, None, {"stop_reasons": ["model_calls"]},
         "model_call_limit"),
        ({"status": "completed", "patch": ""}, None, {}, "empty_patch"),
        ({"status": "completed", "patch": "d"}, None, {}, "grading_missing"),
        ({"status": "completed", "patch": "d"}, {"error": "invalid"}, {}, "grading_error"),
        (
            {"status": "completed", "patch": "d"},
            {"resolved": False, "patch_successfully_applied": False},
            {},
            "patch_apply_failed",
        ),
        (
            {"status": "completed", "patch": "d"},
            {"resolved": False, "patch_successfully_applied": True, "infra_failure": True},
            {},
            "grading_infra_failure",
        ),
        (
            {"status": "completed", "patch": "d"},
            {"resolved": False, "patch_successfully_applied": True,
             "tests_status": _tests(p2p_fail=["t_old"])},
            {},
            "regression",
        ),
        (
            {"status": "completed", "patch": "d"},
            {"resolved": False, "patch_successfully_applied": True,
             "tests_status": _tests(f2p_fail=["t_new"], p2p_fail=["t_old"])},
            {},
            "tests_failed",
        ),
        (
            {"status": "agent_error", "patch": "d"},
            {"resolved": True, "patch_successfully_applied": True},
            {"errors": ["boom"]},
            "resolved",
        ),
    ],
)
def test_classify_covers_failure_categories(record, official, diagnostics, expected):
    assert rep.classify(record, official, diagnostics) == expected


def test_cost_requires_explicit_prices(run_dir):
    unpriced = rep.build_report(run_dir, RUN_ID)
    assert unpriced["summary"]["cost"]["total_usd"] is None
    assert all(row["cost_usd"] is None for row in unpriced["tasks"])

    prices = rep.Prices(input=2.0, cache_hit=0.5, output=8.0)
    priced = rep.build_report(run_dir, RUN_ID, prices=prices)
    # Per task: (1000 * 2 + 4000 * 0.5 + 200 * 8) / 1e6 = 0.0056
    rows = {row["instance_id"]: row for row in priced["tasks"]}
    assert rows["ex__repo-1"]["cost_usd"] == pytest.approx(0.0056)
    assert rows["ex__repo-4"]["cost_usd"] is None
    cost = priced["summary"]["cost"]
    assert cost["total_usd"] == pytest.approx(0.0168)
    assert cost["per_resolved_usd"] == pytest.approx(0.0168)
    assert cost["tasks_priced"] == 3
    assert cost["prices_per_million"]["cache_write"] == 2.0


def test_cache_write_price_is_separate_when_given():
    usage = _usage(input_tokens=0, cache_read=0, cache_creation=1_000_000, output=0)
    prices = rep.Prices(input=1.0, cache_hit=0.1, output=4.0, cache_write=1.25)
    assert rep.cost_of(usage, prices) == pytest.approx(1.25)
    assert rep.cost_of(None, prices) is None


def test_diagnostics_detect_repeats_errors_and_subagents(tmp_path):
    path = tmp_path / "events.jsonl"
    bash = {"type": "tool_call", "tool_name": "Bash", "arguments": {"command": "pytest -x"}}
    _events(
        path,
        [
            bash,
            {"type": "tool_result", "tool_name": "Bash", "is_error": True},
            bash,
            {"type": "tool_result", "tool_name": "Bash", "is_error": True},
            {"type": "tool_call", "tool_name": "Agent", "arguments": {"prompt": "look"}},
            {"type": "tool_result", "tool_name": "Agent", "is_error": False},
            bash,
            {"type": "tool_result", "tool_name": "Bash", "is_error": False},
            {"type": "compaction", "before_tokens": 9000},
            {"type": "retry", "reason": "max_tokens escalation"},
            {"type": "error", "message": "provider failed"},
            {"type": "run_end", "status": "error", "error": "fatal"},
        ],
    )
    diagnostics = rep.diagnose_events(path)
    assert diagnostics["tool_calls"] == 4
    assert diagnostics["tool_errors"] == 2
    assert diagnostics["tool_error_rate"] == pytest.approx(0.5)
    assert diagnostics["max_identical_tool_calls"] == 3
    assert diagnostics["most_repeated_tool"] == "Bash"
    assert diagnostics["max_consecutive_identical_tool_calls"] == 2
    assert diagnostics["subagent_calls"] == 1
    assert diagnostics["compactions"] == 1
    assert diagnostics["retries"] == 1
    assert diagnostics["errors"] == ["provider failed", "fatal"]


def test_missing_events_give_unknown_diagnostics(tmp_path):
    diagnostics = rep.diagnose_events(tmp_path / "missing.jsonl")
    assert diagnostics["events_present"] is False
    assert diagnostics["tool_error_rate"] is None


def test_subagent_runs_mark_usage_incomplete(run_dir):
    _events(
        run_dir / "ex__repo-2" / "events.jsonl",
        [
            {"type": "tool_call", "tool_name": "Agent", "arguments": {"prompt": "x"}},
            {"type": "tool_result", "tool_name": "Agent", "is_error": False},
            {"type": "run_end", "status": "ok", "usage": _usage()},
        ],
    )
    report = rep.build_report(run_dir, RUN_ID, prices=rep.Prices(1.0, 0.1, 2.0))
    rows = {row["instance_id"]: row for row in report["tasks"]}
    assert rows["ex__repo-2"]["usage_complete"] is False
    assert rows["ex__repo-1"]["usage_complete"] is True
    assert report["summary"]["tasks_with_subagents"] == 1
    assert report["summary"]["cost"]["tasks_usage_incomplete"] == 1


def test_report_cli_writes_json_and_markdown(run_dir, capsys):
    code = bench.main(
        [
            "report",
            "--run-dir",
            str(run_dir),
            "--run-id",
            RUN_ID,
            "--price-input",
            "2",
            "--price-cache-hit",
            "0.5",
            "--price-output",
            "8",
        ]
    )
    assert code == 0
    results = json.loads((run_dir / f"results.{RUN_ID}.json").read_text())
    assert results["summary"]["resolved"] == 1
    markdown = (run_dir / f"report.{RUN_ID}.md").read_text()
    assert "25.0%" in markdown
    assert "ex__repo-2" in markdown
    assert json.loads(capsys.readouterr().out)["resolved"] == 1


def test_report_cli_requires_all_core_prices(run_dir, capsys):
    code = bench.main(
        ["report", "--run-dir", str(run_dir), "--run-id", RUN_ID, "--price-input", "2"]
    )
    assert code == 1
    assert "price" in capsys.readouterr().err


def test_grade_execute_runs_inside_run_directory(tmp_path, monkeypatch):
    calls = []

    class Done:
        returncode = 0

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return Done()

    source = tmp_path / "dataset.jsonl"
    source.write_text(
        "".join(
            json.dumps(
                {
                    "instance_id": f"example__repo-{i}",
                    "repo": "example/repo",
                    "base_commit": "a" * 40,
                    "problem_statement": "Fix.",
                }
            )
            + "\n"
            for i in range(3)
        )
    )
    code = tmp_path / "source"
    (code / "birdcode").mkdir(parents=True)
    (code / "birdcode" / "__init__.py").write_text("")
    (code / "pyproject.toml").write_text("")
    (code / "uv.lock").write_text("")
    prepared = tmp_path / "prepared"
    bench.prepare(
        source, prepared, source_root=code, revision="b" * 40,
        debug_count=1, test_count=2, seed=1,
    )
    run = tmp_path / "run"
    run.mkdir()
    (run / "predictions.jsonl").write_text("")
    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    assert (
        bench.main(
            [
                "grade", "--prepared", str(prepared), "--predictions",
                str(run / "predictions.jsonl"), "--run-id", RUN_ID, "--execute",
            ]
        )
        == 0
    )
    command, kwargs = calls[0]
    assert kwargs["cwd"] == run
    assert command[command.index("--report_dir") + 1] == str(run)


def test_subagent_usage_is_complete_when_the_log_counts_all_agents(run_dir):
    # Event logs from version 2 count sub-agents, so their usage is complete.
    record_path = run_dir / "ex__repo-2" / "record.json"
    record = json.loads(record_path.read_text())
    record["usage_scope"] = "all_agents"
    bench.write_json(record_path, record)
    _events(
        run_dir / "ex__repo-2" / "events.jsonl",
        [
            {"type": "tool_call", "tool_name": "Agent", "arguments": {"prompt": "x"}},
            {"type": "tool_result", "tool_name": "Agent", "is_error": False},
            {"type": "run_end", "status": "ok", "usage": _usage(), "usage_by_agent": {}},
        ],
    )
    report = rep.build_report(run_dir, RUN_ID, prices=rep.Prices(1.0, 0.1, 2.0))
    rows = {row["instance_id"]: row for row in report["tasks"]}

    assert rows["ex__repo-2"]["usage_complete"] is True
    assert rows["ex__repo-2"]["usage_scope"] == "all_agents"
    # Other tasks still come from old logs, so the run mixes both scopes.
    assert report["summary"]["cost"]["scope"] == "mixed"


def test_summary_scope_follows_the_task_logs():
    old = {"status": "completed", "usage": _usage(), "usage_scope": "main_agent_only"}
    new = {"status": "completed", "usage": _usage(), "usage_scope": "all_agents"}

    assert bench.summarize([new, dict(new)])["usage_scope"] == "all_agents"
    assert bench.summarize([old, new])["usage_scope"] == "mixed"
    assert bench.summarize([])["usage_scope"] == "main_agent_only"


def _request(*steps: dict) -> list[dict]:
    events = [
        {"type": "run_start", "workspace": "/testbed"},
        {"type": "agent_start", "agent_id": "main", "agent_type": "main"},
        {"type": "request_start", "agent_id": "main", "request": 1},
    ]
    for n, (name, args) in enumerate(steps):
        events.append({"type": "tool_call", "agent_id": "main", "tool_id": f"t{n}",
                       "tool_name": name, "arguments": args})
        events.append({"type": "tool_result", "agent_id": "main", "tool_id": f"t{n}",
                       "tool_name": name, "is_error": False})
    events.append({"type": "request_end", "agent_id": "main", "request": 1, "status": "ok"})
    events.append({"type": "run_end", "status": "ok", "usage": _usage()})
    return events


def test_report_checks_trajectory_rules(run_dir):
    _events(
        run_dir / "ex__repo-1" / "events.jsonl",
        _request(("ReadFile", {"file_path": "a.py"}),
                 ("EditFile", {"file_path": "a.py", "old_string": "a", "new_string": "b"}),
                 ("Bash", {"command": "python -m pytest tests/test_a.py"})),
    )
    _events(
        run_dir / "ex__repo-2" / "events.jsonl",
        _request(("EditFile", {"file_path": "/testbed/b.py", "old_string": "a", "new_string": "b"})),
    )

    report = rep.build_report(run_dir, RUN_ID)

    rows = {row["instance_id"]: row for row in report["tasks"]}
    assert rows["ex__repo-1"]["trajectory_violations"] == []
    assert rows["ex__repo-2"]["trajectory_violations"] == ["edit_before_read", "unverified_change"]
    # No request in the log (repo-3) or no log at all (repo-4): not judged.
    assert rows["ex__repo-3"]["trajectory_violations"] is None
    assert rows["ex__repo-4"]["trajectory_violations"] is None
    assert report["summary"]["trajectory"] == {
        "checked_tasks": 2,
        "clean_tasks": 1,
        "violations": {"edit_before_read": 1, "unverified_change": 1},
    }
    text = rep.render_markdown(report)
    assert "轨迹规则" in text and "unverified_change" in text


def test_stop_reports_are_read_from_the_event_log(tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text(
        json.dumps({"type": "stuck_report", "reason": "model_calls", "model_calls": 3})
        + "\n"
        + json.dumps({"type": "run_end", "status": "ok"})
        + "\n"
    )
    assert rep.diagnose_events(events)["stop_reasons"] == ["model_calls"]
