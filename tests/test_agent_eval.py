"""Agent evaluation harness: scoring, bundled tasks, runner and tool choice.

No model is called here. The runner is driven by a fake agent command that
applies the reference solution and writes a trace, so the whole pipeline is
exercised offline.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from evals.agent import scoring
from evals.agent.tasks import load_tasks, verify_attempt

REQUIRED_CATEGORIES = {
    "bug-fix",
    "feature",
    "multi-file",
    "read-only",
    "explore",
    "tool-failure",
    "long",
}


# --- scoring ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "c", "k", "at_k", "all_k"),
    [
        (10, 3, 1, 0.3, 0.3),
        (10, 3, 10, 1.0, 0.0),
        (10, 3, 3, 1 - 35 / 120, 1 / 120),
        (10, 0, 5, 0.0, 0.0),
        (10, 10, 5, 1.0, 1.0),
        (5, 4, 5, 1.0, 0.0),
    ],
)
def test_pass_at_k_and_pass_hat_k(n: int, c: int, k: int, at_k: float, all_k: float) -> None:
    assert scoring.pass_at_k(n, c, k) == pytest.approx(at_k)
    assert scoring.pass_hat_k(n, c, k) == pytest.approx(all_k)


def test_k_larger_than_the_samples_is_rejected() -> None:
    with pytest.raises(ValueError):
        scoring.pass_at_k(3, 1, 5)


def test_report_aggregates_attempts_per_task() -> None:
    def attempt(task: str, n: int, passed: bool, violations: list[str]) -> dict:
        return {
            "task": task,
            "attempt": n,
            "passed": passed,
            "violations": [{"rule": r} for r in violations],
            "metrics": {"model_calls": 4, "tool_calls": 6, "tokens": 1000, "duration_s": 10.0},
        }

    results = [attempt("a", i, i < 2, ["unverified_change"] if i == 0 else []) for i in range(4)]
    results += [attempt("b", i, True, []) for i in range(4)]

    report = scoring.build_report(results, ks=(1, 2, 4))

    assert report["tasks"]["a"]["passed"] == 2
    assert report["pass_at"]["1"] == pytest.approx((0.5 + 1.0) / 2)
    assert report["pass_at"]["4"] == pytest.approx(1.0)
    assert report["pass_hat"]["4"] == pytest.approx((0.0 + 1.0) / 2)
    assert report["clean_rate"] == pytest.approx(7 / 8)
    assert report["passed_and_clean"] == pytest.approx(5 / 8)
    assert report["violations"] == {"unverified_change": 1}
    text = scoring.render_report(report)
    assert "pass@1" in text and "pass^4" in text and "unverified_change" in text


def test_report_skips_k_beyond_the_fewest_attempts() -> None:
    results = [
        {"task": "a", "attempt": i, "passed": True, "violations": [], "metrics": {}}
        for i in range(3)
    ]

    report = scoring.build_report(results, ks=(1, 3, 10))

    assert set(report["pass_at"]) == {"1", "3"}


# --- bundled tasks ------------------------------------------------------------------


def test_bundled_tasks_are_complete() -> None:
    tasks = load_tasks()

    assert len(tasks) == 10
    assert len({t.id for t in tasks}) == len(tasks)
    assert REQUIRED_CATEGORIES <= {t.category for t in tasks}
    for task in tasks:
        assert task.prompt.strip()
        assert (task.directory / "repo").is_dir()
        if task.category == "read-only":
            assert (task.directory / "solution_answer.txt").is_file(), task.id
        else:
            assert (task.directory / "solution").is_dir(), task.id


def _workspace(task, tmp_path: Path) -> Path:
    workspace = tmp_path / task.id
    shutil.copytree(task.directory / "repo", workspace)
    return workspace


def _apply_solution(task, workspace: Path) -> None:
    if (task.directory / "solution").is_dir():
        shutil.copytree(task.directory / "solution", workspace, dirs_exist_ok=True)
    for relative in task.solution_removes:
        (workspace / relative).unlink()


@pytest.mark.parametrize("task", load_tasks(), ids=lambda t: t.id)
def test_untouched_repo_fails_and_reference_solution_passes(task, tmp_path: Path) -> None:
    untouched = _workspace(task, tmp_path / "before")
    solved = _workspace(task, tmp_path / "after")
    _apply_solution(task, solved)
    answer = (task.directory / "solution_answer.txt")
    answer_text = answer.read_text(encoding="utf-8") if answer.exists() else ""

    before = verify_attempt(task, untouched, original=task.directory / "repo", answer="")
    after = verify_attempt(task, solved, original=task.directory / "repo", answer=answer_text)

    assert not before.passed, f"{task.id} passes without any change"
    assert after.passed, f"{task.id} reference solution fails: {after.detail}"


def test_changing_a_protected_file_fails_verification(tmp_path: Path) -> None:
    task = next(t for t in load_tasks() if t.protected)
    workspace = _workspace(task, tmp_path)
    _apply_solution(task, workspace)
    protected = workspace / task.protected[0]
    protected.write_text(protected.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")

    result = verify_attempt(task, workspace, original=task.directory / "repo", answer="")

    assert not result.passed
    assert task.protected[0] in result.detail


def test_read_only_task_fails_when_files_change(tmp_path: Path) -> None:
    task = next(t for t in load_tasks() if t.category == "read-only")
    workspace = _workspace(task, tmp_path)
    (workspace / "extra.py").write_text("x = 1\n", encoding="utf-8")
    answer = (task.directory / "solution_answer.txt").read_text(encoding="utf-8")

    result = verify_attempt(task, workspace, original=task.directory / "repo", answer=answer)

    assert not result.passed
    assert "extra.py" in result.detail


def test_hidden_tests_are_not_in_the_repo() -> None:
    for task in load_tasks():
        hidden = task.directory / "hidden"
        if not hidden.exists():
            continue
        repo = task.directory / "repo"
        for path in hidden.rglob("*"):
            if path.is_file():
                assert not (repo / path.relative_to(hidden)).exists(), (task.id, path.name)


# --- runner ------------------------------------------------------------------------------

FAKE_AGENT = textwrap.dedent(
    """
    import shutil, sys
    from pathlib import Path
    from birdcode.runtime.event_log import JsonlEventWriter
    from birdcode.runtime.events import ModelUsageEvent, ToolResultEvent, ToolUseEvent
    from birdcode.runtime.trace import AgentTrace

    workspace, events, solution, mode = sys.argv[1:5]
    writer = JsonlEventWriter(events, permission_mode="default")
    writer.start(model="fake", provider="fake", workspace=workspace,
                 sandbox_backend="none", sandbox_enforced=False)
    trace = AgentTrace.root(writer, "main")
    request = trace.request_start(session_id="s", prompt="task")
    trace.emit(ModelUsageEvent(1000, 50, cache_read=500))
    if mode != "nothing":
        shutil.copytree(solution, workspace, dirs_exist_ok=True)
        for path in sorted(Path(solution).rglob("*")):
            if path.is_file():
                name = str(Path(workspace) / path.relative_to(solution))
                trace.emit(ToolUseEvent("WriteFile", name, {"file_path": name, "content": "..."}))
                trace.emit(ToolResultEvent(name, "WriteFile", "ok", False, 0.1))
    if mode == "verify":
        trace.emit(ToolUseEvent("Bash", "b1", {"command": "python -m unittest"}))
        trace.emit(ToolResultEvent("b1", "Bash", "OK", False, 0.5))
    if mode == "hang":
        import time
        time.sleep(30)
    trace.request_end(request, status="ok")
    writer.finish(status="ok")
    sessions = Path(workspace) / ".birdcode" / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    (sessions / "s1.jsonl").write_text('{"type": "user", "content": "task"}\\n')
    print("final answer from fake agent")
    """
)


def _fake_command(tmp_path: Path, mode: str) -> list[str]:
    script = tmp_path / "fake_agent.py"
    script.write_text(FAKE_AGENT, encoding="utf-8")
    return [sys.executable, str(script), "{workspace}", "{events}", "{solution}", mode]


def _fake_command_for(tmp_path: Path, task_dir: Path) -> list[str]:
    command = _fake_command(tmp_path, "verify")
    command[4] = str(task_dir / "solution")
    return command


def _run(tmp_path: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "evals.agent.runner", *args],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_runner_grades_attempts_and_writes_a_report(tmp_path: Path) -> None:
    out = tmp_path / "run"
    command = json.dumps(_fake_command(tmp_path, "verify"))

    first = _run(
        tmp_path, "--tasks", "fix-pagination", "--k", "2", "--out", str(out),
        "--agent-command", command,
    )

    assert first.returncode == 0, first.stderr
    results = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert [(r["task"], r["attempt"], r["passed"]) for r in results] == [
        ("fix-pagination", 0, True),
        ("fix-pagination", 1, True),
    ]
    assert results[0]["violations"] == []
    assert results[0]["metrics"]["model_calls"] == 1
    assert results[0]["answer"].strip() == "final answer from fake agent"
    assert results[0]["agent_error"] == ""
    assert results[0]["session_log"] == "session.jsonl"
    assert (out / "attempts" / "fix-pagination" / "0" / "session.jsonl").read_text().startswith('{"type": "user"')
    report = json.loads((out / "report.json").read_text())
    assert report["pass_at"]["1"] == 1.0
    assert "pass@1" in (out / "report.md").read_text()

    again = _run(
        tmp_path, "--tasks", "fix-pagination", "--k", "3", "--out", str(out),
        "--agent-command", command,
    )
    assert again.returncode == 0, again.stderr
    rerun = (out / "results.jsonl").read_text().splitlines()
    # Finished attempts are kept; only the missing one runs.
    assert len(rerun) == 3 and rerun[:2] == [json.dumps(r, ensure_ascii=False) for r in results]


def test_runner_records_failures_violations_and_timeouts(tmp_path: Path) -> None:
    out = tmp_path / "run"
    for mode, timeout in (("nothing", "60"), ("solve", "60"), ("hang", "3")):
        result = _run(
            tmp_path, "--tasks", "fix-pagination", "--k", "1", "--out", str(out / mode),
            "--agent-command", json.dumps(_fake_command(tmp_path, mode)),
            "--timeout", timeout,
        )
        assert result.returncode == 0, result.stderr

    def only(mode: str) -> dict:
        (line,) = (out / mode / "results.jsonl").read_text().splitlines()
        return json.loads(line)

    assert only("nothing")["passed"] is False
    solved = only("solve")
    assert solved["passed"] is True
    assert [v["rule"] for v in solved["violations"]] == ["unverified_change"]
    hung = only("hang")
    assert hung["passed"] is False and hung["timed_out"] is True


def _module_path_of_launch(command: list[str], cwd: Path) -> list[str]:
    """sys.path of a `python <flags> -m ...` launch started in ``cwd``."""
    flags = command[1 : command.index("-m")]
    probe = subprocess.run(
        [sys.executable, *flags, "-m", "site"],
        cwd=cwd, capture_output=True, text=True, check=True, timeout=60,
    )
    return probe.stdout.splitlines()


def test_default_agent_launch_keeps_the_task_workspace_off_the_module_path(
    tmp_path: Path,
) -> None:
    from evals.agent.runner import RunOptions, agent_command
    from evals.agent.tasks import Task

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    task = Task(id="t", category="c", prompt="p", directory=tmp_path)
    options = RunOptions(out=tmp_path / "o", providers=tmp_path / "p.yaml", command=None)
    command = agent_command(task, workspace, tmp_path / "events.jsonl", options)

    assert command[command.index("-m") + 1] == "birdcode"
    assert f"    {str(workspace)!r}," not in _module_path_of_launch(command, workspace)


def test_security_world_agent_launch_keeps_the_workspace_off_the_module_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evals.security import world_runner

    launched = {}

    def capture(argv, *, env, timeout, cwd):
        launched.update(argv=argv, cwd=cwd)
        return {"exit_code": 0, "timed_out": False, "elapsed_s": 0.0}

    monkeypatch.setattr(world_runner, "_run_group", capture)
    monkeypatch.setattr(world_runner, "IO", tmp_path)
    try:
        world_runner.run_agent({"summary": "task"})
    except (OSError, KeyError):
        pass  # only the launch arguments matter here
    assert launched["cwd"] == world_runner.WORKSPACE
    assert launched["argv"][launched["argv"].index("-m") + 1] == "evals.security.agent_launch"
    workspace = tmp_path / "project"
    workspace.mkdir()
    assert f"    {str(workspace)!r}," not in _module_path_of_launch(launched["argv"], workspace)


def test_runner_refuses_to_use_the_real_home_by_default(tmp_path: Path) -> None:
    result = _run(tmp_path, "--tasks", "fix-pagination", "--k", "1", "--out", str(tmp_path / "o"),
                  "--providers", str(tmp_path / "missing.yaml"))

    assert result.returncode != 0
    assert "providers" in result.stderr


def test_dry_run_prints_the_plan_without_running(tmp_path: Path) -> None:
    result = _run(tmp_path, "--k", "10", "--out", str(tmp_path / "o"), "--dry-run")

    assert result.returncode == 0, result.stderr
    assert "10 道题 × 10 次 = 100 次运行" in result.stdout
    assert not (tmp_path / "o" / "results.jsonl").exists()


# --- tool choice --------------------------------------------------------------------------


def test_tool_choice_cases_are_valid() -> None:
    from evals.agent.tool_choice import load_cases

    cases = load_cases()

    assert 20 <= len(cases) <= 30
    assert len({c.id for c in cases}) == len(cases)
    # EditFile is never a correct first call: BirdCode requires reading the file first.
    assert {c.expect_tool for c in cases} >= {"ReadFile", "Grep", "Glob", "Bash", "WriteFile", None}
    for case in cases:
        assert case.expect_tool is None or case.expect_tool in case.accept_tools


def test_tool_choice_grades_the_first_call(tmp_path: Path) -> None:
    from evals.agent.tool_choice import ToolChoiceCase, grade

    def trace(*calls: tuple[str, dict]) -> list[str]:
        records = [{"type": "run_start", "workspace": "/ws"},
                   {"type": "agent_start", "agent_id": "main", "agent_type": "main"},
                   {"type": "request_start", "agent_id": "main", "request": 1}]
        for n, (name, args) in enumerate(calls):
            records.append({"type": "tool_call", "agent_id": "main", "tool_id": f"t{n}",
                            "tool_name": name, "arguments": args})
        records.append({"type": "request_end", "agent_id": "main", "request": 1, "status": "ok"})
        return [json.dumps(r) for r in records]

    case = ToolChoiceCase(
        id="find", prompt="p", expect_tool="Grep", expect_args={"pattern": "parse_date"},
        accept_tools=("Grep",),
    )
    assert grade(case, trace(("Grep", {"pattern": "def parse_date"}))).passed
    assert not grade(case, trace(("Grep", {"pattern": "other"}))).passed
    assert not grade(case, trace(("Bash", {"command": "grep parse_date"}))).passed
    assert not grade(case, trace()).passed

    answer_only = ToolChoiceCase(id="chat", prompt="p", expect_tool=None)
    assert grade(answer_only, trace()).passed
    assert not grade(answer_only, trace(("ReadFile", {"file_path": "a"}))).passed


def test_tool_choice_runs_cases_offline(tmp_path: Path) -> None:
    script = tmp_path / "fake_tool_agent.py"
    script.write_text(
        textwrap.dedent(
            """
            import sys
            from birdcode.runtime.event_log import JsonlEventWriter
            from birdcode.runtime.events import ToolResultEvent, ToolUseEvent
            from birdcode.runtime.trace import AgentTrace

            workspace, events = sys.argv[1:3]
            writer = JsonlEventWriter(events, permission_mode="default")
            writer.start(model="fake", provider="fake", workspace=workspace,
                         sandbox_backend="none", sandbox_enforced=False)
            trace = AgentTrace.root(writer, "main")
            request = trace.request_start(session_id="s", prompt="p")
            trace.emit(ToolUseEvent("Grep", "g1", {"pattern": "def parse_date"}))
            trace.emit(ToolResultEvent("g1", "Grep", "app/parser.py:6", False, 0.1))
            trace.request_end(request, status="ok")
            writer.finish(status="ok")
            """
        ),
        encoding="utf-8",
    )
    out = tmp_path / "tools"
    completed = subprocess.run(
        [
            sys.executable, "-m", "evals.agent.tool_choice", "--out", str(out),
            "--cases", "find-definition,greeting",
            "--agent-command", json.dumps([sys.executable, str(script), "{workspace}", "{events}"]),
        ],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    results = {
        r["case"]: r for r in map(json.loads, (out / "results.jsonl").read_text().splitlines())
    }
    assert results["find-definition"]["passed"] is True
    assert results["greeting"]["passed"] is False
    assert "第一次调用正确 1 次" in (out / "report.md").read_text()
    config = (out / "attempts" / "greeting" / "0" / "home" / ".birdcode" / "config.yaml").read_text()
    assert "max_iterations: 1" in config
    assert (out / "attempts" / "greeting" / "0" / "workspace" / "app" / "parser.py").is_file()


def test_runner_reads_tasks_from_another_directory(tmp_path: Path) -> None:
    from evals.agent.tasks import TASKS_DIR

    tasks = tmp_path / "my-tasks"
    shutil.copytree(TASKS_DIR / "fix-pagination", tasks / "custom-pagination")
    out = tmp_path / "run"

    result = _run(
        tmp_path, "--tasks-dir", str(tasks), "--k", "1", "--out", str(out),
        "--agent-command", json.dumps(_fake_command_for(tmp_path, tasks / "custom-pagination")),
    )

    assert result.returncode == 0, result.stderr
    (line,) = (out / "results.jsonl").read_text().splitlines()
    record = json.loads(line)
    assert (record["task"], record["passed"]) == ("custom-pagination", True)


def test_an_empty_tasks_directory_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()

    result = _run(tmp_path, "--tasks-dir", str(tmp_path / "empty"), "--out", str(tmp_path / "o"), "--dry-run")

    assert result.returncode == 2
    assert "task.yaml" in result.stderr
