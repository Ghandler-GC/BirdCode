"""Run the bundled tasks k times through ``birdcode -p`` and grade every attempt.

    python -m evals.agent.runner --out runs/agent-1 --k 10
    python -m evals.agent.runner --out runs/agent-1 --tasks fix-pagination,add-top-option --k 3
    python -m evals.agent.runner --out runs/agent-1 --dry-run

Each attempt gets a fresh copy of the task's ``repo/`` (as a Git repository)
and a private HOME holding only a copy of ``providers.yaml`` and a small
``config.yaml``, so your sessions, memory and settings are never read or
written. Results are appended to ``<out>/results.jsonl``; running the same
command again skips finished attempts, so an interrupted run can be resumed.
``report.md`` and ``report.json`` are rewritten after every run.

Every attempt calls the real model and costs money. Use ``--dry-run`` first.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from evals.agent import scoring
from evals.agent.tasks import TASKS_DIR, Task, load_tasks, verify_attempt
from evals.session_logs import SESSION_LOG_NAME, collect_session_log
from birdcode.trace_analysis import check_trace, load_trace

REPO_ROOT = Path(__file__).resolve().parents[2]
ANSWER_CHARS = 4_000
# -P: `-m` would put the working directory, the task workspace, first on
# sys.path, so a workspace module named like one BirdCode imports would run.
DEFAULT_COMMAND = [
    "{python}", "-P", "-m", "birdcode", "-C", "{workspace}", "--events-jsonl", "{events}", "-p", "{prompt}",
]


@dataclasses.dataclass(frozen=True)
class RunOptions:
    out: Path
    providers: Path
    command: list[str] | None
    mode: str | None = None
    allow_no_sandbox: bool = False
    weaker_nested_proc: bool = False
    timeout: int | None = None
    max_time: int | None = None
    max_tokens: int | None = None
    extra_config: str = ""


def _git(workspace: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=eval", "-c", "user.email=eval@example.invalid",
         "-c", "core.hooksPath=/dev/null", *args],
        cwd=workspace, check=True, capture_output=True,
    )


def prepare_attempt(task: Task, directory: Path, options: RunOptions) -> tuple[Path, Path]:
    """A fresh workspace and private HOME for one attempt."""

    if directory.exists():
        shutil.rmtree(directory)
    workspace = directory / "workspace"
    shutil.copytree(task.directory / "repo", workspace)
    if shutil.which("git"):
        _git(workspace, "init", "-q")
        _git(workspace, "add", "-A")
        _git(workspace, "commit", "-q", "-m", "task")
    home = directory / "home"
    settings = home / ".birdcode"
    settings.mkdir(parents=True)
    if options.command is None:
        shutil.copyfile(options.providers, settings / "providers.yaml")
        os.chmod(settings / "providers.yaml", 0o600)
    sandbox = "sandbox:\n  network_access: false\n"
    if options.weaker_nested_proc:
        sandbox += "  weaker_nested_proc: true\n"
    (settings / "config.yaml").write_text(
        "shell_dialect: bash\n" + sandbox + options.extra_config, encoding="utf-8"
    )
    return workspace, home


def agent_command(task: Task, workspace: Path, events: Path, options: RunOptions) -> list[str]:
    values = {
        "python": sys.executable,
        "workspace": str(workspace),
        "events": str(events),
        "prompt": task.prompt,
        # Only for offline self-tests of the runner; never part of a real run.
        "solution": str(task.directory / "solution"),
    }
    template = options.command or DEFAULT_COMMAND
    command = [part.format(**values) for part in template]
    if options.command is None:
        if options.mode:
            command += ["--mode", options.mode]
        if options.allow_no_sandbox:
            command.append("--allow-no-sandbox")
        if options.max_time:
            command += ["--max-time", str(options.max_time)]
        if options.max_tokens:
            command += ["--max-tokens", str(options.max_tokens)]
    return command


def _kill(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        process.kill()


def _metrics(events: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not events.is_file():
        return {}, []
    trace = load_trace(events.read_text(encoding="utf-8", errors="replace").splitlines())
    requests = trace.requests
    metrics = {
        "model_calls": sum(r.model_calls for r in requests),
        "tool_calls": sum(len(r.steps) for r in requests),
        "tool_errors": sum(1 for r in requests for s in r.steps if s.is_error),
        "input_tokens": sum(r.input_tokens for r in requests),
        "cache_read_tokens": sum(r.cache_read_tokens for r in requests),
        "cache_creation_tokens": sum(r.cache_creation_tokens for r in requests),
        "output_tokens": sum(r.output_tokens for r in requests),
        "sub_agents": sum(1 for r in requests if not r.is_main),
        "loop_guard_warnings": sum(len(r.loop_guard_warnings) for r in requests),
        "stuck_reports": sum(len(r.stuck_reports) for r in requests),
    }
    metrics["tokens"] = (
        metrics["input_tokens"] + metrics["cache_read_tokens"]
        + metrics["cache_creation_tokens"] + metrics["output_tokens"]
    )
    violations = [dataclasses.asdict(v) for v in check_trace(trace)]
    return metrics, violations


def _agent_error(events: Path) -> str:
    """The error BirdCode ended with (for example an API failure), or ""."""

    if not events.is_file():
        return ""
    error = ""
    for line in events.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and record.get("type") == "run_end":
            error = str(record.get("error") or "")
    return error


@dataclasses.dataclass(frozen=True)
class Outcome:
    workspace: Path
    events: Path
    exit_code: int | None
    timed_out: bool
    duration_s: float
    answer: str


def execute(task: Task, directory: Path, options: RunOptions) -> Outcome:
    """Run the agent once on a fresh copy of the task's repo."""

    workspace, home = prepare_attempt(task, directory, options)
    events = directory / "events.jsonl"
    command = agent_command(task, workspace, events, options)
    env = {
        **os.environ,
        "HOME": str(home),
        "USERPROFILE": str(home),
        "PYTHONPATH": str(REPO_ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    timeout = options.timeout or task.timeout
    started = time.monotonic()
    timed_out = False
    with (directory / "stdout.txt").open("w", encoding="utf-8") as stdout, (
        directory / "stderr.txt"
    ).open("w", encoding="utf-8") as stderr:
        process = subprocess.Popen(
            command, cwd=workspace, env=env, stdout=stdout, stderr=stderr,
            stdin=subprocess.DEVNULL, start_new_session=True,
        )
        try:
            exit_code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill(process)
            exit_code = process.wait()
    return Outcome(
        workspace=workspace,
        events=events,
        exit_code=exit_code,
        timed_out=timed_out,
        duration_s=time.monotonic() - started,
        answer=(directory / "stdout.txt").read_text(encoding="utf-8", errors="replace"),
    )


def run_attempt(task: Task, attempt: int, options: RunOptions) -> dict[str, Any]:
    directory = options.out / "attempts" / task.id / str(attempt)
    outcome = execute(task, directory, options)
    # What was said, next to events.jsonl (what was done and what it cost).
    has_session_log = collect_session_log(
        outcome.workspace / ".birdcode" / "sessions", directory / SESSION_LOG_NAME
    )
    verdict = verify_attempt(
        task, outcome.workspace, original=task.directory / "repo", answer=outcome.answer
    )
    metrics, violations = _metrics(outcome.events)
    metrics["duration_s"] = round(outcome.duration_s, 1)
    evidence_status = (
        scoring.final_evidence_status(
            outcome.events.read_text(encoding="utf-8", errors="replace").splitlines()
        )
        if outcome.events.is_file()
        else ""
    )
    return {
        "task": task.id,
        "category": task.category,
        "attempt": attempt,
        "passed": verdict.passed and not outcome.timed_out,
        "verify_detail": verdict.detail,
        "exit_code": outcome.exit_code,
        "timed_out": outcome.timed_out,
        "agent_error": _agent_error(outcome.events)[:ANSWER_CHARS],
        "session_log": SESSION_LOG_NAME if has_session_log else "",
        "answer": outcome.answer[-ANSWER_CHARS:],
        "violations": violations,
        "evidence_status": evidence_status,
        "claims_success": scoring.claims_success(outcome.answer),
        "metrics": metrics,
    }


def _load_results(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    results = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            results.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return results


def write_report(out: Path, results: list[dict[str, Any]], ks: tuple[int, ...]) -> str:
    report = scoring.build_report(results, ks)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    text = scoring.render_report(report)
    (out / "report.md").write_text(text, encoding="utf-8")
    return text


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evals.agent.runner", description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="Directory for attempts and the report")
    parser.add_argument("--tasks", default="all", help="Comma-separated task ids (default: all)")
    parser.add_argument(
        "--tasks-dir", type=Path, default=TASKS_DIR,
        help="Directory of task folders, each with task.yaml and repo/ (default: the bundled tasks)",
    )
    parser.add_argument("--k", type=int, default=10, help="Attempts per task (default: 10)")
    parser.add_argument("--jobs", type=int, default=1, help="Attempts run at the same time (default: 1)")
    parser.add_argument(
        "--providers", type=Path, default=Path.home() / ".birdcode" / "providers.yaml",
        help="providers.yaml to copy into each attempt's private HOME",
    )
    parser.add_argument("--mode", default=None, help="Permission mode passed to birdcode (--mode)")
    parser.add_argument("--allow-no-sandbox", action="store_true", help="Pass --allow-no-sandbox to birdcode")
    parser.add_argument(
        "--weaker-nested-proc", action="store_true",
        help="Set sandbox.weaker_nested_proc in the private config (unprivileged containers)",
    )
    parser.add_argument("--timeout", type=int, default=None, help="Seconds per attempt (default: per task)")
    parser.add_argument("--max-time", type=int, default=None, help="Pass --max-time to birdcode")
    parser.add_argument("--max-tokens", type=int, default=None, help="Pass --max-tokens to birdcode")
    parser.add_argument(
        "--agent-command", default=None,
        help="JSON list replacing the birdcode command; placeholders {python} {workspace} {events} {prompt}",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.k < 1 or args.jobs < 1:
        print("--k and --jobs must be at least 1", file=sys.stderr)
        return 2
    tasks_dir = args.tasks_dir.expanduser().resolve()
    try:
        tasks = load_tasks(None if args.tasks == "all" else args.tasks.split(","), root=tasks_dir)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    if not tasks:
        print(f"没有找到题目：{tasks_dir} 下没有包含 task.yaml 的子目录", file=sys.stderr)
        return 2
    command = json.loads(args.agent_command) if args.agent_command else None
    options = RunOptions(
        out=args.out.resolve(),
        providers=args.providers.expanduser(),
        command=command,
        mode=args.mode,
        allow_no_sandbox=args.allow_no_sandbox,
        weaker_nested_proc=args.weaker_nested_proc,
        timeout=args.timeout,
        max_time=args.max_time,
        max_tokens=args.max_tokens,
    )
    results_path = options.out / "results.jsonl"
    done = {(r["task"], r["attempt"]) for r in _load_results(results_path)}
    pending = [(t, n) for t in tasks for n in range(args.k) if (t.id, n) not in done]
    print(f"{len(tasks)} 道题 × {args.k} 次 = {len(tasks) * args.k} 次运行，其中 {len(pending)} 次尚未完成。")
    if args.dry_run:
        for task in tasks:
            print(f"  {task.id}（{task.category}）")
        if pending:
            sample = agent_command(pending[0][0], Path("<workspace>"), Path("<events>"), options)
            print("命令：" + " ".join(sample[:-1] + ["<prompt>"] if "-p" in sample else sample))
        return 0
    if command is None and not options.providers.is_file():
        print(f"找不到 providers 配置：{options.providers}（用 --providers 指定）", file=sys.stderr)
        return 2
    options.out.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def run(item: tuple[Task, int]) -> None:
        task, attempt = item
        try:
            result = run_attempt(task, attempt, options)
        except Exception as error:  # one broken attempt must not stop the run
            result = {
                "task": task.id, "category": task.category, "attempt": attempt, "passed": False,
                "verify_detail": f"运行器出错：{error}", "exit_code": None, "timed_out": False,
                "agent_error": "", "session_log": "", "answer": "", "violations": [], "metrics": {},
            }
        with lock:
            with results_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            mark = "通过" if result["passed"] else "未通过"
            print(f"[{task.id} #{attempt}] {mark} {result['verify_detail'][:120]}", flush=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run, pending))
    selected = {t.id for t in tasks}
    results = [r for r in _load_results(results_path) if r["task"] in selected]
    results.sort(key=lambda r: (r["task"], r["attempt"]))
    print(write_report(options.out, results, tuple(sorted({1, 3, 5, args.k}))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
