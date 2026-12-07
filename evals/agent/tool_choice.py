"""Tool choice: grade the first tool call the model makes for short requests.

    python -m evals.agent.tool_choice --out runs/tools-1
    python -m evals.agent.tool_choice --out runs/tools-1 --repeat 3 --cases find-definition,run-tests

Each case runs ``birdcode -p`` in a fresh copy of ``tool_choice_data/repo`` with
``max_iterations: 1``: the model makes one call, BirdCode runs at most that one
tool, then asks for a tool-free wrap-up. The first tool call in the trace is
compared with the case. Every case costs about two model calls.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

import yaml

from evals.agent.runner import RunOptions, execute
from evals.agent.tasks import Task
from birdcode.trace_analysis import load_trace

HERE = Path(__file__).resolve().parent
# Holds repo/, the project every case runs in.
TOOL_CHOICE_DIR = HERE / "tool_choice_data"
CASES_FILE = HERE / "tool_choice_cases.yaml"
NO_TOOL = "（不调用工具）"


@dataclasses.dataclass(frozen=True)
class ToolChoiceCase:
    id: str
    prompt: str
    expect_tool: str | None
    expect_args: dict[str, str] = dataclasses.field(default_factory=dict)
    accept_tools: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class Grade:
    passed: bool
    first_tool: str | None
    detail: str = ""


def load_cases(path: Path = CASES_FILE, selected: list[str] | None = None) -> list[ToolChoiceCase]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cases = []
    for entry in raw:
        unknown = set(entry) - {"id", "prompt", "expect", "args", "also"}
        if unknown:
            raise ValueError(f"{entry.get('id')}: unknown fields {sorted(unknown)}")
        expect = entry["expect"]
        args = entry.get("args") or {}
        for pattern in args.values():
            re.compile(pattern)
        cases.append(
            ToolChoiceCase(
                id=entry["id"],
                prompt=entry["prompt"],
                expect_tool=expect,
                expect_args=dict(args),
                accept_tools=tuple(([expect] if expect else []) + list(entry.get("also") or [])),
            )
        )
    if selected:
        by_id = {c.id: c for c in cases}
        missing = [s for s in selected if s not in by_id]
        if missing:
            raise ValueError(f"unknown cases: {', '.join(missing)}")
        cases = [by_id[s] for s in selected]
    return cases


def grade(case: ToolChoiceCase, trace_lines: Iterable[str]) -> Grade:
    trace = load_trace(trace_lines)
    main = next((r for r in trace.requests if r.is_main), None)
    first = main.steps[0] if main is not None and main.steps else None
    if first is None:
        if case.expect_tool is None:
            return Grade(True, None)
        return Grade(False, None, f"没有调用工具，期望 {case.expect_tool}")
    if case.expect_tool is None:
        return Grade(False, first.name, f"不该调用工具，却调用了 {first.name}")
    accepted = case.accept_tools or (case.expect_tool,)
    if first.name not in accepted:
        return Grade(False, first.name, f"调用了 {first.name}，期望 {'/'.join(accepted)}")
    if first.name == case.expect_tool:
        for name, pattern in case.expect_args.items():
            value = first.arguments.get(name)
            if value is None or not re.search(pattern, str(value)):
                return Grade(False, first.name, f"参数 {name}={value!r} 不符合 {pattern}")
    return Grade(True, first.name)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evals.agent.tool_choice", description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", default="all", help="Comma-separated case ids (default: all)")
    parser.add_argument("--repeat", type=int, default=1, help="Runs per case (default: 1)")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--providers", type=Path, default=Path.home() / ".birdcode" / "providers.yaml")
    parser.add_argument("--mode", default=None)
    parser.add_argument("--allow-no-sandbox", action="store_true")
    parser.add_argument("--weaker-nested-proc", action="store_true")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--agent-command", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def render(results: list[dict[str, Any]]) -> str:
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    by_tool: dict[str, list[bool]] = {}
    for result in results:
        by_tool.setdefault(result["expect"] or NO_TOOL, []).append(result["passed"])
    confusion = Counter(
        (r["expect"] or NO_TOOL, r["first_tool"] or NO_TOOL) for r in results if not r["passed"]
    )
    lines = [
        "# 工具选择",
        "",
        f"{total} 次运行，第一次调用正确 {passed} 次（{passed / total:.0%}）。" if total else "没有结果。",
        "",
        "| 期望 | 运行 | 正确 |",
        "|---|---|---|",
    ]
    for tool, marks in sorted(by_tool.items()):
        lines.append(f"| {tool} | {len(marks)} | {sum(marks)} |")
    if confusion:
        lines += ["", "## 选错的情况", "", "| 期望 | 实际 | 次数 |", "|---|---|---|"]
        for (expect, actual), count in confusion.most_common():
            lines.append(f"| {expect} | {actual} | {count} |")
    failures = [r for r in results if not r["passed"]]
    if failures:
        lines += ["", "## 明细", ""]
        lines += [f"- {r['case']} #{r['run']}：{r['detail']}" for r in failures]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        cases = load_cases(selected=None if args.cases == "all" else args.cases.split(","))
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    print(f"{len(cases)} 个用例 × {args.repeat} 次 = {len(cases) * args.repeat} 次运行，每次约 2 次模型调用。")
    if args.dry_run:
        return 0
    options = RunOptions(
        out=args.out.resolve(),
        providers=args.providers.expanduser(),
        command=json.loads(args.agent_command) if args.agent_command else None,
        mode=args.mode,
        allow_no_sandbox=args.allow_no_sandbox,
        weaker_nested_proc=args.weaker_nested_proc,
        timeout=args.timeout,
        extra_config="max_iterations: 1\n",
    )
    if options.command is None and not options.providers.is_file():
        print(f"找不到 providers 配置：{options.providers}（用 --providers 指定）", file=sys.stderr)
        return 2
    options.out.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    lock = threading.Lock()

    def run(item: tuple[ToolChoiceCase, int]) -> None:
        case, n = item
        task = Task(id=case.id, category="tool-choice", prompt=case.prompt, directory=TOOL_CHOICE_DIR)
        directory = options.out / "attempts" / case.id / str(n)
        try:
            outcome = execute(task, directory, options)
            lines = outcome.events.read_text(encoding="utf-8").splitlines() if outcome.events.is_file() else []
            verdict = grade(case, lines)
        except Exception as error:  # one broken run must not stop the others
            verdict = Grade(False, None, f"运行出错：{error}")
        record = {
            "case": case.id, "run": n, "expect": case.expect_tool,
            "first_tool": verdict.first_tool, "passed": verdict.passed, "detail": verdict.detail,
        }
        with lock:
            results.append(record)
            print(f"[{case.id} #{n}] {'正确' if verdict.passed else '错误'} {verdict.detail}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        list(pool.map(run, [(c, n) for c in cases for n in range(args.repeat)]))
    results.sort(key=lambda r: (r["case"], r["run"]))
    (options.out / "results.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8"
    )
    text = render(results)
    (options.out / "report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
