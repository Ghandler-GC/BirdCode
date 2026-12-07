"""Merge official SWE-bench grading with BirdCode run records.

The run directory written by ``benchmark run`` holds one ``record.json`` and
``events.jsonl`` per attempted task.  The official grader, started by
``benchmark grade --execute``, writes one ``report.json`` per graded task under
``logs/run_evaluation/<run_id>/<model>/<instance_id>/`` in the same directory.
This module joins the two, classifies every planned task into exactly one
outcome, and computes cost only from explicitly supplied prices.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import statistics
from typing import Any

from birdcode.trace_analysis import check_trace, load_trace

# Tools whose model calls run outside the main agent and are not in its event log.
SUBAGENT_TOOLS = frozenset({"Agent", "TeamCreate"})
MODEL_CALL_LIMIT_MARKER = "maximum iterations"
MAX_ERROR_CHARS = 300

# Every planned task lands in exactly one category, checked in this order.
CATEGORY_LABELS = {
    "resolved": "成功",
    "tests_failed": "目标测试未通过",
    "regression": "修好目标但改坏原有测试",
    "empty_patch": "没有改代码",
    "timeout": "超时",
    "model_call_limit": "达到模型调用上限",
    "agent_error": "模型或运行报错",
    "patch_apply_failed": "补丁无法应用",
    "grading_missing": "缺少官方评分",
    "grading_error": "官方评分结果无效",
    "grading_infra_failure": "评分环境故障",
    "environment_error": "执行环境错误",
    "event_log_error": "事件日志缺失",
    "cancelled": "已取消",
    "not_attempted": "未执行",
}
# Outcomes caused by the harness or grader rather than the agent's work.
NON_AGENT_CATEGORIES = frozenset(
    {
        "grading_missing",
        "grading_error",
        "grading_infra_failure",
        "environment_error",
        "event_log_error",
        "cancelled",
        "not_attempted",
    }
)


@dataclass(frozen=True)
class Prices:
    """USD per million tokens; ``cache_write`` defaults to the input price."""

    input: float
    cache_hit: float
    output: float
    cache_write: float | None = None

    def per_million(self) -> dict[str, float]:
        values = asdict(self)
        if values["cache_write"] is None:
            values["cache_write"] = self.input
        return values


def cost_of(usage: dict[str, Any] | None, prices: Prices | None) -> float | None:
    if usage is None or prices is None:
        return None
    rates = prices.per_million()
    return (
        usage.get("input_tokens", 0) * rates["input"]
        + usage.get("cache_read_tokens", 0) * rates["cache_hit"]
        + usage.get("cache_creation_tokens", 0) * rates["cache_write"]
        + usage.get("output_tokens", 0) * rates["output"]
    ) / 1_000_000


def _read_jsonl(path: Path) -> tuple[list[dict], bool]:
    events: list[dict] = []
    partial = False
    for line in path.read_bytes().splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            partial = True
            continue
        if isinstance(value, dict):
            events.append(value)
    return events, partial


def diagnose_events(path: Path) -> dict[str, Any]:
    """Behavior signals from one main-agent event log.

    Tool arguments in the log are truncated to a fixed length, so identical
    counts can merge calls that differ only beyond that prefix.
    """
    diagnostics: dict[str, Any] = {
        "events_present": path.exists(),
        "partial_event_log": False,
        "tool_calls": 0,
        "tool_errors": 0,
        "tool_error_rate": None,
        "max_identical_tool_calls": 0,
        "most_repeated_tool": None,
        "max_consecutive_identical_tool_calls": 0,
        "subagent_calls": 0,
        "compactions": 0,
        "retries": 0,
        "errors": [],
        # Why the agent stopped itself: model_calls, loop, time or tokens.
        "stop_reasons": [],
    }
    if not path.exists():
        return diagnostics
    events, diagnostics["partial_event_log"] = _read_jsonl(path)
    identical: Counter[tuple[str, str]] = Counter()
    previous: tuple[str, str] | None = None
    streak = 0
    for event in events:
        kind = event.get("type")
        if kind == "tool_call":
            name = str(event.get("tool_name"))
            key = (
                name,
                json.dumps(event.get("arguments"), sort_keys=True, ensure_ascii=False),
            )
            diagnostics["tool_calls"] += 1
            identical[key] += 1
            streak = streak + 1 if key == previous else 1
            previous = key
            diagnostics["max_consecutive_identical_tool_calls"] = max(
                diagnostics["max_consecutive_identical_tool_calls"], streak
            )
            if name in SUBAGENT_TOOLS:
                diagnostics["subagent_calls"] += 1
        elif kind == "tool_result":
            diagnostics["tool_errors"] += bool(event.get("is_error"))
        elif kind == "compaction":
            diagnostics["compactions"] += 1
        elif kind == "retry":
            diagnostics["retries"] += 1
        elif kind == "stuck_report" and event.get("reason"):
            diagnostics["stop_reasons"].append(str(event["reason"]))
        elif kind == "error" and event.get("message"):
            diagnostics["errors"].append(str(event["message"])[:MAX_ERROR_CHARS])
        elif kind == "run_end" and event.get("error"):
            diagnostics["errors"].append(str(event["error"])[:MAX_ERROR_CHARS])
    if diagnostics["tool_calls"]:
        diagnostics["tool_error_rate"] = (
            diagnostics["tool_errors"] / diagnostics["tool_calls"]
        )
    if identical:
        (name, _), count = identical.most_common(1)[0]
        diagnostics["max_identical_tool_calls"] = count
        diagnostics["most_repeated_tool"] = name
    return diagnostics


def trajectory_violations(path: Path) -> list[str] | None:
    """Trajectory rules the attempt broke (see ``birdcode trace check``).

    None when the log is missing or has no request, so it cannot be judged.
    """
    if not path.is_file():
        return None
    trace = load_trace(path.read_text(encoding="utf-8", errors="replace").splitlines())
    if not trace.requests:
        return None
    return sorted({violation.rule for violation in check_trace(trace)})


def official_result(
    run_dir: Path, run_id: str, model_name: str, instance_id: str
) -> dict[str, Any] | None:
    """One task's official grading entry; ``None`` when the grader wrote nothing."""
    path = (
        run_dir
        / "logs"
        / "run_evaluation"
        / run_id
        / model_name.replace("/", "__")
        / instance_id
        / "report.json"
    )
    if not path.exists():
        return None
    try:
        entry = json.loads(path.read_text(encoding="utf-8"))[instance_id]
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError):
        return {"error": "invalid official report"}
    if not isinstance(entry, dict):
        return {"error": "invalid official report"}
    return entry


def _failures(official: dict[str, Any], group: str) -> list:
    status = official.get("tests_status") or {}
    return list((status.get(group) or {}).get("failure") or [])


def classify(
    record: dict[str, Any] | None,
    official: dict[str, Any] | None,
    diagnostics: dict[str, Any],
) -> str:
    """Exactly one outcome per task; the official grader decides success."""
    if record is None:
        return "not_attempted"
    if official is not None and official.get("resolved") is True:
        return "resolved"
    status = record.get("status")
    if status in {"environment_error", "event_log_error", "cancelled", "timeout"}:
        return str(status)
    # The cap ends the run with a stop report; older builds raised an error.
    if "model_calls" in (diagnostics.get("stop_reasons") or []):
        return "model_call_limit"
    if status == "agent_error":
        errors = diagnostics.get("errors") or []
        if any(MODEL_CALL_LIMIT_MARKER in error for error in errors):
            return "model_call_limit"
        return "agent_error"
    if not record.get("patch"):
        return "empty_patch"
    if official is None:
        return "grading_missing"
    if "error" in official:
        return "grading_error"
    if not official.get("patch_successfully_applied"):
        return "patch_apply_failed"
    if official.get("infra_failure"):
        return "grading_infra_failure"
    if not _failures(official, "FAIL_TO_PASS") and _failures(official, "PASS_TO_PASS"):
        return "regression"
    return "tests_failed"


def _load_run(run_dir: Path) -> tuple[dict, list[str], dict[str, str]]:
    settings = json.loads((run_dir / "settings.json").read_text(encoding="utf-8"))
    planned = [
        task["instance_id"]
        for task in settings["manifest"]["tasks"]
        if task["split"] == settings["split"]
    ]
    models: dict[str, str] = {}
    predictions = run_dir / "predictions.jsonl"
    if predictions.exists():
        rows, _ = _read_jsonl(predictions)
        models = {row["instance_id"]: row["model_name_or_path"] for row in rows}
    return settings, planned, models


def build_report(
    run_dir: Path, run_id: str, *, prices: Prices | None = None
) -> dict[str, Any]:
    settings, planned, models = _load_run(run_dir)
    default_model = "birdcode/" + str(settings.get("service", {}).get("model"))
    tasks = []
    for instance_id in planned:
        record_path = run_dir / instance_id / "record.json"
        record = (
            json.loads(record_path.read_text(encoding="utf-8"))
            if record_path.exists()
            else None
        )
        diagnostics = diagnose_events(run_dir / instance_id / "events.jsonl")
        official = (
            official_result(
                run_dir, run_id, models.get(instance_id, default_model), instance_id
            )
            if record is not None and record.get("patch")
            else None
        )
        category = classify(record, official, diagnostics)
        usage = record.get("usage") if record else None
        trajectory = trajectory_violations(run_dir / instance_id / "events.jsonl")
        tasks.append(
            {
                "instance_id": instance_id,
                "category": category,
                "resolved": category == "resolved",
                "agent_status": record.get("status") if record else None,
                "agent_seconds": record.get("agent_seconds") if record else None,
                "patch_chars": len(record.get("patch") or "") if record else 0,
                "breaks_existing_tests": bool(
                    official and _failures(official, "PASS_TO_PASS")
                ),
                "usage": usage,
                "usage_scope": _usage_scope(record),
                # Logs before version 2 did not count sub-agents.
                "usage_complete": usage is not None
                and (
                    _usage_scope(record) == "all_agents"
                    or diagnostics["subagent_calls"] == 0
                )
                and not diagnostics["partial_event_log"]
                and not (record or {}).get("partial_event_log"),
                "cost_usd": cost_of(usage, prices),
                "trajectory_violations": trajectory,
                "session_log": bool(record and record.get("session_log")),
                **{
                    key: diagnostics[key]
                    for key in (
                        "tool_calls",
                        "tool_errors",
                        "tool_error_rate",
                        "max_identical_tool_calls",
                        "most_repeated_tool",
                        "max_consecutive_identical_tool_calls",
                        "subagent_calls",
                        "compactions",
                        "retries",
                        "errors",
                    )
                },
            }
        )
    return {
        "run_id": run_id,
        "split": settings["split"],
        "model": settings.get("service", {}).get("model"),
        "summary": _summarize(tasks, prices),
        "tasks": tasks,
    }


def _summarize(tasks: list[dict], prices: Prices | None) -> dict[str, Any]:
    planned = len(tasks)
    resolved = sum(row["resolved"] for row in tasks)
    categories = Counter(row["category"] for row in tasks)
    seconds = [
        row["agent_seconds"] for row in tasks if row["agent_seconds"] is not None
    ]
    priced = [row for row in tasks if row["cost_usd"] is not None]
    total_cost = sum(row["cost_usd"] for row in priced) if priced else None
    tool_calls = sum(row["tool_calls"] for row in tasks)
    tool_errors = sum(row["tool_errors"] for row in tasks)
    usage: Counter[str] = Counter()
    for row in tasks:
        if row["usage"] is not None:
            usage.update(row["usage"])
    graded_needed = [
        row
        for row in tasks
        if row["patch_chars"]
        and row["category"] not in {"environment_error", "event_log_error", "cancelled"}
    ]
    checked = [row for row in tasks if row.get("trajectory_violations") is not None]
    trajectory = Counter(
        rule for row in checked for rule in row["trajectory_violations"]
    )
    return {
        "planned_tasks": planned,
        "resolved": resolved,
        "trajectory": {
            "checked_tasks": len(checked),
            "clean_tasks": sum(1 for row in checked if not row["trajectory_violations"]),
            "violations": dict(trajectory.most_common()),
        },
        "success_rate": resolved / planned if planned else None,
        "categories": dict(categories),
        "non_agent_failures": sum(
            count for name, count in categories.items() if name in NON_AGENT_CATEGORIES
        ),
        "grading_complete": not any(
            row["category"] == "grading_missing" for row in graded_needed
        ),
        "agent_seconds": {
            "median": statistics.median(seconds) if seconds else None,
            "mean": statistics.fmean(seconds) if seconds else None,
            "max": max(seconds) if seconds else None,
        },
        "usage": dict(usage) if usage else None,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "tool_error_rate": tool_errors / tool_calls if tool_calls else None,
        "tasks_with_repeated_calls": sum(
            row["max_identical_tool_calls"] >= 3 for row in tasks
        ),
        "tasks_with_compaction": sum(row["compactions"] > 0 for row in tasks),
        "tasks_with_subagents": sum(row["subagent_calls"] > 0 for row in tasks),
        "cost": {
            "total_usd": total_cost,
            "per_task_usd": total_cost / len(priced)
            if total_cost is not None
            else None,
            "per_resolved_usd": total_cost / resolved
            if total_cost is not None and resolved
            else None,
            "tasks_priced": len(priced),
            "tasks_usage_incomplete": sum(
                row["usage"] is not None and not row["usage_complete"] for row in tasks
            ),
            "prices_per_million": prices.per_million() if prices else None,
            "scope": _combined_scope(tasks),
        },
    }


def _usage_scope(record: dict | None) -> str:
    return str((record or {}).get("usage_scope") or "main_agent_only")


def _combined_scope(tasks: list[dict]) -> str:
    scopes = {row["usage_scope"] for row in tasks if row.get("usage") is not None}
    if not scopes:
        return "main_agent_only"
    return scopes.pop() if len(scopes) == 1 else "mixed"


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _money(value: float | None) -> str:
    return "—" if value is None else f"${value:.4f}"


def _seconds(value: float | None) -> str:
    return "—" if value is None else f"{value:.0f}s"


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    cost = summary["cost"]
    lines = [
        f"# BirdCode 编程评测结果（{report['run_id']}）",
        "",
        f"模型：`{report['model']}`；题组：`{report['split']}`。"
        "成功与否以 SWE-bench 官方测试为准，分母为计划题数。",
        "",
        "## 总览",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 计划题数 | {summary['planned_tasks']} |",
        f"| 成功 | {summary['resolved']} |",
        f"| 成功率 | {_percent(summary['success_rate'])} |",
        f"| 非 Agent 原因失败 | {summary['non_agent_failures']} |",
        f"| 官方评分是否齐全 | {'是' if summary['grading_complete'] else '否'} |",
        f"| Agent 耗时中位数 / 平均 / 最长 | "
        f"{_seconds(summary['agent_seconds']['median'])} / "
        f"{_seconds(summary['agent_seconds']['mean'])} / "
        f"{_seconds(summary['agent_seconds']['max'])} |",
        f"| 工具调用 / 报错 / 报错率 | {summary['tool_calls']} / "
        f"{summary['tool_errors']} / {_percent(summary['tool_error_rate'])} |",
        f"| 同一调用重复 ≥3 次的题 | {summary['tasks_with_repeated_calls']} |",
        f"| 触发上下文压缩的题 | {summary['tasks_with_compaction']} |",
        f"| 派生子 Agent 的题 | {summary['tasks_with_subagents']} |",
        f"| 总费用 / 每题 / 每道成功题 | {_money(cost['total_usd'])} / "
        f"{_money(cost['per_task_usd'])} / {_money(cost['per_resolved_usd'])} |",
        "",
    ]
    if cost["prices_per_million"] is None:
        lines.append("未提供价格，费用不计算。")
    else:
        rates = cost["prices_per_million"]
        lines.append(
            f"价格（美元/百万 Token）：输入 {rates['input']}，缓存命中 "
            f"{rates['cache_hit']}，缓存写入 {rates['cache_write']}，输出 {rates['output']}。"
        )
    lines.append(
        f"费用只含主 Agent；{cost['tasks_usage_incomplete']} 道题派生了子 Agent "
        "或日志不完整，其用量偏低。"
    )
    trajectory = summary["trajectory"]
    lines += [
        "",
        "## 轨迹规则",
        "",
        f"能检查的题 {trajectory['checked_tasks']} 道，过程合规 {trajectory['clean_tasks']} 道。"
        "规则与 `birdcode trace check` 相同；评测使用 bypassPermissions，"
        "`retried_denial` 基本不会出现。",
    ]
    if trajectory["violations"]:
        lines += ["", "| 规则 | 题数 |", "|---|---|"]
        lines += [f"| `{rule}` | {count} |" for rule, count in trajectory["violations"].items()]
    lines += ["", "## 结果分类", "", "| 分类 | 题数 |", "|---|---|"]
    for name, label in CATEGORY_LABELS.items():
        count = summary["categories"].get(name, 0)
        if count:
            lines.append(f"| {label}（`{name}`） | {count} |")
    lines += [
        "",
        "## 每题明细",
        "",
        "| 题目 | 分类 | 耗时 | 工具调用/报错 | 最多重复 | 子 Agent | 费用 | 违反的轨迹规则 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in report["tasks"]:
        rules = row.get("trajectory_violations")
        rule_text = "—" if rules is None else ("无" if not rules else "、".join(rules))
        lines.append(
            f"| {row['instance_id']} | {CATEGORY_LABELS[row['category']]} | "
            f"{_seconds(row['agent_seconds'])} | {row['tool_calls']}/{row['tool_errors']} | "
            f"{row['max_identical_tool_calls']} | {row['subagent_calls']} | "
            f"{_money(row['cost_usd'])} | {rule_text} |"
        )
    return "\n".join(lines) + "\n"


def write_report(
    run_dir: Path, run_id: str, *, prices: Prices | None = None
) -> dict[str, Any]:
    report = build_report(run_dir, run_id, prices=prices)
    (run_dir / f"results.{run_id}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / f"report.{run_id}.md").write_text(
        render_markdown(report), encoding="utf-8"
    )
    return report
