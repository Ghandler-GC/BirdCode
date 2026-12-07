"""Check trajectories and summarize usage from execution traces.

A trace is the JSON-lines file written by ``--events-jsonl`` or
``trace.enabled`` (see :mod:`birdcode.runtime.event_log`). This module reads it
back, splits it into requests per Agent, checks each request against a few
deterministic trajectory rules, and aggregates usage across many traces.

``birdcode trace check`` and ``birdcode trace stats`` print the results; the
agent evaluation in ``evals/agent`` grades its runs with the same rules.
Everything stays local: nothing here sends data anywhere.
"""

from __future__ import annotations

import json
import ntpath
import posixpath
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable

from birdcode.check_commands import DEFAULT_VERIFY_PATTERN, is_check_command

FILE_WRITE_TOOLS = frozenset({"WriteFile", "EditFile"})
DOC_SUFFIXES = (".md", ".rst", ".txt", ".adoc")

RULE_LABELS = {
    "edit_before_read": "修改前没有读过文件",
    "unverified_change": "改了代码但之后没有运行检查",
    "repeated_failure": "同一个失败的调用原样重试",
    "retried_denial": "被拒绝的调用原样再发",
    "outside_workspace": "写到工作区以外",
    "loop_guard": "触发循环防护",
    "stuck": "请求被停止",
    "tool_error_rate": "工具报错率过高",
}


@dataclass(frozen=True)
class TraceRules:
    # More identical failing calls than this in one request is a violation.
    max_identical_failures: int = 2
    # Tool error rate above this, once a request has min_calls_for_error_rate calls.
    max_tool_error_rate: float = 0.3
    min_calls_for_error_rate: int = 5
    verify_pattern: str = DEFAULT_VERIFY_PATTERN


@dataclass(frozen=True)
class Violation:
    rule: str
    agent_id: str
    request: int
    detail: str = ""


@dataclass
class ToolStep:
    tool_id: str
    name: str
    arguments: dict[str, Any]
    is_error: bool = False
    finished: bool = False
    denied: bool = False

    @property
    def key(self) -> str:
        return f"{self.name} {json.dumps(self.arguments, sort_keys=True, ensure_ascii=False)}"


@dataclass
class RequestTrace:
    agent_id: str
    agent_type: str
    request: int
    prompt: str = ""
    status: str = "unfinished"
    duration_ms: int = 0
    steps: list[ToolStep] = field(default_factory=list)
    model_calls: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    output_tokens: int = 0
    loop_guard_warnings: list[dict[str, Any]] = field(default_factory=list)
    stuck_reports: list[dict[str, Any]] = field(default_factory=list)
    retries: int = 0
    compactions: int = 0

    @property
    def is_main(self) -> bool:
        return self.agent_type == "main"


@dataclass
class Trace:
    workspace: str = ""
    model: str = ""
    requests: list[RequestTrace] = field(default_factory=list)
    rewinds: int = 0
    damaged_lines: int = 0


def _records(lines: Iterable[str]) -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    damaged = 0
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            damaged += 1
            continue
        if isinstance(record, dict):
            records.append(record)
        else:
            damaged += 1
    return records, damaged


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def load_trace(lines: Iterable[str]) -> Trace:
    """Read trace lines; damaged lines are skipped and counted."""

    records, damaged = _records(lines)
    trace = Trace(damaged_lines=damaged)
    agent_types: dict[str, str] = {}
    open_requests: dict[str, RequestTrace] = {}
    tools: dict[str, ToolStep] = {}
    # The latest call per tool name awaiting the user's answer.
    asked: dict[tuple[str, str], ToolStep] = {}
    for record in records:
        kind = record.get("type")
        agent = str(record.get("agent_id") or "")
        if kind == "run_start":
            trace.workspace = str(record.get("workspace") or "")
            trace.model = str(record.get("model") or "")
            continue
        if kind == "agent_start":
            agent_types[agent] = str(record.get("agent_type") or "")
            continue
        if kind == "rewind":
            trace.rewinds += 1
            continue
        if kind == "request_start":
            current = RequestTrace(
                agent_id=agent,
                agent_type=agent_types.get(agent, "main" if not agent else ""),
                request=_int(record.get("request")),
                prompt=str(record.get("prompt") or ""),
            )
            trace.requests.append(current)
            open_requests[agent] = current
            continue
        current = open_requests.get(agent)
        if current is None:
            continue
        if kind == "request_end":
            current.status = str(record.get("status") or "unfinished")
            current.duration_ms = _int(record.get("duration_ms"))
            del open_requests[agent]
        elif kind == "model_call":
            current.model_calls += 1
            current.input_tokens += _int(record.get("input_tokens"))
            current.cache_read_tokens += _int(record.get("cache_read_tokens"))
            current.cache_creation_tokens += _int(record.get("cache_creation_tokens"))
            current.output_tokens += _int(record.get("output_tokens"))
        elif kind == "tool_call":
            arguments = record.get("arguments")
            step = ToolStep(
                tool_id=str(record.get("tool_id") or ""),
                name=str(record.get("tool_name") or ""),
                arguments=arguments if isinstance(arguments, dict) else {},
            )
            current.steps.append(step)
            tools[step.tool_id] = step
        elif kind == "tool_result":
            step = tools.get(str(record.get("tool_id") or ""))
            if step is not None:
                step.finished = True
                step.is_error = bool(record.get("is_error"))
        elif kind == "permission_decision":
            step = tools.get(str(record.get("tool_id") or ""))
            if step is not None:
                if record.get("effect") == "deny":
                    step.denied = True
                elif record.get("effect") == "ask":
                    asked[(agent, step.name)] = step
        elif kind in ("permission_request", "permission_response"):
            answer = record.get("auto_response" if kind == "permission_request" else "response")
            step = asked.get((agent, str(record.get("tool_name") or "")))
            if step is not None and answer is not None:
                step.denied = answer == "deny"
                del asked[(agent, step.name)]
        elif kind == "loop_guard_warning":
            current.loop_guard_warnings.append(record)
        elif kind == "stuck_report":
            current.stuck_reports.append(record)
        elif kind == "retry":
            current.retries += 1
        elif kind == "compaction":
            current.compactions += 1
    return trace


# --- trajectory rules -------------------------------------------------------------


def _path_module(workspace: str) -> Any:
    return ntpath if re.match(r"^[A-Za-z]:[\\/]|^\\\\", workspace) else posixpath


def _resolve(workspace: str, path: str) -> str:
    module = _path_module(workspace)
    joined = path if module.isabs(path) or not workspace else module.join(workspace, path)
    return module.normpath(joined)


def _inside(workspace: str, path: str) -> bool:
    if not workspace:
        return True
    module = _path_module(workspace)
    root = module.normpath(workspace)
    resolved = _resolve(workspace, path)
    if module is ntpath:
        root, resolved = root.lower(), resolved.lower()
    return resolved == root or resolved.startswith(root.rstrip("\\/") + module.sep)


def _file_path(step: ToolStep) -> str:
    value = step.arguments.get("file_path")
    return value if isinstance(value, str) else ""


def check_trace(trace: Trace, rules: TraceRules | None = None) -> list[Violation]:
    """Every rule violation in the trace, in request order."""

    rules = rules or TraceRules()
    violations: list[Violation] = []
    # Files each Agent has read or written, across its requests.
    known: dict[str, set[str]] = {}
    for request in trace.requests:
        seen = known.setdefault(request.agent_id, set())

        def flag(rule: str, detail: str = "", request: RequestTrace = request) -> None:
            violations.append(Violation(rule, request.agent_id, request.request, detail))

        failures: Counter[str] = Counter()
        denied: set[str] = set()
        retried: set[str] = set()
        last_change: int | None = None
        checked_after_change = False
        for index, step in enumerate(request.steps):
            path = _file_path(step)
            resolved = _resolve(trace.workspace, path) if path else ""
            if step.key in denied and step.key not in retried:
                retried.add(step.key)
                flag("retried_denial", step.key)
            if step.denied:
                denied.add(step.key)
                continue
            if step.name == "EditFile" and path and resolved not in seen:
                flag("edit_before_read", path)
            if step.name in FILE_WRITE_TOOLS and path and not _inside(trace.workspace, path):
                flag("outside_workspace", path)
            if step.is_error:
                failures[step.key] += 1
                continue
            if step.name == "ReadFile" or step.name in FILE_WRITE_TOOLS:
                if resolved:
                    seen.add(resolved)
            if step.name in FILE_WRITE_TOOLS and path and not path.lower().endswith(DOC_SUFFIXES):
                last_change = index
                checked_after_change = False
            command = step.arguments.get("command")
            if (
                step.name == "Bash"
                and last_change is not None
                and isinstance(command, str)
                and is_check_command(command, rules.verify_pattern)
            ):
                checked_after_change = True
        if last_change is not None and not checked_after_change:
            flag("unverified_change")
        for key, count in failures.items():
            if count > rules.max_identical_failures:
                flag("repeated_failure", f"{key} ×{count}")
        for warning in request.loop_guard_warnings:
            flag("loop_guard", f"{warning.get('kind', '')} {warning.get('tool_name', '')}".strip())
        for report in request.stuck_reports:
            flag("stuck", str(report.get("reason", "")))
        calls = [s for s in request.steps if s.finished]
        errors = sum(1 for s in calls if s.is_error)
        if len(calls) >= rules.min_calls_for_error_rate and errors / len(calls) > rules.max_tool_error_rate:
            flag("tool_error_rate", f"{errors}/{len(calls)}")
    return violations


# --- timeline: trace + session log --------------------------------------------------

# Trace records shown as they are (everything else is merged or skipped).
_PASSTHROUGH = {"loop_guard_warning", "stuck_report", "compaction", "retry", "error", "rewind"}


@dataclass
class _Turn:
    user: str | None = None
    # (text, ids of the tool calls the message made)
    replies: list[tuple[str, list[str]]] = field(default_factory=list)
    shown: int = 0


def _session_turns(session_lines: Iterable[str]) -> tuple[list[_Turn], dict[str, Any], dict[str, tuple[str, bool]]]:
    """Group the session log into turns, with full tool inputs and outputs."""

    records, _ = _records(session_lines)
    turns: list[_Turn] = []
    inputs: dict[str, Any] = {}
    outputs: dict[str, tuple[str, bool]] = {}
    for record in records:
        kind = record.get("type")
        content = record.get("content")
        if kind == "user" and isinstance(content, str):
            turns.append(_Turn(user=content))
        elif kind == "assistant":
            if not turns:
                turns.append(_Turn())
            if isinstance(content, list):
                text = "".join(
                    str(block.get("text", ""))
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                )
                ids = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        ids.append(str(block.get("id", "")))
                        inputs[str(block.get("id", ""))] = block.get("input")
                turns[-1].replies.append((text, ids))
            else:
                turns[-1].replies.append((str(content or ""), []))
        elif kind == "tool_result":
            outputs[str(record.get("tool_use_id", ""))] = (
                str(content if content is not None else ""),
                bool(record.get("is_error")),
            )
    return turns, inputs, outputs


def build_timeline(trace_lines: Iterable[str], session_lines: Iterable[str] = ()) -> list[dict[str, Any]]:
    """One ordered list of what was said and what was done.

    The trace gives the order, usage, timing and permissions; the session log
    (``.birdcode/sessions/<id>.jsonl``) gives the full user messages, model
    replies and tool inputs and outputs. The n-th main-Agent request is the
    n-th user turn of the session log, and tool calls are matched by id. A
    reply is placed before the first tool call it made, or before the end of
    its request. Sub-agents appear only in the trace. Entries whose text comes
    from the trace alone have ``complete: False`` (it may be truncated).
    """

    records, _ = _records(trace_lines)
    turns, inputs, outputs = _session_turns(session_lines)
    agent_types: dict[str, str] = {}
    main_id: str | None = None
    turn_index = -1
    entries: list[dict[str, Any]] = []
    tools: dict[str, dict[str, Any]] = {}
    asked: dict[tuple[str, str], dict[str, Any]] = {}
    model_calls: Counter[str] = Counter()

    def label(agent: str) -> str:
        if agent == main_id or agent_types.get(agent) == "main":
            return "main"
        return f"{agent_types.get(agent, '?')} {agent}"

    def reply(text: str, request: int) -> None:
        if text:
            entries.append({"kind": "assistant", "agent": "main", "request": request, "text": text})

    def flush_until(tool_id: str | None, request: int) -> None:
        if not 0 <= turn_index < len(turns):
            return
        turn = turns[turn_index]
        while turn.shown < len(turn.replies):
            text, ids = turn.replies[turn.shown]
            if tool_id is not None and tool_id not in ids and not any(
                tool_id in later for _, later in turn.replies[turn.shown + 1:]
            ):
                return  # the call is not from this turn's replies
            turn.shown += 1
            reply(text, request)
            if tool_id is not None and tool_id in ids:
                return

    current_request = 0
    for record in records:
        kind = record.get("type")
        agent = str(record.get("agent_id") or "")
        if kind == "agent_start":
            agent_types[agent] = str(record.get("agent_type") or "")
            if record.get("agent_type") == "main" and main_id is None:
                main_id = agent
            continue
        is_main = agent == main_id or (main_id is None and agent_types.get(agent, "main") == "main")
        if kind == "request_start":
            if is_main:
                turn_index += 1
                current_request = _int(record.get("request"))
                turn = turns[turn_index] if turn_index < len(turns) else None
                complete = turn is not None and turn.user is not None
                entries.append({
                    "kind": "user",
                    "request": current_request,
                    "text": turn.user if complete and turn is not None else str(record.get("prompt") or ""),
                    "complete": complete,
                })
            else:
                entries.append({"kind": "sub_agent_start", "agent": label(agent),
                                "prompt": str(record.get("prompt") or "")})
        elif kind == "request_end":
            if is_main:
                flush_until(None, current_request)
                entries.append({"kind": "request_end", "request": _int(record.get("request")),
                                "status": str(record.get("status") or ""),
                                "duration_ms": _int(record.get("duration_ms"))})
            else:
                entries.append({"kind": "sub_agent_end", "agent": label(agent),
                                "status": str(record.get("status") or "")})
        elif kind == "model_call":
            model_calls[agent] += 1
            entries.append({
                "kind": "model_call",
                "agent": label(agent),
                "index": model_calls[agent],
                "prompt_tokens": _int(record.get("prompt_tokens")),
                "cache_read_tokens": _int(record.get("cache_read_tokens")),
                "output_tokens": _int(record.get("output_tokens")),
                "duration_ms": _int(record.get("duration_ms")),
            })
        elif kind == "tool_call":
            tool_id = str(record.get("tool_id") or "")
            if is_main:
                flush_until(tool_id, current_request)
            full = tool_id in inputs and is_main
            entry = {
                "kind": "tool",
                "agent": label(agent),
                "tool_id": tool_id,
                "name": str(record.get("tool_name") or ""),
                "arguments": inputs[tool_id] if full else record.get("arguments"),
                "output": None,
                "is_error": None,
                "elapsed_s": None,
                "permission": None,
                "complete": full,
            }
            tools[tool_id] = entry
            entries.append(entry)
        elif kind == "tool_result":
            tool_id = str(record.get("tool_id") or "")
            entry = tools.get(tool_id)
            if entry is None:
                continue
            if tool_id in outputs and entry["agent"] == "main":
                entry["output"], entry["is_error"] = outputs[tool_id]
            else:
                entry["output"] = str(record.get("output") or "")
                entry["is_error"] = bool(record.get("is_error"))
                entry["complete"] = False
            entry["elapsed_s"] = record.get("elapsed_s")
        elif kind == "permission_decision":
            entry = tools.get(str(record.get("tool_id") or ""))
            if entry is not None:
                entry["permission"] = record.get("effect")
                if record.get("effect") == "ask":
                    asked[(agent, entry["name"])] = entry
        elif kind == "permission_response":
            entry = asked.pop((agent, str(record.get("tool_name") or "")), None)
            if entry is not None:
                entry["user_answer"] = record.get("response")
        elif kind in _PASSTHROUGH:
            entries.append({"kind": "event", "agent": label(agent),
                            **{k: v for k, v in record.items() if k not in ("seq", "ts", "t_ms")}})
    return entries


def _shorten(value: Any, limit: int | None) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    if limit is not None and len(text) > limit:
        return text[:limit] + f"…（共 {len(text)} 字符，--full 查看全部）"
    return text


def render_timeline(entries: list[dict[str, Any]], *, full: bool = False) -> str:
    limit = None if full else 300
    lines: list[str] = []
    for entry in entries:
        kind = entry["kind"]
        if kind == "user":
            lines.append(f"── 第 {entry['request']} 轮 ──")
            mark = "" if entry["complete"] else "（只有开头，没有会话记录）"
            lines.append(f"用户{mark}：{_shorten(entry['text'], limit)}")
        elif kind == "assistant":
            lines.append(f"模型：{_shorten(entry['text'], limit)}")
        elif kind == "model_call":
            prefix = "" if entry["agent"] == "main" else f"[{entry['agent']}] "
            lines.append(
                f"  {prefix}模型调用 #{entry['index']}：输入 {entry['prompt_tokens']:,}"
                f"（缓存 {entry['cache_read_tokens']:,}）/ 输出 {entry['output_tokens']:,}，"
                f"{entry['duration_ms'] / 1000:.1f}s"
            )
        elif kind == "tool":
            prefix = "" if entry["agent"] == "main" else f"[{entry['agent']}] "
            mark = "✗" if entry["is_error"] else "✓"
            permission = f"，权限：{entry['permission']}" if entry["permission"] else ""
            if entry.get("user_answer"):
                permission += f"（用户：{entry['user_answer']}）"
            lines.append(f"  {prefix}{entry['name']} {_shorten(entry['arguments'], limit)} {mark}{permission}")
            if entry["output"] is not None:
                lines.append(f"    输出：{_shorten(entry['output'], limit)}")
        elif kind == "request_end":
            lines.append(f"── 第 {entry['request']} 轮结束：{entry['status']}，{entry['duration_ms'] / 1000:.1f}s ──")
        elif kind == "sub_agent_start":
            lines.append(f"  [{entry['agent']}] 开始：{_shorten(entry['prompt'], limit)}")
        elif kind == "sub_agent_end":
            lines.append(f"  [{entry['agent']}] 结束：{entry['status']}")
        elif kind == "event":
            detail = {k: v for k, v in entry.items() if k not in ("kind", "agent", "type", "agent_id")}
            lines.append(f"  ！{entry.get('type')} {_shorten(detail, limit)}")
    return "\n".join(lines)


def session_log_for(trace_lines: Iterable[str]) -> str | None:
    """Where the session log of a trace would be: ``<workspace>/.birdcode/sessions/<id>.jsonl``."""

    records, _ = _records(trace_lines)
    workspace = ""
    for record in records:
        if record.get("type") == "run_start":
            workspace = str(record.get("workspace") or "")
        elif record.get("type") == "request_start" and record.get("session_id") and workspace:
            module = _path_module(workspace)
            return module.join(workspace, ".birdcode", "sessions", f"{record['session_id']}.jsonl")
    return None


# --- statistics ---------------------------------------------------------------------


@dataclass
class TraceStats:
    traces: int = 0
    damaged_lines: int = 0
    requests: int = 0
    sub_agent_requests: int = 0
    statuses: dict[str, int] = field(default_factory=dict)
    interrupted: int = 0
    rewinds: int = 0
    model_calls: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    tool_errors_by_name: dict[str, int] = field(default_factory=dict)
    permission_denials: int = 0
    loop_guard_requests: int = 0
    stuck_requests: int = 0
    retries: int = 0
    compactions: int = 0
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    output_tokens: int = 0
    cache_hit_rate: float | None = None
    median_duration_s: float | None = None
    p90_duration_s: float | None = None
    median_model_calls: float | None = None
    p90_model_calls: float | None = None
    # Rule -> number of requests (main and sub-agent) that broke it.
    violations: dict[str, int] = field(default_factory=dict)


def _p90(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(0.9 * (len(ordered) - 1)))]


def summarize(traces: Iterable[Trace], rules: TraceRules | None = None) -> TraceStats:
    stats = TraceStats()
    statuses: Counter[str] = Counter()
    errors_by_name: Counter[str] = Counter()
    violations: Counter[str] = Counter()
    durations: list[float] = []
    calls_per_request: list[float] = []
    for trace in traces:
        stats.traces += 1
        stats.damaged_lines += trace.damaged_lines
        stats.rewinds += trace.rewinds
        for violation in {(v.rule, v.agent_id, v.request) for v in check_trace(trace, rules)}:
            violations[violation[0]] += 1
        for request in trace.requests:
            if request.is_main:
                stats.requests += 1
                statuses[request.status] += 1
                durations.append(request.duration_ms / 1000)
                calls_per_request.append(request.model_calls)
            else:
                stats.sub_agent_requests += 1
            stats.model_calls += request.model_calls
            stats.input_tokens += request.input_tokens
            stats.cache_read_tokens += request.cache_read_tokens
            stats.cache_creation_tokens += request.cache_creation_tokens
            stats.output_tokens += request.output_tokens
            stats.retries += request.retries
            stats.compactions += request.compactions
            stats.loop_guard_requests += bool(request.loop_guard_warnings)
            stats.stuck_requests += bool(request.stuck_reports)
            for step in request.steps:
                stats.tool_calls += 1
                stats.permission_denials += step.denied
                if step.is_error:
                    stats.tool_errors += 1
                    errors_by_name[step.name] += 1
    stats.statuses = dict(statuses)
    stats.interrupted = statuses["cancelled"] + statuses["interrupted"]
    stats.tool_errors_by_name = dict(errors_by_name.most_common())
    stats.violations = dict(violations.most_common())
    prompt = stats.input_tokens + stats.cache_read_tokens + stats.cache_creation_tokens
    stats.cache_hit_rate = stats.cache_read_tokens / prompt if prompt else None
    if durations:
        stats.median_duration_s = statistics.median(durations)
        stats.p90_duration_s = _p90(durations)
    if calls_per_request:
        stats.median_model_calls = statistics.median(calls_per_request)
        stats.p90_model_calls = _p90(calls_per_request)
    return stats


def _share(part: int, whole: int) -> str:
    return f"{part}（{part / whole:.0%}）" if whole else str(part)


def _number(value: float | None, suffix: str = "") -> str:
    if value is None:
        return "—"
    return f"{value:g}{suffix}" if isinstance(value, int) else f"{value:.1f}{suffix}"


def render_stats(stats: TraceStats) -> str:
    total = stats.requests + stats.sub_agent_requests
    status_text = "、".join(f"{name} {count}" for name, count in sorted(stats.statuses.items()))
    lines = [
        f"追踪文件：{stats.traces} 个" + (f"（{stats.damaged_lines} 行损坏已跳过）" if stats.damaged_lines else ""),
        f"请求：{stats.requests} 个主 Agent 请求，{stats.sub_agent_requests} 个子 Agent 请求",
        f"  结束状态：{status_text or '—'}",
        f"  用户中断：{_share(stats.interrupted, stats.requests)}，回退：{stats.rewinds} 次",
        f"  每个请求的耗时：中位 {_number(stats.median_duration_s, 's')}，P90 {_number(stats.p90_duration_s, 's')}",
        f"  每个请求的模型调用：中位 {_number(stats.median_model_calls)}，P90 {_number(stats.p90_model_calls)}",
        f"模型调用：{stats.model_calls} 次，重试 {stats.retries} 次，压缩 {stats.compactions} 次",
        "token：输入 {:,}，缓存读取 {:,}，缓存写入 {:,}，输出 {:,}".format(
            stats.input_tokens, stats.cache_read_tokens, stats.cache_creation_tokens, stats.output_tokens
        ),
        "  缓存命中率："
        + ("—" if stats.cache_hit_rate is None else f"{stats.cache_hit_rate:.1%}"),
        f"工具调用：{stats.tool_calls} 次，权限拒绝 {stats.permission_denials} 次",
        "  工具报错率："
        + (f"{stats.tool_errors / stats.tool_calls:.1%}" if stats.tool_calls else "—")
        + (
            "（" + "、".join(f"{n} {c}" for n, c in list(stats.tool_errors_by_name.items())[:5]) + "）"
            if stats.tool_errors_by_name
            else ""
        ),
        f"循环防护：{_share(stats.loop_guard_requests, total)} 个请求触发，{stats.stuck_requests} 个请求被停止",
        "轨迹规则（违反的请求数）：" + ("无" if not stats.violations else ""),
    ]
    for rule, count in stats.violations.items():
        lines.append(f"  {RULE_LABELS.get(rule, rule)}（{rule}）：{_share(count, total)}")
    return "\n".join(lines)


def render_violations(trace: Trace, violations: list[Violation]) -> str:
    if not violations:
        return f"{len(trace.requests)} 个请求，没有违反轨迹规则。"
    agent_types = {r.agent_id: r.agent_type for r in trace.requests}
    lines = [f"{len(trace.requests)} 个请求，{len(violations)} 处违反轨迹规则："]
    for violation in violations:
        who = "主 Agent" if agent_types.get(violation.agent_id) == "main" else (
            f"子 Agent {violation.agent_id}（{agent_types.get(violation.agent_id, '?')}）"
        )
        detail = f"：{violation.detail}" if violation.detail else ""
        lines.append(
            f"  {who} 第 {violation.request} 轮  {RULE_LABELS.get(violation.rule, violation.rule)}{detail}"
        )
    return "\n".join(lines)
