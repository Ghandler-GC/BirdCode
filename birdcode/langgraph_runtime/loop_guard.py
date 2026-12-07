"""Reminders for an agent that keeps repeating itself within one request.

The guard is advisory: it appends a reminder at the end of the history and
never blocks a call. Everything is derived from the messages of the current
request, so rewinding, resuming or compacting a session needs no extra state.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from birdcode.config import LoopGuardConfig
from birdcode.context.manager import COMPACT_SUMMARY_ID_PREFIX
from birdcode.langgraph_runtime.state import RUNTIME_NOTIFICATION_MESSAGE_KEY

# Set on reminder messages: "<rule>:<subject>:<threshold>".
LOOP_GUARD_MESSAGE_KEY = "birdcode_loop_guard"
# Set on the notice that ends a request; the value is the stop reason.
LOOP_GUARD_STOP_KEY = "birdcode_loop_stop"
CACHE_READ_WEIGHT = 0.1
REPORT_ERRORS = 3
REPORT_ERROR_CHARS = 200
FILE_WRITING_TOOLS = frozenset({"WriteFile", "EditFile"})

ARGUMENTS_PREVIEW_CHARS = 500
ERROR_PREVIEW_CHARS = 300
CYCLE_LENGTHS = (2, 3)


@dataclass(frozen=True)
class ToolStep:
    name: str
    arguments: str
    result: str
    is_error: bool

    @property
    def fingerprint(self) -> str:
        return _digest(self.name, self.arguments, self.result)

    @property
    def call(self) -> str:
        return _digest(self.name, self.arguments)


@dataclass(frozen=True)
class Reminder:
    """One reminder the guard wants to add."""

    kind: str
    key: str
    tool_name: str
    count: int
    threshold: int
    text: str

    def message(self) -> HumanMessage:
        return HumanMessage(
            content=f"<system-reminder>\n{self.text}\n</system-reminder>",
            additional_kwargs={
                RUNTIME_NOTIFICATION_MESSAGE_KEY: True,
                LOOP_GUARD_MESSAGE_KEY: self.key,
            },
        )


def next_reminder(
    messages: Sequence[BaseMessage], config: LoopGuardConfig
) -> HumanMessage | None:
    found = find_reminder(messages, config)
    return found.message() if found is not None else None


def find_reminder(
    messages: Sequence[BaseMessage],
    config: LoopGuardConfig,
    *,
    ignore_cap: bool = False,
) -> Reminder | None:
    """The reminder due now, or None. At most one per model call.

    ``ignore_cap`` reports a due reminder even after ``max_reminders``.
    """

    if not config.enabled:
        return None
    segment = current_request(messages)
    sent = reminders_sent(segment)
    if len(sent) >= config.max_reminders and not ignore_cap:
        return None
    all_steps = tool_steps(segment)
    steps = [s for s in all_steps if s.name not in config.exclude_tools]
    for rule in (_repeat, _failure, _cycle):
        found = rule(steps, config, sent)
        if found is not None:
            return found
    return _tool_calls(len(all_steps), config, sent)


def reminders_sent(segment: Sequence[BaseMessage]) -> list[str]:
    return [
        str(m.additional_kwargs[LOOP_GUARD_MESSAGE_KEY])
        for m in segment
        if isinstance(m, HumanMessage) and LOOP_GUARD_MESSAGE_KEY in m.additional_kwargs
    ]


TODO_REMINDER_MESSAGE_KEY = "birdcode_todo_reminder"
_TODO_MARKS = {"in_progress": "[>]", "pending": "[ ]"}


def _todo_write_items(
    messages: Sequence[BaseMessage], index: int
) -> list[dict[str, Any]] | None:
    """The list a successful TodoWrite at ``messages[index]`` set, else None."""
    message = messages[index]
    if not isinstance(message, AIMessage):
        return None
    for call in message.tool_calls:
        if call.get("name") != "TodoWrite":
            continue
        call_id = call.get("id")
        succeeded = any(
            isinstance(later, ToolMessage)
            and later.tool_call_id == call_id
            and later.status != "error"
            for later in messages[index + 1 :]
        )
        todos = (call.get("args") or {}).get("todos")
        if succeeded and isinstance(todos, list):
            return [item for item in todos if isinstance(item, dict)]
    return None


def find_todo_reminder(
    messages: Sequence[BaseMessage], config: LoopGuardConfig
) -> HumanMessage | None:
    """A reminder of unfinished todo items, when the list has gone stale.

    Due once ``todo_reminder_interval`` model calls have passed since the last
    successful TodoWrite and since the last such reminder. Not in Plan mode,
    where TodoWrite is refused.
    """
    interval = config.todo_reminder_interval
    if interval <= 0:
        return None
    from birdcode.langgraph_runtime.streaming import announced_plan_mode

    if announced_plan_mode(messages):
        return None
    calls_since_reminder: int | None = None
    calls = 0
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if (
            calls_since_reminder is None
            and isinstance(message, HumanMessage)
            and TODO_REMINDER_MESSAGE_KEY in message.additional_kwargs
        ):
            calls_since_reminder = calls
        todos = _todo_write_items(messages, index)
        if todos is not None:
            break
        if isinstance(message, AIMessage):
            calls += 1
    else:
        return None
    if calls < interval or (
        calls_since_reminder is not None and calls_since_reminder < interval
    ):
        return None
    open_items = [
        f"{_TODO_MARKS[item['status']]} {item.get('content', '')}"
        for item in todos
        if item.get("status") in _TODO_MARKS
    ]
    if not open_items:
        return None
    text = (
        f"Your todo list has not been updated for {calls} model calls. "
        "Unfinished items:\n" + "\n".join(open_items) + "\n"
        "If items are done or the plan changed, update the list with TodoWrite; "
        "otherwise continue with the item in progress. Do not mention this "
        "reminder to the user."
    )
    return HumanMessage(
        content=f"<system-reminder>\n{text}\n</system-reminder>",
        additional_kwargs={
            RUNTIME_NOTIFICATION_MESSAGE_KEY: True,
            TODO_REMINDER_MESSAGE_KEY: calls,
        },
    )


def stop_notice(reason: str, detail: str) -> HumanMessage:
    """Ends the request: the next model call must answer without tools."""

    text = (
        f"BirdCode has stopped this request because {detail}. Do not call any "
        "more tools. Reply to the user now with what you completed, what remains "
        "or what is blocking you, and the concrete next step you recommend."
    )
    return HumanMessage(
        content=f"<system-reminder>\n{text}\n</system-reminder>",
        additional_kwargs={
            RUNTIME_NOTIFICATION_MESSAGE_KEY: True,
            LOOP_GUARD_STOP_KEY: reason,
        },
    )


TEAM_HANDOFF_STOP = "team_handoff"


def team_handoff_notice(in_flight: str) -> HumanMessage:
    """Ends the lead's turn once its teammates have all the work that can start."""

    text = (
        "Your teammates now have every task that can start, and they are working:\n"
        f"{in_flight}\n"
        "Do not call any more tools in this turn. Tell the user in one or two "
        "sentences what you handed out and to whom, then end your turn. Each "
        "teammate report wakes you up with a fresh board snapshot."
    )
    return HumanMessage(
        content=f"<system-reminder>\n{text}\n</system-reminder>",
        additional_kwargs={
            RUNTIME_NOTIFICATION_MESSAGE_KEY: True,
            LOOP_GUARD_STOP_KEY: TEAM_HANDOFF_STOP,
        },
    )


def stop_reason(messages: Sequence[BaseMessage]) -> str | None:
    """The stop reason of the current request, if it was stopped."""

    for message in reversed(current_request(messages)):
        if isinstance(message, HumanMessage):
            reason = message.additional_kwargs.get(LOOP_GUARD_STOP_KEY)
            if isinstance(reason, str):
                return reason
    return None


def weighted_tokens(usage: Any) -> int:
    """Tokens of one model call, with cache reads at a tenth of their count."""

    if not usage:
        return 0
    from birdcode.langgraph_runtime.streaming import normalize_usage_metadata

    uncached, output, cache_read, cache_creation = normalize_usage_metadata(usage)
    return uncached + output + cache_creation + int(cache_read * CACHE_READ_WEIGHT)


def build_stuck_report(
    messages: Sequence[BaseMessage],
    *,
    reason: str,
    detail: str,
    model_calls: int,
    elapsed: float,
    tokens: int,
) -> str:
    """A plain account of a stopped request, built without the model."""

    del reason
    segment = current_request(messages)
    steps = tool_steps(segment)
    changed = _changed_files(segment)
    errors = [s for s in steps if s.is_error][-REPORT_ERRORS:]
    lines = [
        f"本次请求已停止：{detail}。",
        f"- 模型调用 {model_calls} 次，工具调用 {len(steps)} 次，用时 {elapsed:.0f} 秒，"
        f"token 约 {tokens:,}（缓存读取按 1/10 计）",
        f"- 修改的文件：{'、'.join(changed) if changed else '无'}",
    ]
    if errors:
        lines.append("- 最近的报错：")
        lines.extend(
            f"  {n}. {s.name}：{_preview(_one_line(s.result), REPORT_ERROR_CHARS)}"
            for n, s in enumerate(errors, start=1)
        )
    reminders = [key.split(":", 1)[0] for key in reminders_sent(segment)]
    if reminders:
        lines.append(f"- 循环防护提醒过 {len(reminders)} 次：{'、'.join(reminders)}")
    lines.append(
        "下一步：补充信息或换一种说法后说“继续”，会在已有结果上接着做；"
        "也可以调高 max_iterations 或 budget 中的上限。"
    )
    return "\n".join(lines)


def _changed_files(segment: Sequence[BaseMessage]) -> list[str]:
    results = {
        str(m.tool_call_id): m for m in segment if isinstance(m, ToolMessage)
    }
    files: list[str] = []
    for message in segment:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            result = results.get(str(call.get("id")))
            if call.get("name") not in FILE_WRITING_TOOLS or result is None:
                continue
            path = (call.get("args") or {}).get("file_path")
            if result.status != "error" and isinstance(path, str) and path not in files:
                files.append(path)
    return files


def _one_line(text: str) -> str:
    return " ".join(text.split())


def current_request(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Messages after the latest request the user typed."""

    for index in range(len(messages) - 1, -1, -1):
        if _is_user_request(messages[index]):
            return list(messages[index + 1 :])
    return list(messages)


def tool_steps(messages: Sequence[BaseMessage]) -> list[ToolStep]:
    results = {
        str(m.tool_call_id): m for m in messages if isinstance(m, ToolMessage)
    }
    steps: list[ToolStep] = []
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            result = results.get(str(call.get("id")))
            if result is None:
                continue
            steps.append(
                ToolStep(
                    name=str(call.get("name") or ""),
                    arguments=_canonical(call.get("args", {})),
                    result=_text(result.content),
                    is_error=result.status == "error",
                )
            )
    return steps


def _is_user_request(message: BaseMessage) -> bool:
    from birdcode.langgraph_runtime.tools import OUTPUT_LIMIT_CONTINUATION

    if not isinstance(message, HumanMessage):
        return False
    if message.additional_kwargs.get(RUNTIME_NOTIFICATION_MESSAGE_KEY):
        return False
    if str(message.id or "").startswith(COMPACT_SUMMARY_ID_PREFIX):
        return False
    return not _text(message.content).startswith(OUTPUT_LIMIT_CONTINUATION)


# --- rules ------------------------------------------------------------------


def _repeat(
    steps: list[ToolStep], config: LoopGuardConfig, sent: list[str]
) -> Reminder | None:
    if not steps:
        return None
    last = steps[-1]
    count = _trailing(steps, lambda s: s.fingerprint == last.fingerprint)
    threshold = _due(f"repeat:{last.fingerprint}", count, config.repeat_thresholds, sent)
    if threshold is None:
        return None
    if threshold == config.repeat_thresholds[0]:
        text = (
            "You are repeating the exact same tool call with identical arguments "
            "and getting the same result. Carefully analyze the previous result "
            "before calling again: if the task is not complete, try a different "
            "approach or different arguments instead of repeating the call."
        )
    else:
        text = (
            "Repeated tool call detected:\n"
            f"- tool: {last.name}\n"
            f"- consecutive_calls: {count}\n"
            f"- arguments: {_preview(last.arguments, ARGUMENTS_PREVIEW_CHARS)}\n"
            "The repeated calls are not making progress. Do not call this tool "
            "with these exact arguments again. Use the latest result to choose a "
            "different action, or stop and explain the blocker to the user."
        )
    return Reminder(
        "repeat", f"repeat:{last.fingerprint}:{threshold}", last.name, count, threshold, text
    )


def _failure(
    steps: list[ToolStep], config: LoopGuardConfig, sent: list[str]
) -> Reminder | None:
    if not steps or not steps[-1].is_error:
        return None
    last = steps[-1]
    count = _trailing(
        steps, lambda s: s.is_error and s.name == last.name and s.result == last.result
    )
    run = steps[-count:]
    if len({s.call for s in run}) < 2:
        # Identical calls failing identically are a repeat, reminded above.
        return None
    subject = _digest(last.name, last.result)
    threshold = _due(f"failure:{subject}", count, config.failure_thresholds, sent)
    if threshold is None:
        return None
    error = _preview(last.result, ERROR_PREVIEW_CHARS)
    if threshold == config.failure_thresholds[0]:
        text = (
            f"The last {count} calls to {last.name} failed with the same error:\n"
            f"{error}\n"
            "Changing the arguments has not helped. Find the cause of this error "
            "before trying again."
        )
    else:
        text = (
            f"The last {count} calls to {last.name} failed with the same error:\n"
            f"{error}\n"
            "Retrying with other arguments is not making progress. Try a different "
            "approach or tool, or stop and explain the blocker to the user."
        )
    return Reminder(
        "failure", f"failure:{subject}:{threshold}", last.name, count, threshold, text
    )


def _cycle(
    steps: list[ToolStep], config: LoopGuardConfig, sent: list[str]
) -> Reminder | None:
    repeats = config.cycle_repeats
    if repeats <= 0:
        return None
    prints = [s.fingerprint for s in steps]
    for length in CYCLE_LENGTHS:
        if len(prints) < length * repeats:
            continue
        block = prints[-length:]
        if len(set(block)) < 2:
            continue
        tail = prints[-length * repeats :]
        if tail != block * repeats:
            continue
        # A cycle shifts by one step as it continues; key it by its rotation.
        subject = _digest(*min(block[i:] + block[:i] for i in range(length)))
        key = f"cycle:{subject}:{repeats}"
        if any(s.startswith(f"cycle:{subject}:") for s in sent):
            return None
        lines = "\n".join(
            f"{n}. {s.name} {_preview(s.arguments, 200)}"
            for n, s in enumerate(steps[-length:], start=1)
        )
        text = (
            "Your recent tool calls are cycling through the same steps with the "
            f"same results, {repeats} times in a row:\n{lines}\n"
            "This loop is not making progress. Break it: use the results you "
            "already have, try a different approach, or stop and explain the "
            "blocker to the user."
        )
        return Reminder("cycle", key, steps[-1].name, repeats, repeats, text)
    return None


def _tool_calls(count: int, config: LoopGuardConfig, sent: list[str]) -> Reminder | None:
    threshold = config.tool_call_warning
    if threshold <= 0 or count < threshold or "tool_calls" in {
        s.split(":", 1)[0] for s in sent
    }:
        return None
    text = (
        f"This request has already made {count} tool calls. Do not keep calling "
        "tools reflexively. Use the gathered results to choose the next step, "
        "summarize the blocker, or ask the user for guidance if you are stuck."
    )
    return Reminder("tool_calls", f"tool_calls:{threshold}", "", count, threshold, text)


# --- helpers ----------------------------------------------------------------


def _trailing(steps: list[ToolStep], matches: Any) -> int:
    count = 0
    for step in reversed(steps):
        if not matches(step):
            break
        count += 1
    return count


def _due(
    subject: str, count: int, thresholds: Sequence[int], sent: list[str]
) -> int | None:
    """Highest crossed threshold not yet reminded for ``subject``."""

    crossed = [t for t in thresholds if count >= t]
    if not crossed:
        return None
    threshold = max(crossed)
    prefix = f"{subject}:"
    reminded = [int(s[len(prefix) :]) for s in sent if s.startswith(prefix)]
    if reminded and max(reminded) >= threshold:
        return None
    return threshold


def _canonical(arguments: Any) -> str:
    try:
        return json.dumps(arguments, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(arguments)


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False, sort_keys=True, default=str)


def _digest(*parts: str) -> str:
    joined = "\x00".join(parts).encode("utf-8", errors="replace")
    return hashlib.sha256(joined).hexdigest()[:16]


def _preview(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"
