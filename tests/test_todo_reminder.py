"""TODO reminder: unfinished checklist items come back into view after a while."""

from __future__ import annotations

import itertools
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from birdcode.config import LoopGuardConfig
from birdcode.langgraph_runtime.loop_guard import (
    TODO_REMINDER_MESSAGE_KEY,
    find_todo_reminder,
)
from birdcode.langgraph_runtime.state import RUNTIME_NOTIFICATION_MESSAGE_KEY
from birdcode.langgraph_runtime.streaming import PLAN_MODE_MESSAGE_KEY
from birdcode.langgraph_runtime.tools import BirdCodeTodoReminderMiddleware

_ids = itertools.count()
_TODOS = [
    {"content": "write the parser", "status": "completed"},
    {"content": "add parser tests", "status": "in_progress"},
    {"content": "update the docs", "status": "pending"},
]


def _todo_write(todos: list[dict[str, str]], *, error: bool = False) -> list[Any]:
    call_id = f"todo-{next(_ids)}"
    return [
        AIMessage(
            content="",
            tool_calls=[{"id": call_id, "name": "TodoWrite", "args": {"todos": todos}}],
        ),
        ToolMessage(
            content="Error: refused" if error else "ok",
            tool_call_id=call_id,
            name="TodoWrite",
            status="error" if error else "success",
        ),
    ]


def _work(calls: int) -> list[Any]:
    messages: list[Any] = []
    for _ in range(calls):
        call_id = f"read-{next(_ids)}"
        messages.append(
            AIMessage(
                content="",
                tool_calls=[{"id": call_id, "name": "ReadFile", "args": {"file_path": "a"}}],
            )
        )
        messages.append(ToolMessage(content="text", tool_call_id=call_id, name="ReadFile"))
    return messages


def _config(interval: int = 10) -> LoopGuardConfig:
    return LoopGuardConfig(todo_reminder_interval=interval)


def test_no_reminder_without_a_todo_list() -> None:
    messages = [HumanMessage("go"), *_work(30)]

    assert find_todo_reminder(messages, _config()) is None


def test_unfinished_items_are_listed_after_the_interval() -> None:
    messages = [HumanMessage("go"), *_todo_write(_TODOS), *_work(10)]

    reminder = find_todo_reminder(messages, _config())

    assert reminder is not None
    assert reminder.additional_kwargs[RUNTIME_NOTIFICATION_MESSAGE_KEY] is True
    assert TODO_REMINDER_MESSAGE_KEY in reminder.additional_kwargs
    text = str(reminder.content)
    assert "add parser tests" in text and "update the docs" in text
    assert "write the parser" not in text
    assert "TodoWrite" in text


def test_no_reminder_before_the_interval() -> None:
    messages = [HumanMessage("go"), *_todo_write(_TODOS), *_work(9)]

    assert find_todo_reminder(messages, _config()) is None


def test_no_reminder_when_every_item_is_done() -> None:
    done = [{**item, "status": "completed"} for item in _TODOS]
    messages = [HumanMessage("go"), *_todo_write(done), *_work(20)]

    assert find_todo_reminder(messages, _config()) is None


def test_the_next_reminder_waits_another_interval() -> None:
    messages = [HumanMessage("go"), *_todo_write(_TODOS), *_work(10)]
    first = find_todo_reminder(messages, _config())
    assert first is not None
    messages.append(first)

    assert find_todo_reminder([*messages, *_work(9)], _config()) is None
    assert find_todo_reminder([*messages, *_work(10)], _config()) is not None


def test_a_refused_todo_write_does_not_count_as_an_update() -> None:
    messages = [
        HumanMessage("go"),
        *_todo_write(_TODOS),
        *_work(5),
        *_todo_write([], error=True),
        *_work(5),
    ]

    assert find_todo_reminder(messages, _config()) is not None


def test_interval_zero_turns_the_reminder_off() -> None:
    messages = [HumanMessage("go"), *_todo_write(_TODOS), *_work(30)]

    assert find_todo_reminder(messages, _config(0)) is None


def test_no_reminder_in_plan_mode() -> None:
    # TodoWrite is refused in Plan mode, so asking for an update would fail.
    plan = HumanMessage("plan mode", additional_kwargs={PLAN_MODE_MESSAGE_KEY: True})
    messages = [HumanMessage("go"), *_todo_write(_TODOS), plan, *_work(15)]

    assert find_todo_reminder(messages, _config()) is None


@pytest.mark.asyncio
async def test_middleware_appends_the_reminder_at_the_end() -> None:
    middleware = BirdCodeTodoReminderMiddleware(_config())
    messages = [HumanMessage("go"), *_todo_write(_TODOS), *_work(10)]

    update = await middleware.abefore_model({"messages": messages}, None)

    assert update is not None
    (reminder,) = update["messages"]
    assert TODO_REMINDER_MESSAGE_KEY in reminder.additional_kwargs
    assert await middleware.abefore_model({"messages": messages[:5]}, None) is None


def test_interval_is_validated_with_the_loop_guard_settings() -> None:
    from birdcode.validator import ConfigError, validate_loop_guard

    assert validate_loop_guard({})["todo_reminder_interval"] == 10
    assert validate_loop_guard({"todo_reminder_interval": 0})["todo_reminder_interval"] == 0
    with pytest.raises(ConfigError, match="todo_reminder_interval"):
        validate_loop_guard({"todo_reminder_interval": -1})
