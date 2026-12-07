"""TodoWrite: a checklist the model keeps while executing multi-step work."""

from __future__ import annotations

import tempfile

import pytest
from pydantic import ValidationError

from birdcode.permissions import (
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from birdcode.tools.todo_write import TodoWriteParams, TodoWriteTool


def _params(*items: tuple[str, str]) -> TodoWriteParams:
    return TodoWriteParams(todos=[{"content": content, "status": status} for content, status in items])


@pytest.mark.asyncio
async def test_each_update_replaces_the_list_and_renders_a_checklist() -> None:
    tool = TodoWriteTool()

    await tool.execute(_params(("读配置", "pending")))
    result = await tool.execute(
        _params(("读配置", "completed"), ("改解析逻辑", "in_progress"), ("补测试", "pending"))
    )

    assert not result.is_error
    assert result.output.splitlines() == [
        "Todo list updated (1/3 done):",
        "☑ 读配置",
        "◐ 改解析逻辑",
        "☐ 补测试",
    ]
    assert [item.content for item in tool.todos] == ["读配置", "改解析逻辑", "补测试"]


@pytest.mark.asyncio
async def test_checklist_is_for_execution_not_plan_mode() -> None:
    tool = TodoWriteTool(is_plan_mode=lambda: True)

    result = await tool.execute(_params(("读配置", "pending")))

    assert result.is_error
    assert "plan mode" in result.output
    assert tool.todos == []


@pytest.mark.parametrize(
    "todos",
    [
        [{"content": "", "status": "pending"}],
        [{"content": "x", "status": "done"}],
        [{"content": "x" * 201, "status": "pending"}],
        [{"content": f"step {n}", "status": "pending"} for n in range(31)],
    ],
)
def test_invalid_items_are_rejected(todos: list[dict[str, str]]) -> None:
    with pytest.raises(ValidationError):
        TodoWriteParams(todos=todos)


@pytest.mark.parametrize("mode", [PermissionMode.DEFAULT, PermissionMode.ACCEPT_EDITS])
def test_updating_the_checklist_never_asks_for_permission(mode: PermissionMode) -> None:
    checker = PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(tempfile.mkdtemp()),
        rule_engine=RuleEngine(),
        mode=mode,
    )

    decision = checker.check(TodoWriteTool(), {"todos": []})

    assert decision.effect == "allow"


def test_system_prompt_says_when_to_keep_a_checklist() -> None:
    from birdcode.prompts import build_system_prompt

    prompt = build_system_prompt()

    assert "TodoWrite" in prompt


def test_subagents_do_not_share_the_main_checklist() -> None:
    from birdcode.agents.tool_filter import ALL_AGENT_DISALLOWED_TOOLS

    assert "TodoWrite" in ALL_AGENT_DISALLOWED_TOOLS
