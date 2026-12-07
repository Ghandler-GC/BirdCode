"""Plan mode works like a conversation: explore, ask multiple-choice questions, then plan."""

from __future__ import annotations

import pytest

from birdcode.line_terminal import LineTerminalRunner
from birdcode.prompts import build_plan_mode_reminder
from birdcode.runtime.events import AskUserEvent
from birdcode.tools import ToolRegistry
from birdcode.tools.ask_user import AskUserTool


def test_plan_prompt_is_a_conversation_not_a_fixed_workflow() -> None:
    prompt = build_plan_mode_reminder("/tmp/plan.md")

    assert "Phase 1" not in prompt
    assert 'subagent_type="plan"' not in prompt
    assert "AskUserQuestion" in prompt
    assert "(Recommended)" in prompt
    assert "/tmp/plan.md" in prompt
    assert "ExitPlanMode" in prompt
    # Same text on every call: the system prompt must stay cacheable.
    assert prompt == build_plan_mode_reminder("/tmp/plan.md")


def test_ask_user_question_is_available_without_tool_search() -> None:
    registry = ToolRegistry()
    registry.register(AskUserTool())

    assert "AskUserQuestion" not in registry.get_deferred_tool_names()


class _Agent:
    def __init__(self) -> None:
        self.registry = None
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.permission_mode = None
        self.permission_checker = None
        self.session_id = "ask"
        self.file_history = None
        self.responses: list[tuple[str, dict[str, str]]] = []

    def submit_interrupt_response(self, request_id: str, response: dict[str, str]) -> None:
        self.responses.append((request_id, response))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("question_type", "reply", "expected"),
    [
        ("radio", "2", "Memcached"),
        ("select", "1", "Redis (Recommended)"),
        ("checkbox", "1, 2", "Redis (Recommended), Memcached"),
        ("radio", "都不要，用进程内缓存", "都不要，用进程内缓存"),
        ("radio", "9", "9"),
    ],
)
async def test_questions_show_numbered_options_and_map_the_reply(
    question_type: str, reply: str, expected: str
) -> None:
    agent = _Agent()
    runner = LineTerminalRunner(agent, input_fn=lambda _prompt: reply)  # type: ignore[arg-type]
    shown: list[str] = []
    runner.add_system_message = shown.append  # type: ignore[method-assign]
    event = AskUserEvent(
        "ask-1",
        [{"type": question_type, "name": "cache", "message": "缓存用什么？", "options": ["Redis (Recommended)", "Memcached"]}],
    )

    await runner._ask_user(event)

    assert any("缓存用什么？" in text and "1. Redis (Recommended)" in text and "2. Memcached" in text for text in shown)
    assert agent.responses == [("ask-1", {"cache": expected})]
