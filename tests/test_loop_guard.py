"""Loop guard: reminders for repeated calls, cycles and repeated failures."""

from __future__ import annotations

import itertools
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from birdcode.config import LoopGuardConfig
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.langgraph_runtime.loop_guard import LOOP_GUARD_MESSAGE_KEY, next_reminder
from birdcode.langgraph_runtime.state import RUNTIME_NOTIFICATION_MESSAGE_KEY
from birdcode.runtime.events import LoopGuardWarning
from birdcode.tools import ToolRegistry
from birdcode.tools.base import Tool, ToolResult

_ids = itertools.count()


def _call(name: str, args: dict[str, Any], result: str, *, error: bool = False) -> list[Any]:
    call_id = f"call-{next(_ids)}"
    return [
        AIMessage(content="", tool_calls=[{"id": call_id, "name": name, "args": args}]),
        ToolMessage(
            content=result,
            tool_call_id=call_id,
            name=name,
            status="error" if error else "success",
        ),
    ]


def _calls(*steps: tuple[str, dict[str, Any], str]) -> list[Any]:
    return [m for name, args, result in steps for m in _call(name, args, result)]


def _request(text: str = "find login") -> HumanMessage:
    return HumanMessage(content=text)


def _grep(result: str = "auth.py:20") -> tuple[str, dict[str, Any], str]:
    return ("Grep", {"pattern": "login", "path": "."}, result)


def _text(message: Any) -> str:
    assert message is not None
    return str(message.content)


def _with(messages: list[Any], config: LoopGuardConfig | None = None) -> list[Any]:
    """Messages followed by the reminder the guard adds, if any."""
    reminder = next_reminder(messages, config or LoopGuardConfig())
    return [*messages, reminder] if reminder is not None else list(messages)


# --- repeated calls ---------------------------------------------------------


def test_two_identical_calls_are_fine() -> None:
    assert next_reminder([_request(), *_calls(_grep(), _grep())], LoopGuardConfig()) is None


def test_three_identical_calls_get_a_gentle_reminder() -> None:
    reminder = next_reminder([_request(), *_calls(_grep(), _grep(), _grep())], LoopGuardConfig())
    assert reminder is not None

    text = _text(reminder)
    assert "<system-reminder>" in text
    assert "same tool call" in text
    assert reminder.additional_kwargs[RUNTIME_NOTIFICATION_MESSAGE_KEY] is True
    assert reminder.additional_kwargs[LOOP_GUARD_MESSAGE_KEY]


def test_the_same_reminder_is_not_sent_twice() -> None:
    messages = _with([_request(), *_calls(_grep(), _grep(), _grep())])

    assert next_reminder(messages, LoopGuardConfig()) is None
    assert next_reminder([*messages, *_calls(_grep())], LoopGuardConfig()) is None


def test_later_thresholds_name_the_tool_count_and_arguments() -> None:
    messages = _with([_request(), *_calls(_grep(), _grep(), _grep())])
    messages = [*messages, *_calls(_grep(), _grep())]

    text = _text(next_reminder(messages, LoopGuardConfig()))
    assert "Grep" in text
    assert "consecutive_calls: 5" in text
    assert '"pattern": "login"' in text


def test_argument_preview_is_capped() -> None:
    big = ("WriteFile", {"path": "a.py", "content": "x" * 5000}, "error: denied")
    messages = _with([_request(), *_calls(big, big, big)])
    text = _text(next_reminder([*messages, *_calls(big, big)], LoopGuardConfig()))

    assert "x" * 400 in text
    assert "x" * 600 not in text


def test_same_arguments_with_changing_results_are_not_a_repeat() -> None:
    poll = [("ProcessOutput", {"id": "p1"}, f"line {n}") for n in range(4)]
    assert next_reminder([_request(), *_calls(*poll)], LoopGuardConfig()) is None


def test_read_edit_read_is_not_a_repeat() -> None:
    read = ("ReadFile", {"path": "a.py"}, "old")
    edit = ("EditFile", {"path": "a.py", "old": "old", "new": "new"}, "ok")
    reread = ("ReadFile", {"path": "a.py"}, "new")
    assert next_reminder([_request(), *_calls(read, edit, reread, read)], LoopGuardConfig()) is None


def test_another_call_in_between_breaks_the_run() -> None:
    other = ("Glob", {"pattern": "*.py"}, "a.py")
    assert next_reminder([_request(), *_calls(_grep(), _grep(), other, _grep())], LoopGuardConfig()) is None


def test_bookkeeping_tools_neither_count_nor_break_the_run() -> None:
    todo = ("TodoWrite", {"todos": []}, "ok")
    steps = _calls(_grep(), todo, _grep(), todo, _grep())
    assert "same tool call" in _text(next_reminder([_request(), *steps], LoopGuardConfig()))


def test_a_new_user_request_starts_over() -> None:
    messages = [_request(), *_calls(_grep(), _grep(), _grep()), _request("now try harder")]
    assert next_reminder([*messages, *_calls(_grep(), _grep())], LoopGuardConfig()) is None


def test_runtime_notifications_do_not_start_a_new_request() -> None:
    notice = HumanMessage(
        content="<system-reminder>hook</system-reminder>",
        additional_kwargs={RUNTIME_NOTIFICATION_MESSAGE_KEY: True},
    )
    messages = [_request(), *_calls(_grep(), _grep()), notice, *_calls(_grep())]
    assert next_reminder(messages, LoopGuardConfig()) is not None


def test_parallel_identical_calls_in_one_batch_count() -> None:
    ids = [f"batch-{n}" for n in range(3)]
    batch: list[Any] = [
        AIMessage(
            content="",
            tool_calls=[{"id": i, "name": "Grep", "args": {"pattern": "login"}} for i in ids],
        ),
        *[ToolMessage(content="auth.py:20", tool_call_id=i, name="Grep") for i in ids],
    ]
    assert next_reminder([_request(), *batch], LoopGuardConfig()) is not None


# --- repeated failures ------------------------------------------------------


def _failing_bash(command: str) -> list[Any]:
    return _call("Bash", {"command": command}, "error: ModuleNotFoundError: foo", error=True)


def test_same_failure_with_different_arguments_gets_a_reminder() -> None:
    messages = [_request(), *_failing_bash("pytest"), *_failing_bash("pytest -x"), *_failing_bash("python -m pytest")]

    text = _text(next_reminder(messages, LoopGuardConfig()))
    assert "failed with the same error" in text
    assert "ModuleNotFoundError" in text


def test_identical_failing_calls_get_one_reminder_not_two() -> None:
    messages = _with([_request(), *_failing_bash("pytest"), *_failing_bash("pytest"), *_failing_bash("pytest")])

    assert next_reminder(messages, LoopGuardConfig()) is None


def test_different_failures_are_not_the_same_failure() -> None:
    messages = [_request()]
    for n in range(3):
        messages += _call("Bash", {"command": f"cmd{n}"}, f"error {n}", error=True)
    assert next_reminder(messages, LoopGuardConfig()) is None


def test_failure_thresholds_escalate() -> None:
    messages = [_request(), *_failing_bash("a"), *_failing_bash("b"), *_failing_bash("c")]
    messages = _with(messages)
    messages += [*_failing_bash("d"), *_failing_bash("e")]

    text = _text(next_reminder(messages, LoopGuardConfig()))
    assert "5" in text and "Bash" in text


# --- cycles -----------------------------------------------------------------


def _a() -> tuple[str, dict[str, Any], str]:
    return ("ReadFile", {"path": "a.py"}, "A")


def _b() -> tuple[str, dict[str, Any], str]:
    return ("ReadFile", {"path": "b.py"}, "B")


def test_two_step_cycle_repeated_three_times_gets_a_reminder() -> None:
    messages = [_request(), *_calls(_a(), _b(), _a(), _b(), _a(), _b())]

    text = _text(next_reminder(messages, LoopGuardConfig()))
    assert "cycl" in text
    assert "a.py" in text and "b.py" in text


def test_a_cycle_two_times_is_fine() -> None:
    assert next_reminder([_request(), *_calls(_a(), _b(), _a(), _b())], LoopGuardConfig()) is None


def test_the_same_cycle_is_reminded_once_even_as_it_shifts() -> None:
    messages = _with([_request(), *_calls(_a(), _b(), _a(), _b(), _a(), _b())])

    assert next_reminder([*messages, *_calls(_a())], LoopGuardConfig()) is None
    assert next_reminder([*messages, *_calls(_a(), _b())], LoopGuardConfig()) is None


def test_three_step_cycle_is_detected() -> None:
    c = ("Grep", {"pattern": "x"}, "C")
    messages = [_request(), *_calls(*([_a(), _b(), c] * 3))]
    assert "cycl" in _text(next_reminder(messages, LoopGuardConfig()))


# --- tool call total, limits, configuration ---------------------------------


def test_many_tool_calls_get_one_reminder() -> None:
    steps = [("ReadFile", {"path": f"f{n}.py"}, f"r{n}") for n in range(50)]
    messages = [_request(), *_calls(*steps)]

    assert "50 tool calls" in _text(next_reminder(messages, LoopGuardConfig()))
    messages = _with(messages)
    more = _calls(("ReadFile", {"path": "z.py"}, "z"))
    assert next_reminder([*messages, *more], LoopGuardConfig()) is None


def test_tool_call_reminder_can_be_turned_off() -> None:
    steps = [("ReadFile", {"path": f"f{n}.py"}, f"r{n}") for n in range(60)]
    config = LoopGuardConfig(tool_call_warning=0)
    assert next_reminder([_request(), *_calls(*steps)], config) is None


def test_at_most_max_reminders_per_request() -> None:
    config = LoopGuardConfig(max_reminders=2)
    messages = _with([_request(), *_calls(_grep(), _grep(), _grep())], config)
    messages = _with([*messages, *_failing_bash("a"), *_failing_bash("b"), *_failing_bash("c")], config)
    assert sum(LOOP_GUARD_MESSAGE_KEY in getattr(m, "additional_kwargs", {}) for m in messages) == 2

    messages += _calls(_grep(), _grep(), _grep(), _grep(), _grep())
    assert next_reminder(messages, config) is None


def test_disabled_guard_sends_nothing() -> None:
    config = LoopGuardConfig(enabled=False)
    assert next_reminder([_request(), *_calls(_grep(), _grep(), _grep())], config) is None


def test_system_messages_are_ignored() -> None:
    messages = [SystemMessage(content="sys"), _request(), *_calls(_grep(), _grep(), _grep())]
    assert next_reminder(messages, LoopGuardConfig()) is not None


# --- runtime ----------------------------------------------------------------


class _EchoParams(BaseModel):
    value: int


class _Echo(Tool):
    name = "Echo"
    description = "echo"
    params_model = _EchoParams
    category = "read"

    async def execute(self, params: _EchoParams) -> ToolResult:
        return ToolResult(f"echo:{params.value}")


class _LoopingModel:
    """Always asks for the same tool call; records what it was sent."""

    def __init__(self) -> None:
        self.calls: list[list[Any]] = []

    def bind(self, **kwargs):
        del kwargs
        return self

    def bind_tools(self, tools, **kwargs):
        del tools, kwargs
        return self

    async def ainvoke(self, messages, **kwargs):
        del kwargs
        self.calls.append(list(messages))
        n = len(self.calls)
        return AIMessage(
            content="",
            tool_calls=[{"id": f"loop-{n}", "name": "Echo", "args": {"value": 1}}],
        )


@pytest.mark.asyncio
async def test_runtime_appends_reminders_at_three_five_and_eight() -> None:
    from birdcode.conversation import ConversationManager

    registry = ToolRegistry()
    registry.register(_Echo())
    model = _LoopingModel()
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="loop-guard",
        max_iterations=10,
    )
    conversation = ConversationManager()
    conversation.add_user_message("echo forever")

    events = [event async for event in runtime.run(conversation)]

    warnings = [e for e in events if isinstance(e, LoopGuardWarning)]
    assert [(w.kind, w.count) for w in warnings] == [("repeat", 3), ("repeat", 5), ("repeat", 8)]
    graph = await runtime._ensure_graph()
    snapshot = await graph.aget_state(runtime._config())
    reminders = [
        m for m in snapshot.values["messages"]
        if LOOP_GUARD_MESSAGE_KEY in getattr(m, "additional_kwargs", {})
    ]
    assert len(reminders) == 3
    # The model saw each reminder, and every request kept the same prefix.
    assert any("same tool call" in str(m.content) for m in model.calls[3])
    first = model.calls[0]
    for sent in model.calls[1:]:
        assert sent[: len(first)] == first
    await runtime.close()


# --- configuration -----------------------------------------------------------


def test_config_defaults_match_the_dataclass() -> None:
    from birdcode.validator import validate_loop_guard

    assert LoopGuardConfig(**validate_loop_guard(None)) == LoopGuardConfig()


def test_config_accepts_custom_thresholds() -> None:
    from birdcode.validator import validate_loop_guard

    config = LoopGuardConfig(
        **validate_loop_guard(
            {"repeat_thresholds": [6, 4], "tool_call_warning": 0, "exclude_tools": ["Glob"]}
        )
    )
    assert config.repeat_thresholds == (4, 6)
    assert config.tool_call_warning == 0
    assert config.exclude_tools == frozenset({"Glob"})


@pytest.mark.parametrize(
    "raw",
    [
        {"repeat_thresholds": []},
        {"repeat_thresholds": [1, 3]},
        {"repeat_thresholds": [3, 3]},
        {"failure_thresholds": "3"},
        {"cycle_repeats": 1},
        {"tool_call_warning": -1},
        {"max_reminders": True},
        {"enabled": "yes"},
        {"exclude_tools": "TodoWrite"},
        {"unknown": 1},
        [],
    ],
)
def test_config_rejects_invalid_values(raw: Any) -> None:
    from birdcode.validator import ConfigError, validate_loop_guard

    with pytest.raises(ConfigError):
        validate_loop_guard(raw)


def test_project_config_cannot_change_the_loop_guard() -> None:
    from birdcode.validator import ConfigError, validate_config_structure

    with pytest.raises(ConfigError, match="loop_guard"):
        validate_config_structure({"loop_guard": {"enabled": False}}, project_layer=True)


def test_user_config_reaches_the_app_config() -> None:
    from birdcode.validator import validate_config_structure

    validated = validate_config_structure({"loop_guard": {"max_reminders": 1}})
    assert LoopGuardConfig(**validated["loop_guard"]).max_reminders == 1


def test_terminal_notice_names_the_pattern() -> None:
    from birdcode.runtime.events import loop_guard_notice

    assert loop_guard_notice(LoopGuardWarning("repeat", "Grep", 3, 3)) == (
        "循环防护：重复调用 Grep（3 次），已提醒模型换个做法"
    )
    assert "工具调用较多" in loop_guard_notice(LoopGuardWarning("tool_calls", "", 50, 50))
