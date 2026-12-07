"""Stopping a request: wrap-up at the call limit, budgets, and the stuck report."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from birdcode.config import BudgetConfig, LoopGuardConfig
from birdcode.conversation import ConversationManager
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.langgraph_runtime.loop_guard import (
    LOOP_GUARD_STOP_KEY,
    build_stuck_report,
    weighted_tokens,
)
from birdcode.runtime.events import ErrorEvent, StuckReport
from birdcode.tools import ToolRegistry
from birdcode.tools.base import Tool, ToolResult

# --- pure helpers ------------------------------------------------------------


def test_weighted_tokens_count_cache_reads_at_a_tenth() -> None:
    usage = {
        "input_tokens": 12_000,
        "output_tokens": 300,
        "input_token_details": {"cache_read": 10_000, "cache_creation": 1_000},
    }
    # 1000 uncached + 1000 cache write + 300 output + 10000 / 10 cache read
    assert weighted_tokens(usage) == 3_300


def _call(name: str, args: dict[str, Any], result: str, n: int, *, error: bool = False) -> list[Any]:
    return [
        AIMessage(content="", tool_calls=[{"id": f"c{n}", "name": name, "args": args}]),
        ToolMessage(content=result, tool_call_id=f"c{n}", name=name, status="error" if error else "success"),
    ]


def test_stuck_report_lists_what_happened() -> None:
    messages = [
        HumanMessage(content="fix the build"),
        *_call("EditFile", {"file_path": "a.py", "old_string": "x", "new_string": "y"}, "ok", 1),
        *_call("WriteFile", {"file_path": "b.py", "content": "z"}, "denied", 2, error=True),
        *_call("Bash", {"command": "pytest"}, "error: E1", 3, error=True),
        *_call("Bash", {"command": "pytest -x"}, "error: E2", 4, error=True),
        *_call("Bash", {"command": "make"}, "error: E3", 5, error=True),
        *_call("Bash", {"command": "make all"}, "error: E4", 6, error=True),
    ]

    report = build_stuck_report(
        messages, reason="tokens", detail="超出 token 预算（3000）", model_calls=7, elapsed=12.4, tokens=3100
    )

    assert "超出 token 预算（3000）" in report
    assert "模型调用 7 次" in report and "工具调用 6 次" in report
    assert "a.py" in report and "b.py" not in report.split("修改的文件")[1].split("\n")[0]
    assert "E4" in report and "E2" in report and "E1" not in report
    assert "继续" in report


def test_stuck_report_covers_only_the_current_request() -> None:
    messages = [
        HumanMessage(content="old"),
        *_call("EditFile", {"file_path": "old.py", "old_string": "x", "new_string": "y"}, "ok", 1),
        HumanMessage(content="new"),
        *_call("ReadFile", {"file_path": "n.py"}, "text", 2),
    ]
    report = build_stuck_report(messages, reason="time", detail="t", model_calls=1, elapsed=1, tokens=0)
    assert "old.py" not in report
    assert "工具调用 1 次" in report


# --- runtime -----------------------------------------------------------------


class _EchoParams(BaseModel):
    value: int


class _Echo(Tool):
    name = "Echo"
    description = "echo"
    params_model = _EchoParams
    category = "read"

    def __init__(self) -> None:
        self.runs = 0

    async def execute(self, params: _EchoParams) -> ToolResult:
        self.runs += 1
        return ToolResult(f"echo:{self.runs}")


class _Model:
    """Keeps calling Echo; when told to wrap up, answers but still asks for a tool."""

    def __init__(self, usage: dict[str, Any] | None = None) -> None:
        self.calls: list[list[Any]] = []
        self.bound: list[list[str]] = []
        self.usage = usage

    def bind(self, **kwargs):
        del kwargs
        self.bound.append([])
        return self

    def bind_tools(self, tools, **kwargs):
        del kwargs
        self.bound.append(sorted(getattr(t, "name", str(t)) for t in tools))
        return self

    async def ainvoke(self, messages, **kwargs):
        del kwargs
        self.calls.append(list(messages))
        n = len(self.calls)
        call = {"id": f"m{n}", "name": "Echo", "args": {"value": n}}
        last = messages[-1]
        if isinstance(last, HumanMessage) and LOOP_GUARD_STOP_KEY in last.additional_kwargs:
            return AIMessage(
                content=[
                    {"type": "text", "text": "SUMMARY: echoed, nothing left"},
                    {"type": "tool_use", "id": call["id"], "name": "Echo", "input": call["args"]},
                ],
                tool_calls=[call],
                usage_metadata=self.usage,
            )
        return AIMessage(content="", tool_calls=[call], usage_metadata=self.usage)


def _runtime(model: _Model, echo: _Echo, **kwargs: Any) -> LangChainRuntimeAgent:
    registry = ToolRegistry()
    registry.register(echo)
    return LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="loop-stop",
        **kwargs,
    )


async def _messages(runtime: LangChainRuntimeAgent) -> list[Any]:
    graph = await runtime._ensure_graph()
    snapshot = await graph.aget_state(runtime._config())
    return list(snapshot.values.get("messages", []))


def _usage(input_tokens: int, output_tokens: int) -> dict[str, Any]:
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


@pytest.mark.asyncio
async def test_call_limit_gets_one_tool_free_wrap_up_and_a_report() -> None:
    model, echo = _Model(), _Echo()
    runtime = _runtime(model, echo, max_iterations=4, loop_guard=LoopGuardConfig(enabled=False))
    conversation = ConversationManager()
    conversation.add_user_message("echo forever")

    events = [event async for event in runtime.run(conversation)]

    assert echo.runs == 4
    assert len(model.calls) == 5
    reports = [e for e in events if isinstance(e, StuckReport)]
    assert [r.reason for r in reports] == ["model_calls"]
    assert reports[0].model_calls == 5 and reports[0].tool_calls == 4
    errors = [e for e in events if isinstance(e, ErrorEvent)]
    assert len(errors) == 1 and "模型调用" in errors[0].message
    # The wrap-up call kept the tool list, so the cached prefix still applies,
    # but its tool calls were dropped and nothing ran.
    assert model.bound[-1] == model.bound[0]
    final = (await _messages(runtime))[-1]
    assert isinstance(final, AIMessage) and not final.tool_calls
    assert "SUMMARY" in final.text
    assert all(
        not (isinstance(b, dict) and b.get("type") == "tool_use") for b in final.content
    )
    await runtime.close()


@pytest.mark.asyncio
async def test_loop_guard_can_stop_after_its_reminders() -> None:
    model, echo = _Model(), _Echo()

    class _Same(_Echo):
        async def execute(self, params: _EchoParams) -> ToolResult:
            self.runs += 1
            return ToolResult("same")

    same = _Same()
    original = model.ainvoke

    async def fixed_args(messages, **kwargs):
        response = await original(messages, **kwargs)
        for call in response.tool_calls:
            call["args"] = {"value": 1}
        return response

    model.ainvoke = fixed_args  # type: ignore[method-assign]
    config = LoopGuardConfig(max_reminders=1, stop_after_reminders=True)
    runtime = _runtime(model, same, max_iterations=20, loop_guard=config)
    conversation = ConversationManager()
    conversation.add_user_message("echo forever")

    events = [event async for event in runtime.run(conversation)]

    # Reminded at 3; at 5 the reminder budget is spent, so the request wraps up.
    assert same.runs == 5
    assert [r.reason for r in events if isinstance(r, StuckReport)] == ["loop"]
    del echo
    await runtime.close()


@pytest.mark.asyncio
async def test_token_budget_stops_without_another_model_call() -> None:
    model, echo = _Model(usage=_usage(1_000, 100)), _Echo()
    runtime = _runtime(
        model, echo, max_iterations=50, budget=BudgetConfig(max_request_tokens=2_500)
    )
    conversation = ConversationManager()
    conversation.add_user_message("echo forever")

    events = [event async for event in runtime.run(conversation)]

    # 1100 after the first call, 2200 after the second, 3300 after the third.
    assert len(model.calls) == 3
    assert echo.runs == 3
    reports = [e for e in events if isinstance(e, StuckReport)]
    assert [r.reason for r in reports] == ["tokens"]
    assert reports[0].tokens == 3_300
    assert any(isinstance(e, ErrorEvent) and "token" in e.message for e in events)
    # The report is in the history, so "continue" picks up from it.
    last = (await _messages(runtime))[-1]
    assert isinstance(last, HumanMessage) and "token" in str(last.content)
    assert "token" in conversation.history[-1].content
    await runtime.close()


@pytest.mark.asyncio
async def test_continuing_after_a_budget_stop_starts_a_fresh_budget() -> None:
    model, echo = _Model(usage=_usage(1_000, 100)), _Echo()
    runtime = _runtime(
        model, echo, max_iterations=50, budget=BudgetConfig(max_request_tokens=2_500)
    )
    conversation = ConversationManager()
    conversation.add_user_message("echo forever")
    _ = [event async for event in runtime.run(conversation)]

    answers = [AIMessage(content="done", usage_metadata=_usage(1_000, 100))]

    async def answer(messages, **kwargs):
        del kwargs
        model.calls.append(list(messages))
        return answers.pop(0)

    model.ainvoke = answer  # type: ignore[method-assign]
    conversation.add_user_message("继续")
    events = [event async for event in runtime.run(conversation)]

    assert not [e for e in events if isinstance(e, (StuckReport, ErrorEvent))]
    sent = model.calls[-1]
    assert any("token" in str(m.content) for m in sent if isinstance(m, HumanMessage))
    await runtime.close()


@pytest.mark.asyncio
async def test_time_budget_stops_before_the_next_model_call() -> None:
    model, echo = _Model(), _Echo()
    runtime = _runtime(model, echo, max_iterations=50, budget=BudgetConfig(max_request_seconds=10))
    now = [0.0]

    def clock() -> float:
        now[0] += 3.0
        return now[0]

    runtime._clock = clock
    conversation = ConversationManager()
    conversation.add_user_message("echo forever")

    events = [event async for event in runtime.run(conversation)]

    reports = [e for e in events if isinstance(e, StuckReport)]
    assert [r.reason for r in reports] == ["time"]
    assert 0 < len(model.calls) < 5
    await runtime.close()


@pytest.mark.asyncio
async def test_no_budget_means_no_stop() -> None:
    model, echo = _Model(usage=_usage(100_000, 100)), _Echo()
    runtime = _runtime(model, echo, max_iterations=3, loop_guard=LoopGuardConfig(enabled=False))
    conversation = ConversationManager()
    conversation.add_user_message("echo forever")

    events = [event async for event in runtime.run(conversation)]

    assert [r.reason for r in events if isinstance(r, StuckReport)] == ["model_calls"]
    await runtime.close()


class _Finisher(_Model):
    """Calls Echo ``rounds`` times, then answers without tools."""

    def __init__(self, rounds: int) -> None:
        super().__init__()
        self.rounds = rounds

    async def ainvoke(self, messages, **kwargs):
        if len(self.calls) >= self.rounds:
            self.calls.append(list(messages))
            return AIMessage(content="all done")
        return await super().ainvoke(messages, **kwargs)


@pytest.mark.asyncio
async def test_call_limit_is_off_by_default() -> None:
    model, echo = _Finisher(rounds=60), _Echo()
    runtime = _runtime(model, echo, loop_guard=LoopGuardConfig(enabled=False))
    conversation = ConversationManager()
    conversation.add_user_message("a long task")

    events = [event async for event in runtime.run(conversation)]

    assert runtime.max_iterations is None
    assert not [e for e in events if isinstance(e, (StuckReport, ErrorEvent))]
    assert len(model.calls) == 61
    assert echo.runs == 60
    await runtime.close()


def test_unlimited_calls_keep_a_high_graph_step_ceiling() -> None:
    from birdcode.langgraph_runtime.agent import LANGGRAPH_RECURSION_STEPS_PER_MODEL_BUDGET

    runtime = _runtime(_Model(), _Echo())
    limited = _runtime(_Model(), _Echo(), max_iterations=50)

    # Far beyond any realistic request, so only the user or a budget stops it.
    assert runtime._graph_recursion_limit() >= LANGGRAPH_RECURSION_STEPS_PER_MODEL_BUDGET * 100_000
    assert limited._graph_recursion_limit() < runtime._graph_recursion_limit()


# --- configuration -----------------------------------------------------------


def test_budget_config_defaults_are_off() -> None:
    from birdcode.validator import validate_budget

    assert BudgetConfig(**validate_budget(None)) == BudgetConfig()
    assert BudgetConfig().max_request_seconds is None
    assert BudgetConfig().max_request_tokens is None


@pytest.mark.parametrize(
    "raw",
    [
        {"max_request_seconds": 0},
        {"max_request_tokens": -5},
        {"max_request_tokens": True},
        {"max_request_seconds": "60"},
        {"other": 1},
        [],
    ],
)
def test_budget_config_rejects_invalid_values(raw: Any) -> None:
    from birdcode.validator import ConfigError, validate_budget

    with pytest.raises(ConfigError):
        validate_budget(raw)


def test_stop_after_reminders_is_validated() -> None:
    from birdcode.validator import ConfigError, validate_loop_guard

    assert validate_loop_guard({"stop_after_reminders": True})["stop_after_reminders"] is True
    with pytest.raises(ConfigError):
        validate_loop_guard({"stop_after_reminders": "yes"})


def test_project_budget_can_lower_but_not_raise_the_user_limit(tmp_path) -> None:
    from birdcode.config import AppConfig, apply_project_budget
    from birdcode.validator import ConfigError

    user = AppConfig(providers=[], budget=BudgetConfig(max_request_tokens=100_000))

    lowered = apply_project_budget(user, {"max_request_tokens": 50_000, "max_request_seconds": 600})
    assert lowered.budget == BudgetConfig(max_request_seconds=600, max_request_tokens=50_000)
    with pytest.raises(ConfigError, match="budget"):
        apply_project_budget(user, {"max_request_tokens": 200_000})
    with pytest.raises(ConfigError, match="budget"):
        apply_project_budget(user, {"max_request_tokens": None})
    unlimited = AppConfig(providers=[])
    assert apply_project_budget(unlimited, {"max_request_seconds": None}).budget == BudgetConfig()


def test_cli_flags_override_the_budget() -> None:
    from birdcode.__main__ import _build_parser, _budget_from_args

    args = _build_parser().parse_args(["-p", "hi", "--max-time", "120", "--max-tokens", "9000"])
    budget = _budget_from_args(BudgetConfig(max_request_tokens=1), args)
    assert budget == BudgetConfig(max_request_seconds=120, max_request_tokens=9000)

    unchanged = _budget_from_args(BudgetConfig(max_request_tokens=1), _build_parser().parse_args([]))
    assert unchanged == BudgetConfig(max_request_tokens=1)
