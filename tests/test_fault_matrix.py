"""Runtime reliability: each fault ends in a clear state and the next request works.

Faults already covered elsewhere are listed in ``evals/agent/README.md``; this
file adds the ones that had no test. Every case checks the same invariants:

* the request ends (no hang, no exception escaping ``run``);
* every tool call in the checkpoint has a matching result;
* a following request reaches the model with a valid history.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from birdcode.conversation import ConversationManager
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.runtime.events import CompactNotification, ErrorEvent, ToolResultEvent
from birdcode.tools import ToolRegistry
from birdcode.tools.base import Tool, ToolResult


class _Value(BaseModel):
    value: int


class _Echo(Tool):
    name = "Echo"
    description = "Echo a number."
    params_model = _Value
    category = "read"

    async def execute(self, params: _Value) -> ToolResult:
        return ToolResult(f"echo:{params.value}")


class _Boom(Tool):
    name = "Boom"
    description = "Always raises."
    params_model = _Value
    category = "read"

    async def execute(self, params: _Value) -> ToolResult:
        raise RuntimeError(f"boom {params.value}")


class _Big(Tool):
    name = "Big"
    description = "Returns a huge output."
    params_model = _Value
    category = "read"

    async def execute(self, params: _Value) -> ToolResult:
        return ToolResult("x" * params.value)


Reply = Callable[[list[Any]], AIMessage]
_USAGE = {"input_tokens": 1_000, "output_tokens": 10, "total_tokens": 1_010}


class _Script:
    """Answers model calls from a list; the last entry repeats."""

    def __init__(self, *replies: AIMessage | Reply) -> None:
        self.replies = list(replies)
        self.calls: list[list[Any]] = []

    def bind(self, **kwargs):
        return self

    def bind_tools(self, tools, **kwargs):
        return self

    async def ainvoke(self, messages, **kwargs):
        self.calls.append(list(messages))
        reply = self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        message = reply(messages) if callable(reply) else reply
        if message.usage_metadata is None:
            # Real providers report usage; without it BirdCode estimates the
            # context from raw tool output and compacts too early.
            message = message.model_copy(update={"usage_metadata": _USAGE})
        return message


def _call(name: str, args: dict[str, Any], call_id: str = "c1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"id": call_id, "name": name, "args": args}])


def _runtime(model: _Script, tmp_path: Path, *tools: Tool) -> LangChainRuntimeAgent:
    registry = ToolRegistry()
    for tool in tools or (_Echo(),):
        registry.register(tool)
    return LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="faults",
        work_dir=str(tmp_path),
    )


async def _ask(runtime: LangChainRuntimeAgent, conversation: ConversationManager, text: str) -> list[Any]:
    conversation.add_user_message(text)
    return [event async for event in runtime.run(conversation)]


def _assert_paired(messages: list[Any]) -> None:
    calls = [c["id"] for m in messages if isinstance(m, AIMessage) for c in m.tool_calls]
    results = [m.tool_call_id for m in messages if isinstance(m, ToolMessage)]
    assert sorted(calls) == sorted(results)


async def _assert_next_request_works(
    runtime: LangChainRuntimeAgent, conversation: ConversationManager, model: _Script
) -> None:
    model.replies.append(AIMessage(content="next ok"))
    before = len(model.calls)
    events = await _ask(runtime, conversation, "and now?")
    assert not [e for e in events if isinstance(e, ErrorEvent)]
    assert len(model.calls) == before + 1
    _assert_paired(model.calls[-1])
    assert conversation.history[-1].content == "next ok"


def _tool_output(model: _Script, call_id: str = "c1") -> str:
    return next(
        str(m.content)
        for m in model.calls[-1]
        if isinstance(m, ToolMessage) and m.tool_call_id == call_id
    )


@pytest.mark.asyncio
async def test_tool_exception_becomes_an_error_result(tmp_path: Path) -> None:
    model = _Script(_call("Boom", {"value": 7}), AIMessage(content="handled"))
    runtime = _runtime(model, tmp_path, _Boom())
    conversation = ConversationManager()

    events = await _ask(runtime, conversation, "go")

    (result,) = [e for e in events if isinstance(e, ToolResultEvent)]
    assert result.is_error and "boom 7" in result.output
    assert not [e for e in events if isinstance(e, ErrorEvent)]
    assert "boom 7" in _tool_output(model)
    await _assert_next_request_works(runtime, conversation, model)
    await runtime.close()


@pytest.mark.asyncio
async def test_unknown_tool_is_reported_to_the_model(tmp_path: Path) -> None:
    model = _Script(_call("NoSuchTool", {"x": 1}), AIMessage(content="sorry"))
    runtime = _runtime(model, tmp_path)
    conversation = ConversationManager()

    events = await _ask(runtime, conversation, "go")

    assert not [e for e in events if isinstance(e, ErrorEvent)]
    assert len(model.calls) == 2
    assert "NoSuchTool" in _tool_output(model)
    await _assert_next_request_works(runtime, conversation, model)
    await runtime.close()


@pytest.mark.asyncio
async def test_invalid_arguments_are_reported_to_the_model(tmp_path: Path) -> None:
    model = _Script(_call("Echo", {"value": "not a number"}), AIMessage(content="fixed"))
    runtime = _runtime(model, tmp_path)
    conversation = ConversationManager()

    events = await _ask(runtime, conversation, "go")

    assert not [e for e in events if isinstance(e, ErrorEvent)]
    assert len(model.calls) == 2
    output = _tool_output(model)
    assert "value" in output and "echo:" not in output
    await _assert_next_request_works(runtime, conversation, model)
    await runtime.close()


@pytest.mark.asyncio
async def test_empty_model_response_ends_the_request(tmp_path: Path) -> None:
    model = _Script(AIMessage(content=""))
    runtime = _runtime(model, tmp_path)
    conversation = ConversationManager()

    events = await _ask(runtime, conversation, "go")

    assert not [e for e in events if isinstance(e, ErrorEvent)]
    assert len(model.calls) == 1
    await _assert_next_request_works(runtime, conversation, model)
    await runtime.close()


@pytest.mark.asyncio
async def test_huge_tool_output_is_bounded_before_it_reaches_the_model(tmp_path: Path) -> None:
    model = _Script(_call("Big", {"value": 2_000_000}), AIMessage(content="read it"))
    runtime = _runtime(model, tmp_path, _Big())
    conversation = ConversationManager()

    events = await _ask(runtime, conversation, "go")

    assert not [e for e in events if isinstance(e, ErrorEvent)]
    assert len(_tool_output(model)) < 200_000
    await _assert_next_request_works(runtime, conversation, model)
    await runtime.close()


@pytest.mark.asyncio
async def test_parallel_calls_with_one_failure_keep_every_result(tmp_path: Path) -> None:
    both = AIMessage(
        content="",
        tool_calls=[
            {"id": "ok", "name": "Echo", "args": {"value": 1}},
            {"id": "bad", "name": "Boom", "args": {"value": 2}},
        ],
    )
    model = _Script(both, AIMessage(content="done"))
    runtime = _runtime(model, tmp_path, _Echo(), _Boom())
    conversation = ConversationManager()

    await _ask(runtime, conversation, "go")

    assert _tool_output(model, "ok") == "echo:1"
    assert "boom 2" in _tool_output(model, "bad")
    await _assert_next_request_works(runtime, conversation, model)
    await runtime.close()


@pytest.mark.asyncio
async def test_a_failing_trace_never_stops_the_agent(tmp_path: Path) -> None:
    from birdcode.runtime.trace import AgentTrace

    class _BrokenWriter:
        def write_record(self, record):
            raise OSError("disk full")

        def write_event(self, event, *, agent_id=None):
            raise OSError("disk full")

    model = _Script(_call("Echo", {"value": 1}), AIMessage(content="done"))
    runtime = _runtime(model, tmp_path)
    runtime.trace = AgentTrace(_BrokenWriter(), runtime.agent_id)  # type: ignore[arg-type]
    conversation = ConversationManager()

    events = await _ask(runtime, conversation, "go")

    assert not [e for e in events if isinstance(e, ErrorEvent)]
    assert conversation.history[-1].content == "done"
    await runtime.close()


@pytest.mark.asyncio
async def test_model_error_on_the_first_call_leaves_a_usable_session(tmp_path: Path) -> None:
    def fail(messages: list[Any]) -> AIMessage:
        raise RuntimeError("503 service unavailable")

    model = _Script(fail)
    runtime = _runtime(model, tmp_path)
    conversation = ConversationManager()

    events = await _ask(runtime, conversation, "go")

    (error,) = [e for e in events if isinstance(e, ErrorEvent)]
    assert "503" in error.message
    model.replies = [AIMessage(content="next ok")]
    events = await _ask(runtime, conversation, "again")
    assert not [e for e in events if isinstance(e, ErrorEvent)]
    assert conversation.history[-1].content == "next ok"
    await runtime.close()


class _ProviderError(Exception):
    """Shaped like an SDK error: a message and an HTTP status code."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


_OVERFLOW = "This model's maximum context length is 131072 tokens. However, you requested 140000 tokens."
_SUMMARY = AIMessage(
    content="<summary>earlier work summarised</summary>",
    response_metadata={"stop_reason": "end_turn"},
)


def _long_history(conversation: ConversationManager, turns: int = 8) -> None:
    for index in range(turns):
        conversation.add_user_message(f"step {index} " + "detail " * 2_000)
        conversation.add_assistant_message(f"done {index} " + "result " * 2_000)


def _raise(error: Exception) -> Reply:
    def reply(messages: list[Any]) -> AIMessage:
        raise error

    return reply


@pytest.mark.asyncio
async def test_context_overflow_compacts_once_and_retries(tmp_path: Path) -> None:
    # The estimate before the call said the history fits; the provider disagreed.
    model = _Script(
        _raise(_ProviderError(_OVERFLOW, 400)), _SUMMARY, AIMessage(content="done")
    )
    runtime = _runtime(model, tmp_path)
    conversation = ConversationManager()
    _long_history(conversation)

    events = await _ask(runtime, conversation, "go on")

    assert not [e for e in events if isinstance(e, ErrorEvent)]
    (compaction,) = [e for e in events if isinstance(e, CompactNotification)]
    assert compaction.trigger == "overflow"
    assert len(model.calls) == 3
    assert len(model.calls[2]) < len(model.calls[0])
    assert "earlier work summarised" in str(model.calls[2])
    assert conversation.history[-1].content == "done"
    await _assert_next_request_works(runtime, conversation, model)
    await runtime.close()


@pytest.mark.asyncio
async def test_repeated_context_overflow_ends_with_one_clear_error(tmp_path: Path) -> None:
    overflow = _raise(_ProviderError(_OVERFLOW, 400))
    model = _Script(overflow, _SUMMARY, overflow)
    runtime = _runtime(model, tmp_path)
    conversation = ConversationManager()
    _long_history(conversation)

    events = await _ask(runtime, conversation, "go on")

    (error,) = [e for e in events if isinstance(e, ErrorEvent)]
    assert "maximum context length" in error.message
    assert len(model.calls) == 3
    model.replies = [AIMessage(content="next ok")]
    events = await _ask(runtime, conversation, "smaller question")
    assert not [e for e in events if isinstance(e, ErrorEvent)]
    await runtime.close()


@pytest.mark.asyncio
async def test_rate_limit_is_not_mistaken_for_context_overflow(tmp_path: Path) -> None:
    model = _Script(
        _raise(_ProviderError("429 Too Many Requests: too many tokens per minute", 429))
    )
    runtime = _runtime(model, tmp_path)
    conversation = ConversationManager()
    _long_history(conversation)

    events = await _ask(runtime, conversation, "go on")

    assert [e for e in events if isinstance(e, ErrorEvent)]
    assert not [e for e in events if isinstance(e, CompactNotification)]
    assert len(model.calls) == 1
    await runtime.close()
