from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from birdcode.langgraph_runtime import build_birdcode_graph
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.langgraph_runtime.tools import (
    InvalidToolCallResponse,
    ModelCallLimitExceeded,
    BirdCodeSecureToolNode,
    BirdCodeToolPreparationMiddleware,
    _OrderedBatchScheduler,
)
from birdcode.permissions import Decision
from birdcode.runtime.events import ErrorEvent, RetryEvent, ToolUseEvent
from birdcode.tools import ToolRegistry
from birdcode.tools.base import Tool, ToolResult
from birdcode.conversation import ConversationManager


class Params(BaseModel):
    value: int


class Echo(Tool):
    name = "Echo"
    description = "Record a local test value"
    category = "read"
    params_model = Params
    is_concurrency_safe = False

    def __init__(self):
        self.executions: list[int] = []

    async def execute(self, params):
        self.executions.append(params.value)
        return ToolResult(f"echo:{params.value}")


class Hooks:
    def __init__(self):
        self.pre_tools: list[dict] = []

    async def run_pre_tool_hooks(self, ctx):
        self.pre_tools.append(ctx.tool_args)

    async def run_hooks(self, event, ctx, **kwargs):
        pass

    def drain_notifications(self):
        return []


class Checker:
    def __init__(self):
        self.checks = 0

    def check(self, tool, args):
        self.checks += 1
        return Decision("allow", "local test")


class SseStream(httpx.AsyncByteStream):
    def __init__(self, events):
        self.events = events

    async def __aiter__(self):
        for event in self.events:
            yield f"data: {json.dumps(event)}\n\n".encode()
            await asyncio.sleep(0)
        yield b"data: [DONE]\n\n"


def response(calls=None, *, split=False):
    def chunk(delta, finish=None):
        return {
            "id": "local-completion",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "local-model",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    events = [chunk({"role": "assistant"})]
    for index, (call_id, value) in enumerate(calls or []):
        args = json.dumps({"value": value})
        events.append(
            chunk(
                {
                    "tool_calls": [
                        {
                            "index": index,
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": "Echo",
                                "arguments": args[:5] if split else args,
                            },
                        }
                    ]
                }
            )
        )
        if split:
            events.append(
                chunk(
                    {
                        "tool_calls": [
                            {"index": index, "function": {"arguments": args[5:]}}
                        ]
                    }
                )
            )
    if calls is None:
        events.append(chunk({"content": "done"}))
    events.append(chunk({}, "tool_calls" if calls else "stop"))
    return events


@asynccontextmanager
async def local_model(responses):
    requests: list[dict[str, Any]] = []

    async def serve(request):
        requests.append(json.loads(request.content))
        assert len(requests) <= len(responses), "unexpected extra model request"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=SseStream(responses[len(requests) - 1]),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
        model = ChatOpenAI(
            model="local-model",
            api_key="DUMMY_LOCAL_KEY",
            base_url="https://local.invalid/v1",
            streaming=True,
            max_retries=0,
            http_async_client=client,
            use_responses_api=False,
        )
        yield model, requests


def registry():
    result = ToolRegistry()
    tool = Echo()
    result.register(tool)
    return result, tool


@pytest.mark.asyncio
@pytest.mark.parametrize("split", [False, True])
async def test_normal_http_tool_ids_and_argument_fragments(split):
    tools, tool = registry()
    async with local_model(
        [response([("a", 1), ("b", 2)], split=split), response()]
    ) as (model, requests):
        graph = build_birdcode_graph(model, tools)
        result = await asyncio.wait_for(
            graph.ainvoke({"messages": [HumanMessage("test")]}), 3
        )
    assert tool.executions == [1, 2]
    assert len(requests) == 2
    assert [
        m.tool_call_id for m in result["messages"] if isinstance(m, ToolMessage)
    ] == ["a", "b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("safe", [False, True])
@pytest.mark.parametrize("bad_values", [(10, 20), (10, 10)])
async def test_duplicate_http_ids_retry_before_any_tool_lifecycle(safe, bad_values):
    tools, tool = registry()
    tool.is_concurrency_safe = safe
    hooks, checker = Hooks(), Checker()
    async with local_model(
        [
            response([("dup", v) for v in bad_values]),
            response([("a", 1), ("b", 2)]),
            response(),
        ]
    ) as (model, requests):
        graph = build_birdcode_graph(
            model, tools, hook_engine=hooks, permission_checker=checker
        )
        result = await asyncio.wait_for(
            graph.ainvoke({"messages": [HumanMessage("test")]}), 3
        )
    assert sorted(tool.executions) == [1, 2]
    assert hooks.pre_tools == [{"value": 1}, {"value": 2}]
    assert checker.checks == 4
    assert len(requests) == 3
    assert requests[0]["messages"] == requests[1]["messages"]
    assert result["model_call_count"] == 3
    assert not any(
        call["id"] == "dup"
        for m in result["messages"]
        if isinstance(m, AIMessage)
        for call in m.tool_calls
    )


@pytest.mark.asyncio
async def test_invalid_batch_is_rejected_before_pre_tool_hooks():
    tools, tool = registry()
    hooks, checker = Hooks(), Checker()
    contexts = {}
    middleware = BirdCodeToolPreparationMiddleware(
        tools,
        hook_engine=hooks,
        permission_checker=checker,
        execution_contexts=contexts,
    )
    message = AIMessage(
        content="",
        tool_calls=[
            {"id": "dup", "name": "Echo", "args": {"value": 1}},
            {"id": "dup", "name": "Echo", "args": {"value": 2}},
        ],
    )
    with pytest.raises(ValueError, match="duplicate"):
        await middleware.aafter_model({"messages": [message]}, None)
    assert (
        not hooks.pre_tools
        and not checker.checks
        and not contexts
        and not tool.executions
    )


@pytest.mark.asyncio
async def test_duplicate_id_in_invalid_argument_call_also_rejects_whole_response():
    tools, tool = registry()
    hooks = Hooks()
    middleware = BirdCodeToolPreparationMiddleware(tools, hook_engine=hooks)
    message = AIMessage(
        content="",
        tool_calls=[{"id": "dup", "name": "Echo", "args": {"value": 1}}],
        invalid_tool_calls=[
            {"id": "dup", "name": "Echo", "args": "{", "error": "bad JSON"}
        ],
    )
    with pytest.raises(InvalidToolCallResponse, match="duplicate"):
        await middleware.aafter_model({"messages": [message]}, None)
    assert not hooks.pre_tools and not tool.executions


@pytest.mark.asyncio
async def test_http_duplicate_id_with_invalid_arguments_retries_before_execution():
    tools, tool = registry()
    bad = response([("dup", 10), ("dup", 20)])
    bad[2]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] = "not-json"
    async with local_model([bad, response([("a", 1)]), response()]) as (
        model,
        requests,
    ):
        graph = build_birdcode_graph(model, tools)
        result = await asyncio.wait_for(
            graph.ainvoke({"messages": [HumanMessage("test")]}), 3
        )
    assert tool.executions == [1]
    assert len(requests) == 3
    assert [
        m.tool_call_id for m in result["messages"] if isinstance(m, ToolMessage)
    ] == ["a"]


@pytest.mark.asyncio
async def test_failed_retry_keeps_session_clean_and_next_run_recovers(tmp_path):
    tools, tool = registry()
    bad = response([("dup", 10), ("dup", 20)])
    saver = InMemorySaver()
    async with local_model([bad, bad, response([("a", 1)]), response()]) as (
        model,
        requests,
    ):
        runtime = LangChainRuntimeAgent(
            model=model,
            protocol="openai-compat",
            registry=tools,
            checkpointer=saver,
            session_id="bad-ids",
            work_dir=tmp_path,
        )
        conversation = ConversationManager()
        conversation.add_user_message("test")
        events = await asyncio.wait_for(collect(runtime.run(conversation)), 3)
        assert len(requests) == 2
        assert sum(isinstance(e, RetryEvent) for e in events) == 1
        assert any(isinstance(e, ErrorEvent) for e in events)
        assert not any(isinstance(e, ToolUseEvent) for e in events)
        assert not tool.executions
        state = await runtime.get_state()
        assert not any(
            isinstance(m, AIMessage) and m.tool_calls for m in state["messages"]
        )
        restored = LangChainRuntimeAgent(
            model=model,
            protocol="openai-compat",
            registry=tools,
            checkpointer=saver,
            session_id="bad-ids",
            work_dir=tmp_path,
        )
        history = await restored.restore_conversation()
        history.add_user_message("continue")
        resumed = await asyncio.wait_for(collect(restored.run(history)), 3)
        assert not any(isinstance(e, ErrorEvent) for e in resumed)
        assert tool.executions == [1]


async def collect(iterator):
    return [item async for item in iterator]


@pytest.mark.asyncio
@pytest.mark.parametrize("call_id", [None, "", "   "])
async def test_missing_http_ids_are_retried_without_executing(call_id):
    tools, tool = registry()
    async with local_model(
        [response([(call_id, 10)]), response([("a", 1)]), response()]
    ) as (model, requests):
        graph = build_birdcode_graph(model, tools)
        result = await asyncio.wait_for(
            graph.ainvoke({"messages": [HumanMessage("test")]}), 3
        )
    assert tool.executions == [1]
    assert len(requests) == 3
    assert result["model_call_count"] == 3


@pytest.mark.asyncio
async def test_reused_provider_id_in_later_batches_has_distinct_internal_identity():
    tools, tool = registry()
    preparations = []
    results = []
    async with local_model(
        [response([("same", 1)]), response([("same", 2)]), response()]
    ) as (model, requests):
        graph = build_birdcode_graph(model, tools)
        async with asyncio.timeout(3):
            async for update in graph.astream(
                {"messages": [HumanMessage("test")]}, stream_mode="updates"
            ):
                for state in update.values():
                    if isinstance(state, dict) and state.get("prepared_calls"):
                        preparations.append(state)
                    if isinstance(state, dict):
                        results.extend(
                            m
                            for m in state.get("messages", [])
                            if isinstance(m, ToolMessage)
                        )
    assert tool.executions == [1, 2]
    assert len(requests) == 3
    assert len(preparations) == 2
    assert len({p["prepared_batch_id"] for p in preparations}) == 2
    assert (
        len({p["prepared_calls"]["same"]["internal_call_id"] for p in preparations})
        == 2
    )
    assert all(p["prepared_calls"]["same"]["call_index"] == 0 for p in preparations)
    assert len({m.artifact["internal_call_id"] for m in results}) == 2
    assert all(m.tool_call_id == "same" for m in results)


@pytest.mark.asyncio
async def test_later_bad_response_does_not_repeat_completed_tools_or_expose_invalid_calls(
    tmp_path,
):
    tools, tool = registry()
    async with local_model(
        [
            response([("earlier", 1)]),
            response([("dup", 10), ("dup", 20)]),
            response([("later", 2)]),
            response(),
        ]
    ) as (model, requests):
        runtime = LangChainRuntimeAgent(
            model=model,
            protocol="openai-compat",
            registry=tools,
            checkpointer=InMemorySaver(),
            session_id="later-bad-ids",
            work_dir=tmp_path,
        )
        conversation = ConversationManager()
        conversation.add_user_message("test")
        events = await asyncio.wait_for(collect(runtime.run(conversation)), 3)
        state = await runtime.get_state()
    assert not any(isinstance(e, ErrorEvent) for e in events)
    assert sum(isinstance(e, RetryEvent) for e in events) == 1
    assert [e.tool_id for e in events if isinstance(e, ToolUseEvent)] == [
        "earlier",
        "later",
    ]
    assert tool.executions == [1, 2]
    assert len(requests) == 4
    assert requests[1]["messages"] == requests[2]["messages"]
    assert any(m.get("tool_call_id") == "earlier" for m in requests[2]["messages"])
    assert state["model_call_count"] == 4
    assert [
        m.tool_call_id for m in state["messages"] if isinstance(m, ToolMessage)
    ] == ["earlier", "later"]


@pytest.mark.asyncio
async def test_identity_retry_cannot_bypass_model_call_budget():
    tools, tool = registry()
    async with local_model(
        [response([("dup", 10), ("dup", 20)]), response([("a", 1)])]
    ) as (model, requests):
        graph = build_birdcode_graph(model, tools, max_model_calls=1)
        with pytest.raises(ModelCallLimitExceeded):
            await asyncio.wait_for(
                graph.ainvoke({"messages": [HumanMessage("test")]}), 3
            )
    assert tool.executions == []
    assert len(requests) == 1


@pytest.mark.asyncio
async def test_identity_retry_counts_toward_the_limit_before_the_wrap_up():
    tools, tool = registry()
    async with local_model(
        [
            response([("dup", 10), ("dup", 20)]),
            response([("a", 1)]),
            response([("after-limit", 2)]),
        ]
    ) as (model, requests):
        graph = build_birdcode_graph(model, tools, max_model_calls=2)
        result = await asyncio.wait_for(
            graph.ainvoke({"messages": [HumanMessage("test")]}), 3
        )
    # The retry used the second call; the third is the tool-free wrap-up, and
    # the tool call it still asked for never runs.
    assert tool.executions == [1]
    assert len(requests) == 3
    assert "stopped this request" in str(requests[2]["messages"][-1]["content"])
    assert not result["messages"][-1].tool_calls


@pytest.mark.asyncio
async def test_secure_direct_node_rejects_duplicate_batch_before_hooks():
    tools, tool = registry()
    hooks = Hooks()
    node = BirdCodeSecureToolNode(tools, hook_engine=hooks)
    message = AIMessage(
        content="",
        tool_calls=[
            {"id": "dup", "name": "Echo", "args": {"value": 1}},
            {"id": "dup", "name": "Echo", "args": {"value": 2}},
        ],
    )
    with pytest.raises(InvalidToolCallResponse, match="duplicate"):
        await node({"messages": [message]})
    assert not hooks.pre_tools and not tool.executions


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "defect", ["missing_call", "duplicate_id", "batch_gap", "internal_collision"]
)
async def test_scheduler_rejects_inconsistent_batch_without_waiting(defect):
    calls = [
        {"id": name, "name": "Echo", "args": {"value": index}}
        for index, name in enumerate(("a", "b"))
    ]
    prepared = {
        "a": {"batch_index": 0, "internal_call_id": "batch:0"},
        "b": {"batch_index": 1, "internal_call_id": "batch:1"},
    }
    if defect == "missing_call":
        prepared.pop("b")
    elif defect == "duplicate_id":
        calls[1]["id"] = "a"
    elif defect == "batch_gap":
        prepared["b"]["batch_index"] = 2
    else:
        prepared["b"]["internal_call_id"] = "batch:0"
    scheduler = _OrderedBatchScheduler()
    with pytest.raises(InvalidToolCallResponse):
        await asyncio.wait_for(
            scheduler.enter(
                {
                    "messages": [AIMessage(content="", tool_calls=calls)],
                    "prepared_calls": prepared,
                },
                "a",
            ),
            0.5,
        )
    assert not scheduler._runs


@pytest.mark.asyncio
async def test_cancellation_during_identity_retry_does_not_execute_or_persist_bad_batch(
    tmp_path,
):
    tools, tool = registry()
    blocked = asyncio.Event()

    class Model:
        calls = 0

        def bind_tools(self, tools, **kwargs):
            return self

        async def ainvoke(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "dup", "name": "Echo", "args": {"value": 1}},
                        {"id": "dup", "name": "Echo", "args": {"value": 2}},
                    ],
                )
            blocked.set()
            await asyncio.Event().wait()

    model = Model()
    runtime = LangChainRuntimeAgent(
        model=model,
        protocol="openai-compat",
        registry=tools,
        checkpointer=InMemorySaver(),
        session_id="cancel-retry",
        work_dir=tmp_path,
    )
    conversation = ConversationManager()
    conversation.add_user_message("test")
    task = asyncio.create_task(collect(runtime.run(conversation)))
    try:
        await asyncio.wait_for(blocked.wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert model.calls == 2 and not tool.executions
        state = await runtime.get_state()
        assert not any(
            isinstance(m, (AIMessage, ToolMessage)) for m in state["messages"]
        )
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
