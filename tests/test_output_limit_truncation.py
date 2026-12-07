"""模型输出因上限截断：不执行半截工具调用，提高上限只作用于紧接着的恢复请求。"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from birdcode.conversation import ConversationManager
from birdcode.langgraph_runtime import build_birdcode_graph
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.langgraph_runtime.tools import (
    OUTPUT_LIMIT_CONTINUATION,
    OUTPUT_LIMIT_RECOVERY_TOKENS,
    _needs_output_limit_recovery,
    _output_limit_settings,
)
from birdcode.permissions import (
    DangerousCommandDetector,
    Decision,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from birdcode.runtime.events import ErrorEvent, ToolResultEvent
from birdcode.tools import ToolRegistry, create_default_registry
from birdcode.tools.base import Tool, ToolResult

TRUNCATED = [
    pytest.param({"stop_reason": "max_tokens"}, id="anthropic"),
    pytest.param({"finish_reason": "length"}, id="chat-completions"),
    pytest.param(
        {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}},
        id="responses-api",
    ),
]


def _anthropic_model(**kwargs: Any) -> ChatAnthropic:
    # LangChain 的 pydantic 字段别名（model/max_tokens）不被类型检查器识别。
    return ChatAnthropic(**kwargs)


def _openai_model(**kwargs: Any) -> ChatOpenAI:
    return ChatOpenAI(**kwargs)


class _ScriptedModel:
    """Return scripted responses and record the output limit bound per call."""

    def __init__(self, responses: list[AIMessage], *, max_tokens: int = 8192) -> None:
        self.responses = list(responses)
        self.max_tokens = max_tokens
        self.output_limits: list[int | None] = []
        self.seen: list[list[Any]] = []
        self._bound_limit: int | None = None

    def bind(self, **kwargs: Any) -> _ScriptedModel:
        self._bound_limit = kwargs.get("max_tokens")
        return self

    def bind_tools(self, tools: Any, **kwargs: Any) -> _ScriptedModel:
        del tools
        self._bound_limit = kwargs.get("max_tokens")
        return self

    async def ainvoke(self, messages: Any, **kwargs: Any) -> AIMessage:
        del kwargs
        self.output_limits.append(self._bound_limit)
        self._bound_limit = None
        self.seen.append(list(messages))
        return self.responses.pop(0)


class _Params(BaseModel):
    value: int


class _Record(Tool):
    name = "Record"
    description = "Record a value"
    category = "read"
    params_model = _Params

    def __init__(self) -> None:
        self.executions: list[int] = []

    async def execute(self, params: _Params) -> ToolResult:
        self.executions.append(params.value)
        return ToolResult(f"recorded:{params.value}")


def _checker(project: Path) -> PermissionChecker:
    return PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(project)),
        rule_engine=RuleEngine(),
        mode=PermissionMode.ACCEPT_EDITS,
        shell_dialect="bash",
    )


def _runtime(model: Any, project: Path, registry: ToolRegistry) -> LangChainRuntimeAgent:
    return LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id=f"output-limit-{id(model)}",
        work_dir=str(project),
        permission_checker=_checker(project),
    )


async def _run(runtime: LangChainRuntimeAgent, conversation: ConversationManager, text: str) -> list[Any]:
    conversation.add_user_message(text)
    return [event async for event in runtime.run(conversation)]


def _write_call(target: Path, call_id: str = "call-1") -> dict[str, Any]:
    return {
        "id": call_id,
        "name": "WriteFile",
        "args": {"file_path": str(target), "content": "def main():\n    retu"},
    }


class TestTruncatedToolCalls:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("metadata", TRUNCATED)
    async def test_truncated_write_is_rejected_and_reported_to_the_model(
        self, tmp_path: Path, metadata: dict[str, Any]
    ) -> None:
        target = tmp_path / "module.py"
        model = _ScriptedModel(
            [
                AIMessage(content="", tool_calls=[_write_call(target)], response_metadata=metadata),
                AIMessage(content="done"),
            ]
        )
        runtime = _runtime(model, tmp_path, create_default_registry(shell_dialect="bash"))

        events = await _run(runtime, ConversationManager(), "write the module")

        assert not target.exists()
        assert not any(isinstance(event, ErrorEvent) for event in events)
        results = [event for event in events if isinstance(event, ToolResultEvent)]
        assert len(results) == 1
        assert results[0].is_error
        assert "output token limit" in results[0].output
        followup = [m for m in model.seen[1] if isinstance(m, ToolMessage)]
        assert [m.tool_call_id for m in followup] == ["call-1"]
        assert "output token limit" in str(followup[0].content)

    @pytest.mark.asyncio
    async def test_whole_truncated_batch_skips_hooks_permissions_and_execution(
        self,
    ) -> None:
        class Hooks:
            def __init__(self) -> None:
                self.pre_tool_calls = 0

            async def run_pre_tool_hooks(self, ctx: Any) -> None:
                self.pre_tool_calls += 1

            async def run_hooks(self, event: str, ctx: Any, **kwargs: Any) -> None:
                pass

            def drain_notifications(self) -> list[Any]:
                return []

        class Checker:
            def __init__(self) -> None:
                self.checks = 0

            def check(self, tool: Any, args: Any) -> Decision:
                self.checks += 1
                return Decision("allow", "test")

        registry = ToolRegistry()
        tool = _Record()
        registry.register(tool)
        hooks, checker = Hooks(), Checker()
        model = _ScriptedModel(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "a", "name": "Record", "args": {"value": 1}},
                        {"id": "b", "name": "Record", "args": {"value": 2}},
                    ],
                    response_metadata={"stop_reason": "max_tokens"},
                ),
                AIMessage(content="done"),
            ]
        )
        graph = build_birdcode_graph(
            model, registry, hook_engine=hooks, permission_checker=checker  # type: ignore[arg-type]
        )

        result = await asyncio.wait_for(
            graph.ainvoke({"messages": [HumanMessage("go")]}), 3
        )

        assert tool.executions == []
        assert hooks.pre_tool_calls == 0
        assert checker.checks == 0
        rejected = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert [m.tool_call_id for m in rejected] == ["a", "b"]
        assert all(m.status == "error" for m in rejected)

    @pytest.mark.asyncio
    async def test_complete_response_still_executes_tools(self, tmp_path: Path) -> None:
        target = tmp_path / "module.py"
        model = _ScriptedModel(
            [
                AIMessage(
                    content="",
                    tool_calls=[_write_call(target)],
                    response_metadata={"stop_reason": "tool_use"},
                ),
                AIMessage(content="done"),
            ]
        )
        runtime = _runtime(model, tmp_path, create_default_registry(shell_dialect="bash"))

        await _run(runtime, ConversationManager(), "write the module")

        assert target.read_text(encoding="utf-8") == "def main():\n    retu"


class TestOutputLimitRecoveryScope:
    @pytest.mark.asyncio
    async def test_raised_limit_applies_only_to_the_call_after_truncation(
        self, tmp_path: Path
    ) -> None:
        registry = ToolRegistry()
        tool = _Record()
        registry.register(tool)
        model = _ScriptedModel(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"id": "a", "name": "Record", "args": {"value": 1}}],
                    response_metadata={"stop_reason": "max_tokens"},
                ),
                AIMessage(
                    content="",
                    tool_calls=[{"id": "b", "name": "Record", "args": {"value": 2}}],
                    response_metadata={"stop_reason": "tool_use"},
                ),
                AIMessage(content="done", response_metadata={"stop_reason": "end_turn"}),
            ]
        )
        runtime = _runtime(model, tmp_path, registry)

        await _run(runtime, ConversationManager(), "go")

        assert tool.executions == [2]
        assert model.output_limits == [None, OUTPUT_LIMIT_RECOVERY_TOKENS, None]
        assert model.max_tokens == 8192

    @pytest.mark.asyncio
    async def test_text_continuation_is_raised_once_and_next_request_is_not(
        self, tmp_path: Path
    ) -> None:
        model = _ScriptedModel(
            [
                AIMessage(content="partial", response_metadata={"stop_reason": "max_tokens"}),
                AIMessage(content="rest", response_metadata={"stop_reason": "end_turn"}),
                AIMessage(content="next", response_metadata={"stop_reason": "end_turn"}),
            ],
            max_tokens=1024,
        )
        runtime = _runtime(model, tmp_path, ToolRegistry())
        conversation = ConversationManager()

        await _run(runtime, conversation, "long answer")
        await _run(runtime, conversation, "another question")

        assert model.output_limits == [None, OUTPUT_LIMIT_RECOVERY_TOKENS, None]
        assert model.max_tokens == 1024

    def test_new_user_message_after_truncation_does_not_raise_the_limit(self) -> None:
        truncated = AIMessage(content="partial", response_metadata={"finish_reason": "length"})

        assert _needs_output_limit_recovery([HumanMessage("q"), truncated])
        assert _needs_output_limit_recovery(
            [truncated, ToolMessage(content="x", tool_call_id="a")]
        )
        assert _needs_output_limit_recovery(
            [truncated, HumanMessage(OUTPUT_LIMIT_CONTINUATION)]
        )
        assert not _needs_output_limit_recovery([truncated, HumanMessage("new question")])
        assert not _needs_output_limit_recovery(
            [AIMessage(content="ok", response_metadata={"stop_reason": "end_turn"})]
        )

    @pytest.mark.parametrize(
        ("model", "field"),
        [
            (_anthropic_model(model="claude-sonnet-4-5", api_key="k", max_tokens=8192), "max_tokens"),
            (
                _openai_model(model="m", api_key="k", base_url="http://local.invalid/v1", max_tokens=8192),
                "max_completion_tokens",
            ),
            (
                _openai_model(model="gpt-5", api_key="k", max_tokens=8192, use_responses_api=True),
                "max_output_tokens",
            ),
        ],
        ids=["anthropic", "chat-completions", "responses-api"],
    )
    def test_per_call_limit_reaches_each_provider_payload(self, model: Any, field: str) -> None:
        settings = _output_limit_settings(model, OUTPUT_LIMIT_RECOVERY_TOKENS)

        payload = model._get_request_payload([HumanMessage("hi")], **settings)

        assert payload[field] == OUTPUT_LIMIT_RECOVERY_TOKENS
        assert model.max_tokens == 8192

    def test_limit_is_never_lowered(self) -> None:
        model = _anthropic_model(model="claude-sonnet-4-5", api_key="k", max_tokens=100_000)

        assert _output_limit_settings(model, OUTPUT_LIMIT_RECOVERY_TOKENS) == {}


class _SseStream(httpx.AsyncByteStream):
    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.events = events

    async def __aiter__(self):
        for event in self.events:
            yield f"data: {json.dumps(event)}\n\n".encode()
            await asyncio.sleep(0)
        yield b"data: [DONE]\n\n"


def _chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    return {
        "id": "local",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "local-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


@asynccontextmanager
async def _local_chat_model(responses: list[list[dict[str, Any]]]):
    requests: list[dict[str, Any]] = []

    async def serve(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_SseStream(responses[len(requests) - 1]),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client:
        yield (
            _openai_model(
                model="local-model",
                api_key="DUMMY_LOCAL_KEY",
                base_url="https://local.invalid/v1",
                streaming=True,
                max_retries=0,
                max_tokens=8192,
                http_async_client=client,
                use_responses_api=False,
            ),
            requests,
        )


@pytest.mark.asyncio
async def test_streamed_length_cutoff_end_to_end(tmp_path: Path) -> None:
    target = tmp_path / "module.py"
    arguments = json.dumps({"file_path": str(target), "content": "def main():\n    return comp"})[:-2]
    truncated = [
        _chunk({"role": "assistant"}),
        _chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "WriteFile", "arguments": arguments}}]}),
        _chunk({}, "length"),
    ]
    text = [_chunk({"role": "assistant", "content": "ok"}), _chunk({}, "stop")]
    async with _local_chat_model([truncated, text, text]) as (model, requests):
        runtime = _runtime(model, tmp_path, create_default_registry(shell_dialect="bash"))
        conversation = ConversationManager()
        first = await _run(runtime, conversation, "write the module")
        await _run(runtime, conversation, "next")

    assert not target.exists()
    assert any(isinstance(e, ToolResultEvent) and e.is_error for e in first)
    assert [r["max_completion_tokens"] for r in requests] == [
        8192,
        OUTPUT_LIMIT_RECOVERY_TOKENS,
        8192,
    ]
    assert model.max_tokens == 8192
