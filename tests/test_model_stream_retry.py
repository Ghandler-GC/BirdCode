"""A model stream that breaks off mid-response is retried once, not failed.

The SDKs retry only until response headers arrive. Once a stream has started,
a dropped connection (``RemoteProtocolError``), a stalled read
(``ReadTimeout``) or an Anthropic ``overloaded_error`` event inside the stream
reaches BirdCode unwrapped and, before this fix, ended the whole request.
"""

from __future__ import annotations

import asyncio
from typing import Any

import anthropic
import httpx
import openai
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from langgraph.checkpoint.memory import InMemorySaver

from birdcode.config import BudgetConfig
from birdcode.conversation import ConversationManager
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.langgraph_runtime.streaming import _StreamTranslator
from birdcode.runtime.events import ErrorEvent, RetryEvent, StuckReport
from birdcode.tools import ToolRegistry

try:  # the HTTP library of current SDK releases
    import httpx2 as _http
except ImportError:  # older SDK releases are built on httpx
    _http = httpx

_REQUEST = _http.Request("POST", "http://127.0.0.1/v1/messages")


def _dropped() -> BaseException:
    return _http.RemoteProtocolError(
        "peer closed connection without sending complete message body",
        request=_REQUEST,
    )


def _stalled() -> BaseException:
    return _http.ReadTimeout("timed out", request=_REQUEST)


def _anthropic_stream_error(kind: str, status: int = 200) -> BaseException:
    response = httpx.Response(status, request=httpx.Request("POST", "http://x/v1/messages"))
    return anthropic.APIStatusError(
        kind,
        response=response,
        body={"type": "error", "error": {"type": kind, "message": kind}},
    )


class _ScriptedModel:
    """Fails with each scripted error in turn, then answers."""

    def __init__(self, *errors: BaseException, answer: str = "done") -> None:
        self.errors = list(errors)
        self.answer = answer
        self.calls = 0

    def bind(self, **kwargs: Any) -> _ScriptedModel:
        return self

    def bind_tools(self, tools: Any, **kwargs: Any) -> _ScriptedModel:
        return self

    async def ainvoke(self, messages: Any, **kwargs: Any) -> AIMessage:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return AIMessage(content=self.answer)


def _runtime(model: _ScriptedModel, **kwargs: Any) -> LangChainRuntimeAgent:
    return LangChainRuntimeAgent(
        model=model,
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="stream-retry",
        **kwargs,
    )


async def _run(model: _ScriptedModel, **kwargs: Any) -> tuple[list[Any], ConversationManager]:
    runtime = _runtime(model, **kwargs)
    conversation = ConversationManager()
    conversation.add_user_message("hello")
    try:
        events = await asyncio.wait_for(
            _collect(runtime, conversation), timeout=15
        )
    finally:
        await runtime.close()
    return events, conversation


async def _collect(runtime: LangChainRuntimeAgent, conversation: ConversationManager) -> list[Any]:
    return [event async for event in runtime.run(conversation)]


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    from birdcode.langgraph_runtime import tools

    monkeypatch.setattr(tools, "MODEL_STREAM_RETRY_DELAY_S", 0.0, raising=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [_dropped(), _stalled(), _anthropic_stream_error("overloaded_error")],
    ids=["connection-dropped", "read-stalled", "anthropic-overloaded-event"],
)
async def test_a_stream_broken_mid_response_is_retried_once(error: BaseException) -> None:
    model = _ScriptedModel(error)

    events, conversation = await _run(model)

    assert model.calls == 2
    assert not [e for e in events if isinstance(e, ErrorEvent)]
    retries = [e for e in events if isinstance(e, RetryEvent)]
    assert len(retries) == 1 and "重试" in retries[0].reason
    assert conversation.history[-1].content == "done"


@pytest.mark.asyncio
async def test_a_second_break_ends_the_request_with_a_clear_error() -> None:
    model = _ScriptedModel(_dropped(), _dropped())

    events, _ = await _run(model)

    assert model.calls == 2
    errors = [e for e in events if isinstance(e, ErrorEvent)]
    assert errors and "中途断开" in errors[-1].message


@pytest.mark.asyncio
async def test_a_second_stall_keeps_the_idle_timeout_advice() -> None:
    model = _ScriptedModel(_stalled(), _stalled())

    events, _ = await _run(model)

    assert model.calls == 2
    errors = [e for e in events if isinstance(e, ErrorEvent)]
    assert errors and "stream_idle_timeout" in errors[-1].message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        # The SDK already retried these before giving up.
        openai.APIConnectionError(request=httpx.Request("POST", "http://x/v1")),
        anthropic.APITimeoutError(request=httpx.Request("POST", "http://x/v1")),
        # A rejected request fails the same way every time.
        _anthropic_stream_error("invalid_request_error", status=400),
        _anthropic_stream_error("invalid_request_error"),
        ValueError("bad request"),
    ],
    ids=["sdk-connection", "sdk-timeout", "http-400", "stream-invalid-request", "other"],
)
async def test_errors_that_a_retry_cannot_fix_are_not_retried(error: BaseException) -> None:
    model = _ScriptedModel(error)

    events, _ = await _run(model)

    assert model.calls == 1
    assert not [e for e in events if isinstance(e, RetryEvent)]
    assert [e for e in events if isinstance(e, ErrorEvent)]


@pytest.mark.asyncio
async def test_the_time_budget_still_bounds_the_retry() -> None:
    class _BreaksThenHangs(_ScriptedModel):
        async def ainvoke(self, messages: Any, **kwargs: Any) -> AIMessage:
            self.calls += 1
            if self.calls == 1:
                raise _dropped()
            await asyncio.sleep(3600)
            raise AssertionError("unreachable")

    model = _BreaksThenHangs()

    events, _ = await _run(model, budget=BudgetConfig(max_request_seconds=1))

    assert model.calls == 2
    assert [e.reason for e in events if isinstance(e, StuckReport)] == ["time"]


def test_the_translator_drops_a_broken_attempt_before_the_retry() -> None:
    translator = _StreamTranslator()

    def part(chunk: AIMessageChunk) -> dict[str, Any]:
        return {"type": "messages", "data": (chunk, {"langgraph_node": "model"})}

    translator.accept(part(AIMessageChunk(
        content="",
        tool_call_chunks=[{"index": 0, "id": "a", "name": "Bash", "args": '{"comm'}],
    )))
    translator.discard_partial()
    translator.accept(part(AIMessageChunk(
        content="",
        tool_call_chunks=[{"index": 0, "id": "b", "name": "Bash", "args": '{"command": "ls"}'}],
    )))
    events = translator.finish()

    from birdcode.langgraph_runtime.streaming import ToolCallComplete

    (complete,) = [e for e in events if isinstance(e, ToolCallComplete)]
    assert complete.tool_id == "b"
    assert complete.arguments == {"command": "ls"}


# --- end to end over HTTP ----------------------------------------------------


def _sse_chunk(content: str, finish: str | None = None) -> bytes:
    import json

    chunk = {
        "id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": content},
                     "finish_reason": finish}],
    }
    body = b"data: " + json.dumps(chunk).encode() + b"\n\n"
    return hex(len(body))[2:].encode() + b"\r\n" + body + b"\r\n"


@pytest.mark.asyncio
async def test_a_real_stream_dropped_mid_response_is_retried_over_http() -> None:
    from birdcode.config import ProviderConfig
    from birdcode.langgraph_runtime.models import create_langchain_chat_model

    connections = 0

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal connections
        connections += 1
        await reader.readuntil(b"\r\n\r\n")
        writer.write(
            b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n"
            b"transfer-encoding: chunked\r\n\r\n"
        )
        if connections == 1:
            writer.write(_sse_chunk("partial"))  # then close mid-body
        else:
            writer.write(_sse_chunk("complete answer"))
            writer.write(_sse_chunk("", finish="stop"))
            done = b"data: [DONE]\n\n"
            writer.write(hex(len(done))[2:].encode() + b"\r\n" + done + b"\r\n0\r\n\r\n")
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    model = create_langchain_chat_model(ProviderConfig(
        name="p", protocol="openai-compat", base_url=f"http://127.0.0.1:{port}/v1",
        model="m", api_key="k",
    ))
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=ToolRegistry(),
        protocol="openai-compat",
        checkpointer=InMemorySaver(),
        session_id="stream-retry-http",
    )
    conversation = ConversationManager()
    conversation.add_user_message("hello")
    try:
        events = await asyncio.wait_for(_collect(runtime, conversation), timeout=15)
    finally:
        await runtime.close()
        server.close()

    assert connections == 2
    assert not [e for e in events if isinstance(e, ErrorEvent)]
    assert [e for e in events if isinstance(e, RetryEvent)]
    assert conversation.history[-1].content == "complete answer"
