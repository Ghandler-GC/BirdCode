"""A model call that stops sending data must end, not hang the request forever.

Before the fix the model clients had no read timeout, and the request time
budget was checked only before the next model call, so a stream that went
silent after its first chunk kept ``-p`` runs, SWE-bench tasks and teammates
waiting until someone killed the process.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from birdcode.config import BudgetConfig, ProviderConfig
from birdcode.conversation import ConversationManager
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.langgraph_runtime.models import create_langchain_chat_model
from birdcode.langgraph_runtime.tools import MODEL_TIMEOUT_ERRORS
from birdcode.runtime.events import ErrorEvent, StuckReport
from birdcode.tools import ToolRegistry
from birdcode.validator import ConfigError, validate_providers


def _provider(**overrides: Any) -> dict[str, Any]:
    entry = {
        "name": "p",
        "protocol": "openai-compat",
        "base_url": "http://127.0.0.1:9/v1",
        "model": "m",
        "api_key": "k",
    }
    entry.update(overrides)
    return entry


# --- configuration -----------------------------------------------------------


def test_stream_idle_timeout_defaults_to_ten_minutes() -> None:
    (provider,) = validate_providers([_provider()])
    assert provider["stream_idle_timeout"] == 600
    assert ProviderConfig(**provider).stream_idle_timeout == 600


def test_stream_idle_timeout_zero_means_no_limit() -> None:
    (provider,) = validate_providers([_provider(stream_idle_timeout=0)])
    model = create_langchain_chat_model(ProviderConfig(**provider))
    assert model.request_timeout.read is None


@pytest.mark.parametrize("value", [-1, "60", True, 1.5])
def test_stream_idle_timeout_must_be_a_non_negative_integer(value: object) -> None:
    with pytest.raises(ConfigError, match="stream_idle_timeout"):
        validate_providers([_provider(stream_idle_timeout=value)])


@pytest.mark.parametrize("protocol", ["openai", "openai-compat", "anthropic"])
def test_every_protocol_applies_the_idle_timeout_to_reads(protocol: str) -> None:
    config = ProviderConfig(**{**_provider(protocol=protocol), "stream_idle_timeout": 42})
    model = create_langchain_chat_model(config)
    if protocol == "anthropic":
        timeout = model._client_params["timeout"]
    else:
        timeout = model.request_timeout
    assert timeout.read == 42
    # Still no total deadline: a long but active stream is never cut off.
    assert timeout.connect == 10.0


# --- a stalled stream ends ---------------------------------------------------


async def _stalled_server() -> asyncio.base_events.Server:
    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(
            b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n"
            b"cache-control: no-cache\r\n\r\n"
        )
        chunk = {
            "id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "partial"},
                         "finish_reason": None}],
        }
        writer.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        await writer.drain()
        await asyncio.sleep(3600)  # one chunk, then silence without closing

    return await asyncio.start_server(handle, "127.0.0.1", 0)


@pytest.mark.asyncio
async def test_a_stream_that_goes_silent_fails_after_the_idle_timeout() -> None:
    server = await _stalled_server()
    port = server.sockets[0].getsockname()[1]
    config = ProviderConfig(
        **{**_provider(base_url=f"http://127.0.0.1:{port}/v1"), "stream_idle_timeout": 1}
    )
    model = create_langchain_chat_model(config)

    async def consume() -> None:
        async for _ in model.astream([HumanMessage("hi")]):
            pass

    started = time.monotonic()
    try:
        with pytest.raises(MODEL_TIMEOUT_ERRORS):
            await asyncio.wait_for(consume(), timeout=15)
    finally:
        server.close()
    assert time.monotonic() - started < 10


# --- the runtime ends the request clearly ------------------------------------


class _HangingModel:
    """A model call that never returns, or fails like a stalled SDK stream."""

    def __init__(self, error: BaseException | None = None) -> None:
        self.error = error
        self.calls = 0

    def bind(self, **kwargs: Any) -> _HangingModel:
        return self

    def bind_tools(self, tools: Any, **kwargs: Any) -> _HangingModel:
        return self

    async def ainvoke(self, messages: Any, **kwargs: Any) -> AIMessage:
        self.calls += 1
        if self.error is not None:
            raise self.error
        await asyncio.sleep(3600)
        raise AssertionError("unreachable")


def _runtime(model: _HangingModel, **kwargs: Any) -> LangChainRuntimeAgent:
    return LangChainRuntimeAgent(
        model=model,
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="stream-timeout",
        **kwargs,
    )


@pytest.mark.asyncio
async def test_the_time_budget_interrupts_a_model_call_in_progress() -> None:
    runtime = _runtime(_HangingModel(), budget=BudgetConfig(max_request_seconds=1))
    conversation = ConversationManager()
    conversation.add_user_message("hello")

    started = time.monotonic()
    events = await asyncio.wait_for(
        _collect(runtime, conversation), timeout=15
    )

    assert time.monotonic() - started < 10
    assert [e.reason for e in events if isinstance(e, StuckReport)] == ["time"]
    await runtime.close()


@pytest.mark.asyncio
async def test_a_stalled_stream_is_reported_with_the_setting_to_change() -> None:
    error = openai.APITimeoutError(request=httpx.Request("POST", "http://127.0.0.1/v1"))
    runtime = _runtime(_HangingModel(error))
    conversation = ConversationManager()
    conversation.add_user_message("hello")

    events = await asyncio.wait_for(_collect(runtime, conversation), timeout=15)

    errors = [e for e in events if isinstance(e, ErrorEvent)]
    assert errors and "stream_idle_timeout" in errors[-1].message
    # The session stays usable for the next request.
    runtime.model = _AnsweringModel()
    conversation.add_user_message("again")
    events = await asyncio.wait_for(_collect(runtime, conversation), timeout=15)
    assert not [e for e in events if isinstance(e, ErrorEvent)]
    await runtime.close()


class _AnsweringModel(_HangingModel):
    async def ainvoke(self, messages: Any, **kwargs: Any) -> AIMessage:
        return AIMessage(content="done")


async def _collect(runtime: LangChainRuntimeAgent, conversation: ConversationManager) -> list[Any]:
    return [event async for event in runtime.run(conversation)]
