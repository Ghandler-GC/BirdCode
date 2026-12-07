"""Provider-native deferred tool loading keeps the request prefix stable."""

from __future__ import annotations

from typing import Any

import pytest
from langchain.agents.middleware.types import ModelRequest
from langchain_anthropic import ChatAnthropic
from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from birdcode.langgraph_runtime.native_tool_search import (
    deferred_tools_prompt,
    native_tool_search_tool,
)
from birdcode.langgraph_runtime.tools import BirdCodeToolExecutionMiddleware
from birdcode.tools import ToolRegistry
from birdcode.tools.base import Tool, ToolResult
from birdcode.tools.impl.tool_search import ToolSearchTool

ANTHROPIC_SEARCH = {
    "type": "tool_search_tool_bm25_20251119",
    "name": "tool_search_tool_bm25",
}
OPENAI_SEARCH = {"type": "tool_search"}


class _Params(BaseModel):
    text: str = ""


class _Local(Tool[_Params]):
    name = "LocalRead"
    description = "A local tool"
    params_model = _Params
    category = "read"

    async def execute(self, params: BaseModel) -> ToolResult:
        return ToolResult(output="ok")


class _Remote(Tool[_Params]):
    name = "mcp__docs__search"
    description = "Search the docs server"
    params_model = _Params
    category = "read"
    should_defer = True

    async def execute(self, params: BaseModel) -> ToolResult:
        return ToolResult(output="ok")


class _RemoteTwo(_Remote):
    name = "mcp__docs__fetch"
    description = "Fetch one docs page"


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(_Local())
    registry.register(_Remote())
    registry.register(_RemoteTwo())
    registry.register(ToolSearchTool(registry))
    return registry


def _anthropic(model: str, base_url: str | None = None) -> ChatAnthropic:
    kwargs: dict[str, Any] = {"api_key": "test", "model": model}
    if base_url is not None:
        kwargs["base_url"] = base_url
    return ChatAnthropic(**kwargs)


def _openai(
    model: str, *, responses: bool = True, base_url: str | None = None
) -> ChatOpenAI:
    return ChatOpenAI(
        api_key="test",
        model=model,
        use_responses_api=responses,
        base_url=base_url,
    )


async def _offered_tools(
    registry: ToolRegistry, native: dict[str, Any] | None
) -> list[Any]:
    middleware = BirdCodeToolExecutionMiddleware(
        registry, [], native_tool_search=native
    )
    captured: list[ModelRequest] = []

    async def handler(request: ModelRequest) -> AIMessage:
        captured.append(request)
        return AIMessage(content="done")

    request = ModelRequest(
        model=_anthropic("claude-opus-5-5"),
        messages=[HumanMessage(content="hi")],
        system_message=None,
        tool_choice=None,
        tools=[],
        response_format=None,
        state={"messages": []},
        runtime=None,
        model_settings={},
    )
    await middleware.awrap_model_call(request, handler)
    return list(captured[0].tools)


def _describe(tools: list[Any]) -> list[tuple[str, Any]]:
    described: list[tuple[str, Any]] = []
    for tool in tools:
        if isinstance(tool, BaseTool):
            described.append((tool.name, (tool.extras or {}).get("defer_loading")))
        else:
            described.append((tool["type"], None))
    return described


@pytest.mark.parametrize(
    "model",
    [
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
        "claude-fable-5-2",
        "claude-mythos-preview",
        "claude-opus-4-6",
        "claude-sonnet-4-5-20250929",
        "claude-haiku-4-5-20251001",
        "claude-opus-4-5-20251101",
    ],
)
def test_official_anthropic_supported_models_use_server_search(model: str) -> None:
    assert native_tool_search_tool(_anthropic(model)) == ANTHROPIC_SEARCH


@pytest.mark.parametrize(
    "model",
    [
        "claude-opus-4-1-20250805",
        "claude-opus-4-20250514",
        "claude-sonnet-4-20250514",
        "claude-3-7-sonnet-20250219",
        "my-custom-model",
    ],
)
def test_anthropic_models_without_tool_search_fall_back(model: str) -> None:
    assert native_tool_search_tool(_anthropic(model)) is None


def test_third_party_anthropic_endpoint_falls_back() -> None:
    model = _anthropic("claude-opus-5-5", base_url="https://proxy.example.com")
    assert native_tool_search_tool(model) is None


@pytest.mark.parametrize("model", ["gpt-5.4", "gpt-5.4-mini", "gpt-5.5", "gpt-6"])
def test_official_openai_responses_models_use_hosted_search(model: str) -> None:
    assert native_tool_search_tool(_openai(model)) == OPENAI_SEARCH


@pytest.mark.parametrize("model", ["gpt-5.2", "gpt-5", "gpt-4.1", "o3", "qwen-max"])
def test_openai_models_without_tool_search_fall_back(model: str) -> None:
    assert native_tool_search_tool(_openai(model)) is None


def test_openai_compat_and_custom_endpoints_fall_back() -> None:
    assert native_tool_search_tool(_openai("gpt-5.4", responses=False)) is None
    custom = _openai("gpt-5.4", base_url="https://gateway.example.com/v1")
    assert native_tool_search_tool(custom) is None


@pytest.mark.asyncio
async def test_native_route_declares_every_tool_up_front_and_never_changes() -> None:
    registry = _registry()

    before = await _offered_tools(registry, ANTHROPIC_SEARCH)
    registry.mark_discovered("mcp__docs__search")
    after = await _offered_tools(registry, ANTHROPIC_SEARCH)

    assert _describe(before) == [
        ("LocalRead", None),
        ("mcp__docs__search", True),
        ("mcp__docs__fetch", True),
        ("tool_search_tool_bm25_20251119", None),
    ]
    assert _describe(after) == _describe(before)


@pytest.mark.asyncio
async def test_fallback_route_keeps_client_tool_search() -> None:
    registry = _registry()

    before = await _offered_tools(registry, None)
    registry.mark_discovered("mcp__docs__search")
    after = await _offered_tools(registry, None)

    assert _describe(before) == [("LocalRead", None), ("ToolSearch", None)]
    assert _describe(after) == [
        ("LocalRead", None),
        ("mcp__docs__search", None),
        ("ToolSearch", None),
    ]


@pytest.mark.asyncio
async def test_native_route_without_deferred_tools_is_unchanged() -> None:
    registry = ToolRegistry()
    registry.register(_Local())
    registry.register(ToolSearchTool(registry))

    assert _describe(await _offered_tools(registry, ANTHROPIC_SEARCH)) == [
        ("LocalRead", None),
        ("ToolSearch", None),
    ]


@pytest.mark.asyncio
async def test_prompt_caching_never_marks_a_deferred_tool() -> None:
    tools = await _offered_tools(_registry(), ANTHROPIC_SEARCH)
    seen: list[ModelRequest] = []

    def handler(request: ModelRequest) -> AIMessage:
        seen.append(request)
        return AIMessage(content="done")

    AnthropicPromptCachingMiddleware().wrap_model_call(
        ModelRequest(
            model=_anthropic("claude-opus-5-5"),
            messages=[HumanMessage(content="hi")],
            system_message=None,
            tool_choice=None,
            tools=tools,
            response_format=None,
            state={"messages": []},
            runtime=None,
            model_settings={},
        ),
        handler,
    )

    for tool in seen[0].tools:
        extras = getattr(tool, "extras", None) or {}
        assert not ("cache_control" in extras and extras.get("defer_loading"))


@pytest.mark.asyncio
async def test_anthropic_payload_carries_defer_loading_and_server_search() -> None:
    tools = await _offered_tools(_registry(), ANTHROPIC_SEARCH)

    bound = _anthropic("claude-opus-5-5").bind_tools(tools)
    sent = bound.kwargs["tools"]  # type: ignore[attr-defined]

    by_name = {tool["name"]: tool for tool in sent}
    assert by_name["mcp__docs__search"]["defer_loading"] is True
    assert "defer_loading" not in by_name["LocalRead"]
    assert sent[-1] == ANTHROPIC_SEARCH


@pytest.mark.asyncio
async def test_openai_payload_carries_defer_loading_and_hosted_search() -> None:
    tools = await _offered_tools(_registry(), OPENAI_SEARCH)
    model = _openai("gpt-5.4")

    bound = model.bind_tools(tools)
    payload = model._get_request_payload(
        [HumanMessage(content="hi")],
        **bound.kwargs,  # type: ignore[attr-defined]
    )

    functions = {
        tool["name"]: tool for tool in payload["tools"] if tool["type"] == "function"
    }
    assert functions["mcp__docs__search"]["defer_loading"] is True
    assert "defer_loading" not in functions["LocalRead"]
    assert payload["tools"][-1] == OPENAI_SEARCH


def test_deferred_tool_listing_stays_identical_after_discovery() -> None:
    registry = _registry()

    before = deferred_tools_prompt(registry, native=False)
    registry.mark_discovered("mcp__docs__search")
    after = deferred_tools_prompt(registry, native=False)

    assert "mcp__docs__search" in before
    assert after == before


def test_native_listing_points_to_server_search() -> None:
    text = deferred_tools_prompt(_registry(), native=True)

    assert "mcp__docs__fetch" in text
    assert "ToolSearch" not in text


def test_no_listing_without_deferred_tools() -> None:
    registry = ToolRegistry()
    registry.register(_Local())

    assert deferred_tools_prompt(registry, native=True) == ""
    assert deferred_tools_prompt(registry, native=False) == ""
