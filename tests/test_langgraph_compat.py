from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from birdcode.conversation import ConversationManager
from birdcode.langgraph_runtime.compat import LangGraphAgentAdapter
from birdcode.runtime.events import (
    ErrorEvent,
    LoopComplete,
    StreamText,
    ThinkingText,
    ToolResultEvent,
    ToolUseEvent,
    TurnComplete,
    UsageEvent,
)


class _FakeGraph:
    def __init__(self, parts: list[dict[str, Any]]) -> None:
        self.parts = parts

    async def astream(self, inputs, *, config, stream_mode, version):
        del inputs, config, stream_mode, version
        for part in self.parts:
            yield part


def _message_part(chunk: AIMessageChunk, *, node: str = "model") -> dict[str, Any]:
    return {
        "type": "messages",
        "ns": (),
        "data": (chunk, {"langgraph_node": node}),
    }


def _update_part(node: str, messages: list[Any], **extra: Any) -> dict[str, Any]:
    update = {"messages": messages, **extra}
    return {
        "type": "updates",
        "ns": (),
        "data": {node: update},
    }


@pytest.mark.asyncio
async def test_adapter_maps_graph_stream_to_legacy_agent_events() -> None:
    graph = _FakeGraph(
        [
            _message_part(
                AIMessageChunk(
                    content="checking",
                )
            ),
            _message_part(
                AIMessageChunk(
                    content=[],
                    tool_call_chunks=[
                        {
                            "id": "call-1",
                            "name": "ReadFile",
                            "args": '{"path":"README.md"}',
                            "index": 0,
                        }
                    ],
                )
            ),
            _message_part(
                AIMessageChunk(
                    content=[],
                    response_metadata={"stop_reason": "tool_use"},
                    chunk_position="last",
                )
            ),
            _update_part(
                "model",
                [
                    AIMessage(
                        content="checking",
                        tool_calls=[
                            {
                                "id": "call-1",
                                "name": "ReadFile",
                                "args": {"path": "README.md"},
                            }
                        ],
                    )
                ],
            ),
            _update_part(
                "tools",
                [
                    ToolMessage(
                        content="contents",
                        tool_call_id="call-1",
                        status="success",
                    )
                ],
                tool_events=[
                    {
                        "tool_call_id": "call-1",
                        "tool_name": "ReadFile",
                        "output_preview": "contents",
                        "is_error": False,
                        "elapsed": 0.25,
                        "phase": "completed",
                    }
                ],
            ),
            _message_part(
                AIMessageChunk(
                    content="done",
                    response_metadata={"finish_reason": "stop"},
                    usage_metadata={
                        "input_tokens": 100,
                        "output_tokens": 10,
                        "total_tokens": 110,
                    },
                    chunk_position="last",
                )
            ),
            _update_part("model", [AIMessage(content="done")]),
        ]
    )
    conversation = ConversationManager()
    conversation.add_user_message("inspect")
    adapter = LangGraphAgentAdapter(
        graph,
        system="system prompt",
        config={"configurable": {"thread_id": "session-1"}},
    )

    events = [event async for event in adapter.run(conversation)]

    assert [event.text for event in events if isinstance(event, StreamText)] == [
        "checking",
        "done",
    ]
    assert [event.text for event in events if isinstance(event, ThinkingText)] == []
    assert [
        (event.tool_name, event.tool_id, event.arguments)
        for event in events
        if isinstance(event, ToolUseEvent)
    ] == [("ReadFile", "call-1", {"path": "README.md"})]
    assert [
        (event.tool_id, event.tool_name, event.output, event.elapsed)
        for event in events
        if isinstance(event, ToolResultEvent)
    ] == [("call-1", "ReadFile", "contents", 0.25)]
    assert [event.turn for event in events if isinstance(event, TurnComplete)] == [1]
    assert [event.total_turns for event in events if isinstance(event, LoopComplete)] == [
        2
    ]
    assert [
        (event.input_tokens, event.output_tokens)
        for event in events
        if isinstance(event, UsageEvent)
    ] == [(100, 10)]
    assert adapter.total_input_tokens == 100
    assert adapter.total_output_tokens == 10
    assert [message.role for message in conversation.history] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


@pytest.mark.asyncio
async def test_adapter_converts_graph_failure_to_error_event() -> None:
    class _FailingGraph:
        async def astream(self, *args, **kwargs):
            del args, kwargs
            raise RuntimeError("provider unavailable")
            yield  # pragma: no cover

    adapter = LangGraphAgentAdapter(_FailingGraph())

    events = [event async for event in adapter.run(ConversationManager())]

    assert [event.message for event in events if isinstance(event, ErrorEvent)] == [
        "provider unavailable"
    ]
