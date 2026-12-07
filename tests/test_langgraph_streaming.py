from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from birdcode.conversation import (
    ConversationManager,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from birdcode.langgraph_runtime.streaming import (
    conversation_to_langchain_messages,
    langchain_messages_to_conversation,
    stream_birdcode_graph,
)
from birdcode.tools.base import (
    StreamEnd,
    TextDelta,
    ThinkingComplete,
    ThinkingDelta,
    ToolCallComplete,
    ToolCallDelta,
    ToolCallStart,
)


def test_conversation_maps_to_provider_independent_langchain_messages() -> None:
    conversation = ConversationManager()
    conversation.add_user_message("inspect the project")
    conversation.add_assistant_message(
        "I will inspect it.",
        tool_uses=[
            ToolUseBlock(
                tool_use_id="call-1",
                tool_name="ReadFile",
                arguments={"path": "README.md"},
            )
        ],
        thinking_blocks=[ThinkingBlock(thinking="locate docs", signature="sig-1")],
    )
    conversation.add_tool_results_message(
        [
            ToolResultBlock(
                tool_use_id="call-1",
                content="contents",
                is_error=True,
            )
        ]
    )

    messages = conversation_to_langchain_messages(
        conversation,
        system="You are BirdCode.",
    )

    assert isinstance(messages[0], SystemMessage)
    assert messages[0].content == "You are BirdCode."
    assert isinstance(messages[1], HumanMessage)
    assert messages[1].content == "inspect the project"
    assistant = messages[2]
    assert isinstance(assistant, AIMessage)
    assert assistant.tool_calls == [
        {
            "type": "tool_call",
            "id": "call-1",
            "name": "ReadFile",
            "args": {"path": "README.md"},
        }
    ]
    assert assistant.content_blocks[:2] == [
        {
            "type": "reasoning",
            "reasoning": "locate docs",
            "extras": {"signature": "sig-1"},
        },
        {"type": "text", "text": "I will inspect it."},
    ]
    result = messages[3]
    assert isinstance(result, ToolMessage)
    assert result.tool_call_id == "call-1"
    assert result.content == "contents"
    assert result.status == "error"


def test_conversation_without_system_prompt_does_not_add_empty_message() -> None:
    conversation = ConversationManager()
    conversation.add_user_message("hello")

    messages = conversation_to_langchain_messages(conversation)

    assert len(messages) == 1
    assert isinstance(messages[0], HumanMessage)


def test_conversation_round_trip_preserves_message_ids() -> None:
    conversation = ConversationManager()
    conversation.add_user_message("question", message_id="user-message")
    conversation.add_assistant_message(
        "",
        tool_uses=[
            ToolUseBlock(
                tool_use_id="call-1",
                tool_name="ReadFile",
                arguments={"path": "README.md"},
            )
        ],
        message_id="assistant-message",
    )
    conversation.add_tool_results_message(
        [ToolResultBlock(tool_use_id="call-1", content="contents")],
        message_id="tool-result-message",
    )

    messages = conversation_to_langchain_messages(conversation)
    restored, _ = langchain_messages_to_conversation(messages)

    assert [message.message_id for message in restored.history] == [
        "user-message",
        "assistant-message",
        "tool-result-message",
    ]


def test_consecutive_langchain_tool_messages_remain_independent_results() -> None:
    conversation, _ = langchain_messages_to_conversation(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "call-1", "name": "ReadFile", "args": {}},
                    {"id": "call-2", "name": "ReadFile", "args": {}},
                ],
            ),
            ToolMessage(content="one", tool_call_id="call-1"),
            ToolMessage(content="two", tool_call_id="call-2"),
        ]
    )

    assert len(conversation.history) == 3
    assert [
        message.tool_results[0].tool_use_id
        for message in conversation.history[1:]
    ] == ["call-1", "call-2"]
    assert all(len(message.tool_results) == 1 for message in conversation.history[1:])


class _FakeGraph:
    def __init__(self, parts: list[dict[str, Any]]) -> None:
        self.parts = parts
        self.call: dict[str, Any] | None = None

    async def astream(self, inputs, *, config, stream_mode, version):
        self.call = {
            "inputs": inputs,
            "config": config,
            "stream_mode": stream_mode,
            "version": version,
        }
        for part in self.parts:
            yield part


def _message_part(chunk: AIMessageChunk, *, node: str = "model") -> dict[str, Any]:
    return {
        "type": "messages",
        "ns": (),
        "data": (chunk, {"langgraph_node": node}),
    }


def _update_part(node: str, messages: list[Any]) -> dict[str, Any]:
    return {
        "type": "updates",
        "ns": (),
        "data": {node: {"messages": messages}},
    }


@pytest.mark.asyncio
async def test_graph_stream_translates_events_and_updates_conversation() -> None:
    first_response = AIMessage(
        content_blocks=[
            {
                "type": "reasoning",
                "reasoning": "inspect first",
                "extras": {"signature": "sig-1"},
            },
            {"type": "text", "text": "checking"},
        ],
        tool_calls=[
            {
                "id": "call-1",
                "name": "ReadFile",
                "args": {"path": "README.md"},
            }
        ],
    )
    tool_result = ToolMessage(
        content="contents",
        tool_call_id="call-1",
        status="success",
    )
    final_response = AIMessage(content="done")
    graph = _FakeGraph(
        [
            _message_part(AIMessageChunk(content="checking")),
            _message_part(
                AIMessageChunk(
                    content=[
                        {
                            "type": "thinking",
                            "thinking": "inspect first",
                            "signature": "sig-1",
                            "index": 0,
                        }
                    ],
                    response_metadata={"model_provider": "anthropic"},
                )
            ),
            _message_part(
                AIMessageChunk(
                    content=[],
                    tool_call_chunks=[
                        {
                            "id": "call-1",
                            "name": "ReadFile",
                            "args": '{"path":',
                            "index": 1,
                        }
                    ],
                )
            ),
            _message_part(
                AIMessageChunk(
                    content=[],
                    tool_call_chunks=[
                        {
                            "id": None,
                            "name": None,
                            "args": '"README.md"}',
                            "index": 1,
                        }
                    ],
                )
            ),
            _message_part(
                AIMessageChunk(
                    content=[],
                    response_metadata={"stop_reason": "tool_use"},
                    usage_metadata={
                        "input_tokens": 100,
                        "output_tokens": 10,
                        "total_tokens": 110,
                        "input_token_details": {
                            "cache_read": 30,
                            "cache_creation": 10,
                        },
                    },
                    chunk_position="last",
                )
            ),
            _update_part("model", [first_response]),
            _message_part(AIMessageChunk(content="must be ignored"), node="tools"),
            _update_part("tools", [tool_result]),
            _message_part(AIMessageChunk(content="done")),
            _message_part(
                AIMessageChunk(
                    content=[],
                    response_metadata={"finish_reason": "stop"},
                    usage_metadata={
                        "input_tokens": 50,
                        "output_tokens": 5,
                        "total_tokens": 55,
                    },
                    chunk_position="last",
                )
            ),
            _update_part("model", [final_response]),
        ]
    )
    conversation = ConversationManager()
    conversation.add_user_message("inspect")
    config = {"configurable": {"thread_id": "session-1"}}

    events = [
        event
        async for event in stream_birdcode_graph(
            graph,
            conversation,
            system="system prompt",
            config=config,
        )
    ]

    assert [event.text for event in events if isinstance(event, TextDelta)] == [
        "checking",
        "done",
    ]
    assert [event.text for event in events if isinstance(event, ThinkingDelta)] == [
        "inspect first"
    ]
    assert [
        (event.thinking, event.signature)
        for event in events
        if isinstance(event, ThinkingComplete)
    ] == [("inspect first", "sig-1")]
    assert [
        (event.tool_name, event.tool_id)
        for event in events
        if isinstance(event, ToolCallStart)
    ] == [("ReadFile", "call-1")]
    assert [event.text for event in events if isinstance(event, ToolCallDelta)] == [
        '{"path":',
        '"README.md"}',
    ]
    assert [
        (event.tool_id, event.tool_name, event.arguments)
        for event in events
        if isinstance(event, ToolCallComplete)
    ] == [("call-1", "ReadFile", {"path": "README.md"})]
    end = events[-1]
    assert end == StreamEnd(
        stop_reason="end_turn",
        input_tokens=110,
        output_tokens=15,
        cache_read=30,
        cache_creation=10,
    )

    assert graph.call is not None
    assert graph.call["config"] == config
    assert graph.call["stream_mode"] == ["messages", "updates"]
    assert graph.call["version"] == "v2"
    graph_input = graph.call["inputs"]["messages"]
    assert isinstance(graph_input[0], SystemMessage)
    assert isinstance(graph_input[1], HumanMessage)

    assert [message.role for message in conversation.history] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert conversation.history[1].tool_uses[0].arguments == {"path": "README.md"}
    assert conversation.history[1].thinking_blocks[0].signature == "sig-1"
    assert conversation.history[2].tool_results[0].content == "contents"
    assert conversation.history[3].content == "done"
    assert conversation.baseline_tokens == 55
    assert conversation.anchor_count == 4


@pytest.mark.asyncio
async def test_graph_stream_normalizes_length_and_invalid_tool_arguments() -> None:
    graph = _FakeGraph(
        [
            _message_part(
                AIMessageChunk(
                    content=[],
                    tool_call_chunks=[
                        {
                            "id": "call-bad",
                            "name": "ReadFile",
                            "args": "not-json",
                            "index": 0,
                        }
                    ],
                )
            ),
            _message_part(
                AIMessageChunk(
                    content=[],
                    response_metadata={"finish_reason": "length"},
                    chunk_position="last",
                )
            ),
        ]
    )

    events = [
        event
        async for event in stream_birdcode_graph(graph, ConversationManager())
    ]

    complete = next(event for event in events if isinstance(event, ToolCallComplete))
    assert complete.arguments == {}
    assert events[-1].stop_reason == "max_tokens"


@pytest.mark.asyncio
async def test_graph_stream_normalizes_openai_incomplete_max_output_tokens() -> None:
    graph = _FakeGraph(
        [
            _message_part(AIMessageChunk(content="partial")),
            _message_part(
                AIMessageChunk(
                    content=[],
                    response_metadata={
                        "status": "incomplete",
                        "incomplete_details": {"reason": "max_output_tokens"},
                    },
                    chunk_position="last",
                )
            ),
        ]
    )

    events = [
        event async for event in stream_birdcode_graph(graph, ConversationManager())
    ]

    end = events[-1]
    assert isinstance(end, StreamEnd)
    assert end.stop_reason == "max_tokens"
