"""Compaction reuses the retained tail's original LangChain messages."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from birdcode.context.manager import build_compact_messages
from birdcode.conversation import ConversationManager
from birdcode.langgraph_runtime.streaming import (
    compacted_graph_messages,
    conversation_to_langchain_messages,
    langchain_messages_to_conversation,
)


def _graph_messages() -> list:
    return [
        HumanMessage(content="old question", id="h1"),
        AIMessage(content="old answer", id="a1"),
        HumanMessage(content="find the docs tool", id="h2"),
        AIMessage(
            content=[
                {"type": "text", "text": "Searching."},
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_1",
                    "name": "tool_search_tool_bm25",
                    "input": {"query": "docs"},
                },
                {
                    "type": "tool_search_tool_result",
                    "tool_use_id": "srvtoolu_1",
                    "content": {
                        "type": "tool_search_tool_search_result",
                        "tool_references": [
                            {"type": "tool_reference", "tool_name": "mcp__docs__search"}
                        ],
                    },
                },
                {
                    "type": "tool_use",
                    "id": "call-1",
                    "name": "mcp__docs__search",
                    "input": {},
                },
            ],
            tool_calls=[{"id": "call-1", "name": "mcp__docs__search", "args": {}}],
            id="a2",
        ),
        ToolMessage(content="page", tool_call_id="call-1", id="t1"),
    ]


def _compact(messages: list, kept: int) -> ConversationManager:
    conversation, _ = langchain_messages_to_conversation(messages)
    tail = conversation.history[-kept:]
    conversation.replace_history(build_compact_messages("SUMMARY") + tail)
    return conversation


def test_retained_tail_reuses_the_original_messages() -> None:
    messages = _graph_messages()
    compacted = _compact(messages, kept=3)

    replacement = compacted_graph_messages(messages, compacted, kept=3)

    assert len(replacement) == 4
    assert isinstance(replacement[0], HumanMessage)
    assert "SUMMARY" in str(replacement[0].content)
    for reused, original in zip(replacement[1:], messages[2:], strict=True):
        assert reused is original
    # The tool search blocks and block order survive compaction.
    assert [block["type"] for block in replacement[2].content] == [
        "text",
        "server_tool_use",
        "tool_search_tool_result",
        "tool_use",
    ]


def test_mismatched_ids_fall_back_to_conversion() -> None:
    messages = _graph_messages()
    compacted = _compact(messages, kept=3)
    unrelated = [
        HumanMessage(content="x", id="other-1"),
        AIMessage(content="y", id="other-2"),
        HumanMessage(content="z", id="other-3"),
    ]

    replacement = compacted_graph_messages(unrelated, compacted, kept=3)

    expected = conversation_to_langchain_messages(compacted)
    assert [type(m) for m in replacement] == [type(m) for m in expected]
    assert [m.content for m in replacement] == [m.content for m in expected]


def test_nothing_kept_converts_the_summary_only() -> None:
    messages = _graph_messages()
    conversation, _ = langchain_messages_to_conversation(messages)
    conversation.replace_history(build_compact_messages("SUMMARY"))

    replacement = compacted_graph_messages(messages, conversation, kept=0)

    assert len(replacement) == 1
    assert "SUMMARY" in str(replacement[0].content)
