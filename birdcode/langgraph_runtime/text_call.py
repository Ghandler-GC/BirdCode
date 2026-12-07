"""One-shot text requests on the same LangChain model the agent loop uses.

Side tasks (compaction summaries, session summaries, memory extraction and
recall) send a short history and read back plain text.  They go through the
provider's LangChain chat model, so there is a single model adapter layer and a
single place that maps provider completion metadata to a stop reason.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from birdcode.conversation import ConversationManager, Message
from birdcode.langgraph_runtime.streaming import (
    _stop_reason_from_metadata,
    conversation_to_langchain_messages,
)

COMPLETE_STOP_REASON = "end_turn"
TRUNCATED_STOP_REASON = "max_tokens"


@dataclass(frozen=True)
class TextCompletion:
    """Text of one model response and its normalized stop reason.

    ``stop_reason`` is ``None`` when the provider reported none; callers that
    replace state with the text must treat that as incomplete.
    """

    text: str
    stop_reason: str | None

    @property
    def complete(self) -> bool:
        return self.stop_reason == COMPLETE_STOP_REASON

    @property
    def truncated(self) -> bool:
        return self.stop_reason == TRUNCATED_STOP_REASON


def _response_text(message: Any) -> str:
    """Visible answer text only; reasoning or thinking blocks are dropped."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    blocks = getattr(message, "content_blocks", None)
    if blocks is None:
        blocks = content if isinstance(content, list) else []
    parts: list[str] = []
    for block in blocks:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            text = block.get("text", "")
            if isinstance(text, str):
                parts.append(text)
    return "".join(parts)


async def complete_text(
    model: Any, messages: Sequence[Message], *, system: str = ""
) -> TextCompletion:
    """Send ``messages`` without tools and return the response text.

    Provider errors propagate unchanged so callers can inspect them (for
    example to shrink an over-long prompt and retry).
    """
    conversation = ConversationManager()
    conversation.history = list(messages)
    request = conversation_to_langchain_messages(conversation, system=system)
    response = await model.ainvoke(request)
    metadata = getattr(response, "response_metadata", None) or {}
    return TextCompletion(
        text=_response_text(response),
        stop_reason=_stop_reason_from_metadata(metadata),
    )


__all__ = ["TextCompletion", "complete_text"]
