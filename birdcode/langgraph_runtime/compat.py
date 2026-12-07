"""Compatibility execution surface for the legacy BirdCode frontends."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from typing import Any

from birdcode.conversation import ConversationManager
from birdcode.langgraph_runtime.streaming import (
    ToolBatchComplete,
    ToolResultStreamEvent,
    stream_birdcode_graph,
)
from birdcode.runtime.events import (
    ErrorEvent,
    LoopComplete,
    RuntimeEvent,
    StreamText,
    ThinkingText,
    ToolResultEvent,
    ToolUseEvent,
    TurnComplete,
    UsageEvent,
)
from birdcode.tools.base import (
    StreamEnd,
    TextDelta,
    ThinkingDelta,
    ToolCallComplete,
)


class LangGraphAgentAdapter:
    """Expose a LangGraph user turn as the legacy ``Agent.run`` contract.

    The adapter deliberately owns only event translation and cumulative usage.
    Tool authorization and side effects remain inside the compiled graph's
    ``BirdCodeSecureToolNode``.
    """

    def __init__(
        self,
        graph: Any,
        *,
        system: str = "",
        config: Mapping[str, Any] | None = None,
    ) -> None:
        self.graph = graph
        self.system = system
        self.config = config
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.last_stop_reason = ""

    async def run(self, conversation: ConversationManager) -> AsyncIterator[RuntimeEvent]:
        """Run one graph turn and yield events understood by existing UIs."""

        turn = 1
        try:
            async for event in stream_birdcode_graph(
                self.graph,
                conversation,
                system=self.system,
                config=self.config,
            ):
                if isinstance(event, TextDelta):
                    yield StreamText(text=event.text)
                elif isinstance(event, ThinkingDelta):
                    yield ThinkingText(text=event.text)
                elif isinstance(event, ToolCallComplete):
                    yield ToolUseEvent(
                        tool_name=event.tool_name,
                        tool_id=event.tool_id,
                        arguments=event.arguments,
                    )
                elif isinstance(event, ToolResultStreamEvent):
                    yield ToolResultEvent(
                        tool_id=event.tool_call_id,
                        tool_name=event.tool_name,
                        output=event.output,
                        is_error=event.is_error,
                        elapsed=event.elapsed,
                    )
                elif isinstance(event, ToolBatchComplete):
                    yield TurnComplete(turn=turn)
                    turn += 1
                elif isinstance(event, StreamEnd):
                    self.last_stop_reason = event.stop_reason
                    self.total_input_tokens += event.input_tokens
                    self.total_output_tokens += event.output_tokens
                    yield UsageEvent(
                        input_tokens=self.total_input_tokens,
                        output_tokens=self.total_output_tokens,
                    )
                    yield LoopComplete(total_turns=turn)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - compatibility surface emits errors
            yield ErrorEvent(message=str(exc))


__all__ = ["LangGraphAgentAdapter"]
