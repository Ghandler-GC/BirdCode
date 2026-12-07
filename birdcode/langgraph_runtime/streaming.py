"""Compatibility adapters between LangGraph streams and BirdCode events."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from birdcode.conversation import (
    ConversationManager,
    Message,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from birdcode.langgraph_runtime.state import (
    PLAN_MODE_MESSAGE_KEY,
    RUNTIME_NOTIFICATION_MESSAGE_KEY,
)
from birdcode.tools.base import (
    StreamEnd,
    StreamEvent,
    TextDelta,
    ThinkingComplete,
    ThinkingDelta,
    ToolCallComplete,
    ToolCallDelta,
    ToolCallStart,
)


def conversation_to_langchain_messages(
    conversation: ConversationManager,
    *,
    system: str = "",
) -> list[BaseMessage]:
    """Convert BirdCode's persisted conversation into LangChain messages."""

    result: list[BaseMessage] = []
    if system:
        result.append(SystemMessage(content=system))

    for message in conversation.get_messages():
        if message.tool_results:
            result.extend(_tool_result_messages(message))
        elif message.role == "user":
            result.append(HumanMessage(content=message.content, id=message.message_id))
        elif message.role == "assistant":
            result.append(_assistant_message(message))
        else:
            raise ValueError(f"Unsupported conversation role: {message.role}")
    return result


def langchain_messages_to_conversation(
    messages: Sequence[BaseMessage],
) -> tuple[ConversationManager, str]:
    """Build a frontend projection without mutating LangGraph messages.

    The returned system text is kept separate because ``ConversationManager``
    only models user, assistant, and tool-result history.
    """

    conversation = ConversationManager()
    system_parts: list[str] = []
    for message in messages:
        if isinstance(message, ToolMessage):
            conversation.add_tool_results_message(
                [
                    ToolResultBlock(
                        tool_use_id=str(message.tool_call_id),
                        content=_content_as_text(message.content),
                        is_error=message.status == "error",
                    )
                ],
                message_id=_tool_result_message_id(message),
            )
            continue

        if isinstance(message, SystemMessage):
            system_parts.append(_content_as_text(message.content))
        elif isinstance(message, HumanMessage):
            conversation.add_user_message(
                _content_as_text(message.content),
                message_id=message.id,
            )
        elif isinstance(message, AIMessage):
            _append_ai_message(conversation, message)
    return conversation, "\n\n".join(system_parts)


def _graph_message_id(message: BaseMessage) -> str | None:
    if isinstance(message, ToolMessage):
        return _tool_result_message_id(message)
    return message.id


def compacted_graph_messages(
    original: Sequence[BaseMessage],
    compacted: ConversationManager,
    *,
    kept: int,
) -> list[BaseMessage]:
    """LangGraph messages for a compacted conversation.

    Only the summary prefix is converted. The ``kept`` most recent messages are
    the original LangGraph objects, because ``Message`` cannot represent
    provider blocks (tool search results) or the order of content blocks.
    Falls back to a full conversion when the tail does not match by id.
    """

    fallback = conversation_to_langchain_messages(compacted)
    if kept <= 0 or kept > len(compacted.history):
        return fallback
    source = [m for m in original if not isinstance(m, SystemMessage)]
    if kept > len(source):
        return fallback
    reused = source[-kept:]
    tail = compacted.history[-kept:]
    if [_graph_message_id(m) for m in reused] != [m.message_id for m in tail]:
        return fallback
    prefix = ConversationManager(history=list(compacted.history[:-kept]))
    return [*conversation_to_langchain_messages(prefix), *reused]


def rewound_graph_messages(
    original: Sequence[BaseMessage], request_id: str
) -> list[BaseMessage] | None:
    """The original messages before the user request ``request_id``.

    Rewinding truncates instead of converting, so kept messages stay byte for
    byte what the model already saw. Returns None unless the request appears
    exactly once.
    """

    hits = [
        index
        for index, message in enumerate(original)
        if isinstance(message, HumanMessage) and message.id == request_id
    ]
    if len(hits) != 1:
        return None
    return list(original[: hits[0]])


def announced_plan_mode(messages: Sequence[BaseMessage]) -> bool:
    """Whether the latest Plan mode notice in ``messages`` announced entry."""

    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            flag = message.additional_kwargs.get(PLAN_MODE_MESSAGE_KEY)
            if isinstance(flag, bool):
                return flag
    return False


def _assistant_message(message: Message) -> AIMessage:
    content_blocks: list[dict[str, Any]] = []
    for thinking in message.thinking_blocks:
        block: dict[str, Any] = {
            "type": "reasoning",
            "reasoning": thinking.thinking,
        }
        if thinking.signature:
            block["extras"] = {"signature": thinking.signature}
        content_blocks.append(block)
    if message.content:
        content_blocks.append({"type": "text", "text": message.content})

    tool_calls = [
        {
            "id": tool.tool_use_id,
            "name": tool.tool_name,
            "args": tool.arguments,
        }
        for tool in message.tool_uses
    ]
    return AIMessage(
        content_blocks=cast(Any, content_blocks),
        tool_calls=tool_calls,
        id=message.message_id,
    )


def _tool_result_messages(message: Message) -> list[ToolMessage]:
    multiple_results = len(message.tool_results) > 1
    messages: list[ToolMessage] = []
    for result in message.tool_results:
        message_id = (
            f"{message.message_id}:{result.tool_use_id}"
            if multiple_results
            else message.message_id
        )
        messages.append(
            ToolMessage(
                content=result.content,
                tool_call_id=result.tool_use_id,
                status="error" if result.is_error else "success",
                id=message_id,
                additional_kwargs={"birdcode_message_id": message_id},
            )
        )
    return messages


def _tool_result_message_id(message: ToolMessage) -> str:
    stored_id = message.additional_kwargs.get("birdcode_message_id")
    if isinstance(stored_id, str) and stored_id:
        return stored_id
    if isinstance(message.id, str) and message.id:
        return message.id
    return f"tool-result:{message.tool_call_id}"


@dataclass
class _ThinkingAccumulator:
    text: str = ""
    signature: str = ""


@dataclass
class _ToolAccumulator:
    tool_id: str = ""
    name: str = ""
    arguments: str = ""
    started: bool = False


@dataclass
class _Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_creation: int = 0


@dataclass(frozen=True)
class ToolResultStreamEvent:
    """Full tool result emitted from a LangGraph tools-node update."""

    tool_call_id: str
    tool_name: str
    output: str
    is_error: bool
    elapsed: float
    executed: bool
    exit_code: int | None = None
    outcome: str | None = None


@dataclass(frozen=True)
class ToolBatchComplete:
    """Marker emitted after all results from one tools-node update."""


class _StreamTranslator:
    def __init__(self) -> None:
        self._thinking: dict[int | str, _ThinkingAccumulator] = {}
        self._tools: dict[tuple[str, int | str], _ToolAccumulator] = {}
        self._turn_usage = _Usage()
        self._total_usage = _Usage()
        self._turn_open = False
        self._last_usage: _Usage | None = None
        self._stop_reason = "end_turn"

    @property
    def last_usage(self) -> _Usage | None:
        return self._last_usage

    def accept(self, part: Mapping[str, Any]) -> list[StreamEvent]:
        if part.get("type") != "messages":
            return []
        data = part.get("data")
        if not isinstance(data, (tuple, list)) or len(data) != 2:
            return []
        chunk, metadata = data
        if not isinstance(chunk, AIMessageChunk):
            return []
        if isinstance(metadata, Mapping):
            node = metadata.get("langgraph_node")
            if node is not None and node != "model":
                return []

        self._turn_open = True
        events: list[StreamEvent] = []
        events.extend(self._content_events(chunk))
        events.extend(self._tool_events(chunk))
        self._record_usage(chunk.usage_metadata)

        stop_reason = _stop_reason_from_metadata(chunk.response_metadata)
        if chunk.chunk_position == "last" or stop_reason is not None:
            if stop_reason is None:
                stop_reason = "tool_use" if self._tools else "end_turn"
            self._stop_reason = stop_reason
            events.extend(self._finish_turn())
        return events

    def discard_partial(self) -> None:
        """Forget a model call that broke off, so its retry starts clean.

        Without this, a retry's tool call at the same index would be appended
        to the broken attempt's partial arguments.
        """
        self._thinking = {}
        self._tools = {}
        self._turn_usage = _Usage()
        self._turn_open = False

    def finish(self) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        if self._turn_open or self._thinking or self._tools:
            events.extend(self._finish_turn())
        events.append(
            StreamEnd(
                stop_reason=self._stop_reason,
                input_tokens=self._total_usage.input_tokens,
                output_tokens=self._total_usage.output_tokens,
                cache_read=self._total_usage.cache_read,
                cache_creation=self._total_usage.cache_creation,
            )
        )
        return events

    def _content_events(self, chunk: AIMessageChunk) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        for block in chunk.content_blocks:
            block_type = block.get("type")
            if block_type == "text":
                text = block.get("text", "")
                if isinstance(text, str) and text:
                    events.append(TextDelta(text=text))
            elif block_type == "reasoning":
                index = block.get("index", 0)
                accumulator = self._thinking.setdefault(
                    index,
                    _ThinkingAccumulator(),
                )
                reasoning = block.get("reasoning", "")
                if isinstance(reasoning, str) and reasoning:
                    accumulator.text += reasoning
                    events.append(ThinkingDelta(text=reasoning))
                extras = block.get("extras", {})
                if isinstance(extras, Mapping):
                    signature = extras.get("signature", "")
                    if isinstance(signature, str) and signature:
                        accumulator.signature = signature
        return events

    def _tool_events(self, chunk: AIMessageChunk) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        for call in chunk.tool_call_chunks:
            index = call.get("index")
            tool_id = call.get("id") or ""
            key: tuple[str, int | str]
            if index is not None:
                key = ("index", index)
            else:
                key = ("id", tool_id)
            accumulator = self._tools.setdefault(key, _ToolAccumulator())
            if tool_id:
                accumulator.tool_id = tool_id
            name = call.get("name") or ""
            if name:
                accumulator.name = name
            if (
                not accumulator.started
                and accumulator.tool_id
                and accumulator.name
            ):
                accumulator.started = True
                events.append(
                    ToolCallStart(
                        tool_name=accumulator.name,
                        tool_id=accumulator.tool_id,
                    )
                )

            arguments = call.get("args")
            if isinstance(arguments, str) and arguments:
                accumulator.arguments += arguments
                events.append(ToolCallDelta(text=arguments))
        return events

    def _record_usage(self, usage: Mapping[str, Any] | None) -> None:
        if usage is None:
            return
        input_tokens, output_tokens, cache_read, cache_creation = (
            normalize_usage_metadata(usage)
        )
        self._turn_usage.input_tokens = max(
            self._turn_usage.input_tokens,
            input_tokens,
        )
        self._turn_usage.output_tokens = max(
            self._turn_usage.output_tokens,
            output_tokens,
        )
        self._turn_usage.cache_read = max(self._turn_usage.cache_read, cache_read)
        self._turn_usage.cache_creation = max(
            self._turn_usage.cache_creation,
            cache_creation,
        )

    def _finish_turn(self) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        for thinking in self._thinking.values():
            if thinking.text or thinking.signature:
                events.append(
                    ThinkingComplete(
                        thinking=thinking.text,
                        signature=thinking.signature,
                    )
                )
        for tool in self._tools.values():
            if not tool.started:
                continue
            try:
                arguments = json.loads(tool.arguments) if tool.arguments else {}
            except (json.JSONDecodeError, TypeError):
                arguments = {}
            if not isinstance(arguments, dict):
                arguments = {}
            events.append(
                ToolCallComplete(
                    tool_id=tool.tool_id,
                    tool_name=tool.name,
                    arguments=arguments,
                )
            )

        self._total_usage.input_tokens += self._turn_usage.input_tokens
        self._total_usage.output_tokens += self._turn_usage.output_tokens
        self._total_usage.cache_read += self._turn_usage.cache_read
        self._total_usage.cache_creation += self._turn_usage.cache_creation
        if any(vars(self._turn_usage).values()):
            self._last_usage = self._turn_usage
        self._thinking = {}
        self._tools = {}
        self._turn_usage = _Usage()
        self._turn_open = False
        return events


def normalize_usage_metadata(usage: Mapping[str, Any]) -> tuple[int, int, int, int]:
    """Return ``(uncached input, output, cache read, cache creation)`` tokens.

    LangChain reports ``input_tokens`` including cached tokens; BirdCode keeps the
    three prompt components additive instead.
    """
    details = usage.get("input_token_details") or {}
    cache_read = _sum_detail(details, "cache_read")
    cache_creation = _cache_creation_tokens(details)
    input_tokens = max(int(usage.get("input_tokens", 0) or 0) - cache_read - cache_creation, 0)
    output_tokens = int(usage.get("output_tokens", 0) or 0)
    return input_tokens, output_tokens, cache_read, cache_creation


def _sum_detail(details: Mapping[str, Any], suffix: str) -> int:
    return sum(
        int(value or 0)
        for key, value in details.items()
        if key == suffix or key.endswith(f"_{suffix}")
    )


def _cache_creation_tokens(details: Mapping[str, Any]) -> int:
    specific = sum(
        int(value or 0)
        for key, value in details.items()
        if key.startswith("ephemeral_") and key.endswith("_input_tokens")
    )
    return specific or _sum_detail(details, "cache_creation")


def _normalize_stop_reason(value: Any) -> str:
    if value in {"length", "max_output_tokens", "max_tokens"}:
        return "max_tokens"
    if value in {"tool_calls", "tool_use"}:
        return "tool_use"
    if value in {None, "completed", "end_turn", "stop"}:
        return "end_turn"
    return str(value)


def _stop_reason_from_metadata(metadata: Mapping[str, Any]) -> str | None:
    """Normalize provider completion metadata without hiding incomplete output."""

    raw_stop = metadata.get("stop_reason")
    if raw_stop is None:
        raw_stop = metadata.get("finish_reason")
    if raw_stop is None and metadata.get("status") == "incomplete":
        details = metadata.get("incomplete_details")
        if isinstance(details, Mapping):
            raw_stop = details.get("reason")
    if raw_stop is None and metadata.get("status") == "completed":
        # The Responses API reports a finished response only through status.
        raw_stop = "completed"
    if raw_stop is None:
        return None
    return _normalize_stop_reason(raw_stop)


def _content_as_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False)


def _append_ai_message(conversation: ConversationManager, message: AIMessage) -> None:
    text_parts: list[str] = []
    thinking_blocks: list[ThinkingBlock] = []
    for block in message.content_blocks:
        if block.get("type") == "text":
            text = block.get("text", "")
            if isinstance(text, str):
                text_parts.append(text)
        elif block.get("type") == "reasoning":
            reasoning = block.get("reasoning", "")
            extras = block.get("extras", {})
            signature = extras.get("signature", "") if isinstance(extras, Mapping) else ""
            thinking_blocks.append(
                ThinkingBlock(
                    thinking=reasoning if isinstance(reasoning, str) else "",
                    signature=signature if isinstance(signature, str) else "",
                )
            )

    tool_uses: list[ToolUseBlock] = []
    for call in message.tool_calls:
        arguments = call.get("args", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        tool_uses.append(
            ToolUseBlock(
                tool_use_id=call.get("id") or "",
                tool_name=call.get("name") or "",
                arguments=arguments,
            )
        )
    conversation.add_assistant_message(
        "".join(text_parts),
        tool_uses=tool_uses,
        thinking_blocks=thinking_blocks,
        message_id=message.id,
    )


def node_updates(update: Any) -> list[Mapping[str, Any]]:
    """The state updates one graph node produced, in the order applied.

    A node usually streams one mapping; a model node whose middleware returned
    an extra state update streams a list of them.
    """
    if isinstance(update, Mapping):
        return [update]
    if isinstance(update, (list, tuple)):
        return [item for item in update if isinstance(item, Mapping)]
    return []


def replaces_history(messages: Any) -> bool:
    """Whether an update's ``messages`` start over from an empty history."""
    if isinstance(messages, BaseMessage):
        messages = [messages]
    if not isinstance(messages, list):
        return False
    return any(
        isinstance(message, RemoveMessage) and message.id == REMOVE_ALL_MESSAGES
        for message in messages
    )


def _apply_update(
    part: Mapping[str, Any], conversation: ConversationManager
) -> list[ToolResultStreamEvent]:
    if part.get("type") != "updates":
        return []
    data = part.get("data")
    if not isinstance(data, Mapping):
        return []
    result_events: list[ToolResultStreamEvent] = []
    for update in (item for value in data.values() for item in node_updates(value)):
        messages = update.get("messages", [])
        if isinstance(messages, BaseMessage):
            messages = [messages]
        if not isinstance(messages, list):
            messages = []

        replace_at = next(
            (
                index
                for index, message in enumerate(messages)
                if isinstance(message, RemoveMessage)
                and message.id == REMOVE_ALL_MESSAGES
            ),
            None,
        )
        if replace_at is not None:
            replacement, _ = langchain_messages_to_conversation(
                [
                    message
                    for message in messages[replace_at + 1 :]
                    if isinstance(message, BaseMessage)
                    and not isinstance(message, RemoveMessage)
                ]
            )
            conversation.replace_history(list(replacement.history))
            continue

        tool_messages: dict[str, ToolMessage] = {}
        for message in messages:
            if isinstance(message, ToolMessage):
                tool_messages[str(message.tool_call_id)] = message
                conversation.add_tool_results_message(
                    [
                        ToolResultBlock(
                            tool_use_id=str(message.tool_call_id),
                            content=_content_as_text(message.content),
                            is_error=message.status == "error",
                        )
                    ],
                    message_id=_tool_result_message_id(message),
                )
            elif isinstance(message, HumanMessage):
                if not any(m.message_id == message.id for m in conversation.history):
                    conversation.add_user_message(
                        _content_as_text(message.content), message_id=message.id
                    )
            elif isinstance(message, AIMessage) and not isinstance(
                message,
                AIMessageChunk,
            ):
                _append_ai_message(conversation, message)

        raw_tool_events = update.get("tool_events", [])
        if not isinstance(raw_tool_events, list):
            raw_tool_events = []
        if not raw_tool_events and tool_messages:
            raw_tool_events = []
            for tool_call_id, tool_message in tool_messages.items():
                artifact = (
                    tool_message.artifact
                    if isinstance(tool_message.artifact, Mapping)
                    else {}
                )
                raw_tool_events.append(
                    {
                        "tool_call_id": tool_call_id,
                        "tool_name": tool_message.name or "",
                        "is_error": tool_message.status == "error",
                        "elapsed": artifact.get("elapsed", 0.0),
                        "phase": (
                            "completed" if artifact.get("executed") else "rejected"
                        ),
                    }
                )
        for raw_event in raw_tool_events:
            if not isinstance(raw_event, Mapping):
                continue
            tool_call_id = str(raw_event.get("tool_call_id", ""))
            tool_message = tool_messages.get(tool_call_id)
            output = (
                _content_as_text(tool_message.content)
                if tool_message is not None
                else str(raw_event.get("output", raw_event.get("output_preview", "")))
            )
            phase = raw_event.get("phase")
            facts = (
                tool_message.artifact
                if tool_message is not None and isinstance(tool_message.artifact, Mapping)
                else {}
            )
            exit_code = facts.get("exit_code")
            outcome = facts.get("outcome")
            result_events.append(
                ToolResultStreamEvent(
                    tool_call_id=tool_call_id,
                    tool_name=str(raw_event.get("tool_name", "")),
                    output=output,
                    is_error=bool(raw_event.get("is_error", False)),
                    elapsed=float(raw_event.get("elapsed", 0.0) or 0.0),
                    executed=phase == "completed",
                    exit_code=exit_code if isinstance(exit_code, int) else None,
                    outcome=outcome if isinstance(outcome, str) else None,
                )
            )
    return result_events


async def stream_birdcode_graph(
    graph: Any,
    conversation: ConversationManager,
    *,
    system: str = "",
    config: Mapping[str, Any] | None = None,
) -> AsyncIterator[StreamEvent | ToolResultStreamEvent | ToolBatchComplete]:
    """Run one LangGraph user turn using BirdCode messages and stream events."""

    translator = _StreamTranslator()
    inputs = {
        "messages": conversation_to_langchain_messages(
            conversation,
            system=system,
        )
    }
    async for part in graph.astream(
        inputs,
        config=config,
        stream_mode=["messages", "updates"],
        version="v2",
    ):
        if isinstance(part, Mapping):
            for event in translator.accept(part):
                yield event
            update_events = _apply_update(part, conversation)
            for event in update_events:
                yield event
            if update_events:
                yield ToolBatchComplete()

    for event in translator.finish():
        yield event
    if translator.last_usage is not None:
        usage = translator.last_usage
        conversation.record_usage_anchor(
            usage.input_tokens,
            usage.output_tokens,
            usage.cache_read,
            usage.cache_creation,
        )


__all__ = [
    "ToolBatchComplete",
    "ToolResultStreamEvent",
    "conversation_to_langchain_messages",
    "normalize_usage_metadata",
    "stream_birdcode_graph",
]
