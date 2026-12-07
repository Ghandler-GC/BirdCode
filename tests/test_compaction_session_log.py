"""Compaction must leave the observational session JSONL consistent.

The JSONL feeds long-term memory extraction, so a compaction summary must not
be recorded as something the user said, and messages kept verbatim across a
compaction must not be written twice.
"""

from __future__ import annotations

import io
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from birdcode.commands.registry import CommandContext
from birdcode.context import CompactBoundary, build_compact_messages
from birdcode.conversation import ConversationManager, Message, ToolResultBlock, ToolUseBlock
from birdcode.line_terminal import LineTerminalRunner, LineTranscript
from birdcode.memory.session import RecordType, SessionManager, SessionRecord
from birdcode.runtime.events import CompactNotification, LoopComplete


def _copy(message: Message) -> Message:
    """Mimic the LangGraph round trip: same ids, new objects."""
    return Message(
        role=message.role,
        content=message.content,
        tool_uses=list(message.tool_uses),
        tool_results=list(message.tool_results),
        message_id=message.message_id,
    )


class _CompactingAgent:
    def __init__(self) -> None:
        self.registry = SimpleNamespace(get=lambda name: None)
        self.permission_mode = SimpleNamespace(value="default")
        self.permission_checker = None
        self.total_input_tokens = self.total_output_tokens = 0

    def submit_interrupt_response(self, request_id, response):
        del request_id, response

    async def run(self, conversation: ConversationManager):
        conversation.add_assistant_message(
            "", tool_uses=[ToolUseBlock("c1", "Bash", {"command": "make"})]
        )
        conversation.add_tool_results_message([ToolResultBlock("c1", "PRE_COMPACT_RESULT")])
        keep = list(conversation.history[-2:])
        yield CompactNotification(
            190_000,
            "上下文已压缩",
            CompactBoundary(summary="THE SUMMARY", keep=keep),
        )
        conversation.replace_history(
            [
                *build_compact_messages("THE SUMMARY", has_keep_tail=True),
                *(_copy(message) for message in keep),
            ]
        )
        conversation.add_assistant_message("AFTER_COMPACT_ANSWER")
        yield LoopComplete(1)


def _records(session_manager_dir) -> list[SessionRecord]:
    paths = list(session_manager_dir.glob(".birdcode/sessions/*.jsonl"))
    assert len(paths) == 1
    records = [
        SessionRecord.from_jsonl(line)
        for line in paths[0].read_text(encoding="utf-8").splitlines()
    ]
    return [record for record in records if record is not None]


@pytest.mark.asyncio
async def test_auto_compaction_writes_boundary_without_fake_user_or_duplicates(tmp_path):
    session = SessionManager(str(tmp_path)).create()
    conversation = ConversationManager()
    conversation.add_user_message("EARLIER_QUESTION")
    conversation.add_assistant_message("EARLIER_ANSWER")
    for message in conversation.history:
        session.append(message)
    runner = LineTerminalRunner(
        _CompactingAgent(),
        transcript=LineTranscript(io.StringIO()),
        input_fn=lambda prompt: "",
        session=session,
    )

    await runner._run_turn("CURRENT_QUESTION", conversation)
    session.close()

    records = _records(tmp_path)
    user_texts = [r.content for r in records if r.type == RecordType.USER]
    assert user_texts == ["EARLIER_QUESTION", "CURRENT_QUESTION"]
    boundaries = [r for r in records if r.type == RecordType.COMPACT_BOUNDARY]
    assert len(boundaries) == 1
    assert boundaries[0].content["summary"] == "THE SUMMARY"
    results = [r.content for r in records if r.type == RecordType.TOOL_RESULT]
    assert results == ["PRE_COMPACT_RESULT"]
    assistant_texts = [
        r.content for r in records if r.type == RecordType.ASSISTANT and isinstance(r.content, str)
    ]
    assert assistant_texts.count("AFTER_COMPACT_ANSWER") == 1
    # 压缩前本回合产生的工具调用要先于压缩记录写入。
    types = [r.type for r in records]
    assert types.index(RecordType.TOOL_RESULT) < types.index(RecordType.COMPACT_BOUNDARY)


@pytest.mark.asyncio
async def test_manual_compact_records_boundary(tmp_path):
    from birdcode.commands.handlers.compact import handle_compact

    session = SessionManager(str(tmp_path)).create()
    keep = [Message(role="user", content="KEPT")]
    agent = SimpleNamespace(
        manual_compact=AsyncMock(
            return_value=CompactNotification(
                20_000, "上下文已压缩", CompactBoundary(summary="MANUAL SUMMARY", keep=keep)
            )
        )
    )
    messages: list[str] = []
    ui = SimpleNamespace(
        add_system_message=messages.append,
        get_token_count=lambda: (20_000, 0),
    )
    ctx = CommandContext(
        args="",
        agent=agent,
        conversation=ConversationManager(),
        session=session,
        session_manager=None,
        memory_manager=None,
        ui=ui,
        config={},
    )

    await handle_compact(ctx)
    session.close()

    boundaries = [r for r in _records(tmp_path) if r.type == RecordType.COMPACT_BOUNDARY]
    assert [b.content["summary"] for b in boundaries] == ["MANUAL SUMMARY"]
