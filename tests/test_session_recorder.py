"""The session log: written once per message, in order, in both entry points."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from birdcode.context import CompactBoundary
from birdcode.conversation import ConversationManager, Message, ToolResultBlock, ToolUseBlock
from birdcode.memory import SessionManager
from birdcode.memory.session import SessionMeta
from birdcode.memory.session_recorder import SessionLogRecorder
from birdcode.runtime.events import CompactNotification
from birdcode.tools import ToolRegistry
from birdcode.tools.base import Tool, ToolResult


@pytest.fixture
def manager(tmp_path: Path) -> SessionManager:
    return SessionManager(str(tmp_path))


def _types(session) -> list[str]:
    return [record.type.value for record in session.read_records()]


def _turn() -> ConversationManager:
    conversation = ConversationManager()
    conversation.add_user_message("find foo")
    conversation.history.append(
        Message(
            role="assistant",
            content="looking",
            tool_uses=[ToolUseBlock(tool_use_id="t1", tool_name="Grep", arguments={"pattern": "foo"})],
        )
    )
    conversation.history.append(
        Message(role="user", content="", tool_results=[ToolResultBlock(tool_use_id="t1", content="a.py:1")])
    )
    conversation.history.append(Message(role="assistant", content="found it in a.py"))
    return conversation


def test_each_message_is_written_once_in_order(manager: SessionManager) -> None:
    session = manager.create()
    recorder = SessionLogRecorder(lambda: session)
    conversation = _turn()
    persisted: set[str] = set()

    recorder.persist_new(conversation, persisted)
    recorder.persist_new(conversation, persisted)

    records = session.read_records()
    assert [r.type.value for r in records] == ["user", "assistant", "tool_result", "assistant"]
    assert records[2].tool_use_id == "t1" and records[2].content == "a.py:1"
    session.close()


def test_runtime_reminders_and_compact_summaries_are_not_written(manager: SessionManager) -> None:
    from birdcode.context import COMPACT_SUMMARY_ID_PREFIX

    session = manager.create()
    recorder = SessionLogRecorder(lambda: session)
    conversation = ConversationManager()
    conversation.add_user_message("<system-reminder>\nnote\n</system-reminder>")
    conversation.add_user_message("summary", message_id=COMPACT_SUMMARY_ID_PREFIX + "x")
    conversation.add_user_message("real question")

    recorder.persist_new(conversation, set())

    assert [r.content for r in session.read_records()] == ["real question"]
    session.close()


class _Flaky:
    """A session whose first append fails."""

    def __init__(self, session) -> None:
        self.session = session
        self.fail = True

    def append(self, message):
        if self.fail:
            self.fail = False
            raise OSError("disk full")
        self.session.append(message)

    def __getattr__(self, name):
        return getattr(self.session, name)


def test_a_failed_write_is_reported_once_and_retried_in_order(manager: SessionManager) -> None:
    session = manager.create()
    flaky = _Flaky(session)
    notices: list[str] = []
    recorder = SessionLogRecorder(lambda: flaky, notify=notices.append)
    conversation = _turn()
    persisted: set[str] = set()

    recorder.persist_new(conversation, persisted)
    assert _types(session) == []
    assert len(notices) == 1 and "disk full" in notices[0]
    assert recorder.unlogged_keys

    persisted -= recorder.unlogged_keys
    recorder.persist_new(conversation, persisted)

    assert _types(session) == ["user", "assistant", "tool_result", "assistant"]
    assert not recorder.unlogged_keys
    session.close()


def test_compaction_writes_a_boundary_and_keeps_the_tail_once(manager: SessionManager) -> None:
    session = manager.create()
    recorder = SessionLogRecorder(lambda: session)
    conversation = _turn()
    persisted: set[str] = set()
    keep = [Message(role="assistant", content="found it in a.py")]
    event = CompactNotification(1000, "compacted", CompactBoundary(summary="S", keep=keep))

    recorder.record_compaction(conversation, persisted, event)
    # The runtime then replaces the history with the summary and the kept tail.
    conversation.replace_history(keep)
    recorder.persist_new(conversation, persisted)

    types = _types(session)
    assert types == ["user", "assistant", "tool_result", "assistant", "compact_boundary"]
    session.close()


def test_session_meta_records_whether_a_person_was_there(manager: SessionManager) -> None:
    interactive = manager.create()
    prompt = manager.create(interactive=False)
    for session in (interactive, prompt):
        session.close()

    metas = {meta.id: meta for meta in manager.list()}

    assert metas[interactive.session_id].interactive is True
    assert metas[prompt.session_id].interactive is False


def test_old_session_meta_counts_as_interactive(tmp_path: Path) -> None:
    import json

    path = tmp_path / "old.meta"
    path.write_text(
        json.dumps(
            {"id": "old", "created_at": "2026-01-01T00:00:00+00:00", "last_active": "2026-01-01T00:00:00+00:00"}
        ),
        encoding="utf-8",
    )

    meta = SessionMeta.load(path, root=tmp_path)

    assert meta is not None and meta.interactive is True


# --- birdcode -p ---------------------------------------------------------------------


class _Pattern(BaseModel):
    pattern: str


class _Grep(Tool):
    name = "Grep"
    description = "Search files for a pattern."
    params_model = _Pattern
    category = "read"

    async def execute(self, params: _Pattern) -> ToolResult:
        return ToolResult(f"a.py:1: {params.pattern}")


class _Model:
    def __init__(self, *, fail_second: bool = False) -> None:
        self.calls = 0
        self.fail_second = fail_second

    def bind(self, **kwargs):
        return self

    def bind_tools(self, tools, **kwargs):
        return self

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        usage = {"input_tokens": 100, "output_tokens": 5, "total_tokens": 105}
        if self.calls == 1:
            return AIMessage(
                content="",
                tool_calls=[{"id": "g1", "name": "Grep", "args": {"pattern": "foo"}}],
                usage_metadata=usage,
            )
        if self.fail_second:
            raise RuntimeError("model went away")
        return AIMessage(content="foo is in a.py", usage_metadata=usage)


def _agent(tmp_path: Path, model: _Model) -> Any:
    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent

    registry = ToolRegistry()
    registry.register(_Grep())
    return LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="prompt",
        work_dir=str(tmp_path),
    )


@pytest.mark.asyncio
async def test_prompt_mode_writes_the_whole_conversation(tmp_path: Path, manager: SessionManager) -> None:
    from birdcode.__main__ import _run_prompt_logged

    session = manager.create(interactive=False)
    agent = _agent(tmp_path, _Model())
    conversation = ConversationManager()
    recorder = SessionLogRecorder(lambda: session)

    result = await _run_prompt_logged(agent, "where is foo?", conversation, recorder)

    assert result == "foo is in a.py"
    records = session.read_records()
    assert [r.type.value for r in records] == ["user", "assistant", "tool_result", "assistant"]
    assert records[0].content == "where is foo?"
    assert records[2].tool_use_id == "g1" and "a.py:1" in records[2].content
    assert records[3].content == "foo is in a.py"
    await agent.close()
    session.close()


@pytest.mark.asyncio
async def test_prompt_mode_keeps_what_happened_before_a_failure(
    tmp_path: Path, manager: SessionManager
) -> None:
    from birdcode.__main__ import _run_prompt_logged

    session = manager.create(interactive=False)
    agent = _agent(tmp_path, _Model(fail_second=True))
    recorder = SessionLogRecorder(lambda: session)

    with pytest.raises(RuntimeError, match="model went away"):
        await _run_prompt_logged(agent, "where is foo?", ConversationManager(), recorder)

    types = _types(session)
    assert types[:3] == ["user", "assistant", "tool_result"]
    await agent.close()
    session.close()


@pytest.mark.asyncio
async def test_follow_up_turns_append_only_new_messages(tmp_path: Path, manager: SessionManager) -> None:
    from birdcode.__main__ import _run_prompt_logged

    session = manager.create(interactive=False)
    model = _Model()
    agent = _agent(tmp_path, model)
    conversation = ConversationManager()
    recorder = SessionLogRecorder(lambda: session)

    await _run_prompt_logged(agent, "where is foo?", conversation, recorder)
    model.calls = 1  # the next call answers without tools
    await _run_prompt_logged(agent, "thanks", conversation, recorder)

    contents = [r.content for r in session.read_records() if r.type.value == "user"]
    assert contents == ["where is foo?", "thanks"]
    await agent.close()
    session.close()


@pytest.mark.asyncio
async def test_real_trace_and_session_log_line_up(tmp_path: Path, manager: SessionManager) -> None:
    from birdcode.__main__ import _run_prompt_logged
    from birdcode.runtime.event_log import JsonlEventWriter
    from birdcode.runtime.trace import AgentTrace
    from birdcode.trace_analysis import build_timeline

    session = manager.create(interactive=False)
    agent = _agent(tmp_path, _Model())
    events = tmp_path / "events.jsonl"
    writer = JsonlEventWriter(events, permission_mode="default")
    writer.start(model="m", provider="p", workspace=str(tmp_path),
                 sandbox_backend="none", sandbox_enforced=False)
    agent.trace = AgentTrace.root(writer, agent.agent_id)

    await _run_prompt_logged(agent, "where is foo?", ConversationManager(), SessionLogRecorder(lambda: session))
    writer.finish(status="ok")
    session_lines = [record.to_jsonl() for record in session.read_records()]

    entries = build_timeline(events.read_text(encoding="utf-8").splitlines(), session_lines)

    kinds = [e["kind"] for e in entries]
    assert kinds == ["user", "model_call", "tool", "model_call", "assistant", "request_end"]
    tool = entries[2]
    assert (tool["name"], tool["complete"], tool["output"]) == ("Grep", True, "a.py:1: foo")
    assert entries[0]["complete"] is True and entries[4]["text"] == "foo is in a.py"
    await agent.close()
    session.close()
