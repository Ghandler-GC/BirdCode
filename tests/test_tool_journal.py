from __future__ import annotations

import asyncio
import os
import stat
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from birdcode.conversation import ConversationManager
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.permissions import Decision
from birdcode.runtime.events import ErrorEvent
from birdcode.runtime.tool_journal import (
    FileState,
    JournalUnavailableError,
    OperationIntent,
    ToolJournal,
    capture_file_state,
    effect_kind,
    recorded_result,
    unknown_result,
)
from birdcode.tools import ToolRegistry
from birdcode.tools.base import Tool, ToolResult


def _intent(operation_id: str = "batch:0", **overrides: Any) -> OperationIntent:
    values: dict[str, Any] = {
        "operation_id": operation_id,
        "tool_call_id": "call-1",
        "tool_name": "Bash",
        "effect": "shell",
        "arguments_digest": "digest",
    }
    values.update(overrides)
    return OperationIntent(**values)


def test_begin_is_durable_and_second_begin_returns_existing(tmp_path: Path) -> None:
    path = tmp_path / "journal.sqlite"
    journal = ToolJournal(path)
    assert journal.begin(_intent()) is None
    journal.close()

    reopened = ToolJournal(path)
    existing = reopened.begin(_intent())
    assert existing is not None
    assert existing.status == "started"
    assert existing.finished_at is None

    reopened.finish("batch:0", "succeeded", "ok")
    record = reopened.get("batch:0")
    assert record is not None
    assert (record.status, record.output) == ("succeeded", "ok")
    # A finished operation cannot be finished again with another outcome.
    reopened.finish("batch:0", "failed", "late")
    assert reopened.get("batch:0").status == "succeeded"  # type: ignore[union-attr]
    reopened.close()


def test_active_since_is_kept_across_reopen(tmp_path: Path) -> None:
    path = tmp_path / "journal.sqlite"
    first = ToolJournal(path)
    since = first.active_since
    first.close()
    second = ToolJournal(path)
    assert second.active_since == since
    second.close()


def test_latest_for_call_and_output_bound(tmp_path: Path) -> None:
    journal = ToolJournal(tmp_path / "journal.sqlite")
    journal.begin(_intent("old:0"))
    journal.begin(_intent("new:0"))
    journal.finish("new:0", "failed", "x" * 40_000)
    latest = journal.latest_for_call("call-1")
    journal.close()
    assert latest is not None
    assert latest.operation_id == "new:0"
    assert len(latest.output) < 33_000
    assert latest.output.endswith("[output truncated in the tool journal]")


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_journal_file_is_private(tmp_path: Path) -> None:
    path = tmp_path / "journal.sqlite"
    path.touch(mode=0o644)
    ToolJournal(path).close()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_journal_refuses_symlink(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere.sqlite"
    target.write_bytes(b"")
    link = tmp_path / "journal.sqlite"
    link.symlink_to(target)
    with pytest.raises((JournalUnavailableError, OSError)):
        ToolJournal(link)
    assert target.read_bytes() == b""


def test_file_state_detects_change_and_absence(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    absent = capture_file_state(target)
    assert absent == FileState(str(target), exists=False, sha256=None)
    target.write_text("one", encoding="utf-8")
    first = capture_file_state(target)
    assert first.exists and first.sha256
    assert absent.same_content(first) is False
    assert first.same_content(capture_file_state(target)) is True
    target.write_text("two", encoding="utf-8")
    assert first.same_content(capture_file_state(target)) is False


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_file_state_does_not_block_on_fifo(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    state = capture_file_state(fifo)
    assert state.exists is True
    assert state.sha256 is None
    assert state.same_content(state) is None


def test_file_state_does_not_follow_symlink(tmp_path: Path) -> None:
    real = tmp_path / "real.txt"
    real.write_text("secret", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(real)
    state = capture_file_state(link)
    assert state.exists is True
    assert state.sha256 is None


def test_effect_kinds() -> None:
    class _T:
        def __init__(self, name: str, category: str, kind: str = "generic") -> None:
            self.name = name
            self.category = category
            self.authorization_kind = kind

    assert effect_kind(_T("ReadFile", "read")) is None
    assert effect_kind(_T("EditFile", "write")) == "file"
    assert effect_kind(_T("Bash", "command")) == "shell"
    assert effect_kind(_T("mcp__x__y", "command", "mcp")) == "mcp"
    assert effect_kind(_T("TaskCreate", "command")) == "runtime"


def test_recorded_and_unknown_results(tmp_path: Path) -> None:
    journal = ToolJournal(tmp_path / "journal.sqlite")
    journal.begin(_intent())
    journal.finish("batch:0", "succeeded", "done output")
    succeeded = recorded_result(journal.get("batch:0"))  # type: ignore[arg-type]
    journal.close()
    assert succeeded.is_error is False
    assert "was not run again" in succeeded.content
    assert succeeded.content.endswith("done output")

    shell = unknown_result("Bash", "shell")
    assert shell.is_error
    assert "git status" in shell.content

    target = tmp_path / "f.txt"
    target.write_text("before", encoding="utf-8")
    pre = capture_file_state(target)
    assert "did not take effect" in unknown_result("EditFile", "file", pre).content
    target.write_text("after", encoding="utf-8")
    assert "has changed since" in unknown_result("EditFile", "file", pre).content


# --- runtime integration ------------------------------------------------------


class _Params(BaseModel):
    value: int


class _CommandTool(Tool):
    name = "TaskCreate"
    description = "create"
    params_model = _Params
    category = "command"

    def __init__(self) -> None:
        self.calls = 0

    async def execute(self, params: _Params) -> ToolResult:
        self.calls += 1
        return ToolResult(f"created:{params.value}")


class _ReadTool(Tool):
    name = "Lookup"
    description = "lookup"
    params_model = _Params
    category = "read"

    async def execute(self, params: _Params) -> ToolResult:
        return ToolResult(f"found:{params.value}")


class _Allow:
    mode = "default"
    plan_file_path = ""

    def check(self, tool: Tool, arguments: dict[str, Any]) -> Decision:
        del tool, arguments
        return Decision("allow", "test policy")


class _OneCallModel:
    def __init__(self, tool_name: str) -> None:
        self.tool_name = tool_name
        self.requests: list[list[Any]] = []

    def bind(self, **kwargs: Any) -> _OneCallModel:
        return self

    def bind_tools(self, tools: Any, **kwargs: Any) -> _OneCallModel:
        return self

    async def ainvoke(self, messages: list[Any], **kwargs: Any) -> AIMessage:
        self.requests.append(list(messages))
        if len(self.requests) == 1:
            return AIMessage(
                content="",
                tool_calls=[{"id": "call-1", "name": self.tool_name, "args": {"value": 1}}],
            )
        return AIMessage(content="done")


def _runtime(
    tmp_path: Path, tool: Tool, model: Any, **kwargs: Any
) -> LangChainRuntimeAgent:
    registry = ToolRegistry()
    registry.register(tool)
    return LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        permission_checker=_Allow(),  # type: ignore[arg-type]
        work_dir=str(tmp_path),
        checkpointer=InMemorySaver(),
        session_id="journal-runtime",
        **kwargs,
    )


def _tool_result(messages: list[Any]) -> ToolMessage:
    return next(m for m in messages if isinstance(m, ToolMessage))


@pytest.mark.asyncio
async def test_unwritable_journal_refuses_side_effecting_tool(tmp_path: Path) -> None:
    class _Broken(ToolJournal):
        def begin(self, intent):  # type: ignore[no-untyped-def]
            raise JournalUnavailableError("disk full")

    tool = _CommandTool()
    model = _OneCallModel("TaskCreate")
    journal = _Broken(tmp_path / "journal.sqlite")
    runtime = _runtime(tmp_path, tool, model, tool_journal=journal)
    conversation = ConversationManager()
    conversation.add_user_message("go")
    events = [event async for event in runtime.run(conversation)]
    journal.close()

    assert not any(isinstance(event, ErrorEvent) for event in events)
    assert tool.calls == 0
    result = _tool_result(model.requests[1])
    assert result.status == "error"
    assert "crash-recovery journal" in str(result.content)


@pytest.mark.asyncio
async def test_read_only_tools_are_not_journaled(tmp_path: Path) -> None:
    model = _OneCallModel("Lookup")
    journal = ToolJournal(tmp_path / "journal.sqlite")
    runtime = _runtime(tmp_path, _ReadTool(), model, tool_journal=journal)
    conversation = ConversationManager()
    conversation.add_user_message("go")
    [event async for event in runtime.run(conversation)]
    assert journal.latest_for_call("call-1") is None
    journal.close()
    assert str(_tool_result(model.requests[1]).content) == "found:1"


@pytest.mark.asyncio
async def test_cancelled_operation_is_marked_cancelled(tmp_path: Path) -> None:
    started = asyncio.Event()

    class _Slow(_CommandTool):
        async def execute(self, params: _Params) -> ToolResult:
            started.set()
            await asyncio.Event().wait()
            return ToolResult("never")

    journal = ToolJournal(tmp_path / "journal.sqlite")
    runtime = _runtime(tmp_path, _Slow(), _OneCallModel("TaskCreate"), tool_journal=journal)
    conversation = ConversationManager()
    conversation.add_user_message("go")

    async def consume() -> None:
        [event async for event in runtime.run(conversation)]

    running = asyncio.create_task(consume())
    await asyncio.wait_for(started.wait(), timeout=2)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    record = journal.latest_for_call("call-1")
    journal.close()
    assert record is not None
    assert record.status == "cancelled"
    assert "stopped waiting" in record.output.lower()


@pytest.mark.asyncio
async def test_prepared_call_without_trusted_journal_is_unknown_not_not_run(
    tmp_path: Path,
) -> None:
    """A journal opened after the checkpoint (e.g. a session from an older
    BirdCode) cannot prove that a prepared call never ran."""

    tool = _CommandTool()
    model = _OneCallModel("TaskCreate")
    runtime = _runtime(tmp_path, tool, model)
    graph = await runtime._ensure_graph()
    await graph.aupdate_state(
        runtime._config(),
        {
            "messages": [
                HumanMessage("go"),
                AIMessage(
                    content="",
                    tool_calls=[{"id": "call-1", "name": "TaskCreate", "args": {"value": 1}}],
                ),
            ],
            "prepared_calls": {
                "call-1": {
                    "tool_call_id": "call-1",
                    "internal_call_id": "legacy:0",
                    "call_index": 0,
                    "tool_name": "TaskCreate",
                    "arguments": {"value": 1},
                    "status": "ready",
                }
            },
        },
        as_node="model",
    )
    # The journal only appears now, after the checkpoint above was written.
    await asyncio.sleep(0.01)
    conversation = await runtime.restore_conversation()
    notices = runtime.take_recovery_notices()
    await runtime.close()

    result = next(
        r for m in conversation.history for r in m.tool_results if r.tool_use_id == "call-1"
    )
    assert "outcome is unknown" in result.content
    assert "TaskList" in result.content
    assert notices == ["TaskCreate · 中断时状态未知，需核实"]
    assert tool.calls == 0
