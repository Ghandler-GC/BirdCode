"""Recovery after the process dies in the middle of a tool call.

Each crash scenario runs the first half in a child process that calls
``os._exit`` right after the tool's side effect, so nothing after that point
(checkpoint writes, result messages) can run. The second half restarts the
runtime in this process with the same work directory, session and SQLite
checkpoint, which is what ``/resume`` does.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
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
from birdcode.runtime.tool_journal import ToolJournal
from birdcode.tools import ToolRegistry
from birdcode.tools.base import Tool, ToolResult

REPO_ROOT = Path(__file__).resolve().parents[1]
SESSION_ID = "crash-recovery-session"
CRASH_EXIT_CODE = 17

_CRASH_SCRIPT = textwrap.dedent(
    """
    import asyncio, os, sys
    from pathlib import Path
    from langchain_core.messages import AIMessage
    from pydantic import BaseModel
    from birdcode.conversation import ConversationManager
    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
    from birdcode.permissions import Decision
    from birdcode.runtime.events import PermissionRequest
    from birdcode.tools import ToolRegistry
    from birdcode.tools.base import Tool, ToolResult

    work_dir = Path(sys.argv[1])
    effect = sys.argv[2]
    category = sys.argv[3]

    class Params(BaseModel):
        file_path: str
        text: str

    class AppendTool(Tool):
        name = "Append"
        description = "append a line"
        params_model = Params

        async def execute(self, params):
            with open(params.file_path, "a", encoding="utf-8") as handle:
                handle.write(params.text + "\\n")
            os._exit(%(exit_code)d)

    AppendTool.category = category

    class Checker:
        mode = "default"
        plan_file_path = ""

        def check(self, tool, arguments):
            return Decision(effect, "test policy")

    class Model:
        def bind(self, **kwargs):
            return self

        def bind_tools(self, tools, **kwargs):
            return self

        async def ainvoke(self, messages, **kwargs):
            return AIMessage(
                content="",
                tool_calls=[{
                    "id": "call-1",
                    "name": "Append",
                    "args": {"file_path": str(work_dir / "target.txt"), "text": "line"},
                }],
            )

    async def main():
        registry = ToolRegistry()
        registry.register(AppendTool())
        runtime = LangChainRuntimeAgent(
            model=Model(),
            registry=registry,
            protocol="anthropic",
            permission_checker=Checker(),
            work_dir=str(work_dir),
            checkpoint_path=work_dir / "checkpoints.sqlite",
            session_id=%(session_id)r,
        )
        conversation = ConversationManager()
        conversation.add_user_message("append a line")
        async for event in runtime.run(conversation):
            if isinstance(event, PermissionRequest):
                runtime.submit_interrupt_response(event.request_id, "allow")
        os._exit(3)

    asyncio.run(main())
    """
) % {"exit_code": CRASH_EXIT_CODE, "session_id": SESSION_ID}


class _Params(BaseModel):
    file_path: str
    text: str


class _CountingAppend(Tool):
    name = "Append"
    description = "append a line"
    params_model = _Params
    category = "write"

    def __init__(self) -> None:
        self.calls = 0

    async def execute(self, params: _Params) -> ToolResult:
        self.calls += 1
        with open(params.file_path, "a", encoding="utf-8") as handle:
            handle.write(params.text + "\n")
        return ToolResult("appended")


class _Allow:
    mode = "default"
    plan_file_path = ""

    def check(self, tool: Tool, arguments: dict[str, Any]) -> Decision:
        del tool, arguments
        return Decision("allow", "test policy")


class _RecordingModel:
    def __init__(self) -> None:
        self.requests: list[list[Any]] = []

    def bind(self, **kwargs: Any) -> _RecordingModel:
        del kwargs
        return self

    def bind_tools(self, tools: Any, **kwargs: Any) -> _RecordingModel:
        del tools, kwargs
        return self

    async def ainvoke(self, messages: list[Any], **kwargs: Any) -> AIMessage:
        del kwargs
        self.requests.append(list(messages))
        return AIMessage(content="done")


def _crash(work_dir: Path, *, effect: str, category: str) -> None:
    script = work_dir.parent / "crash_child.py"
    script.write_text(_CRASH_SCRIPT, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    completed = subprocess.run(
        [sys.executable, str(script), str(work_dir), effect, category],
        cwd=work_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == CRASH_EXIT_CODE, completed.stderr
    assert (work_dir / "target.txt").read_text(encoding="utf-8") == "line\n"


def _restart(work_dir: Path, category: str = "write") -> tuple[
    LangChainRuntimeAgent, _RecordingModel, _CountingAppend
]:
    tool = _CountingAppend()
    tool.category = category  # type: ignore[assignment]
    registry = ToolRegistry()
    registry.register(tool)
    model = _RecordingModel()
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        permission_checker=_Allow(),  # type: ignore[arg-type]
        work_dir=str(work_dir),
        checkpoint_path=work_dir / "checkpoints.sqlite",
        session_id=SESSION_ID,
    )
    return runtime, model, tool


def _recovered_result(messages: list[Any], call_id: str = "call-1") -> ToolMessage:
    """The model request must keep the call and its result adjacent."""

    for index, message in enumerate(messages):
        if isinstance(message, AIMessage) and any(
            call.get("id") == call_id for call in message.tool_calls
        ):
            following = messages[index + 1]
            assert isinstance(following, ToolMessage), messages
            assert following.tool_call_id == call_id
            return following
    raise AssertionError(f"tool call {call_id} missing from model request: {messages}")


async def _continue(runtime: LangChainRuntimeAgent) -> tuple[ConversationManager, list[Any]]:
    conversation = await runtime.restore_conversation()
    assert not await runtime.has_pending_interrupt()
    conversation.add_user_message("继续")
    events = [event async for event in runtime.run(conversation)]
    assert not any(isinstance(event, ErrorEvent) for event in events), events
    return conversation, events


@pytest.mark.asyncio
async def test_crash_after_file_change_reports_changed_file_instead_of_losing_call(
    tmp_path: Path,
) -> None:
    work_dir = tmp_path / "project"
    work_dir.mkdir()
    _crash(work_dir, effect="allow", category="write")

    runtime, model, tool = _restart(work_dir)
    try:
        conversation, _ = await _continue(runtime)
    finally:
        await runtime.close()

    result = _recovered_result(model.requests[0])
    text = str(result.content)
    assert result.status == "error"
    assert "interrupted" in text
    assert "has changed since before the call" in text
    assert tool.calls == 0
    assert (work_dir / "target.txt").read_text(encoding="utf-8") == "line\n"
    # The frontend projection matches the checkpoint: result before the new prompt.
    roles = [
        "result" if message.tool_results else message.role
        for message in conversation.history
    ]
    assert roles[-3:] == ["result", "user", "assistant"]


@pytest.mark.asyncio
async def test_crash_after_approved_command_is_not_approved_or_run_again(
    tmp_path: Path,
) -> None:
    work_dir = tmp_path / "project"
    work_dir.mkdir()
    _crash(work_dir, effect="ask", category="command")

    runtime, model, tool = _restart(work_dir, category="command")
    try:
        await _continue(runtime)
    finally:
        await runtime.close()

    text = str(_recovered_result(model.requests[0]).content)
    assert "outcome is unknown" in text
    assert "Append" in text
    assert tool.calls == 0
    assert (work_dir / "target.txt").read_text(encoding="utf-8") == "line\n"


@pytest.mark.asyncio
async def test_unprepared_tool_call_is_reported_as_not_run(tmp_path: Path) -> None:
    tool = _CountingAppend()
    registry = ToolRegistry()
    registry.register(tool)
    model = _RecordingModel()
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        permission_checker=_Allow(),  # type: ignore[arg-type]
        work_dir=str(tmp_path),
        checkpointer=InMemorySaver(),
        session_id="unprepared-call",
    )
    graph = await runtime._ensure_graph()
    await graph.aupdate_state(
        runtime._config(),
        {
            "messages": [
                HumanMessage("append"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call-1",
                            "name": "Append",
                            "args": {"file_path": str(tmp_path / "t"), "text": "x"},
                        }
                    ],
                ),
            ]
        },
        as_node="model",
    )

    await _continue(runtime)

    text = str(_recovered_result(model.requests[0]).content)
    assert "did not run" in text
    assert tool.calls == 0
    assert not (tmp_path / "t").exists()


@pytest.mark.asyncio
async def test_operation_already_started_is_never_executed_again(tmp_path: Path) -> None:
    """A re-entered operation (same operation id) must not repeat its side effect."""

    class _AlreadyStarted(ToolJournal):
        def begin(self, intent):  # type: ignore[no-untyped-def]
            super().begin(intent)
            return self.get(intent.operation_id)

    class _CallingModel(_RecordingModel):
        async def ainvoke(self, messages: list[Any], **kwargs: Any) -> AIMessage:
            self.requests.append(list(messages))
            if len(self.requests) == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call-1",
                            "name": "Append",
                            "args": {"file_path": str(tmp_path / "t"), "text": "x"},
                        }
                    ],
                )
            return AIMessage(content="done")

    tool = _CountingAppend()
    registry = ToolRegistry()
    registry.register(tool)
    model = _CallingModel()
    journal = _AlreadyStarted(tmp_path / "journal.sqlite")
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        permission_checker=_Allow(),  # type: ignore[arg-type]
        work_dir=str(tmp_path),
        checkpointer=InMemorySaver(),
        session_id="replayed-operation",
        tool_journal=journal,
    )
    conversation = ConversationManager()
    conversation.add_user_message("append")
    events = [event async for event in runtime.run(conversation)]
    journal.close()

    assert not any(isinstance(event, ErrorEvent) for event in events)
    assert tool.calls == 0
    text = str(_recovered_result(model.requests[1]).content)
    assert "outcome is unknown" in text


@pytest.mark.asyncio
async def test_completed_operation_is_journaled_with_its_result(tmp_path: Path) -> None:
    class _CallingModel(_RecordingModel):
        async def ainvoke(self, messages: list[Any], **kwargs: Any) -> AIMessage:
            self.requests.append(list(messages))
            if len(self.requests) == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call-1",
                            "name": "Append",
                            "args": {"file_path": str(tmp_path / "t"), "text": "x"},
                        }
                    ],
                )
            return AIMessage(content="done")

    tool = _CountingAppend()
    registry = ToolRegistry()
    registry.register(tool)
    journal = ToolJournal(tmp_path / "journal.sqlite")
    runtime = LangChainRuntimeAgent(
        model=_CallingModel(),
        registry=registry,
        protocol="anthropic",
        permission_checker=_Allow(),  # type: ignore[arg-type]
        work_dir=str(tmp_path),
        checkpointer=InMemorySaver(),
        session_id="journaled-operation",
        tool_journal=journal,
    )
    conversation = ConversationManager()
    conversation.add_user_message("append")
    [event async for event in runtime.run(conversation)]

    record = journal.latest_for_call("call-1")
    journal.close()
    assert tool.calls == 1
    assert record is not None
    assert record.status == "succeeded"
    assert record.output == "appended"
    assert record.effect == "file"
    assert record.pre_state is not None
    assert record.pre_state.exists is False


# --- session log (JSONL) after recovery ---------------------------------------


def _log_records(project: Path) -> list[Any]:
    from birdcode.memory.session import SessionRecord

    path = next(project.glob(".birdcode/sessions/*.jsonl"))
    lines = path.read_text(encoding="utf-8").splitlines()
    return [r for r in (SessionRecord.from_jsonl(line) for line in lines) if r is not None]


def _crashed_turn() -> tuple[Any, ConversationManager]:
    """What /resume rebuilds from the checkpoint after a crash mid-tool."""

    from birdcode.conversation import Message, ToolResultBlock, ToolUseBlock

    user = Message(role="user", content="append a line", message_id="user-1")
    call = Message(
        role="assistant",
        content="",
        tool_uses=[ToolUseBlock("call-1", "Append", {"text": "line"})],
        message_id="ai-1",
    )
    result = Message(
        role="user",
        content="",
        tool_results=[ToolResultBlock("call-1", "outcome is unknown", is_error=True)],
        message_id="tool-result:call-1",
    )
    return user, ConversationManager(history=[user, call, result])


class _LogAgent:
    def __init__(self) -> None:
        from types import SimpleNamespace

        self.registry = SimpleNamespace(get=lambda name: None)
        self.permission_mode = SimpleNamespace(value="default")
        self.permission_checker = None
        self.total_input_tokens = self.total_output_tokens = 0
        self.recover: list[Any] = []

    def submit_interrupt_response(self, request_id: str, response: Any) -> None:
        del request_id, response

    async def reconcile_interrupted_tool_calls(self, conversation: ConversationManager):
        from birdcode.conversation import Message, ToolResultBlock

        recovered = []
        for call_id in self.recover:
            conversation.history.append(
                Message(
                    role="user",
                    content="",
                    tool_results=[ToolResultBlock(call_id, "did not run", is_error=True)],
                    message_id=f"tool-result:{call_id}",
                )
            )
            recovered.append(call_id)
        self.recover = []
        return recovered

    async def run(self, conversation: ConversationManager):
        from birdcode.runtime.events import LoopComplete

        conversation.add_assistant_message("ANSWER")
        yield LoopComplete(1)


def _log_runner(project: Path) -> tuple[Any, Any]:
    import io

    from birdcode.line_terminal import LineTerminalRunner, LineTranscript
    from birdcode.memory.session import SessionManager

    session = SessionManager(str(project)).create()
    runner = LineTerminalRunner(
        _LogAgent(),
        transcript=LineTranscript(io.StringIO()),
        input_fn=lambda prompt: "",
        session=session,
    )
    return runner, session


def test_resume_logs_the_turn_a_crash_left_out_of_the_session_log(tmp_path: Path) -> None:
    runner, session = _log_runner(tmp_path)
    user, conversation = _crashed_turn()
    # The crashed process logged only the user message, at the start of its turn.
    session.append(user)

    runner._set_conversation(conversation)
    session.close()

    records = _log_records(tmp_path)
    assert [r.message_id for r in records] == ["user-1", "ai-1", "tool-result:call-1"]
    assert records[-1].tool_use_id == "call-1"


def test_resume_does_not_relog_a_complete_session_log(tmp_path: Path) -> None:
    runner, session = _log_runner(tmp_path)
    _user, conversation = _crashed_turn()
    for message in conversation.history:
        session.append(message)

    runner._set_conversation(conversation)
    session.close()

    assert len(_log_records(tmp_path)) == 3


def test_resume_leaves_a_log_without_message_ids_alone(tmp_path: Path) -> None:
    """Older logs cannot be matched to checkpoint messages; never duplicate them."""

    from birdcode.conversation import Message

    runner, session = _log_runner(tmp_path)
    _user, conversation = _crashed_turn()
    session.append(Message(role="user", content="append a line", message_id=""))

    runner._set_conversation(conversation)
    session.close()

    assert len(_log_records(tmp_path)) == 1


@pytest.mark.asyncio
async def test_result_recovered_at_turn_start_is_logged_before_the_new_request(
    tmp_path: Path,
) -> None:
    runner, session = _log_runner(tmp_path)
    conversation = ConversationManager()
    await runner._run_turn("first", conversation)
    conversation.add_assistant_message(
        "",
        tool_uses=[__import__("birdcode.conversation", fromlist=["ToolUseBlock"]).ToolUseBlock(
            "call-9", "Append", {}
        )],
        message_id="ai-9",
    )
    session.append(conversation.history[-1])
    runner.agent.recover = ["call-9"]

    await runner._run_turn("继续", conversation)
    session.close()

    kinds = [
        r.tool_use_id or r.content if isinstance(r.content, str) else "ai"
        for r in _log_records(tmp_path)
    ]
    assert kinds == ["first", "ANSWER", "ai", "call-9", "继续", "ANSWER"]


def _fail_disk_writes(monkeypatch: pytest.MonkeyPatch, failures: int) -> None:
    """Fail the real JSONL write underneath ``Session.append``."""

    import birdcode.memory.session as session_module

    real = session_module.secure_append_text
    state = {"left": failures}

    def append_text(*args: Any, **kwargs: Any) -> Any:
        if state["left"] > 0:
            state["left"] -= 1
            raise OSError(28, "No space left on device")
        return real(*args, **kwargs)

    monkeypatch.setattr(session_module, "secure_append_text", append_text)


@pytest.mark.asyncio
async def test_disk_write_failure_is_retried_in_order_not_silently_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner, session = _log_runner(tmp_path)
    conversation = ConversationManager()
    _fail_disk_writes(monkeypatch, failures=1)

    await runner._run_turn("Q1", conversation)
    await runner._run_turn("Q2", conversation)
    session.close()

    records = _log_records(tmp_path)
    assert [r.content for r in records] == ["Q1", "ANSWER", "Q2", "ANSWER"]
    assert session.meta.message_count == len(records)
    assert "会话记录写入失败" in runner.transcript.stream.getvalue()


@pytest.mark.asyncio
async def test_compact_command_survives_a_failed_boundary_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from birdcode.commands.handlers.compact import handle_compact
    from birdcode.commands.registry import CommandContext
    from birdcode.context import CompactBoundary
    from birdcode.memory.session import SessionManager
    from birdcode.runtime.events import CompactNotification

    session = SessionManager(str(tmp_path)).create()

    async def manual_compact(conversation: ConversationManager, focus: str) -> Any:
        del conversation, focus
        return CompactNotification(
            100, "已压缩", boundary=CompactBoundary(summary="摘要", keep=[])
        )

    messages: list[str] = []
    ctx = CommandContext(
        args="",
        agent=SimpleNamespace(manual_compact=manual_compact),
        conversation=ConversationManager(),
        session=session,
        session_manager=None,
        memory_manager=None,
        ui=SimpleNamespace(
            add_system_message=messages.append,
            get_token_count=lambda: (10_000, 0),
        ),
        config={},
    )
    _fail_disk_writes(monkeypatch, failures=1)

    await handle_compact(ctx)
    session.close()

    assert messages[-1] == "已压缩"
    assert any("压缩记录写入会话记录失败" in message for message in messages)
