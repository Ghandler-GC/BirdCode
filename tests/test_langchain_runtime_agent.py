from __future__ import annotations

import asyncio
import sqlite3
import stat
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from birdcode.agents.task_manager import TaskManager
from birdcode.context import CompactBoundary, CompactEvent
from birdcode.context.manager import AGGREGATE_CHAR_LIMIT
from birdcode.conversation import ConversationManager, Message
from birdcode.hooks import HookEngine
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.permissions import (
    DangerousCommandDetector,
    Decision,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from birdcode.runtime.background_tasks import BackgroundTaskSupervisor, TaskStatus
from birdcode.runtime.events import (
    CompactNotification,
    ErrorEvent,
    LoopComplete,
    PermissionRequest,
    PermissionResponse,
    RetryEvent,
    StreamText,
    UsageEvent,
)
from birdcode.tools import ToolRegistry
from birdcode.tools.base import Tool, ToolResult


class _Params(BaseModel):
    value: int


class _Tool(Tool):
    name = "Write"
    description = "write"
    params_model = _Params
    category = "write"

    def __init__(self, calls: list[int]) -> None:
        self.calls = calls

    async def execute(self, params: _Params) -> ToolResult:
        self.calls.append(params.value)
        return ToolResult(f"wrote:{params.value}")


class _Checker:
    mode = "default"
    plan_file_path = ""

    def check(self, tool: Tool, arguments: dict[str, Any]) -> Decision:
        del tool, arguments
        return Decision("ask", "approval required")


class _Model:
    def __init__(self) -> None:
        self.invocations = 0

    def bind(self, **kwargs):
        del kwargs
        return self

    def bind_tools(self, tools, **kwargs):
        del tools, kwargs
        return self

    async def ainvoke(self, messages, **kwargs):
        del kwargs
        self.invocations += 1
        if self.invocations == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "call-1", "name": "Write", "args": {"value": 2}}
                ],
            )
        return AIMessage(content="finished")


class _FailingModel(_Model):
    async def ainvoke(self, messages, **kwargs):
        del messages, kwargs
        raise RuntimeError("provider unavailable")


def _usage(input_tokens: int = 100, output_tokens: int = 10) -> dict[str, int]:
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


@pytest.mark.asyncio
async def test_run_to_completion_raises_when_runtime_emits_error() -> None:
    runtime = LangChainRuntimeAgent(
        model=_FailingModel(),
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="completion-error",
    )

    with pytest.raises(RuntimeError, match="provider unavailable"):
        await runtime.run_to_completion("do work")


@pytest.mark.asyncio
async def test_background_subagent_is_failed_when_runtime_emits_error() -> None:
    supervisor = BackgroundTaskSupervisor()
    runtime = LangChainRuntimeAgent(
        model=_FailingModel(),
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="background-completion-error",
    )
    manager = TaskManager(task_supervisor=supervisor)

    task_id = manager.launch(runtime, "do work")
    managed = await supervisor.wait(task_id)

    assert managed is not None
    assert managed.status is TaskStatus.FAILED
    background = manager.get(task_id)
    assert background is not None
    assert background.status == "failed"
    assert "provider unavailable" in background.result


@pytest.mark.asyncio
async def test_runtime_bridges_interrupt_without_future_in_public_event() -> None:
    calls: list[int] = []
    registry = ToolRegistry()
    registry.register(_Tool(calls))
    runtime = LangChainRuntimeAgent(
        model=_Model(),
        registry=registry,
        protocol="anthropic",
        permission_checker=_Checker(),  # type: ignore[arg-type]
        checkpointer=InMemorySaver(),
        session_id="session-1",
    )
    conversation = ConversationManager()
    conversation.add_user_message("write two")

    events = []
    async for event in runtime.run(conversation):
        events.append(event)
        if isinstance(event, PermissionRequest):
            assert not hasattr(event, "future")
            runtime.submit_interrupt_response(
                event.request_id, PermissionResponse.ALLOW
            )

    assert calls == [2]
    assert any(isinstance(event, LoopComplete) for event in events)
    assert "finished" in "".join(
        event.text for event in events if isinstance(event, StreamText)
    )


@pytest.mark.asyncio
async def test_runtime_submits_only_new_messages_to_checkpointed_thread() -> None:
    model = _Model()
    registry = ToolRegistry()
    registry.register(_Tool([]))
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        permission_checker=_Checker(),  # type: ignore[arg-type]
        checkpointer=InMemorySaver(),
        session_id="session-2",
    )
    conversation = ConversationManager()
    conversation.add_user_message("first")
    async for event in runtime.run(conversation):
        if isinstance(event, PermissionRequest):
            runtime.submit_interrupt_response(event.request_id, "deny")

    conversation.add_user_message("second")
    async for event in runtime.run(conversation):
        if isinstance(event, PermissionRequest):
            runtime.submit_interrupt_response(event.request_id, "deny")

    state = await runtime.get_state()
    user_contents = [
        message.content
        for message in state["messages"]
        if getattr(message, "type", "") == "human"
    ]
    assert user_contents == ["first", "second"]


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["notification", "mailbox"])
async def test_runtime_injects_new_notifications_before_each_model_call(
    tmp_path, source: str
) -> None:
    pending: list[Any] = []
    expected = (
        "background task finished"
        if source == "notification"
        else "[message from teammate] revised result"
    )

    class _NotifyParams(BaseModel):
        pass

    class _NotifyTool(Tool):
        name = "Notify"
        description = "produce a runtime notification"
        params_model = _NotifyParams
        category = "read"

        async def execute(self, _params: BaseModel) -> ToolResult:
            if source == "notification":
                pending.append("background task finished")
            else:
                pending.append(
                    SimpleNamespace(
                        message_type="message",
                        from_agent="teammate",
                        content="revised result",
                    )
                )
            return ToolResult("notification queued")

    class _NotificationModel:
        def __init__(self) -> None:
            self.invocations = 0
            self.second_call_contents: list[str] = []

        def bind(self, **_kwargs):
            return self

        def bind_tools(self, _tools, **_kwargs):
            return self

        async def ainvoke(self, messages, **_kwargs):
            self.invocations += 1
            if self.invocations == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "notify", "name": "Notify", "args": {}}],
                )
            self.second_call_contents = [str(message.content) for message in messages]
            return AIMessage(content="done")

    class _Mailbox:
        def consume(self, _agent_id: str) -> list[Any]:
            messages = list(pending)
            pending.clear()
            return messages

    class _TeamManager:
        def __init__(self) -> None:
            self.mailbox = _Mailbox()

        def get_mailbox(self, _team_name: str) -> _Mailbox:
            return self.mailbox

    model = _NotificationModel()
    registry = ToolRegistry()
    registry.register(_NotifyTool())
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        work_dir=str(tmp_path),
        session_id=f"mid-run-{source}",
    )
    if source == "notification":

        def drain_notifications() -> list[str]:
            messages = list(pending)
            pending.clear()
            return messages

        runtime.notification_fn = drain_notifications
    else:
        runtime.team_name = "team"
        runtime._team_manager = _TeamManager()
    conversation = ConversationManager()
    conversation.add_user_message("wait for new information")

    async for _event in runtime.run(conversation):
        pass

    state = await runtime.get_state()
    state_contents = [str(message.content) for message in state["messages"]]
    conversation_contents = [str(message.content) for message in conversation.history]
    assert any(expected in content for content in model.second_call_contents)
    assert any(expected in content for content in state_contents)
    assert any(expected in content for content in conversation_contents)
    assert pending == []


@pytest.mark.asyncio
async def test_cancelled_tool_execution_completes_message_chain_before_next_run() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    starts = 0

    class _SlowTool(_Tool):
        async def execute(self, params: _Params) -> ToolResult:
            nonlocal starts
            starts += 1
            started.set()
            await release.wait()
            return ToolResult(f"wrote:{params.value}")

    class _CancellationModel(_Model):
        async def ainvoke(self, messages, **kwargs):
            del kwargs
            self.invocations += 1
            if self.invocations == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "slow-1", "name": "Write", "args": {"value": 1}}
                    ],
                )
            tool_ids = {
                str(message.tool_call_id)
                for message in messages
                if isinstance(message, ToolMessage)
            }
            assert "slow-1" in tool_ids
            return AIMessage(content="recovered")

    registry = ToolRegistry()
    registry.register(_SlowTool([]))
    runtime = LangChainRuntimeAgent(
        model=_CancellationModel(),
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="cancelled-tool-chain",
    )
    conversation = ConversationManager()
    conversation.add_user_message("start slow tool")

    async def consume() -> list[object]:
        return [event async for event in runtime.run(conversation)]

    running = asyncio.create_task(consume())
    await asyncio.wait_for(started.wait(), timeout=1)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    state = await runtime.get_state()
    cancelled_results = [
        message
        for message in state["messages"]
        if isinstance(message, ToolMessage) and message.tool_call_id == "slow-1"
    ]
    assert len(cancelled_results) == 1
    assert cancelled_results[0].status == "error"
    assert "stopped waiting" in str(cancelled_results[0].content).lower()
    assert "cancellation confirmation: unknown" in str(
        cancelled_results[0].content
    ).lower()

    conversation.add_user_message("continue")
    events = [event async for event in runtime.run(conversation)]

    assert starts == 1
    assert not any(isinstance(event, ErrorEvent) for event in events)
    assert "recovered" in "".join(
        event.text for event in events if isinstance(event, StreamText)
    )


@pytest.mark.asyncio
async def test_confirmed_tool_cancellation_reaches_llm_and_ui_notifications() -> None:
    from birdcode.runtime.cancellation import CancellationResult, CancellationStatus

    started = asyncio.Event()

    class _ConfirmedTool(_Tool):
        last_cancellation = None

        async def execute(self, params: _Params) -> ToolResult:
            del params
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.last_cancellation = CancellationResult(
                    CancellationStatus.CONFIRMED,
                    task_id="remote-123",
                    remote=True,
                )
                raise

    class _ConfirmedCancellationModel(_Model):
        async def ainvoke(self, messages, **kwargs):
            del messages, kwargs
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "remote-call", "name": "Write", "args": {"value": 1}}
                ],
            )

    registry = ToolRegistry()
    registry.register(_ConfirmedTool([]))
    runtime = LangChainRuntimeAgent(
        model=_ConfirmedCancellationModel(),
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="confirmed-cancellation",
    )
    conversation = ConversationManager()
    conversation.add_user_message("start")
    async def consume() -> list[object]:
        return [event async for event in runtime.run(conversation)]

    running = asyncio.create_task(consume())

    await asyncio.wait_for(started.wait(), timeout=1)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    state = await runtime.get_state()
    result = next(
        message
        for message in state["messages"]
        if isinstance(message, ToolMessage)
    )
    assert "cancellation confirmation: confirmed cancelled" in str(
        result.content
    ).lower()
    assert "remote-123" in str(result.content)
    assert runtime.take_cancellation_notifications() == [
        (
            "Write",
            CancellationResult(
                CancellationStatus.CONFIRMED,
                task_id="remote-123",
                remote=True,
            ),
        )
    ]


@pytest.mark.asyncio
async def test_cancel_reconciliation_cannot_hold_the_foreground_turn() -> None:
    started = asyncio.Event()
    runtime = LangChainRuntimeAgent(
        model=_Model(),
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="bounded-cancel-reconciliation",
    )
    runtime._cancel_reconciliation_timeout = 0.01
    conversation = ConversationManager()
    conversation.add_user_message("start")

    async def blocked_graph(_conversation):
        started.set()
        await asyncio.Event().wait()
        if False:
            yield None

    async def blocked_reconciliation(_conversation) -> None:
        await asyncio.Event().wait()

    runtime._run_graph = blocked_graph  # type: ignore[method-assign]
    runtime._complete_cancelled_tool_calls = (  # type: ignore[method-assign]
        blocked_reconciliation
    )

    async def consume() -> list[object]:
        return [event async for event in runtime.run(conversation)]

    running = asyncio.create_task(consume())
    await asyncio.wait_for(started.wait(), timeout=1)
    running.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(running, timeout=0.2)


@pytest.mark.asyncio
async def test_permission_mode_change_applies_after_current_run_or_escape(
    tmp_path,
) -> None:
    class _TwoRunModel(_Model):
        async def ainvoke(self, messages, **kwargs):
            del messages, kwargs
            self.invocations += 1
            if self.invocations == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "first-write", "name": "Write", "args": {"value": 1}}
                    ],
                )
            if self.invocations == 3:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "second-write", "name": "Write", "args": {"value": 2}}
                    ],
                )
            return AIMessage(content=f"done:{self.invocations}")

    calls: list[int] = []
    registry = ToolRegistry()
    registry.register(_Tool(calls))
    checker = PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(tmp_path)),
        rule_engine=RuleEngine(),
        mode=PermissionMode.DEFAULT,
    )
    runtime = LangChainRuntimeAgent(
        model=_TwoRunModel(),
        registry=registry,
        protocol="anthropic",
        permission_checker=checker,
        checkpointer=InMemorySaver(),
        session_id="permission-run-snapshot",
        work_dir=str(tmp_path),
    )
    conversation = ConversationManager()
    conversation.add_user_message("first run")

    async for event in runtime.run(conversation):
        if isinstance(event, PermissionRequest):
            runtime.set_permission_mode(PermissionMode.PLAN)
            runtime.submit_interrupt_response(event.request_id, PermissionResponse.ALLOW)

    conversation.add_user_message("second run")
    second_events = [event async for event in runtime.run(conversation)]

    assert calls == [1]
    assert runtime.permission_mode is PermissionMode.PLAN
    assert not any(isinstance(event, PermissionRequest) for event in second_events)


def test_plan_path_is_registered_with_permission_checker(tmp_path) -> None:
    checker = _Checker()
    checker.mode = PermissionMode.PLAN
    checker.plan_file_path = ""
    runtime = LangChainRuntimeAgent(
        model=_Model(),
        registry=ToolRegistry(),
        protocol="anthropic",
        permission_checker=checker,  # type: ignore[arg-type]
        checkpointer=InMemorySaver(),
        work_dir=str(tmp_path),
    )

    announcement = "\n".join(
        str(message.content) for message in runtime._drain_model_notifications()
    )
    plan_path = runtime._get_plan_path()

    assert checker.plan_file_path == str(plan_path)
    assert f"Plan file: {plan_path}" in announcement
    assert "Plan mode" in announcement
    assert "Plan mode" not in runtime._system_prompt()


@pytest.mark.asyncio
async def test_model_receives_budgeted_tool_result_while_checkpoint_keeps_full_output(
    tmp_path,
) -> None:
    large_output = "x" * 60_000

    class _LargeResultTool(_Tool):
        async def execute(self, params: _Params) -> ToolResult:
            del params
            return ToolResult(large_output)

    class _CaptureModel(_Model):
        def __init__(self) -> None:
            super().__init__()
            self.second_tool_content = ""

        async def ainvoke(self, messages, **kwargs):
            del kwargs
            self.invocations += 1
            if self.invocations == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "large-call", "name": "Write", "args": {"value": 1}}
                    ],
                )
            self.second_tool_content = next(
                str(message.content)
                for message in messages
                if getattr(message, "type", "") == "tool"
                and message.tool_call_id == "large-call"
            )
            return AIMessage(content="finished")

    model = _CaptureModel()
    registry = ToolRegistry()
    registry.register(_LargeResultTool([]))
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        work_dir=str(tmp_path),
        session_id="tool-budget",
    )
    conversation = ConversationManager()
    conversation.add_user_message("produce a large result")

    events = [event async for event in runtime.run(conversation)]
    state = await runtime.get_state()

    assert not any(isinstance(event, ErrorEvent) for event in events)
    assert model.second_tool_content.startswith("<persisted-output>")
    assert len(model.second_tool_content) < len(large_output)
    checkpointed = next(
        str(message.content)
        for message in state["messages"]
        if getattr(message, "type", "") == "tool"
        and message.tool_call_id == "large-call"
    )
    assert checkpointed == large_output
    persisted = list(runtime.session_dir.glob("*.txt"))
    assert len(persisted) == 1
    assert persisted[0].read_text(encoding="utf-8") == large_output


@pytest.mark.asyncio
async def test_model_receives_aggregate_budget_across_parallel_tool_messages(
    tmp_path,
) -> None:
    medium_output = "x" * (AGGREGATE_CHAR_LIMIT // 5)

    class _MediumResultTool(_Tool):
        async def execute(self, params: _Params) -> ToolResult:
            return ToolResult(str(params.value) + medium_output)

    class _CaptureModel(_Model):
        def __init__(self) -> None:
            super().__init__()
            self.second_tool_total = 0

        async def ainvoke(self, messages, **kwargs):
            del kwargs
            self.invocations += 1
            if self.invocations == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": f"medium-{index}",
                            "name": "Write",
                            "args": {"value": index},
                        }
                        for index in range(6)
                    ],
                )
            self.second_tool_total = sum(
                len(str(message.content))
                for message in messages
                if getattr(message, "type", "") == "tool"
            )
            return AIMessage(content="finished")

    model = _CaptureModel()
    registry = ToolRegistry()
    registry.register(_MediumResultTool([]))
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        work_dir=str(tmp_path),
        session_id="aggregate-budget",
    )
    conversation = ConversationManager()
    conversation.add_user_message("produce several medium results")

    events = [event async for event in runtime.run(conversation)]

    assert not any(isinstance(event, ErrorEvent) for event in events)
    assert model.second_tool_total <= AGGREGATE_CHAR_LIMIT


@pytest.mark.asyncio
async def test_sqlite_checkpoint_file_is_private(tmp_path) -> None:
    checkpoint = tmp_path / "state.sqlite"
    checkpoint.touch(mode=0o644)
    runtime = LangChainRuntimeAgent(
        model=_Model(),
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpoint_path=checkpoint,
        work_dir=str(tmp_path),
    )

    await runtime._ensure_checkpointer()
    await runtime.close()

    assert stat.S_IMODE(checkpoint.stat().st_mode) == 0o600


@pytest.mark.asyncio
async def test_sqlite_checkpoint_refuses_symlink_without_touching_target(
    tmp_path,
) -> None:
    external = tmp_path / "external.sqlite"
    with sqlite3.connect(external) as connection:
        connection.execute("CREATE TABLE sentinel (value TEXT NOT NULL)")
        connection.execute("INSERT INTO sentinel VALUES ('untouched')")
    external.chmod(0o640)
    original_mode = stat.S_IMODE(external.stat().st_mode)

    project = tmp_path / "project"
    checkpoint_dir = project / ".birdcode"
    checkpoint_dir.mkdir(parents=True)
    checkpoint = checkpoint_dir / "langgraph-checkpoints.sqlite"
    checkpoint.symlink_to(external)
    runtime = LangChainRuntimeAgent(
        model=_Model(),
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpoint_path=checkpoint,
        work_dir=str(project),
    )
    error: OSError | None = None

    try:
        await runtime._ensure_checkpointer()
    except OSError as caught:
        error = caught
    finally:
        await runtime.close()

    with sqlite3.connect(external) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        rows = connection.execute("SELECT value FROM sentinel").fetchall()
    assert tables == {"sentinel"}
    assert rows == [("untouched",)]
    assert stat.S_IMODE(external.stat().st_mode) == original_mode
    assert error is not None
    assert "symbolic link" in str(error)


@pytest.mark.asyncio
async def test_sqlite_checkpoint_refuses_symlinked_parent_directory(
    tmp_path,
) -> None:
    external_dir = tmp_path / "external"
    external_dir.mkdir()
    project = tmp_path / "project"
    project.mkdir()
    (project / ".birdcode").symlink_to(external_dir, target_is_directory=True)
    checkpoint = project / ".birdcode" / "langgraph-checkpoints.sqlite"
    runtime = None
    with pytest.raises(OSError, match="link|reparse"):
        runtime = LangChainRuntimeAgent(
            model=_Model(),
            registry=ToolRegistry(),
            protocol="anthropic",
            checkpoint_path=checkpoint,
            work_dir=str(project),
        )
        try:
            await runtime._ensure_checkpointer()
        finally:
            await runtime.close()

    assert not (external_dir / "langgraph-checkpoints.sqlite").exists()


@pytest.mark.asyncio
async def test_sqlite_checkpoint_refuses_symlinked_ancestor_directory(
    tmp_path,
) -> None:
    external_dir = tmp_path / "external"
    nested_external = external_dir / "nested"
    nested_external.mkdir(parents=True)
    project = tmp_path / "project"
    project.mkdir()
    (project / "redirect").symlink_to(external_dir, target_is_directory=True)
    checkpoint = project / "redirect" / "nested" / "state.sqlite"
    runtime = LangChainRuntimeAgent(
        model=_Model(),
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpoint_path=checkpoint,
        work_dir=str(project),
    )

    try:
        with pytest.raises(OSError, match="symbolic link"):
            await runtime._ensure_checkpointer()
    finally:
        await runtime.close()

    assert not (nested_external / "state.sqlite").exists()


@pytest.mark.asyncio
async def test_turns_never_write_long_term_memory() -> None:
    """Memory is built from finished sessions, never during a turn."""

    class _AnswerModel(_Model):
        async def ainvoke(self, messages, **kwargs):
            del messages, kwargs
            return AIMessage(content="finished")

    class _ReadOnlyMemory:
        def load_prompt(self) -> str:
            return ""

        def __getattr__(self, name: str):
            raise AssertionError(f"turn touched long-term memory: {name}")

    runtime = LangChainRuntimeAgent(
        model=_AnswerModel(),
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="memory-extraction",
        memory_manager=_ReadOnlyMemory(),  # type: ignore[arg-type]
    )
    for turn in range(6):
        conversation = ConversationManager()
        conversation.add_user_message(f"turn {turn}")
        _ = [event async for event in runtime.run(conversation)]

    assert runtime._loop_count == 6


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_memory_citation_is_hidden_from_output_but_kept_in_history(streaming: bool) -> None:
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    reply = "测试用 make test。\n<memory-used>p12 u3</memory-used>"

    class _Streaming(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            del tools, kwargs
            return self

    class _Plain(_Model):
        async def ainvoke(self, messages, **kwargs):
            del messages, kwargs
            return AIMessage(content=reply)

    model = _Streaming(messages=iter([AIMessage(content=reply)])) if streaming else _Plain()
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id=f"citation-{streaming}",
    )
    conversation = ConversationManager()
    conversation.add_user_message("怎么跑测试")

    events = [event async for event in runtime.run(conversation)]

    shown = "".join(event.text for event in events if isinstance(event, StreamText))
    assert "make test" in shown
    assert "memory-used" not in shown and "p12" not in shown
    # The transcript keeps the tag; the memory pipeline counts it later.
    assert "<memory-used>p12 u3</memory-used>" in conversation.history[-1].content


@pytest.mark.asyncio
async def test_replace_session_resets_session_scoped_runtime_state(tmp_path) -> None:
    checker = _Checker()
    checker.mode = PermissionMode.PLAN
    runtime = LangChainRuntimeAgent(
        model=_Model(),
        registry=ToolRegistry(),
        protocol="anthropic",
        permission_checker=checker,  # type: ignore[arg-type]
        checkpointer=InMemorySaver(),
        work_dir=str(tmp_path),
        session_id="old-session",
    )
    old_plan = runtime._get_plan_path()
    runtime.total_input_tokens = 100
    runtime.total_output_tokens = 20
    runtime._loop_count = 4
    runtime.recovery_state.record_file_read("secret.txt", "old session")
    runtime._current_conversation = ConversationManager()
    runtime._conversation = ConversationManager()
    runtime._fork_conversation = ConversationManager()

    await runtime.replace_session(
        "new-session", input_tokens=7, output_tokens=3
    )

    assert runtime._get_plan_path() != old_plan
    assert runtime._get_plan_path().name == "plan-new-session.md"
    assert checker.plan_file_path == str(runtime._get_plan_path())
    assert runtime.total_input_tokens == 7
    assert runtime.total_output_tokens == 3
    assert runtime._loop_count == 0
    assert runtime.recovery_state.snapshot_files(5) == []
    assert runtime._current_conversation is None
    assert runtime._conversation is None
    assert runtime._fork_conversation is None


@pytest.mark.asyncio
async def test_dont_ask_skips_untrusted_hook_without_persisting_session_denial() -> None:
    class _Action:
        command = "echo test"
        message = ""
        url = ""
        type = "command"

    class _Hook:
        id = "untrusted-hook"
        event = "startup"
        action = _Action()

    class _HookEngine:
        def __init__(self) -> None:
            self.denied: list[str] = []

        def set_permission_mode(self, mode) -> None:
            self.mode = mode

        def set_execution_boundary(self, **kwargs) -> None:
            del kwargs

        def pending_authorizations(self):
            return [_Hook()]

        def deny_for_session(self, hook_id: str) -> None:
            self.denied.append(hook_id)

    hooks = _HookEngine()
    runtime = LangChainRuntimeAgent(
        model=_Model(),
        registry=ToolRegistry(),
        protocol="anthropic",
        hook_engine=hooks,  # type: ignore[arg-type]
        checkpointer=InMemorySaver(),
    )
    runtime.set_permission_mode(PermissionMode.DONT_ASK)

    requests = [request async for request in runtime._authorize_hooks(interactive=True)]

    assert requests == []
    assert hooks.denied == []


@pytest.mark.asyncio
async def test_failed_model_call_does_not_resubmit_checkpointed_history() -> None:
    class _FailAfterToolModel(_Model):
        async def ainvoke(self, messages, **kwargs):
            del messages, kwargs
            self.invocations += 1
            if self.invocations == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "call-1", "name": "Write", "args": {"value": 1}}
                    ],
                )
            if self.invocations == 2:
                raise RuntimeError("simulated model failure")
            return AIMessage(content="recovered")

    registry = ToolRegistry()
    registry.register(_Tool([]))
    runtime = LangChainRuntimeAgent(
        model=_FailAfterToolModel(),
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="failed-model-history",
    )
    conversation = ConversationManager()
    conversation.add_user_message("first")

    first_events = [event async for event in runtime.run(conversation)]
    assert any(isinstance(event, ErrorEvent) for event in first_events)

    conversation.add_user_message("second")
    second_events = [event async for event in runtime.run(conversation)]
    assert not any(isinstance(event, ErrorEvent) for event in second_events)
    state = await runtime.get_state()

    assert [
        message.content
        for message in state["messages"]
        if getattr(message, "type", "") == "human"
    ] == ["first", "second"]
    assert [
        call["id"]
        for message in state["messages"]
        if getattr(message, "type", "") == "ai"
        for call in message.tool_calls
    ] == ["call-1"]
    assert [
        message.tool_call_id
        for message in state["messages"]
        if getattr(message, "type", "") == "tool"
    ] == ["call-1"]


def _system_text(messages: Any) -> str:
    return "\n".join(
        str(message.content)
        for message in messages
        if isinstance(message, SystemMessage)
    )


def _human_texts(messages: Any) -> list[str]:
    return [
        str(message.content)
        for message in messages
        if isinstance(message, HumanMessage)
    ]


class _RecordingModel(_Model):
    """Records every model call: (system prompt, non-system messages)."""

    def __init__(self, replies: list[AIMessage] | None = None) -> None:
        super().__init__()
        self.calls: list[tuple[str, list[Any]]] = []
        self.replies = list(replies or [])

    async def ainvoke(self, messages, **kwargs):
        del kwargs
        self.invocations += 1
        self.calls.append(
            (
                _system_text(messages),
                [m for m in messages if not isinstance(m, SystemMessage)],
            )
        )
        if self.replies:
            return self.replies.pop(0)
        return AIMessage(content="done")


@pytest.mark.asyncio
async def test_skill_activated_by_a_tool_is_appended_not_pinned_to_system() -> None:
    sentinel = "ACTIVE_SKILL_SOP_SENTINEL"

    class _ActivateParams(BaseModel):
        pass

    class _ActivateSkill(Tool):
        name = "ActivateSkill"
        description = "activate a test skill"
        params_model = _ActivateParams
        category = "read"

        def __init__(self) -> None:
            self.runtime: LangChainRuntimeAgent | None = None

        async def execute(self, params: BaseModel) -> ToolResult:
            assert isinstance(params, _ActivateParams)
            assert self.runtime is not None
            self.runtime.activate_skill("review-skill", sentinel)
            return ToolResult("activated")

    tool = _ActivateSkill()
    model = _RecordingModel(
        [
            AIMessage(
                content="",
                tool_calls=[{"id": "activate", "name": "ActivateSkill", "args": {}}],
            )
        ]
    )
    registry = ToolRegistry()
    registry.register(tool)
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="dynamic-skill-prompt",
    )
    tool.runtime = runtime
    conversation = ConversationManager()
    conversation.add_user_message("activate the skill")

    events = [event async for event in runtime.run(conversation)]

    assert not any(isinstance(event, ErrorEvent) for event in events)
    (first_system, _), (second_system, second_messages) = model.calls
    assert second_system == first_system
    assert sentinel not in second_system
    assert isinstance(second_messages[-2], ToolMessage)
    assert isinstance(second_messages[-1], HumanMessage)
    assert sentinel in str(second_messages[-1].content)
    assert any(sentinel in m.content for m in conversation.history)
    assert [r.name for r in runtime.recovery_state.snapshot_skills()] == [
        "review-skill"
    ]


@pytest.mark.asyncio
async def test_skill_invoked_before_a_turn_follows_the_user_message() -> None:
    sentinel = "SLASH_SKILL_SOP_SENTINEL"
    model = _RecordingModel()
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="slash-skill",
    )
    runtime.activate_skill("commit", sentinel)
    conversation = ConversationManager()
    conversation.add_user_message("/commit")

    events = [event async for event in runtime.run(conversation)]

    assert not any(isinstance(event, ErrorEvent) for event in events)
    system, messages = model.calls[0]
    assert sentinel not in system
    assert _human_texts(messages)[0] == "/commit"
    assert sentinel in _human_texts(messages)[1]


def test_clearing_skills_drops_pending_skill_content() -> None:
    model = _RecordingModel()
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="clear-skill",
    )
    runtime.activate_skill("commit", "SOP")
    runtime.clear_active_skills()

    assert runtime._drain_model_notifications() == []


@pytest.mark.asyncio
async def test_pending_hook_prompt_is_appended_once_and_kept() -> None:
    sentinel = "TURN_END_HOOK_PROMPT_SENTINEL"
    hooks = HookEngine(authorization_required=False)
    hooks._prompt_messages.append(sentinel)
    model = _RecordingModel(
        [
            AIMessage(
                content="",
                tool_calls=[{"id": "call-1", "name": "Echo", "args": {}}],
            )
        ]
    )

    class _EchoParams(BaseModel):
        pass

    class _Echo(Tool):
        name = "Echo"
        description = "echo"
        params_model = _EchoParams
        category = "read"

        async def execute(self, params: BaseModel) -> ToolResult:
            return ToolResult("echo")

    registry = ToolRegistry()
    registry.register(_Echo())
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        hook_engine=hooks,
        checkpointer=InMemorySaver(),
        session_id="pending-hook-prompt",
    )
    conversation = ConversationManager()
    conversation.add_user_message("use the pending hook guidance")

    events = [event async for event in runtime.run(conversation)]

    assert not any(isinstance(event, ErrorEvent) for event in events)
    (first_system, first_messages), (second_system, second_messages) = model.calls
    assert second_system == first_system
    assert sentinel not in first_system
    assert sum(sentinel in text for text in _human_texts(first_messages)) == 1
    assert sum(sentinel in text for text in _human_texts(second_messages)) == 1
    assert hooks.get_prompt_messages() == []


@pytest.mark.asyncio
async def test_pre_send_hook_prompt_reaches_the_same_model_call() -> None:
    sentinel = "PRE_SEND_HOOK_PROMPT_SENTINEL"

    class _PreSendPromptHooks(HookEngine):
        async def run_hooks(self, event, ctx, *, force_sync=False):
            if event == "pre_send" and sentinel not in self._prompt_messages:
                self._prompt_messages.append(sentinel)
            await super().run_hooks(event, ctx, force_sync=force_sync)

    model = _RecordingModel()
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=ToolRegistry(),
        protocol="anthropic",
        hook_engine=_PreSendPromptHooks(authorization_required=False),
        checkpointer=InMemorySaver(),
        session_id="pre-send-hook-prompt",
    )
    conversation = ConversationManager()
    conversation.add_user_message("hello")

    events = [event async for event in runtime.run(conversation)]

    assert not any(isinstance(event, ErrorEvent) for event in events)
    system, messages = model.calls[0]
    assert sentinel not in system
    assert any(sentinel in text for text in _human_texts(messages))


@pytest.mark.asyncio
async def test_usage_before_approval_interrupt_is_counted() -> None:
    class _UsageModel(_Model):
        async def ainvoke(self, messages, **kwargs):
            del messages, kwargs
            self.invocations += 1
            if self.invocations == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "call-1", "name": "Write", "args": {"value": 2}}
                    ],
                    usage_metadata=_usage(),
                )
            return AIMessage(content="done", usage_metadata=_usage())

    registry = ToolRegistry()
    registry.register(_Tool([]))
    runtime = LangChainRuntimeAgent(
        model=_UsageModel(),
        registry=registry,
        protocol="anthropic",
        permission_checker=_Checker(),  # type: ignore[arg-type]
        checkpointer=InMemorySaver(),
        session_id="approval-usage",
    )
    conversation = ConversationManager()
    conversation.add_user_message("write two")

    events = []
    async for event in runtime.run(conversation):
        events.append(event)
        if isinstance(event, PermissionRequest):
            runtime.submit_interrupt_response(event.request_id, "allow")

    assert runtime.total_input_tokens == 200
    assert runtime.total_output_tokens == 20
    assert [
        (event.input_tokens, event.output_tokens)
        for event in events
        if isinstance(event, UsageEvent)
    ] == [(100, 10), (200, 20)]


@pytest.mark.asyncio
async def test_sqlite_checkpoint_restores_session_without_jsonl(tmp_path) -> None:
    class _AnswerModel(_Model):
        async def ainvoke(self, messages, **kwargs):
            del messages, kwargs
            return AIMessage(content="persisted answer")

    checkpoint = tmp_path / "state.sqlite"
    first = LangChainRuntimeAgent(
        model=_AnswerModel(),
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpoint_path=checkpoint,
        work_dir=str(tmp_path),
        session_id="persistent-session",
    )
    conversation = ConversationManager()
    conversation.add_user_message("remember this")
    _ = [event async for event in first.run(conversation)]
    await first.close()

    second = LangChainRuntimeAgent(
        model=_AnswerModel(),
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpoint_path=checkpoint,
        work_dir=str(tmp_path),
        session_id="persistent-session",
    )
    restored = await second.restore_conversation()
    await second.close()

    assert [message.content for message in restored.history] == [
        "remember this",
        "persisted answer",
    ]
    assert not list((tmp_path / ".birdcode" / "sessions").glob("*.jsonl"))


@pytest.mark.asyncio
async def test_restore_conversation_keeps_parallel_tool_results_independent() -> None:
    runtime = LangChainRuntimeAgent(
        model=_Model(),
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="parallel-tool-restore",
    )
    checkpoint_messages = [
        HumanMessage(content="run both tools"),
        AIMessage(
            content="",
            tool_calls=[
                {"id": "parallel-1", "name": "Write", "args": {"value": 1}},
                {"id": "parallel-2", "name": "Write", "args": {"value": 2}},
            ],
        ),
        ToolMessage(content="wrote:1", tool_call_id="parallel-1"),
        ToolMessage(content="wrote:2", tool_call_id="parallel-2"),
        AIMessage(content="both tools finished"),
        HumanMessage(content="request after the tools"),
    ]

    async def get_state() -> dict[str, list[object]]:
        return {"messages": checkpoint_messages}

    runtime.get_state = get_state  # type: ignore[method-assign]

    restored = await runtime.restore_conversation()

    tool_result_messages = [message for message in restored.history if message.tool_results]
    assert len(tool_result_messages) == 2
    assert [message.tool_results[0].tool_use_id for message in tool_result_messages] == [
        "parallel-1",
        "parallel-2",
    ]
    assert all(len(message.tool_results) == 1 for message in tool_result_messages)
    assert restored.history[5].content == "request after the tools"


@pytest.mark.asyncio
async def test_parallel_tool_history_matches_after_restore_and_rewind() -> None:
    class _ReadTool(_Tool):
        category = "read"

    class _ParallelModel(_Model):
        async def ainvoke(self, messages, **kwargs):
            del kwargs
            self.invocations += 1
            if self.invocations == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "parallel-a", "name": "Write", "args": {"value": 1}},
                        {"id": "parallel-b", "name": "Write", "args": {"value": 2}},
                    ],
                )
            if self.invocations == 2:
                tool_ids = [
                    str(message.tool_call_id)
                    for message in messages
                    if isinstance(message, ToolMessage)
                ]
                assert tool_ids[-2:] == ["parallel-a", "parallel-b"]
                return AIMessage(content="both tools finished")
            return AIMessage(content="follow-up finished")

    calls: list[int] = []
    registry = ToolRegistry()
    registry.register(_ReadTool(calls))
    runtime = LangChainRuntimeAgent(
        model=_ParallelModel(),
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="parallel-tool-history",
    )
    live = ConversationManager()
    live.add_user_message("run both tools")
    _ = [event async for event in runtime.run(live)]
    first_turn_length = len(live.history)
    live.add_user_message("request after the tools")
    _ = [event async for event in runtime.run(live)]

    restored = await runtime.restore_conversation()

    assert calls == [1, 2]
    assert [
        (message.role, message.content, [r.tool_use_id for r in message.tool_results])
        for message in restored.history
    ] == [
        (message.role, message.content, [r.tool_use_id for r in message.tool_results])
        for message in live.history
    ]
    assert [message.message_id for message in restored.history] == [
        message.message_id for message in live.history
    ]
    tool_result_messages = [
        message for message in restored.history if message.tool_results
    ]
    assert len(tool_result_messages) == 2
    assert all(len(message.tool_results) == 1 for message in tool_result_messages)

    await runtime.rewind_conversation(restored, first_turn_length)
    rewound = await runtime.restore_conversation()

    assert [
        (message.role, message.content, [r.tool_use_id for r in message.tool_results])
        for message in rewound.history
    ] == [
        (message.role, message.content, [r.tool_use_id for r in message.tool_results])
        for message in live.history[:first_turn_length]
    ]
    await runtime.close()


@pytest.mark.asyncio
async def test_sqlite_restart_recovers_pending_approval_before_new_message(
    tmp_path,
) -> None:
    class _RestartModel(_Model):
        def __init__(self) -> None:
            super().__init__()
            self.seen_messages: list[list[tuple[str, str]]] = []

        async def ainvoke(self, messages, **kwargs):
            del kwargs
            self.invocations += 1
            visible = [
                (message.type, str(message.content))
                for message in messages
                if message.type != "system"
            ]
            self.seen_messages.append(visible)
            if any(
                isinstance(message, ToolMessage)
                and message.tool_call_id == "restart-call"
                for message in messages
            ):
                if any(
                    message.type == "human" and message.content == "new request"
                    for message in messages
                ):
                    return AIMessage(content="new request answered")
                return AIMessage(content="old request cancelled")
            if any(
                message.type == "human" and message.content == "new request"
                for message in messages
            ):
                return AIMessage(content="new request answered")
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "restart-call",
                        "name": "Write",
                        "args": {"value": 7},
                    }
                ],
            )

    checkpoint = tmp_path / "state.sqlite"
    first_calls: list[int] = []
    first_registry = ToolRegistry()
    first_registry.register(_Tool(first_calls))
    first = LangChainRuntimeAgent(
        model=_RestartModel(),
        registry=first_registry,
        protocol="anthropic",
        permission_checker=_Checker(),  # type: ignore[arg-type]
        checkpoint_path=checkpoint,
        work_dir=str(tmp_path),
        session_id="interrupted-session",
    )
    original = ConversationManager()
    original.add_user_message("original request")
    first_stream = first.run(original)
    async for event in first_stream:
        if isinstance(event, PermissionRequest):
            break
    await first_stream.aclose()
    await first.close()

    second_calls: list[int] = []
    second_model = _RestartModel()
    second_registry = ToolRegistry()
    second_registry.register(_Tool(second_calls))
    second = LangChainRuntimeAgent(
        model=second_model,
        registry=second_registry,
        protocol="anthropic",
        permission_checker=_Checker(),  # type: ignore[arg-type]
        checkpoint_path=checkpoint,
        work_dir=str(tmp_path),
        session_id="interrupted-session",
    )
    restored = await second.restore_conversation()
    restored.add_user_message("new request")

    events = []
    second_stream = second.run(restored)
    async for event in second_stream:
        events.append(event)
        if isinstance(event, PermissionRequest):
            state_while_waiting = await second.get_state()
            assert [
                message.content
                for message in state_while_waiting["messages"]
                if message.type == "human"
            ] == ["original request"]
            second.submit_interrupt_response(event.request_id, PermissionResponse.DENY)
    await second.close()

    assert second_calls == []
    assert any(isinstance(event, PermissionRequest) for event in events)
    tool_result = next(
        message
        for message in restored.history
        if message.tool_results
        and message.tool_results[0].tool_use_id == "restart-call"
    )
    assert tool_result.tool_results[0].is_error is True
    assert "cancelled" in tool_result.tool_results[0].content.lower()
    assert [
        content
        for role, content in second_model.seen_messages[0]
        if role == "human"
    ] == ["original request"]
    assert [
        message.content
        for message in restored.history
        if message.role == "user" and not message.tool_results
    ] == ["original request", "new request"]
    assert "new request answered" in [
        message.content for message in restored.history if message.role == "assistant"
    ]


async def _save_pending_approval(checkpointer: InMemorySaver, session_id: str) -> None:
    registry = ToolRegistry()
    registry.register(_Tool([]))
    runtime = LangChainRuntimeAgent(
        model=_Model(),
        registry=registry,
        protocol="anthropic",
        permission_checker=_Checker(),  # type: ignore[arg-type]
        checkpointer=checkpointer,
        session_id=session_id,
    )
    conversation = ConversationManager()
    conversation.add_user_message("original request")
    stream = runtime.run(conversation)
    async for event in stream:
        if isinstance(event, PermissionRequest):
            break
    await stream.aclose()


@pytest.mark.asyncio
async def test_failed_approval_resume_restores_deferred_user_input() -> None:
    class _ResumeFailureModel(_Model):
        async def ainvoke(self, messages, **kwargs):
            del messages, kwargs
            raise RuntimeError("resume model failed")

    checkpointer = InMemorySaver()
    session_id = "failed-resume-keeps-input"
    await _save_pending_approval(checkpointer, session_id)
    registry = ToolRegistry()
    registry.register(_Tool([]))
    runtime = LangChainRuntimeAgent(
        model=_ResumeFailureModel(),
        registry=registry,
        protocol="anthropic",
        permission_checker=_Checker(),  # type: ignore[arg-type]
        checkpointer=checkpointer,
        session_id=session_id,
    )
    restored = await runtime.restore_conversation()
    restored.add_user_message("new request after restart")

    events = []
    async for event in runtime.run(restored):
        events.append(event)
        if isinstance(event, PermissionRequest):
            runtime.submit_interrupt_response(event.request_id, PermissionResponse.DENY)

    assert any(isinstance(event, ErrorEvent) for event in events)
    assert [
        message.content
        for message in restored.history
        if message.role == "user" and not message.tool_results
    ] == ["original request", "new request after restart"]


@pytest.mark.asyncio
async def test_cancelled_approval_resume_restores_deferred_user_input() -> None:
    checkpointer = InMemorySaver()
    session_id = "cancelled-resume-keeps-input"
    await _save_pending_approval(checkpointer, session_id)
    registry = ToolRegistry()
    registry.register(_Tool([]))
    runtime = LangChainRuntimeAgent(
        model=_Model(),
        registry=registry,
        protocol="anthropic",
        permission_checker=_Checker(),  # type: ignore[arg-type]
        checkpointer=checkpointer,
        session_id=session_id,
    )
    restored = await runtime.restore_conversation()
    restored.add_user_message("new request before cancellation")

    stream = runtime.run(restored)
    async for event in stream:
        if isinstance(event, PermissionRequest):
            break
    await stream.aclose()

    assert [
        message.content
        for message in restored.history
        if message.role == "user" and not message.tool_results
    ] == ["original request", "new request before cancellation"]


def test_inconsistent_checkpoint_is_rejected_without_logging_interrupt_payload(
    caplog,
) -> None:
    runtime = LangChainRuntimeAgent(
        model=_Model(),
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="broken-session",
    )
    snapshot = SimpleNamespace(
        next=(),
        interrupts=(
            SimpleNamespace(
                id="interrupt-1",
                value={"request_id": "call-1", "secret": "must-not-be-logged"},
            ),
        ),
    )

    with pytest.raises(RuntimeError, match="checkpoint"):
        runtime._pending_snapshot_interrupts(snapshot)

    assert "broken-session" in caplog.text
    assert "interrupt_count=1" in caplog.text
    assert "must-not-be-logged" not in caplog.text


@pytest.mark.asyncio
async def test_rewind_conversation_replaces_checkpoint_head() -> None:
    class _AnswerModel(_Model):
        async def ainvoke(self, messages, **kwargs):
            del messages, kwargs
            self.invocations += 1
            return AIMessage(content=f"answer-{self.invocations}")

    runtime = LangChainRuntimeAgent(
        model=_AnswerModel(),
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="rewind-session",
    )
    conversation = ConversationManager()
    conversation.add_user_message("first")
    _ = [event async for event in runtime.run(conversation)]
    first_turn_length = len(conversation.history)
    conversation.add_user_message("second")
    _ = [event async for event in runtime.run(conversation)]

    await runtime.rewind_conversation(conversation, first_turn_length)

    restored = await runtime.restore_conversation()
    assert [message.content for message in restored.history] == ["first", "answer-1"]
    assert [message.content for message in conversation.history] == ["first", "answer-1"]


def _rewind_runtime(session_id: str, replies: list[AIMessage] | None = None):
    return LangChainRuntimeAgent(
        model=_RecordingModel(replies),
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id=session_id,
    )


async def _say(runtime: LangChainRuntimeAgent, conversation, text: str) -> None:
    conversation.add_user_message(text)
    _ = [event async for event in runtime.run(conversation)]


async def _checkpoint_messages(runtime: LangChainRuntimeAgent) -> list[Any]:
    graph = await runtime._ensure_graph()
    snapshot = await graph.aget_state(runtime._config())
    return list(snapshot.values.get("messages", []))


def _index_of(conversation: ConversationManager, text: str) -> int:
    return next(
        index
        for index, message in enumerate(conversation.history)
        if message.role == "user" and message.content == text
    )


@pytest.mark.asyncio
async def test_rewind_keeps_the_original_checkpoint_messages() -> None:
    from birdcode.langgraph_runtime.state import RUNTIME_NOTIFICATION_MESSAGE_KEY

    ordered = [
        {"type": "text", "text": "before"},
        {"type": "thinking", "thinking": "plan", "signature": "sig-1"},
        {"type": "text", "text": "after"},
    ]
    runtime = _rewind_runtime(
        "rewind-keeps-objects",
        [AIMessage(content=ordered), AIMessage(content="answer-2")],
    )
    runtime.permission_mode = PermissionMode.PLAN
    conversation = ConversationManager()
    await _say(runtime, conversation, "first")
    await _say(runtime, conversation, "second")
    before = await _checkpoint_messages(runtime)
    cut = next(
        i for i, m in enumerate(before)
        if isinstance(m, HumanMessage) and m.content == "second"
    )

    await runtime.rewind_conversation(conversation, _index_of(conversation, "second"))

    after = await _checkpoint_messages(runtime)
    assert after == before[:cut]
    assert after[-1].content == ordered
    assert any(
        m.additional_kwargs.get(RUNTIME_NOTIFICATION_MESSAGE_KEY) for m in after
    )
    assert conversation.history[-1].content == "beforeafter"
    await runtime.close()


@pytest.mark.asyncio
async def test_rewind_past_plan_entry_reannounces_plan_mode() -> None:
    runtime = _rewind_runtime("rewind-plan-entry")
    conversation = ConversationManager()
    await _say(runtime, conversation, "first")
    runtime.permission_mode = PermissionMode.PLAN
    await _say(runtime, conversation, "second")

    await runtime.rewind_conversation(conversation, _index_of(conversation, "second"))

    again = runtime._drain_model_notifications()
    assert len(again) == 1
    assert "Plan mode is active" in str(again[0].content)
    await runtime.close()


@pytest.mark.asyncio
async def test_rewind_past_plan_exit_reannounces_the_exit() -> None:
    runtime = _rewind_runtime("rewind-plan-exit")
    runtime.permission_mode = PermissionMode.PLAN
    conversation = ConversationManager()
    await _say(runtime, conversation, "first")
    runtime.permission_mode = PermissionMode.DEFAULT
    await _say(runtime, conversation, "second")

    await runtime.rewind_conversation(conversation, _index_of(conversation, "second"))

    again = runtime._drain_model_notifications()
    assert len(again) == 1
    assert "Plan mode has ended" in str(again[0].content)
    await runtime.close()


@pytest.mark.asyncio
async def test_rewind_keeping_the_plan_entry_does_not_repeat_it() -> None:
    runtime = _rewind_runtime("rewind-plan-kept")
    runtime.permission_mode = PermissionMode.PLAN
    conversation = ConversationManager()
    await _say(runtime, conversation, "first")
    await _say(runtime, conversation, "second")

    await runtime.rewind_conversation(conversation, _index_of(conversation, "second"))

    assert runtime._drain_model_notifications() == []
    await runtime.close()


@pytest.mark.asyncio
async def test_rewind_falls_back_to_conversion_when_the_request_is_missing() -> None:
    runtime = _rewind_runtime("rewind-fallback")
    runtime.permission_mode = PermissionMode.PLAN
    conversation = ConversationManager()
    await _say(runtime, conversation, "first")
    detached = ConversationManager()
    detached.add_user_message("first")
    detached.add_assistant_message("done")
    detached.add_user_message("not in the checkpoint")

    await runtime.rewind_conversation(detached, 2)

    after = await _checkpoint_messages(runtime)
    assert [m.text for m in after] == ["first", "done"]
    again = runtime._drain_model_notifications()
    assert len(again) == 1
    assert "Plan mode is active" in str(again[0].content)
    await runtime.close()


@pytest.mark.asyncio
async def test_run_auto_compacts_and_persists_compacted_history(monkeypatch) -> None:
    class _AnswerModel(_Model):
        async def ainvoke(self, messages, **kwargs):
            del messages, kwargs
            return AIMessage(content="finished")

    async def compact(conversation, *args, **kwargs):
        del args, kwargs
        original = list(conversation.history)
        conversation.replace_history([original[-1]])
        return CompactEvent(
            before_tokens=190_000,
            boundary=CompactBoundary(summary="old turns", keep=list(conversation.history)),
        )

    monkeypatch.setattr("birdcode.langgraph_runtime.agent.auto_compact", compact)
    runtime = LangChainRuntimeAgent(
        model=_AnswerModel(),
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="compact-session",
    )
    conversation = ConversationManager()
    conversation.add_user_message("discarded")
    conversation.add_user_message("kept")

    events = [event async for event in runtime.run(conversation)]
    restored = await runtime.restore_conversation()

    assert any(isinstance(event, CompactNotification) for event in events)
    assert [
        message.content
        for message in restored.history
        if message.role == "user"
    ] == ["kept"]


@pytest.mark.asyncio
async def test_run_auto_compacts_before_later_model_call_in_same_graph_run(
    tmp_path,
) -> None:
    class _LoopModel(_Model):
        def __init__(self) -> None:
            super().__init__()
            self.requests: list[list[str]] = []
            self.summary_calls = 0

        async def ainvoke(self, messages, **kwargs):
            del kwargs
            if any("生成结构化摘要" in str(message.content) for message in messages):
                # Compaction uses the same model as the agent loop.
                self.summary_calls += 1
                return AIMessage(
                    content="<summary>MID-RUN SUMMARY</summary>",
                    response_metadata={"stop_reason": "end_turn"},
                )
            self.invocations += 1
            self.requests.append([str(message.content) for message in messages])
            if self.invocations == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "compact-call", "name": "Write", "args": {"value": 3}}
                    ],
                    usage_metadata=_usage(input_tokens=8_000, output_tokens=100),
                )
            return AIMessage(
                content="finished after compact",
                usage_metadata=_usage(input_tokens=2_000, output_tokens=50),
            )

    calls: list[int] = []
    registry = ToolRegistry()
    registry.register(_Tool(calls))
    model = _LoopModel()
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        context_window=40_000,
        checkpointer=InMemorySaver(),
        session_id="mid-run-compact",
        work_dir=str(tmp_path),
    )
    conversation = ConversationManager()
    for index in range(8):
        conversation.history.extend(
            [
                Message(role="user", content=f"OLD_USER_{index}_" + "u" * 1_000),
                Message(
                    role="assistant",
                    content=f"OLD_ASSISTANT_{index}_" + "a" * 1_000,
                ),
            ]
        )
    conversation.add_user_message("perform the tool loop")

    events = [event async for event in runtime.run(conversation)]
    state = await runtime.get_state()
    restored = await runtime.restore_conversation()

    assert calls == [3]
    assert model.invocations == 2
    assert model.summary_calls == 1
    assert any(isinstance(event, CompactNotification) for event in events)
    assert any("MID-RUN SUMMARY" in item for item in model.requests[1])
    # 被摘要的旧轮次不再原样出现；用户原话由程序保留在摘要消息里。
    assert not any("OLD_ASSISTANT_0" in item for item in model.requests[1])
    assert not any(
        "OLD_ASSISTANT_0" in str(message.content) for message in state["messages"]
    )
    summary_items = [item for item in model.requests[1] if "MID-RUN SUMMARY" in item]
    assert len(summary_items) == 1 and "OLD_USER_0_" in summary_items[0]
    assert [message.content for message in conversation.history] == [
        message.content for message in restored.history
    ]


@pytest.mark.asyncio
async def test_max_iterations_counts_model_calls_instead_of_graph_steps() -> None:
    class _InfiniteToolModel(_Model):
        async def ainvoke(self, messages, **kwargs):
            del messages, kwargs
            self.invocations += 1
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"limit-call-{self.invocations}",
                        "name": "Write",
                        "args": {"value": self.invocations},
                    }
                ],
            )

    calls: list[int] = []
    registry = ToolRegistry()
    registry.register(_Tool(calls))
    model = _InfiniteToolModel()
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        max_iterations=50,
        checkpointer=InMemorySaver(),
        session_id="model-call-limit",
    )
    conversation = ConversationManager()
    conversation.add_user_message("keep using the tool")

    events = [event async for event in runtime.run(conversation)]

    errors = [event for event in events if isinstance(event, ErrorEvent)]
    # 50 counted calls, then one tool-free wrap-up whose tool call never runs.
    assert model.invocations == 51
    assert calls == list(range(1, 51))
    assert len(errors) == 1
    assert errors[0].message.startswith("Agent reached maximum iterations (50 model calls)\n")
    state = await runtime.get_state()
    assert state["model_call_count"] == 51


@pytest.mark.asyncio
async def test_max_tokens_recovery_does_not_reset_model_call_limit() -> None:
    class _AlwaysMaxTokensModel(_Model):
        async def ainvoke(self, messages, **kwargs):
            del messages, kwargs
            self.invocations += 1
            return AIMessage(
                content="partial",
                response_metadata={"stop_reason": "max_tokens"},
            )

    model = _AlwaysMaxTokensModel()
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=ToolRegistry(),
        protocol="anthropic",
        max_iterations=1,
        checkpointer=InMemorySaver(),
        session_id="max-token-model-call-limit",
    )
    conversation = ConversationManager()
    conversation.add_user_message("write a long answer")

    events = [event async for event in runtime.run(conversation)]

    # The limit allows one call plus the wrap-up; a further continuation is refused.
    assert model.invocations == 2
    messages = [event.message for event in events if isinstance(event, ErrorEvent)]
    assert len(messages) == 1
    assert messages[0].startswith("Agent reached maximum iterations (1 model calls)\n")


@pytest.mark.asyncio
async def test_model_call_limit_resets_for_each_new_user_request() -> None:
    class _AnswerModel(_Model):
        async def ainvoke(self, messages, **kwargs):
            del messages, kwargs
            self.invocations += 1
            return AIMessage(content=f"answer-{self.invocations}")

    model = _AnswerModel()
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=ToolRegistry(),
        protocol="anthropic",
        max_iterations=1,
        checkpointer=InMemorySaver(),
        session_id="reset-model-call-limit",
    )
    conversation = ConversationManager()
    conversation.add_user_message("first")
    first_events = [event async for event in runtime.run(conversation)]
    conversation.add_user_message("second")
    second_events = [event async for event in runtime.run(conversation)]

    assert model.invocations == 2
    assert not any(isinstance(event, ErrorEvent) for event in first_events)
    assert not any(isinstance(event, ErrorEvent) for event in second_events)
    state = await runtime.get_state()
    assert state["model_call_count"] == 1


@pytest.mark.asyncio
async def test_run_recovers_from_max_tokens_with_larger_output_limit() -> None:
    class _MaxTokensModel(_Model):
        def __init__(self) -> None:
            super().__init__()
            self.max_tokens = 1024
            self.bound_limits: list[int | None] = []

        def bind(self, **kwargs):
            self.bound_limits.append(kwargs.get("max_tokens"))
            return self

        async def ainvoke(self, messages, **kwargs):
            del messages, kwargs
            self.invocations += 1
            if self.invocations == 1:
                return AIMessage(
                    content="partial",
                    response_metadata={"stop_reason": "max_tokens"},
                )
            return AIMessage(content="done")

    model = _MaxTokensModel()
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="max-token-session",
    )
    conversation = ConversationManager()
    conversation.add_user_message("write a long answer")

    events = [event async for event in runtime.run(conversation)]

    assert model.invocations == 2
    # 只有续写这一次请求使用更高的上限，模型自身的配置保持不变。
    assert model.bound_limits == [None, 64_000]
    assert model.max_tokens == 1024
    assert any(isinstance(event, RetryEvent) for event in events)
    assert "done" in [message.content for message in conversation.history]


@pytest.mark.asyncio
async def test_run_recovers_from_openai_incomplete_max_output_tokens() -> None:
    class _IncompleteOpenAIModel(_Model):
        def __init__(self) -> None:
            super().__init__()
            self.max_tokens = 1024
            self.bound_limits: list[int | None] = []

        def bind(self, **kwargs):
            self.bound_limits.append(kwargs.get("max_tokens"))
            return self

        async def ainvoke(self, messages, **kwargs):
            del messages, kwargs
            self.invocations += 1
            if self.invocations == 1:
                return AIMessage(
                    content="partial",
                    response_metadata={
                        "status": "incomplete",
                        "incomplete_details": {"reason": "max_output_tokens"},
                    },
                )
            return AIMessage(content="done")

    model = _IncompleteOpenAIModel()
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=ToolRegistry(),
        protocol="openai",
        checkpointer=InMemorySaver(),
        session_id="openai-incomplete-max-token-session",
    )
    conversation = ConversationManager()
    conversation.add_user_message("write a long answer")

    events = [event async for event in runtime.run(conversation)]

    assert model.invocations == 2
    # 只有续写这一次请求使用更高的上限，模型自身的配置保持不变。
    assert model.bound_limits == [None, 64_000]
    assert model.max_tokens == 1024
    assert any(isinstance(event, RetryEvent) for event in events)
    assert "done" in [message.content for message in conversation.history]


class _FailingChecker:
    """Raise from the first ``check`` call whose index is in ``failing_calls``."""

    mode = "default"
    plan_file_path = ""

    def __init__(self, failing_calls: set[int]) -> None:
        self.failing_calls = failing_calls
        self.calls = 0

    def check(self, tool: Tool, arguments: dict[str, Any]) -> Decision:
        del tool, arguments
        self.calls += 1
        if self.calls in self.failing_calls:
            raise RuntimeError("Could not determine home directory.")
        return Decision("allow", "test allow")


class _ToolResultModel(_Model):
    """Request one Write call, then record the tool results it is shown."""

    def __init__(self) -> None:
        super().__init__()
        self.seen_tool_results: list[tuple[str, str]] = []

    async def ainvoke(self, messages, **kwargs):
        if self.invocations >= 1:
            self.seen_tool_results = [
                (str(message.tool_call_id), str(message.content))
                for message in messages
                if isinstance(message, ToolMessage)
            ]
        return await super().ainvoke(messages, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failing_calls",
    [{1}, {2}],
    ids=["preparation-check", "pre-execution-recheck"],
)
async def test_permission_check_exception_rejects_call_and_keeps_message_chain(
    failing_calls: set[int],
) -> None:
    calls: list[int] = []
    registry = ToolRegistry()
    registry.register(_Tool(calls))
    model = _ToolResultModel()
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id=f"failing-permission-check-{min(failing_calls)}",
        permission_checker=_FailingChecker(failing_calls),  # type: ignore[arg-type]
    )
    conversation = ConversationManager()
    conversation.add_user_message("write")

    events = [event async for event in runtime.run(conversation)]

    assert not any(isinstance(event, ErrorEvent) for event in events)
    assert calls == []
    assert model.invocations == 2
    assert len(model.seen_tool_results) == 1
    call_id, content = model.seen_tool_results[0]
    assert call_id == "call-1"
    assert "Permission denied" in content
    assert "permission check failed" in content
    assert "Could not determine home directory" in content


@pytest.mark.asyncio
async def test_unresolvable_tilde_path_is_rejected_without_breaking_the_turn(
    tmp_path,
) -> None:
    from birdcode.tools.bash import Bash

    class _TildeModel(_ToolResultModel):
        async def ainvoke(self, messages, **kwargs):
            if self.invocations == 0:
                self.invocations += 1
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call-1",
                            "name": "Bash",
                            "args": {"command": "ls ~birdcode-no-such-user-1f3a"},
                        }
                    ],
                )
            return await super().ainvoke(messages, **kwargs)

    checker = PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(tmp_path)),
        rule_engine=RuleEngine(),
        mode=PermissionMode.DEFAULT,
        shell_dialect="bash",
    )
    registry = ToolRegistry()
    registry.register(Bash())
    model = _TildeModel()
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="unresolvable-tilde",
        permission_checker=checker,
    )
    conversation = ConversationManager()
    conversation.add_user_message("list it")

    events = [event async for event in runtime.run(conversation)]

    assert not any(isinstance(event, ErrorEvent) for event in events)
    assert [call_id for call_id, _ in model.seen_tool_results] == ["call-1"]
    assert "permission check failed" in model.seen_tool_results[0][1]


class _ReadParams(BaseModel):
    file_path: str


class _FakeReadFile(Tool):
    name = "ReadFile"
    description = "read"
    params_model = _ReadParams
    category = "read"

    async def execute(self, params: _ReadParams) -> ToolResult:
        return ToolResult(f"1\tcontents of {params.file_path}")


class _TodoParams(BaseModel):
    todos: list[dict[str, str]]


class _FakeTodoWrite(Tool):
    name = "TodoWrite"
    description = "todo"
    params_model = _TodoParams
    category = "read"

    async def execute(self, params: _TodoParams) -> ToolResult:
        return ToolResult(f"Todo list updated ({len(params.todos)})")


class _ReadAndTodoModel(_Model):
    async def ainvoke(self, messages, **kwargs):
        del messages, kwargs
        self.invocations += 1
        if self.invocations == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {"id": "read-1", "name": "ReadFile", "args": {"file_path": "src/app.py"}},
                    {
                        "id": "todo-1",
                        "name": "TodoWrite",
                        "args": {"todos": [{"content": "修复压缩", "status": "in_progress"}]},
                    },
                ],
            )
        return AIMessage(content="finished")


@pytest.mark.asyncio
async def test_read_and_todo_results_feed_recovery_state_and_survive_restart(tmp_path) -> None:
    registry = ToolRegistry()
    registry.register(_FakeReadFile())
    registry.register(_FakeTodoWrite())
    saver = InMemorySaver()
    runtime = LangChainRuntimeAgent(
        model=_ReadAndTodoModel(),
        registry=registry,
        protocol="anthropic",
        checkpointer=saver,
        session_id="recovery-session",
        work_dir=str(tmp_path),
    )
    conversation = ConversationManager()
    conversation.add_user_message("read and plan")

    _ = [event async for event in runtime.run(conversation)]

    files = runtime.recovery_state.snapshot_files(0)
    assert [(r.path, r.content) for r in files] == [("src/app.py", "1\tcontents of src/app.py")]
    assert runtime.recovery_state.snapshot_todos() == [
        {"content": "修复压缩", "status": "in_progress"}
    ]

    restarted = LangChainRuntimeAgent(
        model=_ReadAndTodoModel(),
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpointer=saver,
        session_id="recovery-session",
        work_dir=str(tmp_path),
    )
    assert [r.path for r in restarted.recovery_state.snapshot_files(0)] == ["src/app.py"]
    assert restarted.recovery_state.snapshot_todos() == [
        {"content": "修复压缩", "status": "in_progress"}
    ]

    other = LangChainRuntimeAgent(
        model=_ReadAndTodoModel(),
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpointer=saver,
        session_id="other-session",
        work_dir=str(tmp_path),
    )
    assert other.recovery_state.snapshot_files(0) == []
    await other.replace_session("recovery-session")
    assert [r.path for r in other.recovery_state.snapshot_files(0)] == ["src/app.py"]


@pytest.mark.asyncio
async def test_failed_read_is_not_recorded_for_recovery(tmp_path) -> None:
    class _FailingRead(_FakeReadFile):
        async def execute(self, params: _ReadParams) -> ToolResult:
            return ToolResult("permission denied", is_error=True)

    registry = ToolRegistry()
    registry.register(_FailingRead())
    registry.register(_FakeTodoWrite())
    runtime = LangChainRuntimeAgent(
        model=_ReadAndTodoModel(),
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="failed-read",
        work_dir=str(tmp_path),
    )
    conversation = ConversationManager()
    conversation.add_user_message("read")

    _ = [event async for event in runtime.run(conversation)]

    assert runtime.recovery_state.snapshot_files(0) == []


@pytest.mark.asyncio
async def test_compact_notification_arrives_before_frontend_history_is_replaced(
    tmp_path,
) -> None:
    class _LoopModel(_Model):
        async def ainvoke(self, messages, **kwargs):
            del kwargs
            if any("生成结构化摘要" in str(message.content) for message in messages):
                return AIMessage(
                    content="<summary>ORDER SUMMARY</summary>",
                    response_metadata={"stop_reason": "end_turn"},
                )
            self.invocations += 1
            if self.invocations == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"id": "order-call", "name": "Write", "args": {"value": 1}}],
                    usage_metadata=_usage(input_tokens=8_000, output_tokens=100),
                )
            return AIMessage(content="done", usage_metadata=_usage(input_tokens=2_000))

    registry = ToolRegistry()
    registry.register(_Tool([]))
    runtime = LangChainRuntimeAgent(
        model=_LoopModel(),
        registry=registry,
        protocol="anthropic",
        context_window=40_000,
        checkpointer=InMemorySaver(),
        session_id="order-compact",
        work_dir=str(tmp_path),
    )
    conversation = ConversationManager()
    for index in range(8):
        conversation.history.extend([
            Message(role="user", content=f"OLD_USER_{index}_" + "u" * 1_000),
            Message(role="assistant", content=f"OLD_ASSISTANT_{index}_" + "a" * 1_000),
        ])
    conversation.add_user_message("perform the tool loop")

    seen_at_notification: list[str] = []
    async for event in runtime.run(conversation):
        if isinstance(event, CompactNotification):
            seen_at_notification = [message.content for message in conversation.history]

    assert any(content.startswith("OLD_USER_0") for content in seen_at_notification)
    assert not any(content.startswith("OLD_USER_0") for content in (m.content for m in conversation.history))


@pytest.mark.asyncio
async def test_runtime_passes_compact_ratio_to_auto_compaction(monkeypatch) -> None:
    seen: list[float] = []

    async def compact(conversation, *args, **kwargs):
        del conversation, args
        seen.append(kwargs.get("compact_ratio", 0.0))
        return None

    monkeypatch.setattr("birdcode.langgraph_runtime.agent.auto_compact", compact)

    class _AnswerModel(_Model):
        async def ainvoke(self, messages, **kwargs):
            del messages, kwargs
            return AIMessage(content="ok")

    runtime = LangChainRuntimeAgent(
        model=_AnswerModel(),
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="ratio-session",
        compact_ratio=0.6,
    )
    conversation = ConversationManager()
    conversation.add_user_message("hi")
    _ = [event async for event in runtime.run(conversation)]
    await runtime.manual_compact(conversation)

    assert seen and all(value == 0.6 for value in seen)


@pytest.mark.asyncio
@pytest.mark.parametrize("plan", [True, False])
async def test_auto_compaction_keeps_tail_objects_and_reannounces_plan_mode(
    monkeypatch: pytest.MonkeyPatch, plan: bool
) -> None:
    import birdcode.langgraph_runtime.agent as agent_module
    from birdcode.context.manager import build_compact_messages
    from birdcode.permissions import PermissionMode

    async def _fake_auto_compact(conversation, *args, **kwargs):
        del args, kwargs
        tail = list(conversation.history[-2:])
        conversation.replace_history(build_compact_messages("SUMMARY") + tail)
        return CompactEvent(
            before_tokens=10,
            boundary=CompactBoundary(summary="SUMMARY", keep=tail),
        )

    monkeypatch.setattr(agent_module, "auto_compact", _fake_auto_compact)
    runtime = LangChainRuntimeAgent(
        model=_RecordingModel(),
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="compact-keep-tail",
    )
    if plan:
        runtime.permission_mode = PermissionMode.PLAN
        runtime._drain_model_notifications()
    messages = [
        HumanMessage(content="old", id="h1"),
        AIMessage(content="old answer", id="a1"),
        HumanMessage(content="recent", id="h2"),
        AIMessage(content=[{"type": "text", "text": "recent answer"}], id="a2"),
    ]

    compaction = await runtime._compact_before_model(messages)

    assert compaction is not None and compaction.messages is not None
    replacement = list(compaction.messages)
    assert "SUMMARY" in str(replacement[0].content)
    assert replacement[1] is messages[2]
    assert replacement[2] is messages[3]
    reminders = [m for m in replacement[3:] if "Plan mode is active" in str(m.content)]
    assert len(reminders) == (1 if plan else 0)
    assert runtime._drain_model_notifications() == []
