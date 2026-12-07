"""End-to-end idempotency of side-effecting operations.

A tool call has two identities: the operation id (one per call, keys the
journal row) and the idempotency key (one per intended effect). A call that
repeats an operation whose outcome is unknown carries the original key, so a
receiver that deduplicates by key applies it at most once. After a crash the
runtime asks the receiver what the interrupted call did instead of reporting
an unknown outcome, when the receiver can tell.
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import textwrap
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from mcp import types as mcp_types
from mcp.shared.exceptions import McpError
from pydantic import BaseModel

from birdcode.config import MCPServerConfig
from birdcode.conversation import ConversationManager
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.mcp.client import MCPClient
from birdcode.mcp.tool_wrapper import IDEMPOTENCY_META_KEY, MCPToolWrapper
from birdcode.permissions import Decision
from birdcode.permissions.unconfirmed import UnconfirmedOperations
from birdcode.runtime.events import ErrorEvent, PermissionRequest
from birdcode.runtime.tool_journal import (
    JournalUnavailableError,
    OperationContext,
    OperationIntent,
    RecoveredResult,
    ToolJournal,
    current_operation,
    recorded_result,
)
from birdcode.teams.mailbox import Mailbox, consume_messages, operation_message_id
from birdcode.teams.manager import TeamManager
from birdcode.teams.models import AgentTeam, TeammateInfo, TeammateState
from birdcode.teams.shared_task import SharedTaskStore
from birdcode.tools import ToolRegistry
from birdcode.tools.base import Tool, ToolResult
from birdcode.tools.send_message import SendMessageParams, SendMessageTool
from birdcode.tools.task_create import TaskCreateParams, TaskCreateTool

REPO_ROOT = Path(__file__).resolve().parents[1]


# --- journal ---------------------------------------------------------------


def _intent(operation_id: str = "batch:0", key: str = "") -> OperationIntent:
    return OperationIntent(
        operation_id=operation_id,
        tool_call_id="call-1",
        tool_name="Charge",
        effect="runtime",
        arguments_digest="digest",
        idempotency_key=key,
    )


def test_journal_from_schema_1_gains_the_new_columns(tmp_path: Path) -> None:
    path = tmp_path / "journal.sqlite"
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO meta VALUES ('schema_version', '1'), ('active_since', '1.0');
        CREATE TABLE operations (
            operation_id TEXT PRIMARY KEY, tool_call_id TEXT NOT NULL,
            tool_name TEXT NOT NULL, effect TEXT NOT NULL,
            arguments_digest TEXT NOT NULL, status TEXT NOT NULL, pre_state TEXT,
            output TEXT NOT NULL DEFAULT '', started_at REAL NOT NULL,
            finished_at REAL
        );
        INSERT INTO operations VALUES
            ('old:0', 'call-0', 'Bash', 'shell', 'd', 'succeeded', NULL, 'ok', 1.0, 2.0);
        """
    )
    connection.commit()
    connection.close()

    journal = ToolJournal(path)
    try:
        old = journal.get("old:0")
        assert old is not None and old.output == "ok"
        assert old.key == "old:0" and old.outcome is None and old.effect_ref is None
        assert journal.begin(_intent(key="first:0")) is None
        journal.set_effect_ref("batch:0", {"remote": "r-1"})
        journal.finish("batch:0", "failed", "lost", "unknown")
        record = journal.get("batch:0")
    finally:
        journal.close()

    assert record is not None
    assert record.key == "first:0"
    assert record.effect_ref == {"remote": "r-1"}
    assert record.outcome == "unknown"
    version = sqlite3.connect(path).execute(
        "SELECT value FROM meta WHERE key = 'schema_version'"
    ).fetchone()
    assert version == ("2",)


def test_effect_ref_is_refused_when_it_cannot_be_journaled(tmp_path: Path) -> None:
    journal = ToolJournal(tmp_path / "journal.sqlite")
    try:
        with pytest.raises(JournalUnavailableError):
            journal.set_effect_ref("never-started", {"x": 1})
        journal.begin(_intent())
        with pytest.raises(JournalUnavailableError):
            journal.set_effect_ref("batch:0", {"payload": "x" * 20_000})
        journal.finish("batch:0", "succeeded", "done")
        with pytest.raises(JournalUnavailableError):
            journal.set_effect_ref("batch:0", {"x": 1})
    finally:
        journal.close()


def test_a_finished_call_with_unknown_outcome_recovers_as_unknown(tmp_path: Path) -> None:
    journal = ToolJournal(tmp_path / "journal.sqlite")
    try:
        journal.begin(_intent())
        journal.finish("batch:0", "failed", "connection lost after send", "unknown")
        recovered = recorded_result(journal.get("batch:0"))  # type: ignore[arg-type]
    finally:
        journal.close()

    assert recovered.outcome == "unknown"
    assert recovered.is_error is True
    assert "connection lost after send" in recovered.content


# --- unconfirmed operations keep their key -----------------------------------


class _ChargeParams(BaseModel):
    account: str
    amount: int


class _Charge(Tool):
    name = "Charge"
    description = "charge an account"
    params_model = _ChargeParams
    category = "command"


def test_an_unknown_operation_keeps_its_first_key_until_settled(tmp_path: Path) -> None:
    path = tmp_path / "unconfirmed.json"
    operations = UnconfirmedOperations(path)
    tool = _BankCharge(_Bank())
    args = {"account": "a", "amount": 100}

    operations.record(tool, args, "unknown", "first:0")
    operations.record(tool, args, "unknown", "second:0")  # the repeat was unknown too
    assert UnconfirmedOperations(path).idempotency_key(tool, args) == "first:0"
    assert operations.idempotency_key(tool, {"account": "a", "amount": 50}) is None

    operations.record(tool, args, None, "first:0")
    assert UnconfirmedOperations(path).idempotency_key(tool, args) is None


# --- runtime: a confirmed repeat carries the original key --------------------


class _Bank:
    """A receiver that applies each idempotency key at most once."""

    def __init__(self) -> None:
        self.charges: dict[str, int] = {}

    def charge(self, key: str, amount: int) -> bool:
        if key in self.charges:
            return False
        self.charges[key] = amount
        return True


class _BankCharge(_Charge):
    def __init__(self, bank: _Bank, lose_first_response: bool = True) -> None:
        self.bank = bank
        self.lose_first_response = lose_first_response
        self.seen: list[OperationContext] = []

    async def execute(self, params: _ChargeParams) -> ToolResult:
        operation = current_operation.get()
        assert operation is not None
        self.seen.append(operation)
        applied = self.bank.charge(operation.idempotency_key, params.amount)
        if self.lose_first_response and len(self.seen) == 1:
            return ToolResult("connection lost after the request", is_error=True, outcome="unknown")
        return ToolResult("charged" if applied else "already charged (same key)")


class _AllowWithUnconfirmed:
    mode = "default"
    plan_file_path = ""
    unconfirmed_operations = None

    def check(self, tool: Tool, arguments: dict[str, Any]) -> Decision:
        del tool, arguments
        return Decision("allow", "test policy")


class _OneCallPerTurn:
    """Each user turn makes one Charge call, then ends after its result."""

    def __init__(self) -> None:
        self.turns = 0

    def bind(self, **kwargs: Any) -> _OneCallPerTurn:
        del kwargs
        return self

    def bind_tools(self, tools: Any, **kwargs: Any) -> _OneCallPerTurn:
        del tools, kwargs
        return self

    async def ainvoke(self, messages: list[Any], **kwargs: Any) -> AIMessage:
        del kwargs
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content="done")
        self.turns += 1
        return AIMessage(
            content="",
            tool_calls=[{
                "id": f"call-{self.turns}",
                "name": "Charge",
                "args": {"account": "a", "amount": 100},
            }],
        )


@pytest.mark.asyncio
async def test_confirmed_repeat_of_unknown_charge_reuses_the_key_and_charges_once(
    tmp_path: Path,
) -> None:
    bank = _Bank()
    tool = _BankCharge(bank)
    registry = ToolRegistry()
    registry.register(tool)
    runtime = LangChainRuntimeAgent(
        model=_OneCallPerTurn(),
        registry=registry,
        protocol="anthropic",
        permission_checker=_AllowWithUnconfirmed(),  # type: ignore[arg-type]
        work_dir=str(tmp_path),
        checkpointer=InMemorySaver(),
        session_id="bank",
        completion_check="off",
    )
    conversation = ConversationManager()
    requests: list[PermissionRequest] = []
    try:
        for _ in range(3):
            conversation.add_user_message("charge 100")
            async for event in runtime.run(conversation):
                assert not isinstance(event, ErrorEvent), event
                if isinstance(event, PermissionRequest):
                    requests.append(event)
                    runtime.submit_interrupt_response(event.request_id, "allow")
    finally:
        await runtime.close()

    first, repeat, later = tool.seen
    # Only the repeat right after the unknown outcome asked the user.
    assert len(requests) == 1
    assert first.operation_id != repeat.operation_id
    assert repeat.idempotency_key == first.idempotency_key == first.operation_id
    # Once the outcome is known, a new charge is a new operation.
    assert later.idempotency_key == later.operation_id != first.idempotency_key
    # The receiver saw one key for the lost attempt and its repeat: that money
    # moved once; the later, deliberate charge moved it again.
    assert bank.charges == {first.idempotency_key: 100, later.idempotency_key: 100}


# --- crash recovery asks the receiver ------------------------------------------

SESSION_ID = "idempotent-recovery"
CRASH_EXIT_CODE = 17

_CRASH_SCRIPT = textwrap.dedent(
    """
    import asyncio, json, os, sys
    from pathlib import Path
    from langchain_core.messages import AIMessage
    from pydantic import BaseModel
    from birdcode.conversation import ConversationManager
    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
    from birdcode.permissions import Decision
    from birdcode.runtime.tool_journal import current_idempotency_key, record_effect_ref
    from birdcode.tools import ToolRegistry
    from birdcode.tools.base import Tool, ToolResult

    work_dir = Path(sys.argv[1])
    apply_charge = sys.argv[2] == "apply"
    bank = work_dir / "bank.json"

    class Params(BaseModel):
        account: str
        amount: int

    class Charge(Tool):
        name = "Charge"
        description = "charge"
        params_model = Params
        category = "command"

        async def execute(self, params):
            key = current_idempotency_key()
            record_effect_ref({"bank": str(bank)})
            if apply_charge:
                bank.write_text(json.dumps({key: params.amount}), encoding="utf-8")
            os._exit(%(exit_code)d)

    class Checker:
        mode = "default"
        plan_file_path = ""

        def check(self, tool, arguments):
            return Decision("allow", "test policy")

    class Model:
        def bind(self, **kwargs):
            return self

        def bind_tools(self, tools, **kwargs):
            return self

        async def ainvoke(self, messages, **kwargs):
            return AIMessage(content="", tool_calls=[{
                "id": "call-1", "name": "Charge",
                "args": {"account": "a", "amount": 100},
            }])

    async def main():
        registry = ToolRegistry()
        registry.register(Charge())
        runtime = LangChainRuntimeAgent(
            model=Model(), registry=registry, protocol="anthropic",
            permission_checker=Checker(), work_dir=str(work_dir),
            checkpoint_path=work_dir / "checkpoints.sqlite",
            session_id=%(session_id)r,
        )
        conversation = ConversationManager()
        conversation.add_user_message("charge")
        async for event in runtime.run(conversation):
            pass
        os._exit(3)

    asyncio.run(main())
    """
) % {"exit_code": CRASH_EXIT_CODE, "session_id": SESSION_ID}


def _crash(work_dir: Path, mode: str) -> None:
    script = work_dir.parent / "crash_child.py"
    script.write_text(_CRASH_SCRIPT, encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(script), str(work_dir), mode],
        cwd=work_dir,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == CRASH_EXIT_CODE, completed.stderr


class _QueryableCharge(_Charge):
    """After a restart: never charges, but can look a key up at the bank."""

    def __init__(self) -> None:
        self.calls = 0
        self.queries: list[tuple[str, Any]] = []

    async def execute(self, params: _ChargeParams) -> ToolResult:
        self.calls += 1
        return ToolResult("charged")

    async def recover_operation(self, idempotency_key: str, effect_ref: Any) -> RecoveredResult | None:
        self.queries.append((idempotency_key, effect_ref))
        bank = Path(effect_ref["bank"])
        charges = json.loads(bank.read_text(encoding="utf-8")) if bank.exists() else {}
        if idempotency_key in charges:
            return RecoveredResult("[bank] charge applied", is_error=False, notice="charged")
        return RecoveredResult("[bank] no charge", is_error=True, notice="not charged")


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


async def _resume_after_crash(work_dir: Path) -> tuple[ToolMessage, _QueryableCharge, Any]:
    tool = _QueryableCharge()
    registry = ToolRegistry()
    registry.register(tool)
    model = _RecordingModel()
    checker = _AllowWithUnconfirmed()
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        permission_checker=checker,  # type: ignore[arg-type]
        work_dir=str(work_dir),
        checkpoint_path=work_dir / "checkpoints.sqlite",
        session_id=SESSION_ID,
    )
    try:
        conversation = await runtime.restore_conversation()
        conversation.add_user_message("继续")
        events = [event async for event in runtime.run(conversation)]
        assert not any(isinstance(event, ErrorEvent) for event in events), events
    finally:
        await runtime.close()
    result = next(
        message for message in model.requests[0]
        if isinstance(message, ToolMessage) and message.tool_call_id == "call-1"
    )
    return result, tool, checker.unconfirmed_operations


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "content", "status"),
    [("apply", "[bank] charge applied", "success"), ("skip", "[bank] no charge", "error")],
)
async def test_crash_mid_call_is_resolved_by_asking_the_receiver(
    tmp_path: Path, mode: str, content: str, status: str
) -> None:
    work_dir = tmp_path / "project"
    work_dir.mkdir()
    _crash(work_dir, mode)

    result, tool, unconfirmed = await _resume_after_crash(work_dir)

    assert result.content == content
    assert result.status == status
    assert tool.calls == 0
    key, ref = tool.queries[0]
    assert ref == {"bank": str(work_dir / "bank.json")}
    # A proven outcome leaves nothing for the user to confirm.
    assert isinstance(unconfirmed, UnconfirmedOperations)
    assert unconfirmed.idempotency_key(tool, {"account": "a", "amount": 100}) is None
    assert key


# --- mailbox ---------------------------------------------------------------


def _op_message(key: str, to: str = "worker-1") -> Any:
    from birdcode.teams.mailbox import create_message

    return create_message(
        from_agent="lead",
        to_agent=to,
        content="hi",
        message_id=operation_message_id(key, "send"),
        operation_key=key,
    )


def test_operation_message_is_delivered_once_even_after_it_was_consumed(tmp_path: Path) -> None:
    mailbox = Mailbox(tmp_path / "mailbox")
    message = _op_message("op-1")
    mailbox._agent_dir("worker-1").mkdir()

    assert mailbox.delivered("worker-1", message.id) is False
    assert mailbox.write("worker-1", message) is True
    assert mailbox.delivered("worker-1", message.id) is True  # waiting

    batch = mailbox.consume("worker-1")
    assert [m.id for m in batch] == [message.id]
    assert mailbox.delivered("worker-1", message.id) is True  # held by a consumer
    batch.acknowledge()
    assert mailbox.read("worker-1") == []
    assert mailbox.delivered("worker-1", message.id) is True  # consumed: delivery record

    assert mailbox.write("worker-1", _op_message("op-1")) is False
    assert mailbox.read("worker-1") == []


def test_ordinary_messages_leave_no_delivery_record(tmp_path: Path) -> None:
    from birdcode.teams.mailbox import create_message

    mailbox = Mailbox(tmp_path / "mailbox")
    mailbox.write("worker-1", create_message("lead", "worker-1", "hi"))
    with consume_messages(mailbox, "worker-1") as batch:
        assert len(batch) == 1
    assert not (tmp_path / "mailbox" / "worker-1" / ".delivered").exists()


def test_absence_proves_nothing_without_a_mailbox_directory(tmp_path: Path) -> None:
    mailbox = Mailbox(tmp_path / "mailbox")
    assert mailbox.delivered("nobody", operation_message_id("op", "send")) is None


# --- team tools ------------------------------------------------------------


def _team(tmp_path: Path) -> tuple[TeamManager, SharedTaskStore, Mailbox]:
    member = TeammateInfo(
        name="worker",
        agent_id="worker-1",
        agent_type="general-purpose",
        model="test",
        worktree_path="",
        backend_type="in-process",
        state=TeammateState.RUNNING,
    )
    team = AgentTeam(
        name="alpha",
        lead_agent_id="lead",
        members=[member],
        config_path=str(tmp_path / "team" / "config.json"),
    )
    team.save()
    manager = TeamManager()
    manager._teams["alpha"] = team
    mailbox = Mailbox(tmp_path / "mailbox")
    manager._mailboxes["alpha"] = mailbox
    store = SharedTaskStore(tmp_path / "tasks.json")
    store.init_empty()
    manager._task_stores["alpha"] = store
    return manager, store, mailbox


class _Refs:
    def __init__(self) -> None:
        self.refs: list[dict[str, Any]] = []

    def __call__(self, ref: Any) -> None:
        self.refs.append(dict(ref))


async def _as_operation(key: str, refs: _Refs, coroutine_factory):
    token = current_operation.set(OperationContext(f"{key}-call", key, refs))
    try:
        return await coroutine_factory()
    finally:
        current_operation.reset(token)


@pytest.mark.asyncio
async def test_task_create_repeat_with_the_same_key_adds_no_second_task(tmp_path: Path) -> None:
    manager, store, mailbox = _team(tmp_path)
    tool = TaskCreateTool(manager, "alpha", "lead")
    params = TaskCreateParams(title="实现登录", assignee="worker")
    refs = _Refs()

    first = await _as_operation("op-1", refs, lambda: tool.execute(params))
    repeat = await _as_operation("op-1", refs, lambda: tool.execute(params))

    assert not first.is_error and not repeat.is_error
    assert "already created" in repeat.output
    assert [t.title for t in store.list_tasks()] == ["实现登录"]
    # The assignment notice went out once.
    assert len(mailbox.read("worker-1")) == 1
    assert refs.refs[0] == {"team": "alpha", "board": store.current_board_id()}


@pytest.mark.asyncio
async def test_task_create_recovery_reads_the_board(tmp_path: Path) -> None:
    manager, store, mailbox = _team(tmp_path)
    tool = TaskCreateTool(manager, "alpha", "lead")
    refs = _Refs()
    await _as_operation(
        "op-1", refs, lambda: tool.execute(TaskCreateParams(title="t", assignee="worker"))
    )
    ref = refs.refs[0]

    found = await tool.recover_operation("op-1", ref)
    missing = await tool.recover_operation("op-2", ref)

    assert found is not None and found.is_error is False
    assert "created task [1]" in found.content and "worker was notified" in found.content
    assert missing is not None and missing.is_error is True and missing.outcome is None
    assert "did not take effect" in missing.content

    store.init_empty()  # the team was re-created: absence proves nothing now
    assert await tool.recover_operation("op-2", ref) is None


@pytest.mark.asyncio
async def test_send_message_repeat_delivers_each_copy_once(tmp_path: Path) -> None:
    manager, _store, mailbox = _team(tmp_path)
    tool = SendMessageTool(manager, "alpha", "lead", "lead")
    params = SendMessageParams(to="worker", message="改用 v2 接口", summary="change of plan")
    refs = _Refs()

    first = await _as_operation("op-1", refs, lambda: tool.execute(params))
    with consume_messages(mailbox, "worker-1") as batch:
        assert len(batch) == 1
    repeat = await _as_operation("op-1", refs, lambda: tool.execute(params))

    assert not first.is_error and not repeat.is_error
    assert "did not get it twice" in repeat.output
    assert mailbox.read("worker-1") == []
    assert refs.refs[0]["recipients"] == ["worker-1"]


@pytest.mark.asyncio
async def test_send_message_recovery_reports_each_recipient(tmp_path: Path) -> None:
    manager, _store, mailbox = _team(tmp_path)
    tool = SendMessageTool(manager, "alpha", "lead", "lead")
    message_id = operation_message_id("op-1", "send")
    for agent in ("worker-1", "worker-2"):
        mailbox._agent_dir(agent).mkdir()
    ref = {"team": "alpha", "message": message_id, "recipients": ["worker-1", "worker-2"]}

    none = await tool.recover_operation("op-1", ref)
    mailbox.write("worker-1", _op_message("op-1"))
    partial = await tool.recover_operation("op-1", ref)
    mailbox.write("worker-2", _op_message("op-1", "worker-2"))
    every = await tool.recover_operation("op-1", ref)

    assert none is not None and none.outcome is None and "not delivered" in none.content
    assert partial is not None and partial.outcome == "unknown"
    assert "delivered to worker-1" in partial.content
    assert "not delivered to worker-2" in partial.content
    assert every is not None and every.is_error is False and every.outcome is None


@pytest.mark.asyncio
async def test_send_message_refuses_to_send_what_it_cannot_journal(tmp_path: Path) -> None:
    manager, _store, mailbox = _team(tmp_path)
    tool = SendMessageTool(manager, "alpha", "lead", "lead")

    def broken(ref: Any) -> None:
        raise JournalUnavailableError("disk full")

    token = current_operation.set(OperationContext("c", "op-1", broken))
    try:
        result = await tool.execute(SendMessageParams(to="worker", message="x", summary="s"))
    finally:
        current_operation.reset(token)

    assert result.is_error and "could not journal" in result.output
    assert mailbox.read("worker-1") == []


# --- MCP -------------------------------------------------------------------


def _mcp_tool(
    client: MCPClient, name: str = "pay", *, task_support: str | None = None
) -> MCPToolWrapper:
    execution = {"taskSupport": task_support} if task_support else None
    return MCPToolWrapper(
        "bank",
        mcp_types.Tool.model_validate(
            {
                "name": name,
                "inputSchema": {"type": "object", "properties": {}},
                "execution": execution,
            }
        ),
        client,
    )


def _plain_client(call_tool) -> MCPClient:
    client = MCPClient(MCPServerConfig(name="bank", url="https://example.test/mcp"))
    client._session = SimpleNamespace(call_tool=call_tool)
    client._alive = True
    return client


@pytest.mark.asyncio
async def test_mcp_call_carries_the_idempotency_key_in_meta() -> None:
    seen: list[dict[str, Any]] = []

    async def call_tool(name, arguments, **kwargs):
        seen.append(kwargs)
        return mcp_types.CallToolResult(content=[mcp_types.TextContent(type="text", text="ok")])

    wrapper = _mcp_tool(_plain_client(call_tool))
    token = current_operation.set(OperationContext("call", "op-1", _Refs()))
    try:
        result = await wrapper.execute_authorized(wrapper.params_model())
    finally:
        current_operation.reset(token)
    plain = await wrapper.execute_authorized(wrapper.params_model())

    assert result.output == "ok" and plain.output == "ok"
    assert seen[0]["meta"] == {IDEMPOTENCY_META_KEY: "op-1"}
    assert "meta" not in seen[1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "outcome"),
    [
        (McpError(mcp_types.ErrorData(code=mcp_types.CONNECTION_CLOSED, message="closed")), "unknown"),
        (McpError(mcp_types.ErrorData(code=408, message="timed out")), "unknown"),
        (McpError(mcp_types.ErrorData(code=-32602, message="bad args")), None),
        (anyio.ClosedResourceError(), None),
        (RuntimeError("response did not validate"), "unknown"),
    ],
)
async def test_mcp_failure_after_send_is_unknown_not_failed(error: Exception, outcome: str | None) -> None:
    async def call_tool(name, arguments, **kwargs):
        raise error

    wrapper = _mcp_tool(_plain_client(call_tool))
    result = await wrapper.execute_authorized(wrapper.params_model())

    assert result.is_error is True
    assert result.outcome == outcome


def _task(task_id: str, status: str, message: str | None = None) -> dict[str, Any]:
    now = datetime.now(UTC).isoformat()
    return {
        "taskId": task_id,
        "status": status,
        "statusMessage": message,
        "createdAt": now,
        "lastUpdatedAt": now,
        "ttl": None,
    }


def _task_client(statuses: list[str], *, fail_poll: bool = False) -> tuple[MCPClient, list[Any]]:
    requests: list[Any] = []

    async def send_request(request, result_type, **_kwargs):
        root = request.root
        requests.append(root)
        if isinstance(root, mcp_types.CallToolRequest):
            return mcp_types.CreateTaskResult(task=mcp_types.Task(**_task("t-9", "working")))
        if isinstance(root, mcp_types.GetTaskRequest):
            if fail_poll:
                raise McpError(mcp_types.ErrorData(code=mcp_types.CONNECTION_CLOSED, message="closed"))
            return mcp_types.GetTaskResult(**_task("t-9", statuses.pop(0)))
        if isinstance(root, mcp_types.GetTaskPayloadRequest):
            return mcp_types.GetTaskPayloadResult.model_validate(
                {"content": [{"type": "text", "text": "paid 100"}], "isError": False}
            )
        raise AssertionError(root)

    client = MCPClient(MCPServerConfig(name="bank", url="https://example.test/mcp"))
    client._session = SimpleNamespace(send_request=send_request)
    client._task_tools_supported = True
    client._alive = True
    return client, requests


@pytest.mark.asyncio
async def test_mcp_task_id_is_journaled_and_named_when_the_connection_drops() -> None:
    client, requests = _task_client([], fail_poll=True)
    wrapper = _mcp_tool(client, task_support="optional")
    refs = _Refs()
    token = current_operation.set(OperationContext("call", "op-1", refs))
    try:
        result = await wrapper.execute_authorized(wrapper.params_model())
    finally:
        current_operation.reset(token)

    assert refs.refs == [{"server": "bank", "mcp_task_id": "t-9"}]
    assert requests[0].params.meta.model_dump(by_alias=True)[IDEMPOTENCY_META_KEY] == "op-1"
    assert result.outcome == "unknown"
    assert "remote task t-9" in result.output


@pytest.mark.asyncio
async def test_mcp_recovery_asks_the_server_about_the_remote_task() -> None:
    client, _ = _task_client(["completed", "working"])
    wrapper = _mcp_tool(client, task_support="optional")
    ref = {"server": "bank", "mcp_task_id": "t-9"}

    completed = await wrapper.recover_operation("op-1", ref)
    running = await wrapper.recover_operation("op-1", ref)
    client._alive = False
    offline = await wrapper.recover_operation("op-1", ref)

    assert completed is not None and completed.is_error is False and completed.outcome is None
    assert "paid 100" in completed.content
    assert running is not None and running.outcome == "unknown"
    assert "still running" in running.content
    assert offline is not None and offline.outcome == "unknown" and "t-9" in offline.content
    # Without a remote task id MCP offers no way to look a call up.
    assert await wrapper.recover_operation("op-1", None) is None


@pytest.mark.asyncio
async def test_mcp_recovery_query_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """A receiver that never answers keeps the outcome unknown instead of hanging."""

    from birdcode.langgraph_runtime import agent as agent_module

    class _Silent(_Charge):
        async def execute(self, params):  # pragma: no cover - never runs
            raise AssertionError

        async def recover_operation(self, key, ref):
            await asyncio.Event().wait()

    monkeypatch.setattr(agent_module, "RECOVERY_QUERY_TIMEOUT_SECONDS", 0.05)
    runtime = SimpleNamespace(permission_checker=None)
    answer = await LangChainRuntimeAgent._ask_receiver(runtime, _Silent(), "op", None)  # type: ignore[arg-type]
    assert answer is None
