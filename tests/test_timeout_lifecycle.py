from __future__ import annotations

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from birdcode.config import MCPServerConfig
from birdcode.mcp.client import MCPClient
from birdcode.runtime.cancellation import CancellationStatus
from birdcode.runtime.background_tasks import (
    BackgroundTaskSupervisor,
    TaskKind,
    TaskStatus,
)
from birdcode.sandbox import ProcessResult, SandboxPolicy
from birdcode.tools.base import ToolExecutionContext


@pytest.mark.asyncio
async def test_mcp_connect_has_one_total_deadline() -> None:
    client = MCPClient(
        MCPServerConfig(name="slow", url="https://example.test/mcp"),
        connect_timeout=0.01,
    )

    async def blocked_connect():
        await asyncio.sleep(30)

    client._connect_http = AsyncMock(side_effect=blocked_connect)

    with pytest.raises(TimeoutError):
        await client.connect()

    assert client.is_alive is False


@pytest.mark.asyncio
async def test_mcp_call_has_no_fixed_total_timeout_and_forwards_progress() -> None:
    client = MCPClient(MCPServerConfig(name="slow", url="https://example.test/mcp"))
    release = asyncio.Event()
    progress = AsyncMock()

    async def call_tool(*_args, progress_callback=None, **_kwargs):
        assert progress_callback is progress
        await release.wait()
        return SimpleNamespace(content=[], isError=False)

    client._session = SimpleNamespace(call_tool=call_tool)
    task = asyncio.create_task(client.call_tool("build", {}, progress_callback=progress))
    await asyncio.sleep(0.02)

    assert task.done() is False
    release.set()
    await task


@pytest.mark.asyncio
async def test_mcp_progress_is_reported_as_tool_activity() -> None:
    from mcp import types as mcp_types

    from birdcode.mcp.tool_wrapper import MCPToolWrapper

    client = AsyncMock()
    client.is_alive = True
    client.config = MCPServerConfig(name="demo", url="https://example.test/mcp")

    async def call_tool(_name, _arguments, *, progress_callback):
        await progress_callback(2, 10, "indexed files")
        return mcp_types.CallToolResult(content=[])

    client.call_tool.side_effect = call_tool
    activities: list[str] = []
    wrapper = MCPToolWrapper(
        "demo",
        mcp_types.Tool(name="build", inputSchema={"type": "object"}),
        client,
    )
    context = ToolExecutionContext(
        activity_callback=lambda message: activities.append(message)
    )

    result = await wrapper.execute_authorized(wrapper.params_model(), context)

    assert result.is_error is False
    assert activities == ["indexed files"]


@pytest.mark.asyncio
async def test_mcp_tool_cancellation_is_bounded() -> None:
    client = MCPClient(
        MCPServerConfig(name="slow", url="https://example.test/mcp"),
        cancel_timeout=0.01,
    )
    release = asyncio.Event()

    async def call_tool(*_args, **_kwargs):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release.wait()
            raise

    client._session = SimpleNamespace(call_tool=call_tool)
    task = asyncio.create_task(client.call_tool("build", {}))
    await asyncio.sleep(0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=0.1)
    assert client.is_alive is False
    assert client.last_cancellation is not None
    assert client.last_cancellation.status is CancellationStatus.UNKNOWN
    assert client.last_cancellation.task_id is None

    release.set()
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_mcp_task_cancellation_retains_remote_id_and_confirmation() -> None:
    from datetime import UTC, datetime

    from mcp import types as mcp_types

    client = MCPClient(
        MCPServerConfig(name="tasks", url="https://example.test/mcp"),
        cancel_timeout=0.1,
    )
    created = asyncio.Event()
    now = datetime.now(UTC).isoformat()

    async def send_request(request, result_type, **_kwargs):
        root = request.root
        if isinstance(root, mcp_types.CallToolRequest):
            created.set()
            return mcp_types.CreateTaskResult(
                task=mcp_types.Task(
                    taskId="remote-123",
                    status="working",
                    createdAt=now,
                    lastUpdatedAt=now,
                    ttl=None,
                )
            )
        if isinstance(root, mcp_types.CancelTaskRequest):
            return mcp_types.CancelTaskResult(
                taskId="remote-123",
                status="cancelled",
                createdAt=now,
                lastUpdatedAt=now,
                ttl=None,
            )
        if isinstance(root, mcp_types.GetTaskRequest):
            await asyncio.Event().wait()
        raise AssertionError(result_type)

    client._session = SimpleNamespace(send_request=send_request)
    client._task_tools_supported = True
    client._task_cancel_supported = True
    running = asyncio.create_task(
        client.call_tool("build", {}, task_support="optional")
    )
    await asyncio.wait_for(created.wait(), timeout=1)
    running.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(running, timeout=1)

    outcome = client.last_cancellation
    assert outcome is not None
    assert outcome.status is CancellationStatus.CONFIRMED
    assert outcome.task_id == "remote-123"
    assert client.get_remote_task("remote-123") is not None


@pytest.mark.asyncio
async def test_file_worker_request_deadline_includes_blocked_send(tmp_path: Path) -> None:
    from birdcode.file_worker.client import FileWorkerClient
    from birdcode.sandbox import UnsandboxedBackend

    client = FileWorkerClient(UnsandboxedBackend(), request_timeout=0.01)
    client._acquire_boundary = AsyncMock()
    client._release_boundary = AsyncMock()

    async def blocked_send(_payload: bytes) -> None:
        await asyncio.sleep(30)

    client._send = AsyncMock(side_effect=blocked_send)
    context = ToolExecutionContext(
        working_directory=str(tmp_path),
        sandbox_policy=SandboxPolicy.unrestricted(tmp_path),
    )

    with pytest.raises(TimeoutError):
        await client.request("worker.test", {}, context)


@pytest.mark.asyncio
async def test_internal_background_task_has_a_total_deadline() -> None:
    supervisor = BackgroundTaskSupervisor(default_timeout=0.01)
    record = supervisor.start(
        lambda: asyncio.sleep(30),
        kind=TaskKind.SUBAGENT,
        name="slow-agent",
    )

    await supervisor.wait(record.id)

    assert record.status is TaskStatus.FAILED
    assert "timed out" in record.error.lower()


@pytest.mark.asyncio
async def test_foreground_bash_has_no_default_total_deadline(tmp_path: Path) -> None:
    from birdcode.tools.bash import Bash, Params

    from birdcode.sandbox import SandboxExecutor

    class RecordingExecutor(SandboxExecutor):
        timeout = object()
        started = 0

        async def run(self, argv, *, policy, cwd, env, timeout, **kwargs):
            self.timeout = timeout
            return ProcessResult(stdout=b"ok", stderr=b"", returncode=0)

        async def start(self, argv, **kwargs):
            self.started += 1
            return await super().start(argv, **kwargs)

    executor = RecordingExecutor()
    context = ToolExecutionContext(
        working_directory=str(tmp_path),
        sandbox_policy=SandboxPolicy.unrestricted(tmp_path),
    )
    bash = Bash("bash", process_executor=executor)

    # Without a timeout the command is started and never given a deadline.
    result = await bash.execute_authorized(Params(command="echo ok"), context)
    assert result.is_error is False
    assert (executor.started, executor.timeout) == (1, RecordingExecutor.timeout)

    # An explicit timeout is the deadline of a foreground run.
    await bash.execute_authorized(Params(command="echo ok", timeout=7), context)
    assert executor.timeout == 7


@pytest.mark.asyncio
async def test_foreground_bash_reports_confirmed_process_tree_cancellation(
    tmp_path: Path,
) -> None:
    from birdcode.sandbox import SandboxExecutor, UnsandboxedBackend
    from birdcode.tools.bash import Bash, Params

    bash = Bash(
        "bash",
        process_executor=SandboxExecutor(UnsandboxedBackend()),
    )
    context = ToolExecutionContext(
        working_directory=str(tmp_path),
        sandbox_policy=SandboxPolicy.unrestricted(tmp_path),
    )
    running = asyncio.create_task(
        bash.execute_authorized(Params(command="sleep 30"), context)
    )
    await asyncio.sleep(0.05)
    running.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(running, timeout=2)

    assert bash.last_cancellation is not None
    assert bash.last_cancellation.status is CancellationStatus.CONFIRMED


@pytest.mark.asyncio
async def test_bash_managed_background_is_tracked_only_in_memory(tmp_path: Path) -> None:
    from birdcode.runtime.process_tasks import ManagedProcessTask
    from birdcode.tools.bash import Bash, Params

    manager = AsyncMock()
    manager.start_managed.return_value = ManagedProcessTask(
        id="task-123", name="train", command="python train.py"
    )
    context = ToolExecutionContext(
        working_directory=str(tmp_path),
        sandbox_policy=SandboxPolicy.unrestricted(tmp_path),
    )

    result = await Bash("bash", process_task_manager=manager).execute_authorized(
        Params(
            command="python train.py",
            execution_mode="managed_background",
            task_name="train",
        ),
        context,
    )

    assert result.is_error is False
    assert "task-123" in result.output
    manager.start_managed.assert_awaited_once()


@pytest.mark.asyncio
async def test_bash_detached_background_returns_a_persistent_service_record(
    tmp_path: Path,
) -> None:
    from birdcode.tools.bash import Bash, Params

    manager = AsyncMock()
    manager.start_detached.return_value = SimpleNamespace(
        id="service-123", name="service", run_directory=tmp_path / "run",
    )
    context = ToolExecutionContext(
        working_directory=str(tmp_path),
        sandbox_policy=SandboxPolicy.unrestricted(tmp_path),
    )

    result = await Bash("bash", process_task_manager=manager).execute_authorized(
        Params(command="python train.py", execution_mode="detached_background"),
        context,
    )

    assert result.is_error is False
    assert "started" in result.output.lower()
    assert "service-123" in result.output
    manager.start_detached.assert_awaited_once()
    manager.start_managed.assert_not_called()


def test_detached_background_bash_always_requires_confirmation(tmp_path: Path) -> None:
    from birdcode.permissions import (
        DangerousCommandDetector,
        PathSandbox,
        PermissionChecker,
        PermissionMode,
        RuleEngine,
    )
    from birdcode.tools.bash import Bash

    checker = PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(tmp_path)),
        rule_engine=RuleEngine(),
        mode=PermissionMode.DEFAULT,
        shell_dialect="bash",
    )

    decision = checker.check(
        Bash("bash"),
        {
            "command": "printf ready",
            "execution_mode": "detached_background",
        },
    )

    assert decision.effect == "ask"
    assert "退出后继续运行" in decision.reason


@pytest.mark.asyncio
async def test_shell_background_operator_cannot_bypass_execution_mode() -> None:
    from birdcode.tools.bash import Bash, Params

    result = await Bash("bash").execute(
        Params(command="sleep 30 &", execution_mode="foreground")
    )

    assert result.is_error is True
    assert "execution_mode" in result.output


@pytest.mark.asyncio
async def test_managed_process_has_no_runtime_deadline_and_stops_on_shutdown(
    tmp_path: Path,
) -> None:
    from birdcode.runtime.process_tasks import ProcessTaskManager, ProcessTaskStatus
    from birdcode.sandbox import SandboxExecutor, UnsandboxedBackend

    manager = ProcessTaskManager(
        SandboxExecutor(UnsandboxedBackend()),
        cancel_grace=0.1,
        cleanup_timeout=1.0,
    )
    record = await manager.start_managed(
        ("/bin/sh", "-c", "sleep 30"),
        command="sleep 30",
        name="long task",
        policy=SandboxPolicy.unrestricted(tmp_path),
        cwd=tmp_path,
        env={},
    )
    await asyncio.sleep(0.02)

    assert record.status is ProcessTaskStatus.RUNNING
    assert manager.active_tasks == [record]

    assert await manager.shutdown() == []
    assert record.status is ProcessTaskStatus.CANCELLED


@pytest.mark.skipif(os.name == "nt", reason="POSIX file-lock contention test")
def test_file_lock_acquisition_has_a_deadline(tmp_path: Path) -> None:
    from birdcode.locking import acquire_file_lock, release_file_lock

    path = tmp_path / "state.lock"
    first = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    second = os.open(path, os.O_RDWR)
    try:
        acquire_file_lock(first, timeout=0.1)
        with pytest.raises(TimeoutError):
            acquire_file_lock(second, timeout=0.01)
        release_file_lock(first)
    finally:
        os.close(first)
        os.close(second)
