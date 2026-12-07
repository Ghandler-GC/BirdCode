"""统一后台任务生命周期管理测试。"""

from __future__ import annotations

import asyncio
from datetime import timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

import birdcode.agents.task_manager as task_manager_module
from birdcode.agents.task_manager import TaskManager
from birdcode.hooks import Action, Hook, HookContext, HookEngine
from birdcode.runtime.background_tasks import (
    NO_TIMEOUT,
    BackgroundTaskSupervisor,
    TaskKind,
    TaskStatus,
)


class TestBackgroundTaskSupervisor:
    @pytest.mark.asyncio
    async def test_records_successful_task_lifecycle(self) -> None:
        supervisor = BackgroundTaskSupervisor()

        record = supervisor.start(
            lambda: asyncio.sleep(0, result="done"),
            kind=TaskKind.SYSTEM,
            name="example",
            owner="test",
        )
        await supervisor.wait(record.id)

        assert record.status is TaskStatus.COMPLETED
        assert record.result == "done"
        assert record.started_at.tzinfo is timezone.utc
        assert record.finished_at is not None
        assert record.finished_at >= record.started_at
        assert supervisor.active_count == 0

    @pytest.mark.asyncio
    async def test_records_exception_without_leaking_task_error(self) -> None:
        supervisor = BackgroundTaskSupervisor()

        async def fail() -> None:
            raise RuntimeError("boom")

        record = supervisor.start(
            fail,
            kind=TaskKind.HOOK,
            name="broken-hook",
        )
        await supervisor.wait(record.id)

        assert record.status is TaskStatus.FAILED
        assert "boom" in record.error
        assert supervisor.active_count == 0

    @pytest.mark.asyncio
    async def test_active_key_reuses_existing_task(self) -> None:
        supervisor = BackgroundTaskSupervisor()
        release = asyncio.Event()
        starts = 0

        async def work() -> None:
            nonlocal starts
            starts += 1
            await release.wait()

        first = supervisor.start(
            work,
            kind=TaskKind.MEMORY,
            name="memory-extraction",
            key="memory:main",
        )
        second = supervisor.start(
            work,
            kind=TaskKind.MEMORY,
            name="memory-extraction",
            key="memory:main",
        )
        await asyncio.sleep(0)

        assert second is first
        assert starts == 1

        release.set()
        await supervisor.wait(first.id)

    @pytest.mark.asyncio
    async def test_immediate_cancel_cleans_up_before_task_starts(self) -> None:
        supervisor = BackgroundTaskSupervisor()
        started = False

        async def work() -> None:
            nonlocal started
            started = True

        record = supervisor.start(
            work,
            kind=TaskKind.SYSTEM,
            name="cancel-before-start",
            key="immediate-cancel",
        )

        assert supervisor.cancel(record.id)
        await supervisor.wait(record.id)

        assert started is False
        assert record.status is TaskStatus.CANCELLED
        assert record.finished_at is not None
        assert supervisor.active_count == 0

        replacement = supervisor.start(
            work,
            kind=TaskKind.SYSTEM,
            name="replacement",
            key="immediate-cancel",
        )
        await supervisor.wait(replacement.id)
        assert replacement.status is TaskStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_shutdown_cancels_and_waits_for_running_tasks(self) -> None:
        supervisor = BackgroundTaskSupervisor()
        started = asyncio.Event()
        cleaned_up = asyncio.Event()

        async def work() -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaned_up.set()

        record = supervisor.start(
            work,
            kind=TaskKind.SUBAGENT,
            name="long-agent",
        )
        await started.wait()

        pending = await supervisor.shutdown(timeout=1.0)

        assert pending == []
        assert cleaned_up.is_set()
        assert record.status is TaskStatus.CANCELLED
        assert record.finished_at is not None
        assert supervisor.active_count == 0

        # 关闭操作必须可以安全重复调用。
        assert await supervisor.shutdown(timeout=1.0) == []

        with pytest.raises(RuntimeError, match="shutting down"):
            supervisor.start(
                lambda: asyncio.sleep(0),
                kind=TaskKind.SYSTEM,
                name="too-late",
            )

    @pytest.mark.asyncio
    async def test_completed_history_is_bounded(self) -> None:
        supervisor = BackgroundTaskSupervisor(max_history=2)

        for index in range(3):
            record = supervisor.start(
                lambda i=index: asyncio.sleep(0, result=i),
                kind=TaskKind.HOOK,
                name=f"hook-{index}",
            )
            await supervisor.wait(record.id)

        records = supervisor.list_tasks()
        assert [record.name for record in records] == ["hook-1", "hook-2"]

    @pytest.mark.asyncio
    async def test_wait_timeout_is_reported_without_cancelling_the_task(
        self,
    ) -> None:
        supervisor = BackgroundTaskSupervisor()
        release = asyncio.Event()
        record = supervisor.start(release.wait, kind=TaskKind.SYSTEM, name="slow")

        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(supervisor.wait(record.id), timeout=0.05)

        assert record.status is TaskStatus.RUNNING
        release.set()
        await supervisor.wait(record.id)
        assert record.status is TaskStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_cancelling_a_waiter_propagates_to_the_waiter_only(
        self,
    ) -> None:
        supervisor = BackgroundTaskSupervisor()
        release = asyncio.Event()
        record = supervisor.start(release.wait, kind=TaskKind.SYSTEM, name="slow")
        waiter = asyncio.create_task(supervisor.wait(record.id))
        await asyncio.sleep(0)

        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

        assert record.status is TaskStatus.RUNNING
        release.set()
        await supervisor.wait(record.id)
        assert record.status is TaskStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_wait_returns_record_of_a_cancelled_task(self) -> None:
        supervisor = BackgroundTaskSupervisor()
        record = supervisor.start(
            asyncio.Event().wait, kind=TaskKind.SYSTEM, name="cancelled"
        )
        await asyncio.sleep(0)
        supervisor.cancel(record.id)

        assert await supervisor.wait(record.id) is record
        assert record.status is TaskStatus.CANCELLED


class TestBackgroundTaskIntegration:
    @pytest.mark.asyncio
    async def test_async_hook_is_registered_and_cancelled(self) -> None:
        supervisor = BackgroundTaskSupervisor()
        started = asyncio.Event()

        async def slow_action(*args, **kwargs):
            started.set()
            await asyncio.Event().wait()

        hook = Hook(
            id="slow",
            event="post_tool_use",
            action=Action(type="command", command="slow"),
            async_exec=True,
        )
        engine = HookEngine([hook], task_supervisor=supervisor)
        engine._execute_action = AsyncMock(side_effect=slow_action)

        await engine.run_hooks(
            "post_tool_use", HookContext(event_name="post_tool_use")
        )
        await started.wait()

        records = supervisor.list_tasks(kind=TaskKind.HOOK)
        assert len(records) == 1
        assert records[0].name == "hook:post_tool_use:slow"

        await supervisor.shutdown(timeout=1.0)
        assert records[0].status is TaskStatus.CANCELLED

    @pytest.mark.asyncio
    async def test_task_manager_shutdown_cancels_subagents(self) -> None:
        supervisor = BackgroundTaskSupervisor()
        started = asyncio.Event()
        agent = MagicMock()
        agent.total_input_tokens = 0
        agent.total_output_tokens = 0
        agent.team_name = ""
        agent._team_manager = None

        async def run_forever(*args, **kwargs):
            started.set()
            await asyncio.Event().wait()

        agent.run_to_completion = run_forever
        manager = TaskManager(task_supervisor=supervisor)
        task_id = manager.launch(agent, "long task", name="worker")
        await started.wait()

        await manager.shutdown(timeout=1.0)

        assert manager.get(task_id).status == "cancelled"
        assert supervisor.get(task_id).status is TaskStatus.CANCELLED
        assert supervisor.active_count == 0

    @pytest.mark.asyncio
    async def test_task_manager_immediate_cancel_finalizes_business_task(self) -> None:
        supervisor = BackgroundTaskSupervisor()
        agent = MagicMock()
        agent.total_input_tokens = 0
        agent.total_output_tokens = 0
        agent.team_name = ""
        agent._team_manager = None
        agent.close = AsyncMock()
        agent.run_to_completion = AsyncMock(return_value="should not run")
        manager = TaskManager(task_supervisor=supervisor)

        task_id = manager.launch(agent, "cancel immediately", name="worker")
        assert manager.cancel(task_id)
        await supervisor.wait(task_id)
        for _ in range(3):
            await asyncio.sleep(0)

        task = manager.get(task_id)
        assert task is not None
        assert task.status == "cancelled"
        assert task.result == "Task was cancelled"
        assert [item.id for item in manager.poll_completed()] == [task_id]
        agent.close.assert_awaited_once_with(status="cancelled")

    @pytest.mark.asyncio
    async def test_no_timeout_task_outlives_the_default_timeout(self) -> None:
        supervisor = BackgroundTaskSupervisor(default_timeout=0.01)
        release = asyncio.Event()

        async def wait_for_release() -> str:
            await release.wait()
            return "released"

        record = supervisor.start(
            wait_for_release,
            kind=TaskKind.TEAMMATE,
            name="long-lived",
            timeout=NO_TIMEOUT,
        )
        await asyncio.sleep(0.05)
        assert record.status is TaskStatus.RUNNING

        release.set()
        await supervisor.wait(record.id)
        assert record.status is TaskStatus.COMPLETED
        assert record.result == "released"

    @pytest.mark.asyncio
    async def test_teammate_waiting_for_messages_outlives_the_default_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A teammate stays alive between turns, polling its mailbox. Its whole
        # life used to run under the 30-minute default, so a team older than
        # that lost every teammate while their tasks stayed in progress.
        monkeypatch.setattr(task_manager_module, "TEAM_MAILBOX_POLL_INTERVAL", 0.005)
        supervisor = BackgroundTaskSupervisor(default_timeout=0.02)
        mailbox = MagicMock()
        mailbox.consume.return_value = []
        team_manager = MagicMock()
        team_manager.get_mailbox.return_value = mailbox
        agent = MagicMock()
        agent.agent_id = "worker-agent-7"
        agent.team_name = "team-one"
        agent._team_manager = team_manager
        agent.total_input_tokens = 0
        agent.total_output_tokens = 0
        agent.close = AsyncMock()
        agent.run_to_completion = AsyncMock(return_value="done")
        manager = TaskManager(task_supervisor=supervisor)

        task_id = manager.launch(agent, "finish work", name="worker")
        await asyncio.sleep(0.1)

        assert supervisor.get(task_id).status is TaskStatus.RUNNING
        assert manager.get(task_id).status == "running"
        team_manager.on_teammate_stopped.assert_not_called()
        assert supervisor.cancel(task_id)
        await supervisor.wait(task_id)

    @pytest.mark.asyncio
    async def test_team_task_completion_uses_team_lifecycle_event(self) -> None:
        supervisor = BackgroundTaskSupervisor()
        mailbox = MagicMock()
        team = MagicMock(lead_agent_id="lead-agent-42")
        team_manager = MagicMock()
        team_manager.get_team.return_value = team
        team_manager.get_mailbox.return_value = mailbox
        agent = MagicMock()
        agent.agent_id = "worker-agent-7"
        agent.team_name = "team-one"
        agent._team_manager = team_manager
        agent.total_input_tokens = 0
        agent.total_output_tokens = 0
        agent.close = AsyncMock()
        agent.run_to_completion = AsyncMock(return_value="done")
        manager = TaskManager(task_supervisor=supervisor)

        task_id = manager.launch(agent, "finish work", name="worker")
        for _ in range(20):
            await asyncio.sleep(0)
            if team_manager.on_teammate_turn_completed.called:
                break

        team_manager.on_teammate_turn_completed.assert_called_once_with(
            "worker-agent-7", "done", turn_name="worker"
        )
        assert supervisor.cancel(task_id)
        await supervisor.wait(task_id)
