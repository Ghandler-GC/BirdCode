"""Background Agents: progress tracking, no-progress notices and the concurrency cap."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from birdcode.agents.task_manager import TaskManager
from birdcode.runtime.background_tasks import BackgroundTaskSupervisor
from birdcode.runtime.events import (
    ModelUsageEvent,
    ToolActivityEvent,
    ToolResultEvent,
    ToolUseEvent,
)

MINUTE = 60.0


class _Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, minutes: float) -> None:
        self.now += minutes * MINUTE


def _agent(run) -> MagicMock:
    agent = MagicMock()
    agent.agent_id = "child-1"
    agent.team_name = ""
    agent._team_manager = None
    agent.total_input_tokens = 0
    agent.total_output_tokens = 0
    agent.close = AsyncMock()
    agent.run_to_completion = run
    return agent


def _blocking_run(events: list, started: asyncio.Event, release: asyncio.Event):
    async def run(task, conversation=None, *, event_sink=None, **kwargs):
        for event in events:
            if event_sink is not None:
                event_sink(event)
        started.set()
        await release.wait()
        return "done"

    return run


async def _launch(manager: TaskManager, events: list) -> tuple[str, asyncio.Event]:
    started, release = asyncio.Event(), asyncio.Event()
    task_id = manager.launch(_agent(_blocking_run(events, started, release)), "work", name="worker")
    await asyncio.wait_for(started.wait(), 1)
    return task_id, release


@pytest.mark.asyncio
async def test_model_and_tool_events_count_as_progress_but_heartbeats_do_not() -> None:
    clock = _Clock()
    manager = TaskManager(BackgroundTaskSupervisor(), clock=clock)
    task_id, release = await _launch(
        manager,
        [
            ToolUseEvent("Bash", "c1", {"command": "pytest -q"}),
        ],
    )
    task = manager.get(task_id)
    assert task.progress.tool_call_count == 1
    assert task.progress.last_progress_at == clock.now
    assert "pytest -q" in task.progress.last_activity

    clock.advance(5)
    manager.note_event(task_id, ToolActivityEvent("c1", "still running"))
    assert task.progress.last_progress_at == clock.now - 5 * MINUTE

    manager.note_event(task_id, ToolResultEvent("c1", "Bash", "ok", False, 1.0))
    assert task.progress.last_progress_at == clock.now
    manager.note_event(task_id, ModelUsageEvent(10, 5, 0, 0))
    assert task.progress.last_progress_at == clock.now
    release.set()
    await manager.shutdown(timeout=1.0)


@pytest.mark.asyncio
async def test_no_progress_is_reported_with_growing_intervals() -> None:
    clock = _Clock()
    manager = TaskManager(BackgroundTaskSupervisor(), clock=clock, stall_after_minutes=15)
    task_id, release = await _launch(
        manager, [ToolUseEvent("Bash", "c1", {"command": "make build"})]
    )

    clock.advance(14)
    assert manager.poll_stalled() == []
    clock.advance(1)
    (notice,) = manager.poll_stalled()
    assert task_id in notice and "15 minutes" in notice and "make build" in notice
    assert "TaskStop" in notice
    assert manager.poll_stalled() == []

    # Next notices at 45 and 105 minutes without progress.
    clock.advance(29)
    assert manager.poll_stalled() == []
    clock.advance(1)
    assert len(manager.poll_stalled()) == 1
    clock.advance(59)
    assert manager.poll_stalled() == []
    clock.advance(1)
    assert len(manager.poll_stalled()) == 1
    release.set()
    await manager.shutdown(timeout=1.0)


@pytest.mark.asyncio
async def test_progress_resets_the_no_progress_notices() -> None:
    clock = _Clock()
    manager = TaskManager(BackgroundTaskSupervisor(), clock=clock, stall_after_minutes=15)
    task_id, release = await _launch(manager, [ModelUsageEvent(1, 1, 0, 0)])

    clock.advance(15)
    assert len(manager.poll_stalled()) == 1
    manager.note_event(task_id, ModelUsageEvent(1, 1, 0, 0))
    clock.advance(14)
    assert manager.poll_stalled() == []
    clock.advance(1)
    assert len(manager.poll_stalled()) == 1
    release.set()
    await manager.shutdown(timeout=1.0)


@pytest.mark.asyncio
async def test_finished_and_idle_agents_are_not_reported() -> None:
    clock = _Clock()
    manager = TaskManager(BackgroundTaskSupervisor(), clock=clock, stall_after_minutes=15)
    task_id, release = await _launch(manager, [])
    release.set()
    await manager.supervisor_wait(task_id)
    clock.advance(60)

    assert manager.poll_stalled() == []

    # A teammate waiting in its mailbox between turns is idle, not stuck.
    team_manager = MagicMock()
    team_manager.get_mailbox.return_value = MagicMock(consume=MagicMock(return_value=[]))
    teammate = _agent(AsyncMock(return_value="turn done"))
    teammate.team_name = "team"
    teammate._team_manager = team_manager
    teammate_id = manager.launch(teammate, "first turn", name="mate")
    for _ in range(20):
        await asyncio.sleep(0)
        if team_manager.on_teammate_turn_completed.called:
            break
    clock.advance(60)
    assert manager.poll_stalled() == []
    manager.cancel(teammate_id)
    await manager.shutdown(timeout=1.0)


@pytest.mark.asyncio
async def test_background_agents_have_no_fixed_lifetime_limit() -> None:
    # One-shot Agents are watched for progress instead of being cut off at a
    # fixed age, so a long but busy Agent is not killed.
    supervisor = BackgroundTaskSupervisor(default_timeout=0.01)
    manager = TaskManager(supervisor)
    task_id, release = await _launch(manager, [])
    await asyncio.sleep(0.05)

    assert manager.get(task_id).status == "running"
    release.set()
    await supervisor.wait(task_id)
    assert manager.get(task_id).status == "completed"


@pytest.mark.asyncio
async def test_concurrency_limit_counts_running_background_agents() -> None:
    manager = TaskManager(BackgroundTaskSupervisor(), max_concurrent=2)
    assert manager.concurrency_problem() is None
    first, release_first = await _launch(manager, [])
    second, release_second = await _launch(manager, [])

    problem = manager.concurrency_problem()
    assert problem is not None and "2" in problem and "TaskStop" in problem

    release_first.set()
    await manager.supervisor_wait(first)
    assert manager.concurrency_problem() is None
    release_second.set()
    await manager.shutdown(timeout=1.0)


def test_zero_means_no_concurrency_limit() -> None:
    assert TaskManager(BackgroundTaskSupervisor(), max_concurrent=0).concurrency_problem() is None


def test_settings_are_validated() -> None:
    from birdcode.validator import ConfigError, validate_non_negative_int_field

    assert validate_non_negative_int_field(0, "max_concurrent_agents") == 0
    with pytest.raises(ConfigError, match="max_concurrent_agents"):
        validate_non_negative_int_field(-1, "max_concurrent_agents")
    with pytest.raises(ConfigError, match="subagent_stall_minutes"):
        validate_non_negative_int_field(True, "subagent_stall_minutes")


def _pane_team_manager(*states):
    from birdcode.teams.manager import TeamManager
    from birdcode.teams.models import AgentTeam, BackendType, TeammateInfo, TeammateState

    manager = TeamManager()
    members = [
        TeammateInfo(f"mate{index}", f"mate{index}@team", "general-purpose", "", "",
                     BackendType.TMUX.value, state=getattr(TeammateState, state))
        for index, state in enumerate(states)
    ]
    members.append(
        TeammateInfo("local", "local@team", "general-purpose", "", "",
                     BackendType.IN_PROCESS.value, state=TeammateState.RUNNING)
    )
    manager._teams["team"] = AgentTeam("team", "lead", members=members)
    return manager


def test_teammates_in_their_own_panes_count_toward_the_limit() -> None:
    # A pane teammate is a separate process; the task manager never sees it.
    team_manager = _pane_team_manager("RUNNING", "IDLE", "STOPPED")
    assert team_manager.live_pane_member_count() == 2

    manager = TaskManager(BackgroundTaskSupervisor(), max_concurrent=2)
    manager.external_running = team_manager.live_pane_member_count
    problem = manager.concurrency_problem()
    assert problem is not None and "2 in their own terminal panes" in problem
    manager.max_concurrent = 3
    assert manager.concurrency_problem() is None
