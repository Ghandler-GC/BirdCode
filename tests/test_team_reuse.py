"""Teammates stay around after a goal is accepted so the lead can reuse them.

Idle teammates cost no model calls and keep their context, and both exit
paths delete the team anyway. So a passing review no longer tells the lead to
shut the team down; a new goal from the user reopens the same board. Deleting
a team asks its teammates to stop on their own before forcing them.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

import pytest

from birdcode.teams.mailbox import create_message
from birdcode.teams.manager import TeamError, TeamManager
from birdcode.teams.models import TeammateInfo, TeammateState

from test_team_lead_dispatch import _add_team, _inbox, _lead_tools, _member, _run


def _accepted_team(tmp_path: Path) -> tuple[TeamManager, dict]:
    manager = TeamManager()
    store = _add_team(manager, tmp_path, "alpha", [_member("worker"), _member("tester")])
    store.set_goal("实现 slugify", "pytest 通过")
    task = store.create(title="实现 slugify", assignee="worker")
    store.claim(task.id, "worker")
    store.update(task.id, status="completed")
    tools = _lead_tools(manager)
    assert not _run(tools["TeamReview"], passed=True, findings="pytest 通过").is_error
    return manager, tools


def test_passing_review_keeps_the_teammates_for_the_next_request(tmp_path: Path) -> None:
    manager = TeamManager()
    store = _add_team(manager, tmp_path, "alpha", [_member("worker")])
    store.set_goal("goal", "tests pass")
    task = store.create(title="work")
    store.claim(task.id, "worker")
    store.update(task.id, status="completed")

    review = _run(_lead_tools(manager)["TeamReview"], passed=True, findings="ok").output

    assert "shutdown_request" not in review
    assert "保留" in review and "TeamGoal" in review
    manager.on_teammate_turn_completed("worker-id", "done")
    [note] = manager.drain_lead_mailbox()
    assert "不要再派发" in note and "保留" in note
    assert "shutdown_request" not in note and "TeamDelete" not in note


def test_an_accepted_plan_reopens_only_after_the_user_asks(tmp_path: Path) -> None:
    manager, tools = _accepted_team(tmp_path)

    # A turn woken by a teammate report must not start new work on its own.
    manager.mark_turn_source(user=False)
    refused = _run(tools["TeamGoal"], goal="再加 word_count", acceptance="pytest 通过")
    assert refused.is_error and "用户" in refused.output
    assert manager.get_task_store("alpha").plan().status == "accepted"

    manager.mark_turn_source(user=True)
    reopened = _run(tools["TeamGoal"], goal="再加 word_count", acceptance="pytest 通过")
    assert not reopened.is_error
    # The lead is pointed at the teammates it already has.
    assert "worker" in reopened.output and "tester" in reopened.output


def test_a_reopened_plan_hands_new_work_to_the_same_teammate(tmp_path: Path) -> None:
    manager, tools = _accepted_team(tmp_path)
    _inbox(manager, "alpha", "worker-id")  # drop the first assignment
    manager.mark_turn_source(user=True)
    _run(tools["TeamGoal"], goal="再加 word_count", acceptance="pytest 通过")

    created = _run(tools["TaskCreate"], title="实现 word_count", assignee="worker")

    assert not created.is_error and "已通知 worker" in created.output
    [message] = _inbox(manager, "alpha", "worker-id")
    assert "实现 word_count" in message
    assert manager.get_team("alpha").get_member("worker").agent_id == "worker-id"


# ── TeamDelete asks before it forces ────────────────────────────────────


class _Handle:
    """Stands in for an in-process teammate's background task."""

    def __init__(self) -> None:
        self.status = "running"
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True
        self.status = "cancelled"


async def _obey_shutdown(manager: TeamManager, member: TeammateInfo, handle: _Handle) -> None:
    mailbox = manager.get_mailbox("alpha")
    while True:
        batch = mailbox.consume(member.agent_id)
        batch.acknowledge()
        if any(m.message_type == "shutdown_request" for m in batch):
            handle.status = "completed"
            manager.on_teammate_stopped(member.agent_id)
            return
        await asyncio.sleep(0.01)


def _team(manager: TeamManager, tmp_path: Path, *members: TeammateInfo) -> None:
    _add_team(manager, tmp_path / ".birdcode" / "teams", "alpha", list(members))
    for member in members:
        manager._teammate_team_map[member.agent_id] = "alpha"


@pytest.mark.asyncio
async def test_delete_lets_idle_in_process_teammates_stop_on_their_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pathlib.Path.home", classmethod(lambda cls: tmp_path))
    manager = TeamManager()
    worker = _member("worker")
    _team(manager, tmp_path, worker)
    handle = _Handle()
    manager.register_inprocess_handle(worker.agent_id, handle)
    obeying = asyncio.create_task(_obey_shutdown(manager, worker, handle))

    await manager.delete_team("alpha")

    await asyncio.wait_for(obeying, 1)
    assert handle.cancelled is False and handle.status == "completed"
    assert "alpha" not in manager._teams


@pytest.mark.asyncio
async def test_delete_forces_a_teammate_that_does_not_stop_in_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pathlib.Path.home", classmethod(lambda cls: tmp_path))
    manager = TeamManager()
    manager.shutdown_grace_s = 0.05
    worker = _member("worker")
    _team(manager, tmp_path, worker)
    handle = _Handle()
    manager.register_inprocess_handle(worker.agent_id, handle)

    await manager.delete_team("alpha")

    assert handle.cancelled is True
    assert "alpha" not in manager._teams


@pytest.mark.asyncio
async def test_delete_waits_for_a_pane_teammate_to_report_it_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pathlib.Path.home", classmethod(lambda cls: tmp_path))
    manager = TeamManager()
    pane = _member("pane")
    pane.backend_type = "tmux"
    _team(manager, tmp_path, pane)
    manager.register_pane_id(pane.agent_id, "%7")
    mailbox = manager.get_mailbox("alpha")

    async def pane_child() -> None:
        # The child process writes worker_stopped, then runs its own cleanup.
        while not any(m.message_type == "shutdown_request" for m in mailbox.read(pane.agent_id)):
            await asyncio.sleep(0.01)
        mailbox.write(
            manager.get_team("alpha").lead_agent_id,
            create_message(
                from_agent="pane",
                to_agent="lead",
                content="Teammate stopped",
                message_type="teammate_event",
                metadata={"event_type": "worker_stopped", "agent_id": pane.agent_id},
            ),
        )

    child = asyncio.create_task(pane_child())
    with patch.object(manager, "_kill_pane", return_value=True) as kill:
        await manager.delete_team("alpha")

    await asyncio.wait_for(child, 1)
    kill.assert_not_called()
    assert "alpha" not in manager._teams


@pytest.mark.asyncio
async def test_delete_still_refuses_while_a_teammate_is_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pathlib.Path.home", classmethod(lambda cls: tmp_path))
    manager = TeamManager()
    busy = _member("busy", state=TeammateState.RUNNING)
    _team(manager, tmp_path, busy)

    with pytest.raises(TeamError, match="busy"):
        await manager.delete_team("alpha")

    assert manager.get_mailbox("alpha").read(busy.agent_id) == []
