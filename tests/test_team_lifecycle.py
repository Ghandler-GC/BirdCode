from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from birdcode.__main__ import _run_team_child_mailbox_loop
from birdcode.agents.task_manager import TaskManager
from birdcode.runtime.background_tasks import BackgroundTaskSupervisor
from birdcode.teams.mailbox import Mailbox, create_message
from birdcode.teams.manager import TeamError, TeamManager
from birdcode.teams.models import AgentTeam, TeammateInfo, TeammateState
from birdcode.tools.send_message import SendMessageParams, SendMessageTool
from birdcode.tools.task_stop import TaskStopParams, TaskStopTool


def _member(
    *,
    name: str = "worker",
    agent_id: str = "worker-1",
    state: TeammateState = TeammateState.RUNNING,
    worktree_path: str = "",
    backend_type: str = "in-process",
) -> TeammateInfo:
    return TeammateInfo(
        name=name,
        agent_id=agent_id,
        agent_type="general-purpose",
        model="test",
        worktree_path=worktree_path,
        backend_type=backend_type,
        state=state,
    )


def test_teammate_state_replaces_ambiguous_active_flag() -> None:
    member = _member(state=TeammateState.IDLE)

    assert member.is_active is False
    assert member.is_busy is False
    assert member.is_reachable is True
    assert member.to_dict()["state"] == "idle"


@pytest.mark.parametrize("state", [TeammateState.RUNNING, TeammateState.IDLE])
def test_loaded_reachable_member_becomes_orphaned_without_runtime_handle(
    tmp_path: Path,
    state: TeammateState,
) -> None:
    with patch("pathlib.Path.home", return_value=tmp_path):
        team_dir = tmp_path / ".birdcode" / "teams" / "alpha"
        team_dir.mkdir(parents=True)
        team = AgentTeam(
            name="alpha",
            lead_agent_id="lead",
            members=[_member(state=state)],
            config_path=str(team_dir / "config.json"),
        )
        team.save()

        loaded = TeamManager().get_team("alpha")

    assert loaded is not None
    assert loaded.members[0].state is TeammateState.ORPHANED


def test_independent_child_load_preserves_parent_owned_lifecycle_state(
    tmp_path: Path,
) -> None:
    with patch("pathlib.Path.home", return_value=tmp_path):
        team_dir = tmp_path / ".birdcode" / "teams" / "alpha"
        team_dir.mkdir(parents=True)
        team = AgentTeam(
            name="alpha",
            lead_agent_id="lead",
            members=[_member(state=TeammateState.RUNNING)],
            config_path=str(team_dir / "config.json"),
        )
        team.save()

        loaded = TeamManager().get_team("alpha", recover_orphans=False)

    assert loaded is not None
    assert loaded.members[0].state is TeammateState.RUNNING


def test_structured_turn_event_updates_state_and_delivers_result_once(
    tmp_path: Path,
) -> None:
    team = AgentTeam(
        name="alpha",
        lead_agent_id="lead",
        members=[_member()],
        config_path=str(tmp_path / "team" / "config.json"),
    )
    team.save()
    manager = TeamManager()
    manager._teams["alpha"] = team
    mailbox = Mailbox(tmp_path / "mailbox")
    manager._mailboxes["alpha"] = mailbox
    mailbox.write(
        "lead",
        create_message(
            from_agent="worker",
            to_agent="lead",
            content="finished",
            summary="worker completed",
            message_type="teammate_event",
            metadata={
                "event_type": "turn_completed",
                "agent_id": "worker-1",
                "turn_id": "turn-1",
                "result": "actual result",
            },
        ),
    )

    notes = manager.drain_lead_mailbox()

    assert team.members[0].state is TeammateState.IDLE
    assert len(notes) == 1
    assert "actual result" in notes[0]
    assert manager.drain_lead_mailbox() == []


@pytest.mark.asyncio
async def test_team_worker_stays_reachable_for_follow_up_until_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "birdcode.agents.task_manager.TEAM_MAILBOX_POLL_INTERVAL", 0.001, raising=False
    )
    supervisor = BackgroundTaskSupervisor()
    inbox: list[object] = []
    empty_polls = {"remaining": 61}
    mailbox = MagicMock()

    def consume(_agent_id: str) -> list[object]:
        if empty_polls["remaining"]:
            empty_polls["remaining"] -= 1
            return []
        messages = list(inbox)
        inbox.clear()
        return messages

    mailbox.consume.side_effect = consume
    team_manager = MagicMock()
    team_manager.get_team.return_value = SimpleNamespace(lead_agent_id="lead")
    team_manager.get_mailbox.return_value = mailbox

    agent = MagicMock()
    agent.agent_id = "worker-1"
    agent.team_name = "alpha"
    agent._team_manager = team_manager
    agent.total_input_tokens = 0
    agent.total_output_tokens = 0
    agent.close = AsyncMock()
    agent.run_to_completion = AsyncMock(side_effect=["initial result", "follow-up result"])
    manager = TaskManager(task_supervisor=supervisor)

    task_id = manager.launch(agent, "initial", name="worker")
    for _ in range(100):
        await asyncio.sleep(0.001)
        if team_manager.on_teammate_turn_completed.called:
            break

    task = manager.get(task_id)
    assert task is not None
    assert task.status == "running"
    assert manager.poll_completed() == []
    team_manager.on_teammate_turn_completed.assert_called_once_with(
        "worker-1", "initial result", turn_name="worker"
    )

    inbox.append(
        SimpleNamespace(
            message_type="text", from_agent="lead", content="continue"
        )
    )
    for _ in range(200):
        await asyncio.sleep(0.001)
        if agent.run_to_completion.await_count == 2:
            break

    assert agent.run_to_completion.await_count == 2
    assert agent.run_to_completion.await_args_list[1].args == ("[Message from lead] continue",)
    assert manager.cancel(task_id) is True
    await supervisor.wait(task_id)
    team_manager.on_teammate_stopped.assert_called_once_with("worker-1")


@pytest.mark.asyncio
async def test_pane_child_waits_for_follow_up_until_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages = [
        [SimpleNamespace(message_type="text", from_agent="lead", content="continue")],
        [
            SimpleNamespace(
                message_type="shutdown_request",
                from_agent="lead",
                content="stop",
            )
        ],
    ]
    mailbox = MagicMock()
    mailbox.consume.side_effect = lambda _agent_id: messages.pop(0)
    team_manager = MagicMock()
    team_manager.get_team.return_value = SimpleNamespace(lead_agent_id="lead")
    team_manager.get_mailbox.return_value = mailbox
    agent = MagicMock()
    agent.run_to_completion = AsyncMock(return_value="follow-up result")
    events: list[tuple[str, str]] = []

    async def no_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr("birdcode.__main__.asyncio.sleep", no_sleep)
    monkeypatch.setattr(
        "birdcode.__main__._write_team_child_event",
        lambda _manager, _context, *, event_type, result: events.append(
            (event_type, result)
        ),
    )

    await _run_team_child_mailbox_loop(
        agent,
        MagicMock(),
        team_manager,
        {
            "team_name": "alpha",
            "agent_id": "worker-1",
            "teammate_name": "worker",
        },
        "initial result",
    )

    assert agent.run_to_completion.await_args.args[0] == "[Message from lead] continue"
    assert events == [
        ("turn_completed", "initial result"),
        ("turn_started", ""),
        ("turn_completed", "follow-up result"),
        ("worker_stopped", "Teammate stopped"),
    ]


@pytest.mark.asyncio
async def test_send_message_rejects_stopped_member() -> None:
    team = AgentTeam(
        name="alpha",
        lead_agent_id="lead",
        members=[_member(state=TeammateState.STOPPED)],
    )
    manager = MagicMock()
    manager.get_team.return_value = team
    mailbox = MagicMock()
    manager.get_mailbox.return_value = mailbox
    manager.resolve_recipient.return_value = "worker-1"
    tool = SendMessageTool(manager, "alpha", "lead", "lead")

    result = await tool.execute(
        SendMessageParams(to="worker", message="continue", summary="continue work")
    )

    assert result.is_error is True
    assert "stopped" in result.output.lower()
    mailbox.write.assert_not_called()


@pytest.mark.asyncio
async def test_task_stop_uses_team_manager_lifecycle() -> None:
    manager = MagicMock()
    manager.stop_teammate = AsyncMock(
        return_value=_member(state=TeammateState.STOPPED)
    )
    tool = TaskStopTool(manager)

    result = await tool.execute(TaskStopParams(agent_id="worker-1"))

    assert result.is_error is False
    manager.stop_teammate.assert_awaited_once_with("worker-1")


@pytest.mark.asyncio
async def test_team_delete_preserves_retryable_state_after_partial_cleanup(
    tmp_path: Path,
) -> None:
    worktree_manager = MagicMock()
    clean = SimpleNamespace(status="clean", inspection_error="")
    worktree_manager.inspect_changes = AsyncMock(return_value=(MagicMock(), clean))
    worktree_manager.remove = AsyncMock(
        side_effect=[None, RuntimeError("second removal failed")]
    )
    manager = TeamManager(worktree_manager=worktree_manager)

    with patch("pathlib.Path.home", return_value=tmp_path):
        team = manager.create_team("alpha", "lead", teammate_mode="in-process")
        first = _member(
            name="first",
            agent_id="first-1",
            state=TeammateState.STOPPED,
            worktree_path="/repo/team-alpha/first",
        )
        second = _member(
            name="second",
            agent_id="second-1",
            state=TeammateState.STOPPED,
            worktree_path="/repo/team-alpha/second",
        )
        manager.register_member(team.name, first)
        manager.register_member(team.name, second)

        with pytest.raises(TeamError, match="second"):
            await manager.delete_team(team.name)

        assert first.worktree_path == ""
        assert second.worktree_path.endswith("/second")
        assert manager.get_team(team.name) is team

        worktree_manager.remove.side_effect = None
        worktree_manager.remove.return_value = None
        await manager.delete_team(team.name)

    assert manager.get_team_for_teammate("first-1") is None
    assert manager.get_team_for_teammate("second-1") is None


@pytest.mark.asyncio
async def test_team_delete_fails_when_pane_cannot_be_terminated(
    tmp_path: Path,
) -> None:
    manager = TeamManager()
    with patch("pathlib.Path.home", return_value=tmp_path):
        team = manager.create_team("alpha", "lead", teammate_mode="in-process")
        member = _member(
            state=TeammateState.IDLE,
            backend_type="tmux",
        )
        manager.register_member(team.name, member)
        manager.register_pane_id(member.agent_id, "%12")
        # No child answers the shutdown request, so deletion falls back to kill.
        manager.shutdown_grace_s = 0.01

        with (
            patch.object(manager, "_kill_pane", return_value=False),
            pytest.raises(TeamError, match="terminate"),
        ):
            await manager.delete_team(team.name)

        assert manager.get_team(team.name) is team


@pytest.mark.asyncio
async def test_team_delete_does_not_kill_stale_handle_for_stopped_member(
    tmp_path: Path,
) -> None:
    manager = TeamManager()
    with patch("pathlib.Path.home", return_value=tmp_path):
        team = manager.create_team("alpha", "lead", teammate_mode="in-process")
        member = _member(
            state=TeammateState.STOPPED,
            backend_type="tmux",
        )
        manager.register_member(team.name, member)
        manager.register_pane_id(member.agent_id, "%12")

        with patch.object(manager, "_kill_pane") as kill_pane:
            await manager.delete_team(team.name)

    kill_pane.assert_not_called()
    assert member.backend_handle == ""
    assert manager.get_pane_id(member.agent_id) is None


@pytest.mark.asyncio
async def test_team_delete_reports_directory_removal_failure(
    tmp_path: Path,
) -> None:
    manager = TeamManager()
    with patch("pathlib.Path.home", return_value=tmp_path):
        team = manager.create_team("alpha", "lead", teammate_mode="in-process")
        with (
            patch("shutil.rmtree", side_effect=PermissionError("denied")),
            pytest.raises(TeamError, match="team directory"),
        ):
            await manager.delete_team(team.name)

        assert manager.get_team(team.name) is team
