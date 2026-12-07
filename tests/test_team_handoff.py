"""The lead hands off to its teammates instead of waiting inside its turn.

Once everything that can start has been handed out and a teammate is
working, the runtime ends the lead's turn: one tool-free call lets it tell the
user what it dispatched, then the turn ends and teammate reports wake it up.
Teammate history is recorded per member and deleted with the team.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from birdcode.conversation import ConversationManager
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.langgraph_runtime.loop_guard import LOOP_GUARD_STOP_KEY
from birdcode.runtime.events import ErrorEvent, StuckReport
from birdcode.teams.backend_detect import detect_backend
from birdcode.teams.mailbox import create_message
from birdcode.teams.manager import TeamManager
from birdcode.teams.models import BackendType, TeammateState
from birdcode.tools import ToolRegistry

from test_loop_guard_stop import _Echo, _Model
from test_team_lead_dispatch import LEAD_ID, _add_team, _member


# ── when the lead's turn should end ─────────────────────────────────────


def _team(tmp_path: Path, *members) -> tuple[TeamManager, Any]:
    manager = TeamManager()
    store = _add_team(manager, tmp_path, "alpha", list(members))
    store.set_goal("goal", "tests pass")
    return manager, store


def test_handoff_is_due_once_all_ready_work_is_out_and_someone_works(tmp_path: Path) -> None:
    manager, store = _team(tmp_path, _member("worker", state=TeammateState.RUNNING))
    task = store.create(title="build", assignee="worker")
    store.claim(task.id, "worker")

    reason = manager.lead_handoff_reason(LEAD_ID)

    assert "[1] build" in reason and "worker" in reason
    # Only the lead of the team is handed off, never a teammate.
    assert manager.lead_handoff_reason("worker-id") == ""


def test_an_assigned_task_the_teammate_has_not_picked_up_counts_as_work(tmp_path: Path) -> None:
    manager, store = _team(tmp_path, _member("worker"))
    store.create(title="build", assignee="worker")
    manager.get_mailbox("alpha").write(
        "worker-id", create_message(from_agent="lead", to_agent="worker-id", content="go")
    )

    assert manager.lead_handoff_reason(LEAD_ID) != ""


def test_no_handoff_while_work_can_still_be_dispatched(tmp_path: Path) -> None:
    manager, store = _team(
        tmp_path, _member("worker", state=TeammateState.RUNNING), _member("helper")
    )
    first = store.create(title="build", assignee="worker")
    store.claim(first.id, "worker")
    store.create(title="docs")  # ready, nobody assigned

    assert manager.lead_handoff_reason(LEAD_ID) == ""


def test_no_handoff_while_a_task_waits_for_a_teammate_not_spawned_yet(tmp_path: Path) -> None:
    manager, store = _team(tmp_path, _member("worker", state=TeammateState.RUNNING))
    first = store.create(title="build", assignee="worker")
    store.claim(first.id, "worker")
    store.create(title="review", assignee="reviewer")  # the lead still has to spawn it

    assert manager.lead_handoff_reason(LEAD_ID) == ""
    manager.on_teammate_turn_completed("worker-id", "done")
    [note] = manager.drain_lead_mailbox()
    assert "reviewer" in note


def test_no_handoff_while_a_waiting_task_is_assigned_to_a_teammate_not_spawned(
    tmp_path: Path,
) -> None:
    # Seen with a real model: the verifier's task waited on the build, the lead
    # assigned it to "verifier" but had not spawned it yet, and was cut off.
    manager, store = _team(tmp_path, _member("worker", state=TeammateState.RUNNING))
    build = store.create(title="build", assignee="worker")
    store.claim(build.id, "worker")
    store.create(title="verify", assignee="verifier", blocked_by=[build.id])

    assert manager.lead_handoff_reason(LEAD_ID) == ""


def test_no_handoff_when_a_report_is_waiting_or_nothing_is_running(tmp_path: Path) -> None:
    manager, store = _team(tmp_path, _member("worker", state=TeammateState.RUNNING))
    task = store.create(title="build", assignee="worker")
    store.claim(task.id, "worker")
    manager.get_mailbox("alpha").write(
        LEAD_ID, create_message(from_agent="worker", to_agent=LEAD_ID, content="question")
    )
    assert manager.lead_handoff_reason(LEAD_ID) == ""

    manager.drain_lead_mailbox()
    store.update(task.id, status="completed")
    manager.get_team("alpha").members[0].set_state(TeammateState.IDLE)
    # All tasks ended: the lead reviews the result itself.
    assert manager.lead_handoff_reason(LEAD_ID) == ""


def test_no_handoff_while_a_task_is_stuck_behind_a_failed_one(tmp_path: Path) -> None:
    manager, store = _team(
        tmp_path, _member("worker", state=TeammateState.RUNNING), _member("helper")
    )
    broken = store.create(title="broken", assignee="helper")
    store.claim(broken.id, "helper")
    store.update(broken.id, status="failed", error="boom")
    store.create(title="after", blocked_by=[broken.id])
    running = store.create(title="other", assignee="worker")
    store.claim(running.id, "worker")

    assert manager.lead_handoff_reason(LEAD_ID) == ""


# ── the runtime ends the turn ───────────────────────────────────────────


class _Board:
    """Stands in for the team manager; hands off once a tool step has run."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        self.asked: list[str] = []

    def lead_handoff_reason(self, agent_id: str) -> str:
        self.asked.append(agent_id)
        return self.reason


def _lead(model: _Model, echo: _Echo, board: _Board) -> LangChainRuntimeAgent:
    registry = ToolRegistry()
    registry.register(echo)
    agent = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="lead-handoff",
    )
    agent._team_manager = board
    return agent


@pytest.mark.asyncio
async def test_lead_turn_ends_with_a_tool_free_reply_after_dispatch() -> None:
    model, echo = _Model(), _Echo()
    runtime = _lead(model, echo, _Board("进行中：[1] build（worker）"))
    runtime.max_iterations = 5  # without a handoff the scripted model never stops
    drained: list[int] = []

    def notes() -> list[str]:
        drained.append(len(model.calls))
        return []

    runtime.notification_fn = notes
    conversation = ConversationManager()
    conversation.add_user_message("build it with the team")

    events = [event async for event in runtime.run(conversation)]

    # The first call of a request is never cut: the lead must see what woke it.
    assert echo.runs == 1 and len(model.calls) == 2
    notice = model.calls[-1][-1]
    assert isinstance(notice, HumanMessage)
    assert notice.additional_kwargs[LOOP_GUARD_STOP_KEY] == "team_handoff"
    assert "[1] build" in notice.text
    # Reports that arrive now stay queued for the turn that wakes the lead.
    assert drained == [0]
    graph = await runtime._ensure_graph()
    final = list((await graph.aget_state(runtime._config())).values["messages"])[-1]
    assert isinstance(final, AIMessage) and not final.tool_calls
    # Handing off is normal, not a failure.
    assert not [e for e in events if isinstance(e, (ErrorEvent, StuckReport))]
    await runtime.close()


@pytest.mark.asyncio
async def test_lead_keeps_working_when_no_handoff_is_due() -> None:
    model, echo = _Model(), _Echo()
    runtime = _lead(model, echo, _Board(""))
    runtime.max_iterations = 3
    conversation = ConversationManager()
    conversation.add_user_message("work")

    [event async for event in runtime.run(conversation)]

    assert echo.runs == 3
    await runtime.close()


# ── teammates run in-process unless panes are asked for ─────────────────


def test_interactive_default_is_in_process_even_with_tmux_around() -> None:
    with (
        patch.dict(os.environ, {"TMUX": "/tmp/tmux,1,0"}, clear=True),
        patch("birdcode.teams.backend_detect.shutil.which", return_value="/usr/bin/tmux"),
    ):
        assert detect_backend("", is_interactive=True) is BackendType.IN_PROCESS
        assert detect_backend("tmux", is_interactive=True) is BackendType.TMUX
        # -p still never opens panes.
        assert detect_backend("tmux", is_interactive=False) is BackendType.IN_PROCESS


def test_tmux_is_a_valid_teammate_mode() -> None:
    from birdcode.validator import ConfigError, validate_config_structure

    assert validate_config_structure({"teammate_mode": "tmux"})["teammate_mode"] == "tmux"
    with pytest.raises(ConfigError):
        validate_config_structure({"teammate_mode": "screen"})


# ── teammate history goes with the team ─────────────────────────────────


async def _thread_ids(path: Path) -> set[str]:
    import aiosqlite

    async with aiosqlite.connect(path) as db:
        rows = await (await db.execute("SELECT DISTINCT thread_id FROM checkpoints")).fetchall()
    return {row[0] for row in rows}


@pytest.mark.asyncio
async def test_deleting_a_team_deletes_its_teammates_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("pathlib.Path.home", classmethod(lambda cls: tmp_path))
    project = tmp_path / "project"
    project.mkdir()

    class _Answer(_Model):
        async def ainvoke(self, messages, **kwargs):
            self.calls.append(list(messages))
            return AIMessage(content="done")

    agents = {}
    for session in ("lead-session", "mate-session"):
        agent = LangChainRuntimeAgent(
            model=_Answer(), registry=ToolRegistry(), protocol="anthropic",
            work_dir=str(project), session_id=session,
        )
        await agent.run_to_completion("hi")
        await agent.close()
        agents[session] = agent
    checkpoints = agents["lead-session"].checkpoint_path
    mate = agents["mate-session"]
    (Path(mate.session_dir) / "result.txt").write_text("cached tool output")
    assert await _thread_ids(checkpoints) == {"lead-session", "mate-session"}

    manager = TeamManager()
    worker = _member("worker")
    worker.session_id = mate.session_id
    worker.checkpoint_path = str(mate.checkpoint_path)
    worker.session_dir = str(mate.session_dir)
    _add_team(manager, tmp_path / ".birdcode" / "teams", "alpha", [worker])

    await manager.delete_team("alpha")

    assert await _thread_ids(checkpoints) == {"lead-session"}
    assert not Path(mate.session_dir).exists()


def test_member_history_location_survives_a_reload() -> None:
    from birdcode.teams.models import TeammateInfo

    member = _member("worker")
    member.session_id, member.checkpoint_path, member.session_dir = "s", "/p/c.sqlite", "/p/s"

    loaded = TeammateInfo.from_dict(member.to_dict())

    assert (loaded.session_id, loaded.checkpoint_path, loaded.session_dir) == ("s", "/p/c.sqlite", "/p/s")
