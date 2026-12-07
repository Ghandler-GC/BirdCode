"""The lead plans on the task board and dispatches work in batches.

The lead has its own board tools and SendMessage. Assigning a task whose
prerequisites are done wakes the assignee through its mailbox; finishing a
prerequisite wakes the owners of tasks it unblocks. Every notification the
lead receives ends with a snapshot: which tasks can be dispatched now and
which teammates are idle, so it can hand out several tasks in one turn.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from birdcode.agents.tool_filter import apply_coordinator_filter, build_teammate_tools
from birdcode.teams.mailbox import Mailbox
from birdcode.teams.manager import TeamManager
from birdcode.teams.models import AgentTeam, TeammateInfo, TeammateState
from birdcode.teams.shared_task import SharedTaskStore, TaskConflict
from birdcode.tools import ToolRegistry
from birdcode.tools.lead_team_tools import LEAD_TEAM_TOOL_NAMES, build_lead_team_tools

LEAD_ID = "lead-agent-1"


def _member(name: str, agent_type: str = "general-purpose", state=TeammateState.IDLE) -> TeammateInfo:
    return TeammateInfo(
        name=name,
        agent_id=f"{name}-id",
        agent_type=agent_type,
        model="test",
        worktree_path="",
        backend_type="in-process",
        state=state,
    )


def _add_team(manager: TeamManager, root: Path, name: str, members: list[TeammateInfo]) -> SharedTaskStore:
    team_dir = root / name
    team = AgentTeam(name=name, lead_agent_id=LEAD_ID, members=members, config_path=str(team_dir / "config.json"))
    team.save()
    manager._teams[name] = team
    manager._mailboxes[name] = Mailbox(team_dir / "mailbox")
    store = SharedTaskStore(team_dir / "tasks.json")
    store.init_empty()
    manager._task_stores[name] = store
    return store


def _lead_tools(manager: TeamManager) -> dict:
    return {tool.name: tool for tool in build_lead_team_tools(manager)}


def _run(tool, **params):
    return asyncio.run(tool.execute(tool.params_model(**params)))


def _inbox(manager: TeamManager, team: str, agent_id: str) -> list[str]:
    return [message.content for message in manager.get_mailbox(team).consume(agent_id)]


# ── the lead has board tools ────────────────────────────────────────────


def test_coordinator_mode_keeps_the_lead_board_tools_and_send_message() -> None:
    registry = ToolRegistry()
    for tool in build_lead_team_tools(TeamManager()):
        registry.register(tool)

    kept = {tool.name for tool in apply_coordinator_filter(registry).list_tools()}

    assert {"TaskCreate", "TaskList", "TaskGet", "TaskUpdate", "SendMessage"} <= set(LEAD_TEAM_TOOL_NAMES)
    assert set(LEAD_TEAM_TOOL_NAMES) <= kept


@pytest.mark.parametrize("source", ["builtin", "project"])
def test_one_shot_sub_agents_do_not_inherit_the_lead_board_tools(source: str) -> None:
    # Sub-agents inherit the lead registry minus a deny list; without this a
    # one-shot helper could plan or message the team as "lead".
    from birdcode.agents.parser import AgentDef
    from birdcode.agents.tool_filter import resolve_agent_tools

    registry = ToolRegistry()
    for tool in build_lead_team_tools(TeamManager()):
        registry.register(tool)
    definition = AgentDef(agent_type="helper", when_to_use="d", source=source)

    inherited = {tool.name for tool in resolve_agent_tools(registry, definition).list_tools()}

    assert inherited.isdisjoint(LEAD_TEAM_TOOL_NAMES)


def test_lead_tools_pick_the_only_team_and_ask_when_there_are_several(tmp_path: Path) -> None:
    manager = TeamManager()
    tools = _lead_tools(manager)

    missing = _run(tools["TaskCreate"], title="t")
    assert missing.is_error and "TeamCreate" in missing.output

    store = _add_team(manager, tmp_path, "alpha", [])
    created = _run(tools["TaskCreate"], title="t")
    assert not created.is_error
    assert store.list_tasks()[0].created_by == "lead"

    _add_team(manager, tmp_path, "beta", [])
    ambiguous = _run(tools["TaskList"])
    assert ambiguous.is_error and "alpha" in ambiguous.output and "beta" in ambiguous.output
    chosen = _run(tools["TaskList"], team_name="alpha")
    assert not chosen.is_error and "[1] t" in chosen.output


def test_lead_can_message_a_teammate(tmp_path: Path) -> None:
    manager = TeamManager()
    _add_team(manager, tmp_path, "alpha", [_member("worker")])

    result = _run(_lead_tools(manager)["SendMessage"], to="worker", message="改用 5433 端口", summary="port change")

    assert not result.is_error
    [message] = manager.get_mailbox("alpha").consume("worker-id")
    assert (message.from_agent, message.content) == ("lead", "改用 5433 端口")


# ── assignment wakes the assignee ───────────────────────────────────────


def test_assigning_a_ready_task_wakes_the_assignee(tmp_path: Path) -> None:
    manager = TeamManager()
    store = _add_team(manager, tmp_path, "alpha", [_member("worker"), _member("tester")])
    tools = _lead_tools(manager)

    _run(tools["TaskCreate"], title="实现登录接口", assignee="worker")
    later = store.create(title="写测试")
    _run(tools["TaskUpdate"], task_id=later.id, assignee="tester")

    [to_worker] = _inbox(manager, "alpha", "worker-id")
    assert "[1] 实现登录接口" in to_worker and "TaskClaim" in to_worker
    [to_tester] = _inbox(manager, "alpha", "tester-id")
    assert "[2] 写测试" in to_tester


def test_a_waiting_task_wakes_its_assignee_only_when_the_prerequisite_completes(tmp_path: Path) -> None:
    manager = TeamManager()
    store = _add_team(manager, tmp_path, "alpha", [_member("worker"), _member("tester")])
    lead = _lead_tools(manager)
    first = store.create(title="实现登录接口")

    waiting = _run(lead["TaskCreate"], title="写测试", assignee="tester", blocked_by=[first.id])
    assert "1" in waiting.output and _inbox(manager, "alpha", "tester-id") == []

    worker_tools = {
        tool.name: tool
        for tool in build_teammate_tools(ToolRegistry(), manager, "alpha", "worker-id", "worker", "in-process")
        .list_tools()
    }
    _run(worker_tools["TaskClaim"], task_id=first.id)
    _run(worker_tools["TaskUpdate"], task_id=first.id, status="completed")

    [message] = _inbox(manager, "alpha", "tester-id")
    assert "[2] 写测试" in message


def test_assigning_to_a_teammate_that_does_not_exist_yet_says_so(tmp_path: Path) -> None:
    manager = TeamManager()
    _add_team(manager, tmp_path, "alpha", [])

    result = _run(_lead_tools(manager)["TaskCreate"], title="t", assignee="worker")

    assert not result.is_error
    assert "worker" in result.output and "Agent" in result.output


# ── prerequisites are enforced ──────────────────────────────────────────


def test_a_task_cannot_start_before_its_prerequisites_complete(tmp_path: Path) -> None:
    store = SharedTaskStore(tmp_path / "tasks.json")
    store.init_empty()
    first = store.create(title="first")
    via_blocked_by = store.create(title="second", blocked_by=[first.id])
    via_blocks = store.create(title="third")
    store.update(first.id, add_blocks=[via_blocks.id])

    for task in (via_blocked_by, via_blocks):
        with pytest.raises(TaskConflict, match=r"\[1\] first"):
            store.claim(task.id, "A")
    with pytest.raises(TaskConflict, match="first"):
        store.update(via_blocked_by.id, status="in_progress", actor="A")

    store.update(first.id, status="completed")
    assert store.claim(via_blocked_by.id, "A").status == "in_progress"
    assert store.claim(via_blocks.id, "B").status == "in_progress"


def test_unknown_prerequisites_are_rejected(tmp_path: Path) -> None:
    store = SharedTaskStore(tmp_path / "tasks.json")
    store.init_empty()
    task = store.create(title="t")

    with pytest.raises(TaskConflict, match="99"):
        store.create(title="u", blocked_by=["99"])
    with pytest.raises(TaskConflict, match="99"):
        store.update(task.id, add_blocked_by=["99"])
    with pytest.raises(TaskConflict):
        store.update(task.id, add_blocked_by=[task.id])


# ── the lead sees people and gets a dispatch snapshot ───────────────────


def test_task_list_shows_members_with_role_state_and_current_task(tmp_path: Path) -> None:
    manager = TeamManager()
    store = _add_team(
        manager,
        tmp_path,
        "alpha",
        [_member("scout", "Explore"), _member("worker", state=TeammateState.RUNNING)],
    )
    task = store.create(title="实现登录接口")
    store.claim(task.id, "worker")

    output = _run(_lead_tools(manager)["TaskList"]).output

    assert "scout (Explore) idle" in output
    assert "worker (general-purpose) running — [1] 实现登录接口" in output


def test_lead_notification_lists_dispatchable_tasks_and_idle_teammates(tmp_path: Path) -> None:
    manager = TeamManager()
    store = _add_team(
        manager,
        tmp_path,
        "alpha",
        [
            _member("scout", "Explore"),
            _member("worker", state=TeammateState.RUNNING),
            _member("queued"),
        ],
    )
    running = store.create(title="running")
    store.claim(running.id, "worker")
    store.create(title="ready")
    store.create(title="waiting", blocked_by=[running.id])
    broken = store.create(title="broken")
    store.update(broken.id, status="failed", error="boom")
    store.create(title="stuck", blocked_by=[broken.id])
    store.create(title="handed out", assignee="queued")
    store.create(title="later", assignee="scout", blocked_by=[running.id])

    manager.on_teammate_turn_completed("scout-id", "看完了")
    [note] = manager.drain_lead_mailbox()

    assert "可派发" in note and "[2] ready" in note
    assert "[3] waiting" not in note.split("可派发")[1].split("\n")[0]
    assert "空闲队友" in note and "scout (Explore)" in note
    # queued already has a ready task waiting for it, worker is busy.
    idle_line = next(line for line in note.splitlines() if "空闲队友" in line)
    assert "queued" not in idle_line and "worker" not in idle_line
    # scout is free now but its next task is already lined up.
    assert "scout (Explore)（已排 [7]" in idle_line
    assert "[5] stuck" in note and "[4] broken" in note


def test_parallel_plan_runs_two_tasks_at_once_and_releases_the_join(tmp_path: Path) -> None:
    manager = TeamManager()
    store = _add_team(manager, tmp_path, "alpha", [_member("a"), _member("b")])
    lead = _lead_tools(manager)
    _run(lead["TaskCreate"], title="backend")
    _run(lead["TaskCreate"], title="frontend")
    _run(lead["TaskCreate"], title="integrate", blocked_by=["1", "2"])

    # One lead turn hands out both independent tasks.
    _run(lead["TaskUpdate"], task_id="1", assignee="a")
    _run(lead["TaskUpdate"], task_id="2", assignee="b")
    assert len(_inbox(manager, "alpha", "a-id")) == 1
    assert len(_inbox(manager, "alpha", "b-id")) == 1

    def teammate(name: str) -> dict:
        registry = build_teammate_tools(ToolRegistry(), manager, "alpha", f"{name}-id", name, "in-process")
        return {tool.name: tool for tool in registry.list_tools()}

    a, b = teammate("a"), teammate("b")
    _run(a["TaskClaim"], task_id="1")
    _run(b["TaskClaim"], task_id="2")
    _run(a["TaskUpdate"], task_id="1", status="completed")
    manager.on_teammate_turn_completed("a-id", "backend done")
    [first] = manager.drain_lead_mailbox()
    assert "[3] integrate" not in first.split("可派发")[-1]

    _run(b["TaskUpdate"], task_id="2", status="completed")
    manager.on_teammate_turn_completed("b-id", "frontend done")
    [second] = manager.drain_lead_mailbox()
    dispatch_line = next(line for line in second.splitlines() if "可派发" in line)
    assert "[3] integrate" in dispatch_line
    idle_line = next(line for line in second.splitlines() if "空闲队友" in line)
    assert "a (" in idle_line and "b (" in idle_line
    assert store.get("3").status == "pending"
