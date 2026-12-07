"""Shared task board: claiming is exclusive and failures are recorded.

A claim is checked and written under one lock, so two teammates cannot both
own a task. When a teammate fails, the unfinished tasks it owned are marked
failed with the reason, and the lead is told which ones.
"""

from __future__ import annotations

import asyncio
import multiprocessing
from pathlib import Path

import pytest

from birdcode.teams.mailbox import Mailbox, create_message
from birdcode.teams.manager import TeamManager
from birdcode.teams.models import AgentTeam, TeammateInfo, TeammateState
from birdcode.teams.shared_task import SharedTaskStore, TaskConflict
from birdcode.tools.task_claim import TaskClaimParams, TaskClaimTool
from birdcode.tools.task_get import TaskGetParams, TaskGetTool
from birdcode.tools.task_list import TaskListParams, TaskListTool
from birdcode.tools.task_update import TaskUpdateParams, TaskUpdateTool


def _claim_in_process(path: str, task_id: str, name: str, start, results) -> None:
    start.wait(10)
    try:
        SharedTaskStore(path).claim(task_id, name)
    except TaskConflict:
        results.put((name, False))
    else:
        results.put((name, True))


def test_two_processes_claiming_one_task_have_exactly_one_winner(tmp_path: Path) -> None:
    path = str(tmp_path / "tasks.json")
    store = SharedTaskStore(path)
    store.init_empty()
    task = store.create(title="实现登录接口")
    context = multiprocessing.get_context("spawn")
    start = context.Event()
    results = context.Queue()
    processes = [
        context.Process(target=_claim_in_process, args=(path, task.id, name, start, results))
        for name in ("A", "B")
    ]
    for process in processes:
        process.start()
    start.set()
    for process in processes:
        process.join(timeout=20)
        assert process.exitcode == 0
    outcomes = dict(results.get(timeout=5) for _ in processes)

    assert sorted(outcomes.values()) == [False, True]
    winner = next(name for name, won in outcomes.items() if won)
    claimed = SharedTaskStore(path).get(task.id)
    assert claimed is not None
    assert (claimed.assignee, claimed.status) == (winner, "in_progress")


def _store(tmp_path: Path) -> SharedTaskStore:
    store = SharedTaskStore(tmp_path / "tasks.json")
    store.init_empty()
    return store


def test_claim_rules(tmp_path: Path) -> None:
    store = _store(tmp_path)
    free = store.create(title="free")
    mine = store.create(title="pre-assigned", assignee="A")
    blocked = store.create(title="blocked")
    store.update(blocked.id, status="blocked")
    done = store.create(title="done")
    store.update(done.id, status="completed")

    assert store.claim(free.id, "A").assignee == "A"
    # Claiming again is a no-op for the owner, refused for anyone else.
    assert store.claim(free.id, "A").status == "in_progress"
    with pytest.raises(TaskConflict, match="A"):
        store.claim(free.id, "B")
    with pytest.raises(TaskConflict, match="A"):
        store.claim(mine.id, "B")
    assert store.claim(mine.id, "A").status == "in_progress"
    with pytest.raises(TaskConflict, match="blocked"):
        store.claim(blocked.id, "A")
    with pytest.raises(TaskConflict, match="completed"):
        store.claim(done.id, "A")
    assert store.claim("404", "A") is None


def test_failed_task_can_be_claimed_by_another_teammate_and_loses_its_error(tmp_path: Path) -> None:
    store = _store(tmp_path)
    task = store.create(title="t", assignee="A")
    store.update(task.id, status="failed", error="A crashed")

    claimed = store.claim(task.id, "B")

    assert (claimed.assignee, claimed.status, claimed.error) == ("B", "in_progress", "")


def _tools(tmp_path: Path, agent_name: str):
    store = _store(tmp_path) if not (tmp_path / "tasks.json").exists() else SharedTaskStore(tmp_path / "tasks.json")
    manager = TeamManager()
    manager._task_stores["alpha"] = store
    return store, manager


def test_claim_tool_reports_the_current_owner(tmp_path: Path) -> None:
    store, manager = _tools(tmp_path, "B")
    task = store.create(title="t")
    store.claim(task.id, "A")

    result = asyncio.run(TaskClaimTool(manager, "alpha", "B").execute(TaskClaimParams(task_id=task.id)))

    assert result.is_error
    assert "A" in result.output


def test_assigning_yourself_through_update_is_checked_like_a_claim(tmp_path: Path) -> None:
    store, manager = _tools(tmp_path, "B")
    task = store.create(title="t")
    store.claim(task.id, "A")
    tool = TaskUpdateTool(manager, "alpha", "B")

    taken = asyncio.run(tool.execute(TaskUpdateParams(task_id=task.id, assignee="B", status="in_progress")))
    assert taken.is_error and "A" in taken.output
    assert store.get(task.id).assignee == "A"

    # Assigning someone else (reassignment) is still allowed.
    moved = asyncio.run(tool.execute(TaskUpdateParams(task_id=task.id, assignee="C")))
    assert not moved.is_error
    assert store.get(task.id).assignee == "C"


def test_failed_status_carries_an_error_that_list_and_get_show(tmp_path: Path) -> None:
    store, manager = _tools(tmp_path, "A")
    task = store.create(title="t", assignee="A")
    update = TaskUpdateTool(manager, "alpha", "A")

    result = asyncio.run(update.execute(TaskUpdateParams(task_id=task.id, status="failed", error="依赖装不上")))
    assert not result.is_error
    listed = asyncio.run(TaskListTool(manager, "alpha").execute(TaskListParams()))
    shown = asyncio.run(TaskGetTool(manager, "alpha").execute(TaskGetParams(task_id=task.id)))
    assert "failed" in listed.output and "依赖装不上" in listed.output
    assert "依赖装不上" in shown.output

    # Leaving the failed state clears the stale reason.
    asyncio.run(update.execute(TaskUpdateParams(task_id=task.id, status="pending")))
    assert store.get(task.id).error == ""


def _team(tmp_path: Path) -> tuple[TeamManager, AgentTeam, SharedTaskStore, Mailbox]:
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
        name="alpha", lead_agent_id="lead", members=[member], config_path=str(tmp_path / "team" / "config.json")
    )
    team.save()
    manager = TeamManager()
    manager._teams["alpha"] = team
    mailbox = Mailbox(tmp_path / "mailbox")
    manager._mailboxes["alpha"] = mailbox
    store = _store(tmp_path)
    manager._task_stores["alpha"] = store
    return manager, team, store, mailbox


def _board(store: SharedTaskStore) -> dict[str, tuple[str, str]]:
    return {task.title: (task.status, task.error) for task in store.list_tasks()}


def _seed(store: SharedTaskStore) -> None:
    running = store.create(title="running", assignee="worker")
    store.claim(running.id, "worker")
    store.create(title="queued", assignee="worker")
    done = store.create(title="done", assignee="worker")
    store.update(done.id, status="completed")
    other = store.create(title="other")
    store.claim(other.id, "someone-else")


def test_in_process_teammate_failure_marks_its_unfinished_tasks_failed(tmp_path: Path) -> None:
    manager, _team_, store, _mailbox = _team(tmp_path)
    _seed(store)

    manager.on_teammate_failed("worker-1", "Error: boom")

    board = _board(store)
    for title in ("running", "queued"):
        status, error = board[title]
        assert status == "failed"
        assert "worker" in error and "boom" in error
    assert board["done"] == ("completed", "")
    assert board["other"] == ("in_progress", "")
    notes = manager.drain_lead_mailbox()
    assert len(notes) == 1
    assert "[1] running" in notes[0] and "[2] queued" in notes[0]


def test_pane_teammate_failure_event_marks_tasks_when_the_lead_reads_it(tmp_path: Path) -> None:
    manager, team, store, mailbox = _team(tmp_path)
    _seed(store)
    # A pane teammate runs in its own process and only reports the event.
    mailbox.write(
        "lead",
        create_message(
            from_agent="worker",
            to_agent="lead",
            content="Error: boom",
            summary="worker failed",
            message_type="teammate_event",
            metadata={"event_type": "turn_failed", "agent_id": "worker-1", "result": "Error: boom"},
        ),
    )

    notes = manager.drain_lead_mailbox()

    assert team.members[0].state is TeammateState.FAILED
    assert _board(store)["running"][0] == "failed"
    assert _board(store)["queued"][0] == "failed"
    assert "[1] running" in notes[0]


# ── only the current owner can change a task ────────────────────────────


def test_former_owner_cannot_complete_a_task_reassigned_to_someone_else(tmp_path: Path) -> None:
    store = _store(tmp_path)
    task = store.create(title="login api")
    store.claim(task.id, "A")
    store.update(task.id, assignee="B", actor="lead")

    with pytest.raises(TaskConflict, match="B"):
        store.update(task.id, status="completed", actor="A")

    assert (store.get(task.id).status, store.get(task.id).assignee) == ("in_progress", "B")


def test_failed_owner_cannot_complete_a_task_another_teammate_took_over(tmp_path: Path) -> None:
    store = _store(tmp_path)
    task = store.create(title="login api")
    store.claim(task.id, "A")
    store.fail_assigned({"A"}, "超时")
    store.claim(task.id, "B")

    with pytest.raises(TaskConflict, match="B"):
        store.update(task.id, status="completed", actor="A")

    assert (store.get(task.id).status, store.get(task.id).assignee) == ("in_progress", "B")


def test_teammate_cannot_change_status_or_content_of_another_owners_task(tmp_path: Path) -> None:
    store = _store(tmp_path)
    task = store.create(title="t")
    store.claim(task.id, "B")
    other = store.create(title="other")

    for change in (
        {"status": "cancelled"},
        {"status": "failed", "error": "不想做"},
        {"description": "改掉"},
        {"write_scopes": ["src/"]},
        {"add_blocked_by": [other.id]},
    ):
        with pytest.raises(TaskConflict, match="B"):
            store.update(task.id, actor="C", **change)

    kept = store.get(task.id)
    assert (kept.status, kept.description, kept.write_scopes, kept.blocked_by) == ("in_progress", "", [], [])


def test_lead_and_owner_can_still_change_the_task(tmp_path: Path) -> None:
    store = _store(tmp_path)
    task = store.create(title="t")
    store.claim(task.id, "A")

    assert store.update(task.id, description="细化", actor="A").description == "细化"
    assert store.update(task.id, status="cancelled", actor="lead").status == "cancelled"


def test_stale_owner_gets_a_clear_message_from_the_update_tool(tmp_path: Path) -> None:
    store, manager = _tools(tmp_path, "A")
    task = store.create(title="t")
    store.claim(task.id, "A")
    store.update(task.id, assignee="B", actor="lead")

    result = asyncio.run(
        TaskUpdateTool(manager, "alpha", "A").execute(TaskUpdateParams(task_id=task.id, status="completed"))
    )

    assert result.is_error
    assert "B" in result.output and "停止" in result.output
    assert store.get(task.id).status == "in_progress"


# ── taking over a failed task shows what went wrong before ──────────────


def test_claiming_a_failed_task_shows_the_previous_owner_and_error(tmp_path: Path) -> None:
    store, manager = _tools(tmp_path, "B")
    task = store.create(title="t")
    store.claim(task.id, "A")
    store.update(task.id, status="failed", error="测试运行超时", actor="A")

    result = asyncio.run(TaskClaimTool(manager, "alpha", "B").execute(TaskClaimParams(task_id=task.id)))

    assert not result.is_error
    assert "A" in result.output and "测试运行超时" in result.output
    assert "核对" in result.output
    claimed = store.get(task.id)
    assert (claimed.assignee, claimed.status, claimed.error) == ("B", "in_progress", "")


def test_claiming_a_fresh_task_has_no_handoff_note(tmp_path: Path) -> None:
    store, manager = _tools(tmp_path, "B")
    task = store.create(title="t")

    result = asyncio.run(TaskClaimTool(manager, "alpha", "B").execute(TaskClaimParams(task_id=task.id)))

    assert not result.is_error and "核对" not in result.output


# ── the former owner is told when its running task is moved ─────────────


def test_reassigning_a_running_task_tells_the_former_owner_to_stop(tmp_path: Path) -> None:
    manager, team, store, mailbox = _team(tmp_path)
    team.members.append(
        TeammateInfo(
            name="other", agent_id="other-1", agent_type="general-purpose", model="test",
            worktree_path="", backend_type="in-process", state=TeammateState.IDLE,
        )
    )
    team.save()
    task = store.create(title="login api")
    store.claim(task.id, "worker")
    mailbox.read("worker-1")

    result = asyncio.run(
        TaskUpdateTool(manager, "alpha", "lead").execute(TaskUpdateParams(task_id=task.id, assignee="other"))
    )

    assert not result.is_error
    messages = mailbox.read("worker-1")
    assert any("停止" in m.content and "[1]" in m.content for m in messages)
