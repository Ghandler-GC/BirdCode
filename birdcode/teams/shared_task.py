from __future__ import annotations

import json
import os
import uuid
from pathlib import PurePosixPath
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from birdcode.locking import SidecarLock
from birdcode.path_security import (
    absolute_path,
    secure_atomic_write_text,
    secure_read_text,
)

# The actor name the lead's task tools use; the lead manages the whole board.
LEAD_ACTOR = "lead"
VALID_STATUSES = ("pending", "in_progress", "completed", "blocked", "failed", "cancelled")
# Statuses a teammate still owes work on; a failed teammate's tasks in these
# states are marked failed.
UNFINISHED_STATUSES = frozenset({"pending", "in_progress", "blocked"})
# A prerequisite in one of these states will never complete on its own; the
# tasks waiting on it need the plan changed.
DEAD_END_STATUSES = frozenset({"failed", "cancelled"})


class TaskConflict(Exception):
    """A claim or self-assignment was refused because of the task's state."""


@dataclass
class SharedTask:
    id: str
    title: str
    description: str = ""
    status: str = "pending"  # one of VALID_STATUSES
    assignee: str = ""
    blocks: list[str] = field(default_factory=list)
    blocked_by: list[str] = field(default_factory=list)
    created_by: str = ""
    # Why the task failed; empty unless status == "failed".
    error: str = ""
    # Files or directories the task expects to change. Advisory: overlapping
    # scopes of tasks that can run at the same time are reported, not locked.
    write_scopes: list[str] = field(default_factory=list)
    # Set when someone takes the task over after it failed: who held it and
    # why it failed, so the new owner starts from what went wrong.
    handoff_from: str = ""
    handoff_error: str = ""
    # Set when the task is completed: the completing teammate's turn evidence
    # (a TurnEvidence status, "" when none was recorded) and a one-line summary.
    evidence_status: str = ""
    evidence_summary: str = ""
    # Idempotency key of the TaskCreate operation that made this task; a
    # repeat of that operation returns this task instead of adding another.
    operation_key: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SharedTask:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


DEFAULT_MAX_REVIEW_FAILURES = 3
PLAN_STATUSES = ("working", "accepted", "needs_user")


@dataclass
class TeamPlan:
    """The team's goal and where it stands in acceptance.

    ``working``: tasks are being done or fixed. ``accepted``: the lead checked
    the result against the acceptance criteria and it passed. ``needs_user``:
    acceptance failed ``max_review_failures`` times; the user decides next.
    The last two refuse new or dispatched work.
    """

    goal: str = ""
    acceptance: str = ""
    status: str = "working"
    max_review_failures: int = DEFAULT_MAX_REVIEW_FAILURES
    review_failures: int = 0
    # Findings of the failed reviews since the goal was last set.
    failed_findings: list[str] = field(default_factory=list)
    accepted_summary: str = ""

    @property
    def is_open(self) -> bool:
        return self.status == "working"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TeamPlan:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class SharedTaskStore:
    def __init__(self, path: str | Path) -> None:
        self._path = absolute_path(path)
        self._root = self._path.parent
        self._lock_path = self._path.with_name(f".{self._path.name}.lock")
        self._next_id = 1
        self._tasks: dict[str, SharedTask] = {}
        self._plan = TeamPlan()
        # Changes whenever the board is reset, so a task's absence can be
        # trusted only on the board it was looked for.
        self._board_id = ""
        self._load()

    def _load(self) -> None:
        with self._file_lock(exclusive=False):
            self._load_unlocked()

    def _load_unlocked(self) -> None:
        self._tasks.clear()
        self._plan = TeamPlan()
        self._board_id = ""
        if not os.path.lexists(self._path):
            return
        data = json.loads(secure_read_text(self._path, root=self._root))
        self._next_id = data.get("next_id", 1)
        board_id = data.get("board_id")
        self._board_id = board_id if isinstance(board_id, str) else ""
        if isinstance(data.get("plan"), dict):
            self._plan = TeamPlan.from_dict(data["plan"])
        for t in data.get("tasks", []):
            task = SharedTask.from_dict(t)
            self._tasks[task.id] = task

    @contextmanager
    def _file_lock(self, *, exclusive: bool):
        with SidecarLock(self._lock_path, root=self._root, exclusive=exclusive):
            yield

    def _save(self) -> None:
        data = {
            "board_id": self._board_id,
            "next_id": self._next_id,
            "plan": self._plan.to_dict(),
            "tasks": [t.to_dict() for t in self._tasks.values()],
        }
        secure_atomic_write_text(
            self._path,
            json.dumps(data, indent=2, ensure_ascii=False),
            root=self._root,
        )

    def create(
        self,
        title: str,
        description: str = "",
        assignee: str = "",
        blocks: list[str] | None = None,
        blocked_by: list[str] | None = None,
        created_by: str = "",
        write_scopes: list[str] | None = None,
    ) -> SharedTask:
        with self._file_lock(exclusive=True):
            self._load_unlocked()
            return self._create_unlocked(
                title=title,
                description=description,
                assignee=assignee,
                blocks=blocks,
                blocked_by=blocked_by,
                created_by=created_by,
                write_scopes=write_scopes,
            )

    def _create_unlocked(
        self,
        *,
        title: str,
        description: str = "",
        assignee: str = "",
        blocks: list[str] | None = None,
        blocked_by: list[str] | None = None,
        created_by: str = "",
        write_scopes: list[str] | None = None,
        operation_key: str = "",
    ) -> SharedTask:
        self._check_plan_open()
        task_id = str(self._next_id)
        self._check_references(task_id, list(blocks or []) + list(blocked_by or []))
        self._next_id += 1
        task = SharedTask(
            id=task_id,
            title=title,
            description=description,
            assignee=assignee,
            blocks=blocks or [],
            blocked_by=blocked_by or [],
            created_by=created_by,
            write_scopes=normalize_scopes(write_scopes),
            operation_key=operation_key,
        )
        self._tasks[task_id] = task
        self._save()
        return task

    def create_once(
        self, operation_key: str, **fields: Any
    ) -> tuple[SharedTask, bool]:
        """Create a task for *operation_key* unless that operation already did.

        Returns the task and whether it was created now. The check and the
        write happen under one lock, and the key is saved with the task in the
        same atomic write, so the board itself proves whether the operation
        took effect.
        """

        if not operation_key:
            raise ValueError("operation_key must not be empty")
        with self._file_lock(exclusive=True):
            self._load_unlocked()
            existing = self._find_by_operation_unlocked(operation_key)
            if existing is not None:
                return existing, False
            return self._create_unlocked(**fields, operation_key=operation_key), True

    def find_by_operation(self, operation_key: str) -> SharedTask | None:
        """The task created by the operation with this key, if any."""

        with self._file_lock(exclusive=False):
            self._load_unlocked()
            return self._find_by_operation_unlocked(operation_key)

    def _find_by_operation_unlocked(self, operation_key: str) -> SharedTask | None:
        if not operation_key:
            return None
        return next(
            (t for t in self._tasks.values() if t.operation_key == operation_key),
            None,
        )

    def get(self, task_id: str) -> SharedTask | None:
        with self._file_lock(exclusive=False):
            self._load_unlocked()
            return self._tasks.get(task_id)

    def list_tasks(
        self,
        status: str | None = None,
        assignee: str | None = None,
    ) -> list[SharedTask]:
        with self._file_lock(exclusive=False):
            self._load_unlocked()
            result = list(self._tasks.values())
        if status:
            result = [t for t in result if t.status == status]
        if assignee:
            result = [t for t in result if t.assignee == assignee]
        return result

    def claim(self, task_id: str, agent_name: str) -> SharedTask | None:
        """Take a task for ``agent_name``; check and write under one lock.

        Allowed when the task is pending and unassigned or already assigned
        to the caller, or when it failed (a retry, possibly by someone else).
        Claiming a task one already holds is a no-op. Otherwise raise
        ``TaskConflict`` naming the current state and owner.
        """
        with self._file_lock(exclusive=True):
            self._load_unlocked()
            task = self._tasks.get(task_id)
            if task is None:
                return None
            if task.status == "in_progress" and task.assignee == agent_name:
                return task
            self._check_plan_open()
            _check_claimable(task, agent_name)
            self._check_ready(task)
            _record_handoff(task)
            task.status = "in_progress"
            task.assignee = agent_name
            task.error = ""
            self._save()
            return task

    def fail_assigned(self, assignees: set[str], error: str) -> list[SharedTask]:
        """Mark every unfinished task owned by one of ``assignees`` failed."""
        with self._file_lock(exclusive=True):
            self._load_unlocked()
            failed = [
                task
                for task in self._tasks.values()
                if task.assignee and task.assignee in assignees and task.status in UNFINISHED_STATUSES
            ]
            for task in failed:
                task.status = "failed"
                task.error = error
            if failed:
                self._save()
            return failed

    def update(
        self,
        task_id: str,
        status: str | None = None,
        assignee: str | None = None,
        description: str | None = None,
        add_blocks: list[str] | None = None,
        add_blocked_by: list[str] | None = None,
        *,
        error: str | None = None,
        actor: str = "",
        write_scopes: list[str] | None = None,
        evidence_status: str | None = None,
        evidence_summary: str | None = None,
    ) -> SharedTask | None:
        """Change fields of a task.

        Assigning a task to someone else is a reassignment and always allowed.
        Assigning it to ``actor`` (the caller) is a claim and follows the same
        rules as ``claim``, so a teammate cannot take over a task another one
        holds by naming itself.

        Any other change to a task another teammate owns is refused for a
        teammate ``actor``: after a reassignment or takeover, the former owner
        must not be able to complete, fail or rewrite the task. The lead
        (``actor`` ``"lead"``) and internal callers (no ``actor``) manage the
        board and are not limited. The check runs under the same lock as the
        write, so the owner cannot change in between.
        """
        with self._file_lock(exclusive=True):
            self._load_unlocked()
            task = self._tasks.get(task_id)
            if task is None:
                return None
            if assignee or status in ("pending", "in_progress"):
                self._check_plan_open()
            claiming = bool(actor) and assignee == actor and task.assignee != actor
            if claiming:
                _check_claimable(task, actor)
                self._check_ready(task)
            elif actor and actor != LEAD_ACTOR and task.assignee and task.assignee != actor:
                changes_task = any(
                    value is not None
                    for value in (status, description, error, write_scopes, add_blocks, add_blocked_by)
                )
                if changes_task:
                    raise TaskConflict(
                        f"任务 {task.id} 当前由 {task.assignee} 负责，你不是负责人，不能修改它的状态或内容。"
                        "如果你之前负责过它，说明它已被改派或被别人接手：请停止这个任务的工作，"
                        "不要再提交它的结果；已经改过的文件请在回复里说明。"
                    )
            if status == "in_progress" and task.status != "in_progress":
                self._check_ready(task)
            self._check_references(task.id, list(add_blocks or []) + list(add_blocked_by or []))
            if claiming:
                _record_handoff(task)
            if status is not None:
                task.status = status
                if status == "failed":
                    task.error = error if error is not None else task.error
                else:
                    task.error = ""
                if status == "completed":
                    task.evidence_status = evidence_status or ""
                    task.evidence_summary = evidence_summary or ""
                else:
                    task.evidence_status = ""
                    task.evidence_summary = ""
            elif error is not None and task.status == "failed":
                task.error = error
            if assignee is not None:
                task.assignee = assignee
            if description is not None:
                task.description = description
            if write_scopes is not None:
                task.write_scopes = normalize_scopes(write_scopes)
            if add_blocks:
                for bid in add_blocks:
                    if bid not in task.blocks:
                        task.blocks.append(bid)
            if add_blocked_by:
                for bid in add_blocked_by:
                    if bid not in task.blocked_by:
                        task.blocked_by.append(bid)
            self._save()
            return task

    def write_overlaps(self) -> list[tuple[SharedTask, SharedTask, list[str]]]:
        """Pairs of unfinished tasks that may run together and write the same paths.

        Two tasks are ordered, and so never reported, when one is among the
        other's prerequisites, directly or through other tasks.
        """
        with self._file_lock(exclusive=False):
            self._load_unlocked()
            open_tasks = sorted(
                (t for t in self._tasks.values() if t.status in UNFINISHED_STATUSES and t.write_scopes),
                key=lambda t: _id_key(t.id),
            )
            before = {t.id: self._all_prerequisites(t) for t in open_tasks}
            overlaps = []
            for index, first in enumerate(open_tasks):
                for second in open_tasks[index + 1:]:
                    if first.id in before[second.id] or second.id in before[first.id]:
                        continue
                    shared = _shared_scopes(first.write_scopes, second.write_scopes)
                    if shared:
                        overlaps.append((first, second, shared))
            return overlaps

    def _all_prerequisites(self, task: SharedTask) -> set[str]:
        seen: set[str] = set()
        pending = list(self._prerequisite_ids(task))
        while pending:
            current = pending.pop()
            if current in seen or current not in self._tasks:
                continue
            seen.add(current)
            pending.extend(self._prerequisite_ids(self._tasks[current]))
        return seen

    def plan(self) -> TeamPlan:
        with self._file_lock(exclusive=False):
            self._load_unlocked()
            return self._plan

    def set_goal(
        self,
        goal: str,
        acceptance: str,
        *,
        max_review_failures: int | None = None,
    ) -> TeamPlan:
        """Set or replace the goal; this (re)opens the plan and resets failures."""
        with self._file_lock(exclusive=True):
            self._load_unlocked()
            limit = max_review_failures or self._plan.max_review_failures
            self._plan = TeamPlan(goal=goal, acceptance=acceptance, max_review_failures=limit)
            self._save()
            return self._plan

    def record_review(self, passed: bool, findings: str) -> TeamPlan:
        """Record the lead's acceptance verdict once every task has ended."""
        with self._file_lock(exclusive=True):
            self._load_unlocked()
            if not self._plan.is_open:
                raise TaskConflict(self._closed_message())
            unfinished = [t for t in self._tasks.values() if t.status in UNFINISHED_STATUSES]
            if unfinished:
                listed = "、".join(f"[{t.id}] {t.title}（{t.status}）" for t in unfinished)
                raise TaskConflict(
                    f"还有未结束的任务：{listed}。等它们完成，或把不再需要的设为 cancelled，再验收。"
                )
            if passed:
                self._plan.status = "accepted"
                self._plan.accepted_summary = findings
            else:
                self._plan.review_failures += 1
                self._plan.failed_findings.append(findings)
                if self._plan.review_failures >= self._plan.max_review_failures:
                    self._plan.status = "needs_user"
            self._save()
            return self._plan

    def _check_plan_open(self) -> None:
        if not self._plan.is_open:
            raise TaskConflict(self._closed_message())

    def _closed_message(self) -> str:
        if self._plan.status == "accepted":
            return (
                "团队目标已验收通过，任务板不再接受新任务或派发。"
                "如果用户提出了新要求，用 TeamGoal 写明新目标后再继续。"
            )
        return (
            f"验收已失败 {self._plan.review_failures} 次，计划已暂停，任务板不再接受新任务或派发。"
            "请把失败原因和当前进展告诉用户，等用户回复后再用 TeamGoal 重新开始。"
        )

    def released_by(self, task_id: str) -> list[SharedTask]:
        """Pending tasks that waited on ``task_id`` and can start now."""
        with self._file_lock(exclusive=False):
            self._load_unlocked()
            return [
                task
                for task in self._tasks.values()
                if task.status == "pending"
                and task_id in self._prerequisite_ids(task)
                and not self._unmet(task)
            ]

    def board(self) -> list[tuple[SharedTask, list[SharedTask]]]:
        """Every task with the prerequisites it still waits for, in one read."""
        with self._file_lock(exclusive=False):
            self._load_unlocked()
            return [(task, self._unmet(task)) for task in self._tasks.values()]

    def unmet_prerequisites(self, task_id: str) -> list[SharedTask]:
        with self._file_lock(exclusive=False):
            self._load_unlocked()
            task = self._tasks.get(task_id)
            return self._unmet(task) if task is not None else []

    def _prerequisite_ids(self, task: SharedTask) -> list[str]:
        """Prerequisites from both directions: ``blocked_by`` and others' ``blocks``."""
        ids = list(task.blocked_by)
        for other in self._tasks.values():
            if task.id in other.blocks and other.id not in ids:
                ids.append(other.id)
        return ids

    def _unmet(self, task: SharedTask) -> list[SharedTask]:
        return [
            self._tasks[pid]
            for pid in self._prerequisite_ids(task)
            if pid in self._tasks and self._tasks[pid].status != "completed"
        ]

    def _check_ready(self, task: SharedTask) -> None:
        unmet = self._unmet(task)
        if unmet:
            waiting = "、".join(f"[{t.id}] {t.title}（{t.status}）" for t in unmet)
            raise TaskConflict(
                f"任务 {task.id} 还在等前置任务 {waiting} 完成，现在不能开始。"
            )

    def _check_references(self, task_id: str, ids: list[str]) -> None:
        for ref in ids:
            if ref == task_id:
                raise TaskConflict(f"任务 {task_id} 不能依赖自己。")
            if ref not in self._tasks:
                raise TaskConflict(f"依赖的任务 {ref} 不存在，先用 TaskList 确认任务编号。")

    def init_empty(self) -> None:
        with self._file_lock(exclusive=True):
            self._tasks.clear()
            self._next_id = 1
            self._plan = TeamPlan()
            self._board_id = uuid.uuid4().hex
            self._save()

    def ensure_board_id(self) -> str:
        """This board's identity, assigning one to a board saved without it."""

        with self._file_lock(exclusive=True):
            self._load_unlocked()
            if not self._board_id:
                self._board_id = uuid.uuid4().hex
                self._save()
            return self._board_id

    def current_board_id(self) -> str:
        with self._file_lock(exclusive=False):
            self._load_unlocked()
            return self._board_id


def normalize_scopes(scopes: list[str] | None) -> list[str]:
    """Project-relative POSIX paths; a trailing slash marks a directory."""
    result: list[str] = []
    for raw in scopes or []:
        text = str(raw).strip().replace("\\", "/")
        if not text:
            continue
        is_dir = text.endswith("/")
        path = PurePosixPath(text)
        normalized = "/".join(part for part in path.parts if part not in (".", ""))
        if not normalized:
            continue
        normalized += "/" if is_dir else ""
        if normalized not in result:
            result.append(normalized)
    return result


def _scope_parts(scope: str) -> tuple[str, ...]:
    return tuple(part for part in scope.rstrip("/").split("/") if part)


def _shared_scopes(left: list[str], right: list[str]) -> list[str]:
    """Paths both lists may write: equal paths, or a path inside the other's directory."""
    shared: list[str] = []
    for a in left:
        for b in right:
            pa, pb = _scope_parts(a), _scope_parts(b)
            if pa[: len(pb)] == pb or pb[: len(pa)] == pa:
                deeper = a if len(pa) >= len(pb) else b
                if deeper not in shared:
                    shared.append(deeper)
    return shared


def _id_key(task_id: str) -> tuple[int, str]:
    return (int(task_id), "") if task_id.isdigit() else (1 << 30, task_id)


def describe_overlaps(overlaps: list[tuple[SharedTask, SharedTask, list[str]]]) -> list[str]:
    return [
        f"[{a.id}] {a.title} 与 [{b.id}] {b.title} 都要改 {'、'.join(shared)}"
        for a, b, shared in overlaps
    ]


def _record_handoff(task: SharedTask) -> None:
    """On a claim, keep who held a failed task and why; clear it otherwise."""
    if task.status == "failed":
        task.handoff_from = task.assignee
        task.handoff_error = task.error
    else:
        task.handoff_from = ""
        task.handoff_error = ""


def _check_claimable(task: SharedTask, agent_name: str) -> None:
    if task.status == "failed":
        return
    if task.status == "pending" and task.assignee in ("", agent_name):
        return
    owner = f"，负责人 {task.assignee}" if task.assignee else ""
    raise TaskConflict(
        f"任务 {task.id} 当前是 {task.status}{owner}，不能认领。"
        "只能认领 pending 且没有负责人（或负责人是你）的任务，或者 failed 的任务。"
    )


def evidence_label(task: SharedTask) -> str:
    """How a completed task's evidence reads on the board; "" when not completed."""
    if task.status != "completed":
        return ""
    if task.evidence_summary:
        return task.evidence_summary
    return "未记录证据"


def lacks_evidence(task: SharedTask) -> bool:
    """A completed task whose change was not shown to pass a check."""
    from birdcode.runtime.turn_evidence import UNSETTLED_STATUSES

    return task.status == "completed" and (
        task.evidence_status in UNSETTLED_STATUSES or not task.evidence_status
    )
