from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from birdcode.runtime.turn_evidence import current_turn_evidence
from birdcode.teams.shared_task import LEAD_ACTOR, VALID_STATUSES, TaskConflict, evidence_label
from birdcode.tools.base import Tool, ToolResult

if TYPE_CHECKING:
    from birdcode.teams.manager import TeamManager


class TaskUpdateParams(BaseModel):
    task_id: str = Field(description="ID of the shared task to update.")
    status: str | None = Field(
        default=None,
        description=(
            "New task status: 'pending', 'in_progress', 'completed', 'blocked', "
            "'failed' (give the reason in error), or 'cancelled' (no longer "
            "needed). Omit to leave the status unchanged."
        ),
    )
    assignee: str | None = Field(
        default=None,
        description=(
            "Assign the task to a teammate by name (they are notified once its "
            "prerequisites are completed), or use an empty string to unassign it; "
            "omit to leave the assignee unchanged. To take a task yourself use "
            "TaskClaim."
        ),
    )
    error: str | None = Field(
        default=None,
        description="Why the task failed. Used with status 'failed'.",
    )
    description: str | None = Field(
        default=None,
        description=(
            "Replacement task description. Use an empty string to clear it; omit "
            "to leave it unchanged."
        ),
    )
    add_blocks: list[str] | None = Field(
        default=None,
        description="Task IDs to add to the set of tasks blocked by this task.",
    )
    add_blocked_by: list[str] | None = Field(
        default=None,
        description="Task IDs to add as prerequisites that block this task.",
    )
    write_scopes: list[str] | None = Field(
        default=None,
        description=(
            "Files or directories (project-relative; end a directory with '/') this "
            "task will change; replaces the current list. Tasks that can run at the same time with "
            "overlapping scopes are flagged so you can merge them or order them."
        ),
    )


class TaskUpdateTool(Tool[TaskUpdateParams]):
    name = "TaskUpdate"
    description = (
        "Update a shared task's status, assignee, description, or dependencies. "
        "Use add_blocks/add_blocked_by to add dependency relations. Set status "
        "'failed' with an error when a task cannot be done, so others can see why. "
        "Taking a task yourself goes through the same check as TaskClaim, and a "
        "task cannot become in_progress before its prerequisites are completed. "
        "Completing a task notifies the owners of the tasks it unblocks."
    )
    params_model = TaskUpdateParams
    category = "command"
    is_concurrency_safe = True


    def __init__(self, team_manager: TeamManager, team_name: str, agent_name: str = "") -> None:
        self._team_manager = team_manager
        self._team_name = team_name
        self._agent_name = agent_name


    def _team(self, params: BaseModel) -> str | ToolResult:
        return self._team_name


    async def execute(self, params: BaseModel) -> ToolResult:
        p: TaskUpdateParams = params  # type: ignore[assignment]

        if p.status and p.status not in VALID_STATUSES:
            return ToolResult(
                output=f"Invalid status '{p.status}'. Must be one of: {', '.join(sorted(VALID_STATUSES))}",
                is_error=True,
            )

        team_name = self._team(p)
        if isinstance(team_name, ToolResult):
            return team_name
        store = self._team_manager.get_task_store(team_name)
        if store is None:
            return ToolResult(output=f"Task store not found for team '{team_name}'", is_error=True)

        # Read before the write only to know whom to tell about a reassignment;
        # who may change the task is decided inside ``update`` under its lock.
        before = store.get(p.task_id) if p.assignee is not None else None
        evidence_status = evidence_summary = None
        recorder = current_turn_evidence.get()
        if p.status == "completed" and recorder is not None and self._agent_name != LEAD_ACTOR:
            # The completing teammate's own turn record, not its description of it.
            evidence = await recorder.current()
            evidence_status, evidence_summary = evidence.status, evidence.summary()
        try:
            task = store.update(
                task_id=p.task_id,
                status=p.status,
                assignee=p.assignee,
                description=p.description,
                add_blocks=p.add_blocks,
                add_blocked_by=p.add_blocked_by,
                error=p.error,
                actor=self._agent_name,
                write_scopes=p.write_scopes,
                evidence_status=evidence_status,
                evidence_summary=evidence_summary,
            )
        except TaskConflict as exc:
            return ToolResult(output=str(exc), is_error=True)

        if task is None:
            return ToolResult(output=f"Task '{p.task_id}' not found", is_error=True)

        changes: list[str] = []
        if p.status:
            changes.append(f"status → {p.status}")
        if p.status == "completed":
            changes.append(f"evidence: {evidence_label(task)}")
        if task.status == "failed" and task.error:
            changes.append(f"error: {task.error}")
        if p.assignee is not None:
            changes.append(f"assignee → {p.assignee or '(unassigned)'}")
        if p.description is not None:
            changes.append("description updated")
        if p.add_blocks:
            changes.append(f"blocks += {', '.join(p.add_blocks)}")
        if p.add_blocked_by:
            changes.append(f"blocked_by += {', '.join(p.add_blocked_by)}")
        if p.write_scopes is not None:
            changes.append(f"writes → {', '.join(task.write_scopes) or '(none)'}")

        notes: list[str] = []
        if (
            before is not None
            and before.status == "in_progress"
            and before.assignee not in ("", task.assignee, self._agent_name)
        ):
            note = self._team_manager.notify_reassigned_away(
                team_name, task, before.assignee, self._agent_name
            )
            if note:
                notes.append(note)
        if p.assignee:
            note = self._team_manager.notify_assignment(team_name, task, self._agent_name)
            if note:
                notes.append(note)
        if p.status == "completed":
            released = self._team_manager.release_dependents(team_name, task.id, self._agent_name)
            if released:
                notes.append(
                    "现在可以开始："
                    + "、".join(
                        f"[{t.id}] {t.title}" + (f"（{note}）" if note else "（还没有负责人）")
                        for t, note in released
                    )
                )

        output = f"Task {task.id} updated: {'; '.join(changes) if changes else 'no changes'}"
        if notes:
            output += "\n" + "\n".join(notes)
        return ToolResult(output=output)
