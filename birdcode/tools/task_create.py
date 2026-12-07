from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from birdcode.runtime.tool_journal import (
    JournalUnavailableError,
    RecoveredResult,
    current_idempotency_key,
    record_effect_ref,
)
from birdcode.teams.shared_task import TaskConflict, describe_overlaps
from birdcode.tools.base import Tool, ToolResult

if TYPE_CHECKING:
    from birdcode.teams.manager import TeamManager


class TaskCreateParams(BaseModel):
    title: str = Field(description="Short title for the new shared task.")
    description: str = Field(
        default="",
        description="Optional detailed task instructions or acceptance criteria.",
    )
    assignee: str = Field(
        default="",
        description=(
            "Optional teammate name to assign. The teammate is notified as soon "
            "as the task's prerequisites are completed. Leave empty to create an "
            "unassigned task."
        ),
    )
    blocks: list[str] | None = Field(
        default=None,
        description="Existing task IDs that this new task prevents from starting.",
    )
    blocked_by: list[str] | None = Field(
        default=None,
        description="Existing task IDs that must complete before this task can start.",
    )
    write_scopes: list[str] | None = Field(
        default=None,
        description=(
            "Files or directories (project-relative; end a directory with '/') this "
            "task will change. Tasks that can run at the same time with "
            "overlapping scopes are flagged so you can merge them or order them."
        ),
    )


class TaskCreateTool(Tool[TaskCreateParams]):
    name = "TaskCreate"
    description = (
        "Create a shared task in the team's task board. "
        "Supports dependency tracking with blocks/blocked_by fields."
    )
    params_model = TaskCreateParams
    category = "command"
    is_concurrency_safe = True


    def __init__(self, team_manager: TeamManager, team_name: str, agent_name: str = "") -> None:
        self._team_manager = team_manager
        self._team_name = team_name
        self._agent_name = agent_name


    def _team(self, params: BaseModel) -> str | ToolResult:
        return self._team_name


    async def execute(self, params: BaseModel) -> ToolResult:
        p: TaskCreateParams = params  # type: ignore[assignment]

        team_name = self._team(p)
        if isinstance(team_name, ToolResult):
            return team_name
        store = self._team_manager.get_task_store(team_name)
        if store is None:
            return ToolResult(output=f"Task store not found for team '{team_name}'", is_error=True)

        fields: dict[str, Any] = {
            "title": p.title,
            "description": p.description,
            "assignee": p.assignee,
            "blocks": p.blocks,
            "blocked_by": p.blocked_by,
            "created_by": self._agent_name,
            "write_scopes": p.write_scopes,
        }
        key = current_idempotency_key()
        created = True
        try:
            if key:
                # Which board to ask after a crash; the key lives on the task.
                record_effect_ref({"team": team_name, "board": store.ensure_board_id()})
                task, created = store.create_once(key, **fields)
            else:
                task = store.create(**fields)
        except TaskConflict as exc:
            return ToolResult(output=str(exc), is_error=True)
        except JournalUnavailableError as exc:
            return ToolResult(
                output=f"Task not created: BirdCode could not journal it ({exc}).",
                is_error=True,
            )
        note = self._team_manager.notify_assignment(
            team_name, task, self._agent_name, operation_key=key or ""
        )

        output = (
            "This operation had already created the task before; no new task "
            "was added.\n"
            if not created
            else ""
        ) + (
            f"Task created:\n"
            f"  ID: {task.id}\n"
            f"  Title: {task.title}\n"
            f"  Status: {task.status}\n"
            f"  Assignee: {task.assignee or '(unassigned)'}"
        )
        if task.blocked_by:
            output += f"\n  Blocked by: {', '.join(task.blocked_by)}"
        if task.write_scopes:
            output += f"\n  Writes: {', '.join(task.write_scopes)}"
        warnings = describe_overlaps(
            [o for o in store.write_overlaps() if task.id in (o[0].id, o[1].id)]
        )
        if warnings:
            output += "\n  改动范围重叠：" + "；".join(warnings) + (
                "。它们可能同时进行：考虑合并成一个任务、用 blocked_by 排先后，"
                "或确认它们改的是同一文件里互不相干的部分。"
            )
        if note:
            output += f"\n  {note}"
        return ToolResult(output=output)

    async def recover_operation(
        self,
        idempotency_key: str,
        effect_ref: Mapping[str, Any] | None,
    ) -> RecoveredResult | None:
        """Look the interrupted call up on the task board by its key.

        The key is saved with the task in one atomic write, so on the same
        board a missing task proves the call did not create one.
        """

        if not effect_ref:
            return None
        team_name, board = effect_ref.get("team"), effect_ref.get("board")
        if not isinstance(team_name, str) or not isinstance(board, str) or not board:
            return None
        store = self._team_manager.get_task_store(team_name)
        if store is None or store.current_board_id() != board:
            return None
        task = store.find_by_operation(idempotency_key)
        if task is None:
            return RecoveredResult(
                content=(
                    "BirdCode was interrupted while TaskCreate ran. The task board has "
                    "no task from this call, so it did not take effect and was not "
                    "run again; call TaskCreate again if the task is still needed."
                ),
                is_error=True,
                notice="TaskCreate · 中断前未生效（任务板中没有该任务）",
            )
        note = self._assignment_note(team_name, task, idempotency_key)
        return RecoveredResult(
            content=(
                "[Recovered from the task board: this call had created task "
                f"[{task.id}] {task.title} (status {task.status}, assignee "
                f"{task.assignee or '(unassigned)'}) before BirdCode was interrupted. "
                f"It was not run again.]{note}"
            ),
            is_error=False,
            notice=f"TaskCreate · 中断前已创建任务 [{task.id}]",
        )

    def _assignment_note(self, team_name: str, task: Any, key: str) -> str:
        """Whether the interrupted call got to notify the assignee."""

        from birdcode.teams.mailbox import operation_message_id

        if not task.assignee:
            return ""
        team = self._team_manager.get_team(team_name)
        mailbox = self._team_manager.get_mailbox(team_name)
        member = team.get_member(task.assignee) if team is not None else None
        if member is None or mailbox is None:
            return ""
        try:
            delivered = mailbox.delivered(
                member.agent_id,
                operation_message_id(key, "assignment", member.agent_id),
            )
        except (OSError, ValueError):
            delivered = None
        if delivered:
            return f" {task.assignee} was notified of the assignment."
        return (
            f" {task.assignee} may not have been notified (a notice is sent only "
            "once the task can start); if it should start now, tell it with "
            "SendMessage."
        )
