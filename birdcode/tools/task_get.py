from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from birdcode.teams.shared_task import evidence_label
from birdcode.tools.base import Tool, ToolResult

if TYPE_CHECKING:
    from birdcode.teams.manager import TeamManager


class TaskGetParams(BaseModel):
    task_id: str = Field(description="ID of the shared task to retrieve.")


class TaskGetTool(Tool[TaskGetParams]):
    name = "TaskGet"
    description = "Get details of a shared task by ID, including dependency information."
    params_model = TaskGetParams
    category = "read"
    is_concurrency_safe = True


    def __init__(self, team_manager: TeamManager, team_name: str) -> None:
        self._team_manager = team_manager
        self._team_name = team_name


    def _team(self, params: BaseModel) -> str | ToolResult:
        return self._team_name


    async def execute(self, params: BaseModel) -> ToolResult:
        p: TaskGetParams = params  # type: ignore[assignment]

        team_name = self._team(p)
        if isinstance(team_name, ToolResult):
            return team_name
        store = self._team_manager.get_task_store(team_name)
        if store is None:
            return ToolResult(output=f"Task store not found for team '{team_name}'", is_error=True)

        task = store.get(p.task_id)
        if task is None:
            return ToolResult(output=f"Task '{p.task_id}' not found", is_error=True)

        lines = [
            f"Task {task.id}:",
            f"  Title:      {task.title}",
            f"  Status:     {task.status}",
            f"  Assignee:   {task.assignee or '(unassigned)'}",
            f"  Created by: {task.created_by or '(unknown)'}",
        ]
        if task.status == "failed" and task.error:
            lines.append(f"  Error:      {task.error}")
        if task.status == "completed":
            lines.append(f"  Evidence:   {evidence_label(task)}")
        if task.description:
            lines.append(f"  Description: {task.description}")
        if task.blocks:
            lines.append(f"  Blocks:     {', '.join(task.blocks)}")
        if task.blocked_by:
            lines.append(f"  Blocked by: {', '.join(task.blocked_by)}")
        if task.write_scopes:
            lines.append(f"  Writes:     {', '.join(task.write_scopes)}")
        unmet = store.unmet_prerequisites(task.id)
        if unmet:
            waiting = ", ".join(f"[{t.id}] {t.title} ({t.status})" for t in unmet)
            lines.append(f"  Waiting for: {waiting}")

        return ToolResult(output="\n".join(lines))
