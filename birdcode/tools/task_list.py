from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from birdcode.teams.shared_task import describe_overlaps, evidence_label
from birdcode.tools.base import Tool, ToolResult

if TYPE_CHECKING:
    from birdcode.teams.manager import TeamManager


class TaskListParams(BaseModel):
    status: str | None = Field(
        default=None,
        description=(
            "Optional status filter: 'pending', 'in_progress', 'completed', "
            "'blocked', 'failed', or 'cancelled'. Omit to include every status."
        ),
    )
    assignee: str | None = Field(
        default=None,
        description="Optional teammate-name filter. Omit to include every assignee.",
    )


class TaskListTool(Tool[TaskListParams]):
    name = "TaskList"
    description = (
        "List the shared tasks on the team's task board and the team members "
        "with their role, state and current task. Optionally filter tasks by "
        "status (pending/in_progress/completed/blocked/failed/cancelled) or assignee."
    )
    params_model = TaskListParams
    category = "read"
    is_concurrency_safe = True


    def __init__(self, team_manager: TeamManager, team_name: str) -> None:
        self._team_manager = team_manager
        self._team_name = team_name


    def _team(self, params: BaseModel) -> str | ToolResult:
        return self._team_name


    async def execute(self, params: BaseModel) -> ToolResult:
        p: TaskListParams = params  # type: ignore[assignment]

        team_name = self._team(p)
        if isinstance(team_name, ToolResult):
            return team_name
        store = self._team_manager.get_task_store(team_name)
        if store is None:
            return ToolResult(output=f"Task store not found for team '{team_name}'", is_error=True)

        board = store.board()
        tasks = [
            (task, unmet)
            for task, unmet in board
            if (not p.status or task.status == p.status)
            and (not p.assignee or task.assignee == p.assignee)
        ]

        lines: list[str] = []
        plan = store.plan()
        if plan.goal or plan.acceptance:
            lines.append(f"Goal: {plan.goal or '(not set)'}")
            lines.append(f"Acceptance: {plan.acceptance or '(not set)'}")
            state = plan.status
            if plan.review_failures:
                state += f", failed reviews {plan.review_failures}/{plan.max_review_failures}"
            lines.append(f"Plan: {state}")
        if tasks:
            lines.append(f"Tasks ({len(tasks)}):")
            for t, unmet in tasks:
                icon = _STATUS_ICONS.get(t.status, "?")
                assignee = f" [{t.assignee}]" if t.assignee else ""
                deps = ""
                if unmet and t.status not in ("completed", "cancelled"):
                    deps = f" (waiting for: {', '.join(d.id for d in unmet)})"
                failure = f" — failed: {t.error}" if t.status == "failed" and t.error else ""
                writes = f" (writes: {', '.join(t.write_scopes)})" if t.write_scopes else ""
                proof = f" — 证据：{evidence_label(t)}" if t.status == "completed" else ""
                lines.append(f"  {icon} [{t.id}] {t.title}{assignee}{writes}{deps}{failure}{proof}")
            overlaps = describe_overlaps(store.write_overlaps())
            if overlaps:
                lines.append("改动范围重叠（可能同时进行）：")
                lines.extend(f"  ! {warning}" for warning in overlaps)
        else:
            filters = []
            if p.status:
                filters.append(f"status={p.status}")
            if p.assignee:
                filters.append(f"assignee={p.assignee}")
            filter_str = f" (filters: {', '.join(filters)})" if filters else ""
            lines.append(f"No tasks found{filter_str}")

        team = self._team_manager.get_team(team_name)
        if team is not None and team.members:
            lines.append(f"Members ({len(team.members)}):")
            for member in team.members:
                current = [
                    f"[{t.id}] {t.title}"
                    for t, _unmet in board
                    if t.status == "in_progress" and t.assignee in (member.name, member.agent_id)
                ]
                doing = f" — {', '.join(current)}" if current else ""
                lines.append(f"  {member.name} ({member.agent_type}) {member.state.value}{doing}")

        return ToolResult(output="\n".join(lines))


_STATUS_ICONS = {
    "pending": "○",
    "in_progress": "◐",
    "completed": "●",
    "blocked": "✕",
    "failed": "!",
    "cancelled": "–",
}
