from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Any

from pydantic import BaseModel, Field

from birdcode.tools.base import Tool, ToolResult

if TYPE_CHECKING:
    from birdcode.teams.manager import TeamManager


class TaskStopParams(BaseModel):
    agent_id: str = Field(
        min_length=1,
        description="Agent ID of the running or idle teammate to stop.",
    )
    mode: Literal["stop", "interrupt"] = Field(default="stop", description="interrupt stops only this turn and retains the background agent for SendMessage.")


class TaskStopTool(Tool[TaskStopParams]):
    name = "TaskStop"
    description = (
        "Stop a background agent by task ID or a team member by agent ID. "
        "For a background agent, mode='interrupt' stops only this turn and retains "
        "its context for a later SendMessage; default mode='stop' closes it. "
        "The operation waits for the worker or "
        "terminal pane to terminate and reports an error if termination fails."
    )
    params_model = TaskStopParams
    category = "command"
    is_concurrency_safe = False

    def __init__(self, team_manager: TeamManager, task_manager: Any = None) -> None:
        self._team_manager = team_manager
        self._task_manager = task_manager

    async def execute(self, params: BaseModel) -> ToolResult:
        from birdcode.teams.manager import TeamError

        values: TaskStopParams = params  # type: ignore[assignment]
        bg = self._task_manager.resolve(values.agent_id) if self._task_manager else None
        if bg is not None and not bg.agent.team_name:
            stopped = await self._task_manager.interrupt(bg.id)
            if not stopped:
                return ToolResult("Agent is not running or its interruption has not finished.", is_error=True)
            if values.mode == "stop":
                await self._task_manager._close_agent_scope(bg.agent, "cancelled")
                bg.status = "stopped"
            return ToolResult(f"Background agent '{bg.name}' stopped; context " + ("retained." if values.mode == "interrupt" else "closed."))
        if values.mode == "interrupt":
            return ToolResult("interrupt currently supports background one-shot agents only; use stop for teammates.", is_error=True)
        try:
            member = await self._team_manager.stop_teammate(values.agent_id)
        except TeamError as error:
            return ToolResult(output=str(error), is_error=True)
        except Exception as error:  # noqa: BLE001 - tool boundary returns failures
            return ToolResult(
                output=f"Failed to stop teammate: {error}", is_error=True
            )
        return ToolResult(
            output=f"Teammate '{member.name}' ({member.agent_id}) stopped."
        )
