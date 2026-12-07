from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from birdcode.tools.base import Tool, ToolResult

if TYPE_CHECKING:
    from birdcode.runtime.agent_protocol import RuntimeAgent
    from birdcode.teams.manager import TeamManager


class TeamDeleteParams(BaseModel):
    team_name: str = Field(
        description=(
            "Exact name of the existing team to delete after its members are idle."
        ),
    )


class TeamDeleteTool(Tool[TeamDeleteParams]):
    name = "TeamDelete"
    description = (
        "Delete an Agent Team. Asks idle teammates to stop and waits briefly for "
        "them, then terminates any that remain, removes worktrees, and cleans up the "
        "mailbox and team directory. Refuses while a member is busy. Use it only when "
        "the user is done with the team: idle teammates keep their context for later "
        "requests, and teams are cleaned up when BirdCode exits."
    )
    params_model = TeamDeleteParams
    category = "command"
    is_concurrency_safe = False


    def __init__(self, team_manager: TeamManager, parent_agent: RuntimeAgent | None = None) -> None:
        self._team_manager = team_manager
        self._parent_agent = parent_agent


    async def execute(self, params: BaseModel) -> ToolResult:
        p: TeamDeleteParams = params  # type: ignore[assignment]

        from birdcode.teams.manager import TeamError

        try:
            await self._team_manager.delete_team(p.team_name)
        except TeamError as e:
            return ToolResult(output=str(e), is_error=True)
        except Exception as e:
            return ToolResult(output=f"Failed to delete team: {e}", is_error=True)

        coordinator_note = ""
        if self._parent_agent and self._parent_agent.coordinator_mode:
            full_registry = getattr(self._parent_agent, '_full_registry', None)
            if full_registry is not None:
                self._parent_agent.registry = full_registry
                setattr(self._parent_agent, "_full_registry", None)
            self._parent_agent.coordinator_mode = False
            coordinator_note = "\nCoordinator Mode deactivated: full tools restored."

        return ToolResult(output=f"Team '{p.team_name}' deleted successfully.{coordinator_note}")
