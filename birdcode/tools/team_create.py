from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from birdcode.teams.shared_task import DEFAULT_MAX_REVIEW_FAILURES
from birdcode.tools.base import Tool, ToolResult

if TYPE_CHECKING:
    from birdcode.runtime.agent_protocol import RuntimeAgent
    from birdcode.teams.manager import TeamManager


class TeamCreateParams(BaseModel):
    team_name: str = Field(
        description=(
            "Requested base name for the new team. It may be sanitized or given a "
            "numeric suffix for uniqueness; use the actual team name returned by "
            "TeamCreate in later team-scoped tool calls."
        ),
    )
    description: str = Field(
        default="",
        description="Optional human-readable summary of the team's shared objective.",
    )
    goal: str = Field(
        default="",
        description="What the team must achieve, in one or two sentences.",
    )
    acceptance: str = Field(
        default="",
        description=(
            "How to tell the goal is met: concrete checks such as commands that "
            "must pass or behaviour that must be observable. When every task has "
            "ended you check the result against this and record it with TeamReview."
        ),
    )


class TeamCreateTool(Tool[TeamCreateParams]):
    name = "TeamCreate"
    description = (
        "Create a new team for coordinating multiple agents.\n\n"
        "## When to Use\n\n"
        "Use this tool proactively whenever:\n"
        "- The user explicitly asks to use a team, swarm, or group of agents\n"
        "- The user mentions wanting agents to work together, coordinate, or collaborate\n"
        "- A task requires sequential or parallel collaboration between multiple agents\n\n"
        "When in doubt about whether a task warrants a team, prefer spawning a team.\n\n"
        "## Team Workflow\n\n"
        "1. **Create a team** with TeamCreate\n"
        "2. **Plan on the task board**: TaskCreate one task per independently checkable "
        "piece of work, with blocked_by for anything that must finish first and "
        "write_scopes for the files it will change. Tasks with no dependency between "
        "them run in parallel. Teammates work in your project directory and see each "
        "other's edits at once, so give parallel tasks disjoint write scopes; "
        "overlaps are flagged on the board\n"
        "3. **Spawn teammates** using the Agent tool with team_name and name parameters "
        "— this is REQUIRED to create long-running team members. Pick roles that fit the "
        "tasks; tell each one in its prompt to check TaskList for the tasks assigned to it\n"
        "4. **Dispatch in batches**: assign every task that can start to a suitable idle "
        "teammate with TaskUpdate(assignee=...), one call per task, all in the same turn. "
        "A teammate is notified as soon as its task's prerequisites are completed\n"
        "5. **Each time a teammate reports**, the notification ends with a board snapshot "
        "(tasks that can start, idle teammates, tasks stuck behind a failed or cancelled "
        "one). Hand out everything that can start, and re-plan when results call for it: "
        "rewrite or add tasks, reassign, or cancel tasks that are no longer needed\n"
        "6. **After dispatching, end your turn.** Teammate results reach you "
        "automatically when each of their turns ends and wake you up with a fresh board "
        "snapshot; do not sleep or poll TaskList to wait for them. Synthesize their "
        "results for the user\n"
        "7. **Accept and stop**: when every task has ended, check the result against the "
        "acceptance criteria and record the verdict with TeamReview. On a pass, report to "
        "the user and stop dispatching. Keep the team: idle teammates cost nothing and "
        "keep their context, so when the user asks for more, set the new goal with "
        "TeamGoal and give the work to teammates who did related work. TeamDelete only "
        "when the user is done with the team or the new request is unrelated; the team is "
        "also cleaned up when BirdCode exits. On a fail, add fix tasks and dispatch them. "
        "After repeated failures "
        "the plan pauses and you hand the decision to the user\n\n"
        "## CRITICAL: Spawning Teammates\n\n"
        "To add a member to a team, you MUST pass both team_name and name to the Agent tool:\n"
        "```\nAgent({\n"
        '  "team_name": "<team name from step 1>",\n'
        '  "name": "<member name, e.g. reviewer>",\n'
        '  "prompt": "...",\n'
        '  "description": "..."\n'
        "})\n```\n"
        "Without team_name, the agent runs as a one-shot sub-agent that blocks and returns inline "
        "— it will NOT be a team member.\n\n"
        "## Teammate Idle State\n\n"
        "Teammates go idle after every turn — this is completely normal. "
        "Sending a message to an idle teammate wakes them up.\n\n"
        "## Communication\n\n"
        "- Use SendMessage to talk to teammates by name (follow-ups, changes of plan); "
        "hand out work through the task board\n"
        "- Messages from teammates arrive as system reminders at the start of each turn\n"
        "- Messages are delivered automatically — you do NOT need to manually check your inbox"
    )
    params_model = TeamCreateParams
    category = "command"
    is_concurrency_safe = False


    def __init__(
        self,
        team_manager: TeamManager,
        parent_agent: RuntimeAgent,
        teammate_mode: str = "",
        is_interactive: bool = True,
        enable_coordinator_mode: bool = False,
        max_review_failures: int = DEFAULT_MAX_REVIEW_FAILURES,
    ) -> None:
        self._team_manager = team_manager
        self._parent_agent = parent_agent
        self._teammate_mode = teammate_mode
        self._is_interactive = is_interactive
        self._enable_coordinator_mode = enable_coordinator_mode
        self._max_review_failures = max_review_failures


    async def execute(self, params: BaseModel) -> ToolResult:
        p: TeamCreateParams = params  # type: ignore[assignment]

        from birdcode.teams.backend_detect import BackendDetectionError

        try:
            backend = self._team_manager.detect_backend(
                self._teammate_mode, self._is_interactive
            )
        except BackendDetectionError as e:
            return ToolResult(output=str(e), is_error=True)

        try:
            team = self._team_manager.create_team(
                name=p.team_name,
                lead_agent_id=self._parent_agent.agent_id,
                description=p.description,
                teammate_mode=self._teammate_mode,
                is_interactive=self._is_interactive,
            )
        except Exception as e:
            return ToolResult(output=f"Failed to create team: {e}", is_error=True)

        store = self._team_manager.get_task_store(team.name)
        if store is not None:
            store.set_goal(
                p.goal.strip() or p.description.strip(),
                p.acceptance.strip(),
                max_review_failures=self._max_review_failures,
            )

        coordinator_note = ""
        from birdcode.teams.coordinator import is_coordinator_mode
        if is_coordinator_mode(self._enable_coordinator_mode):
            from birdcode.agents.tool_filter import apply_coordinator_filter
            self._parent_agent.coordinator_mode = True
            self._parent_agent._team_manager = self._team_manager
            setattr(self._parent_agent, "_full_registry", self._parent_agent.registry)
            self._parent_agent.registry = apply_coordinator_filter(self._parent_agent.registry)
            coordinator_note = "\nCoordinator Mode activated: tools narrowed to dispatch-only."

        return ToolResult(
            output=(
                f"Team '{team.name}' created successfully.\n"
                f"Backend: {backend.value}\n"
                f"Config: {team.config_path}\n"
                f"Use Agent tool with team_name='{team.name}' to spawn teammates."
                f"{coordinator_note}"
            )
        )
