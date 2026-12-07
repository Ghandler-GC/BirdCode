"""Task board and messaging tools for the lead.

Teammates get these tools bound to their team and name when they are spawned.
The lead's tools are registered once at startup, before any team exists, so
they resolve the team when called: the only team the lead owns, or the one
named by ``team_name`` when it leads several. They act as "lead".
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from birdcode.teams.manager import LEAD_WAIT_HINT
from birdcode.runtime.turn_evidence import current_turn_evidence
from birdcode.teams.shared_task import LEAD_ACTOR, TaskConflict, evidence_label, lacks_evidence
from birdcode.tools.base import Tool, ToolResult
from birdcode.tools.send_message import SendMessageParams, SendMessageTool
from birdcode.tools.task_create import TaskCreateParams, TaskCreateTool
from birdcode.tools.task_get import TaskGetParams, TaskGetTool
from birdcode.tools.task_list import TaskListParams, TaskListTool
from birdcode.tools.task_update import TaskUpdateParams, TaskUpdateTool

if TYPE_CHECKING:
    from birdcode.teams.manager import TeamManager

LEAD_NAME = LEAD_ACTOR
LEAD_TEAM_TOOL_NAMES = (
    "TaskCreate",
    "TaskList",
    "TaskGet",
    "TaskUpdate",
    "SendMessage",
    "TeamReview",
    "TeamGoal",
)

_TEAM_NAME_DESCRIPTION = "Team to act on. Needed only when you lead more than one team."


class _LeadTeam:
    _team_manager: TeamManager

    def _team(self, params: BaseModel) -> str | ToolResult:
        name, error = self._team_manager.resolve_lead_team(getattr(params, "team_name", ""))
        if name is None:
            return ToolResult(output=error, is_error=True)
        return name


class _LeadDispatch(_LeadTeam):
    """After handing out a task, remind the lead to end its turn and wait."""

    async def execute(self, params: BaseModel) -> ToolResult:
        result = await super().execute(params)  # type: ignore[misc]
        assignee = getattr(params, "assignee", None)
        if result.is_error or not assignee or assignee == LEAD_NAME:
            return result
        return ToolResult(output=f"{result.output}\n{LEAD_WAIT_HINT}")


class LeadTaskCreateParams(TaskCreateParams):
    team_name: str = Field(default="", description=_TEAM_NAME_DESCRIPTION)


class LeadTaskListParams(TaskListParams):
    team_name: str = Field(default="", description=_TEAM_NAME_DESCRIPTION)


class LeadTaskGetParams(TaskGetParams):
    team_name: str = Field(default="", description=_TEAM_NAME_DESCRIPTION)


class LeadTaskUpdateParams(TaskUpdateParams):
    team_name: str = Field(default="", description=_TEAM_NAME_DESCRIPTION)


class LeadSendMessageParams(SendMessageParams):
    team_name: str = Field(default="", description=_TEAM_NAME_DESCRIPTION)


class LeadTaskCreateTool(_LeadDispatch, TaskCreateTool):
    description = (
        "Add a task to your team's task board. Put the whole plan on the board "
        "before spawning teammates: one task per independently checkable piece "
        "of work, with blocked_by for anything that must finish first. Tasks "
        "without dependencies between them can run in parallel. Teammates share "
        "your project directory, so list the files each task will change in "
        "write_scopes and keep parallel tasks disjoint; overlaps are flagged. "
        "Assigning a task to a teammate notifies it as soon as the task can start."
    )
    params_model = LeadTaskCreateParams

    def __init__(self, team_manager: TeamManager) -> None:
        super().__init__(team_manager, "", LEAD_NAME)


class LeadTaskListTool(_LeadTeam, TaskListTool):
    description = (
        "Show your team's task board and members: each task's status, owner "
        "and unfinished prerequisites, and each teammate's role, state and "
        "current task. Use it to see which tasks can start and who is idle."
    )
    params_model = LeadTaskListParams

    def __init__(self, team_manager: TeamManager) -> None:
        super().__init__(team_manager, "")


class LeadTaskGetTool(_LeadTeam, TaskGetTool):
    params_model = LeadTaskGetParams

    def __init__(self, team_manager: TeamManager) -> None:
        super().__init__(team_manager, "")


class LeadTaskUpdateTool(_LeadDispatch, TaskUpdateTool):
    description = (
        "Change a task on your team's board: assign or reassign it (the "
        "teammate is notified once the task can start), rewrite its "
        "description, add dependencies, or set status 'cancelled' when the "
        "plan no longer needs it. Call it once per task; several calls in one "
        "turn hand out several tasks at once."
    )
    params_model = LeadTaskUpdateParams

    def __init__(self, team_manager: TeamManager) -> None:
        super().__init__(team_manager, "", LEAD_NAME)


class LeadSendMessageTool(_LeadTeam, SendMessageTool):
    description = (
        "Send a message to a background agent by task ID or unique name, or "
        "to one of your teammates by name, or to='*' for all of "
        "them. An idle teammate wakes up and starts a new turn with it. Use it "
        "for follow-ups and changes of plan; to hand out work, prefer assigning "
        "a task on the board. For text messages include a short summary. "
        "message_type 'shutdown_request' asks a teammate to stop. "
        "A running background agent receives the message before its next model call; "
        "a finished or interrupted background agent starts another turn with its existing context."
    )
    params_model = LeadSendMessageParams

    def __init__(self, team_manager: TeamManager) -> None:
        super().__init__(team_manager, "", "", LEAD_NAME)

    def _sender(self, team: Any) -> tuple[str, str]:
        return team.lead_agent_id, LEAD_NAME


class TeamReviewParams(BaseModel):
    passed: bool = Field(description="Whether the result meets the acceptance criteria.")
    findings: str = Field(
        description=(
            "What you checked and what you found. Required when passed is false: "
            "name each problem concretely so it can become a fix task."
        ),
    )
    confirm_unverified: bool = Field(
        default=False,
        description=(
            "Pass the review although some completed tasks have no record of a "
            "passing check. Set it only after you checked them yourself and wrote "
            "the commands and results in findings."
        ),
    )
    team_name: str = Field(default="", description=_TEAM_NAME_DESCRIPTION)


class TeamReviewTool(_LeadTeam, Tool[TeamReviewParams]):
    name = "TeamReview"
    description = (
        "Record the acceptance verdict for your team's goal, after every task on "
        "the board has ended and you have checked the result against the "
        "acceptance criteria (read the code, run the tests, or have a "
        "Verification teammate do it). passed=true closes the plan: report to "
        "the user and shut the team down. passed=false counts a failure; plan "
        "fix tasks and dispatch them. After the configured number of failures "
        "the plan pauses and you must hand the decision to the user."
    )
    params_model = TeamReviewParams
    category = "command"
    is_concurrency_safe = False

    def __init__(self, team_manager: TeamManager) -> None:
        self._team_manager = team_manager

    async def execute(self, params: BaseModel) -> ToolResult:
        p: TeamReviewParams = params  # type: ignore[assignment]
        team_name = self._team(p)
        if isinstance(team_name, ToolResult):
            return team_name
        store = self._team_manager.get_task_store(team_name)
        if store is None:
            return ToolResult(output=f"Task store not found for team '{team_name}'", is_error=True)
        findings = p.findings.strip()
        if not p.passed and not findings:
            return ToolResult(
                output="验收不通过时必须在 findings 里写明具体问题，才能据此安排修复任务。",
                is_error=True,
            )
        if p.passed and not p.confirm_unverified:
            reminder = _unverified_reminder(store)
            if reminder:
                return ToolResult(output=reminder, is_error=True)
        try:
            plan = store.record_review(p.passed, findings)
        except TaskConflict as exc:
            return ToolResult(output=str(exc), is_error=True)

        if plan.status == "accepted":
            return ToolResult(
                output=(
                    "验收通过，计划已结束，任务板不再接受新任务或派发。汇总结果回复用户，然后结束这一轮。\n"
                    "队友保留：空闲时不花费模型调用，并带着各自做过的工作和上下文。用户提出新需求时，"
                    "用 TeamGoal 设定新目标，把任务优先派给做过相关工作的队友。"
                    "只有用户要求结束团队，或新需求和这个团队无关时，才用 TeamDelete；"
                    "程序退出时也会自动清理团队。"
                )
            )
        if plan.status == "needs_user":
            history = "\n".join(
                f"  第 {index} 次：{text}" for index, text in enumerate(plan.failed_findings, 1)
            )
            return ToolResult(
                output=(
                    f"验收已失败 {plan.review_failures} 次，达到上限，计划已暂停，任务板不再接受新任务或派发。\n"
                    f"历次失败原因：\n{history}\n"
                    "请停止派发，把这些原因和当前进展告诉用户，等用户决定是否继续、怎样调整。"
                )
            )
        return ToolResult(
            output=(
                f"第 {plan.review_failures}/{plan.max_review_failures} 次验收未通过。"
                "把问题拆成修复任务（TaskCreate）并派发；修完后再次验收。"
            )
        )


class TeamGoalParams(BaseModel):
    goal: str = Field(description="What the team must achieve, in one or two sentences.")
    acceptance: str = Field(
        description=(
            "How to tell the goal is met: concrete checks such as commands that "
            "must pass or behaviour that must be observable."
        ),
    )
    team_name: str = Field(default="", description=_TEAM_NAME_DESCRIPTION)


class TeamGoalTool(_LeadTeam, Tool[TeamGoalParams]):
    name = "TeamGoal"
    description = (
        "Set or change your team's goal and acceptance criteria. This reopens a "
        "plan that was accepted or paused and resets the failure count, so use "
        "it only when the user gives a new or changed requirement; the team's "
        "existing teammates keep their context and can take the new tasks. An "
        "accepted or paused plan can only be reopened in a turn where the user "
        "has replied."
    )
    params_model = TeamGoalParams
    category = "command"
    is_concurrency_safe = False

    def __init__(self, team_manager: TeamManager) -> None:
        self._team_manager = team_manager

    async def execute(self, params: BaseModel) -> ToolResult:
        p: TeamGoalParams = params  # type: ignore[assignment]
        team_name = self._team(p)
        if isinstance(team_name, ToolResult):
            return team_name
        store = self._team_manager.get_task_store(team_name)
        if store is None:
            return ToolResult(output=f"Task store not found for team '{team_name}'", is_error=True)
        before = store.plan()
        if before.status == "accepted" and not self._team_manager.user_turn_active:
            return ToolResult(
                output=(
                    "团队目标已验收通过。只有用户提出新需求后的那一轮才能设定新目标；"
                    "现在请汇总结果回复用户，然后结束这一轮。"
                ),
                is_error=True,
            )
        if before.status == "needs_user" and not self._team_manager.user_turn_active:
            return ToolResult(
                output=(
                    "计划因验收多次失败而暂停，只有用户回复后才能重新开始。"
                    "请先把情况告诉用户并等待回复。"
                ),
                is_error=True,
            )
        plan = store.set_goal(p.goal.strip(), p.acceptance.strip())
        output = (
            f"目标已更新，计划重新开始（验收最多失败 {plan.max_review_failures} 次）。\n"
            f"目标：{plan.goal}\n验收标准：{plan.acceptance}"
        )
        team = self._team_manager.get_team(team_name)
        reachable = [m for m in team.members if m.is_reachable] if team is not None else []
        if reachable:
            output += (
                "\n现有队友（带着之前的上下文）："
                + "、".join(f"{m.name} ({m.agent_type}, {m.state.value})" for m in reachable)
                + "。新任务优先派给做过相关工作的队友，需要新角色时再用 Agent 新开。"
            )
        return ToolResult(output=output)


def build_lead_team_tools(team_manager: TeamManager) -> list[Tool]:
    return [
        LeadTaskCreateTool(team_manager),
        LeadTaskListTool(team_manager),
        LeadTaskGetTool(team_manager),
        LeadTaskUpdateTool(team_manager),
        LeadSendMessageTool(team_manager),
        TeamReviewTool(team_manager),
        TeamGoalTool(team_manager),
    ]


def _unverified_reminder(store: Any) -> str:
    """Why passing now needs the lead's own check; "" when the board shows evidence.

    Completed tasks carry the evidence of the teammate's turn. A task whose
    change was not shown to pass a check is listed, unless the lead itself ran
    checks in this turn and all of them passed. Nothing is required when
    completion checks are off (no evidence is recorded then).
    """
    recorder = current_turn_evidence.get()
    if recorder is None:
        return ""
    missing = [task for task in store.list_tasks() if lacks_evidence(task)]
    if not missing:
        return ""
    checks = recorder.checks_run()
    if checks and all(check.outcome == "ok" for check in checks):
        return ""
    listed = "\n".join(f"  [{t.id}] {t.title}：{evidence_label(t)}" for t in missing)
    ran = (
        "你本轮运行的检查：" + "；".join(check.describe() for check in checks) + "。\n"
        if checks
        else ""
    )
    return (
        "以下已完成的任务没有\"改动后检查通过\"的记录：\n"
        f"{listed}\n{ran}"
        "队友说做完了只是证据，不是证明。先亲自运行验收标准里的检查（或让 Verification 队友运行），"
        "检查全部通过后再验收；证据不足就判为不通过。若你已核实，把命令和结果写进 findings，"
        "并设置 confirm_unverified=true 再调用。"
    )
