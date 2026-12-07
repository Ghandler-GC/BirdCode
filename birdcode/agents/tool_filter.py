from __future__ import annotations

from typing import TYPE_CHECKING, Any

from birdcode.tools import ToolRegistry


_INHERIT_FILE_HISTORY = object()
_INHERIT_FILE_WORKER = object()
_INHERIT_FILE_CACHE = object()

if TYPE_CHECKING:
    from birdcode.agents.parser import AgentDef
    from birdcode.teams.manager import TeamManager
    from birdcode.tools.file_state_cache import FileStateCache

ALL_AGENT_DISALLOWED_TOOLS: frozenset[str] = frozenset({
    "GoalGet", "GoalUpdate",
    # The checklist belongs to the main session; a sub-agent must not overwrite it.
    "TodoWrite",
    "TaskOutput",
    "ExitPlanMode",
    "EnterPlanMode",
    "Agent",
    "AskUserQuestion",
    "TaskStop",
    "Workflow",
    # The lead's task board and messaging tools act as "lead"; teammates get
    # their own copies bound to their name in build_teammate_tools.
    "TaskCreate",
    "TaskList",
    "TaskGet",
    "TaskUpdate",
    "SendMessage",
    "TeamReview",
    "TeamGoal",
})

CUSTOM_AGENT_DISALLOWED_TOOLS: frozenset[str] = frozenset({
    "GoalGet", "GoalUpdate",
    "TaskOutput",
    "ExitPlanMode",
    "EnterPlanMode",
    "Agent",
    "AskUserQuestion",
    "TaskStop",
    "Workflow",
    "TaskCreate",
    "TaskList",
    "TaskGet",
    "TaskUpdate",
    "SendMessage",
    "TeamReview",
    "TeamGoal",
})

ASYNC_AGENT_ALLOWED_TOOLS: frozenset[str] = frozenset({
    "ReadFile",
    "WebSearch",
    "TodoWrite",
    "Grep",
    "WebFetch",
    "Glob",
    "Bash",
    "ProcessList",
    "ProcessOutput",
    "ProcessStop",
    "EditFile",
    "WriteFile",
    "NotebookEdit",
    "Skill",
    "LoadSkill",
    "SyntheticOutput",
    "ToolSearch",
})

TEAMMATE_COORDINATION_TOOLS: frozenset[str] = frozenset({
    "TaskClaim",
    "TaskCreate",
    "TaskGet",
    "TaskList",
    "TaskUpdate",
    "SendMessage",
})

IN_PROCESS_TEAMMATE_ALLOWED_TOOLS: frozenset[str] = (
    ASYNC_AGENT_ALLOWED_TOOLS | TEAMMATE_COORDINATION_TOOLS | frozenset({
        "CronCreate",
        "CronDelete",
        "CronList",
    })
)

COORDINATOR_MODE_ALLOWED_TOOLS: frozenset[str] = frozenset({
    "GoalGet", "GoalUpdate",
    "Agent",
    "TaskStop",
    "SendMessage",
    "TaskCreate",
    "TaskList",
    "TaskGet",
    "TaskUpdate",
    "TeamReview",
    "TeamGoal",
    "SyntheticOutput",
    "TeamCreate",
    "TeamDelete",
})


# A Bash command still running after its yield is read and stopped with these;
# an agent allowed Bash gets them unless it disallows them by name.
BASH_COMPANION_TOOLS: tuple[str, ...] = ("ProcessOutput", "ProcessStop")


def _allowed_with_companions(
    allowed: set[str], disallowed: list[str] | None
) -> set[str]:
    if "Bash" not in allowed:
        return allowed
    blocked = set(disallowed or ())
    return allowed | {name for name in BASH_COMPANION_TOOLS if name not in blocked}


def get_file_state_cache(registry: ToolRegistry) -> FileStateCache | None:
    """Return the state cache used by the first visible file tool, if any."""
    for name in ("ReadFile", "WriteFile", "EditFile"):
        tool = registry.get(name)
        if tool is not None:
            state_cache = getattr(tool, "_state_cache", None)
            if state_cache is not None:
                return state_cache
    return None


def rebind_file_tools(
    registry: ToolRegistry,
    file_state_cache: FileStateCache,
    *,
    file_cache: Any = _INHERIT_FILE_CACHE,
    file_history: Any = _INHERIT_FILE_HISTORY,
    file_worker: Any = _INHERIT_FILE_WORKER,
) -> ToolRegistry:
    """Recreate visible file tools while preserving their I/O dependencies."""
    from birdcode.tools.edit_file import EditFile
    from birdcode.tools.glob import Glob
    from birdcode.tools.grep import Grep
    from birdcode.tools.read_file import ReadFile
    from birdcode.tools.write_file import WriteFile

    rebound = ToolRegistry()
    for tool in registry.list_tools():
        if isinstance(tool, ReadFile):
            kwargs = {}
            if file_cache is not _INHERIT_FILE_CACHE:
                kwargs["file_cache"] = file_cache
            if file_worker is not _INHERIT_FILE_WORKER:
                kwargs["file_worker"] = file_worker
            tool = tool.clone_with_state_cache(file_state_cache, **kwargs)
        elif isinstance(tool, WriteFile):
            kwargs = {}
            if file_cache is not _INHERIT_FILE_CACHE:
                kwargs["file_cache"] = file_cache
            if file_history is not _INHERIT_FILE_HISTORY:
                kwargs["file_history"] = file_history
            if file_worker is not _INHERIT_FILE_WORKER:
                kwargs["file_worker"] = file_worker
            tool = tool.clone_with_state_cache(file_state_cache, **kwargs)
        elif isinstance(tool, EditFile):
            kwargs = {}
            if file_cache is not _INHERIT_FILE_CACHE:
                kwargs["file_cache"] = file_cache
            if file_history is not _INHERIT_FILE_HISTORY:
                kwargs["file_history"] = file_history
            if file_worker is not _INHERIT_FILE_WORKER:
                kwargs["file_worker"] = file_worker
            tool = tool.clone_with_state_cache(file_state_cache, **kwargs)
        elif isinstance(tool, (Glob, Grep)) and file_worker is not _INHERIT_FILE_WORKER:
            tool = tool.clone_with_file_worker(file_worker)
        rebound.register(tool)
    return rebound


def _is_mcp_tool(tool: Any) -> bool:
    if isinstance(tool, str):
        return tool.startswith("mcp__")
    return getattr(tool, "authorization_kind", "generic") == "mcp"


def resolve_agent_tools(
    parent_registry: ToolRegistry,
    definition: AgentDef,
    is_background: bool = False,
) -> ToolRegistry:
    all_tools = {t.name: t for t in parent_registry.list_tools()}

    # 第 1 层：全局禁用工具
    for name in ALL_AGENT_DISALLOWED_TOOLS:
        all_tools.pop(name, None)

    # 第 2 层：自定义 agent 额外限制
    if definition.source in ("project", "user", "plugin"):
        for name in CUSTOM_AGENT_DISALLOWED_TOOLS:
            all_tools.pop(name, None)

    # 第 3 层：后台任务白名单
    if is_background:
        all_tools = {
            name: tool
            for name, tool in all_tools.items()
            if name in ASYNC_AGENT_ALLOWED_TOOLS
        }

    # 第 4 层：按 agent 定义中的禁用/允许列表过滤
    if definition.disallowed_tools:
        for name in definition.disallowed_tools:
            all_tools.pop(name, None)

    if definition.tools:
        allowed_set = _allowed_with_companions(
            set(definition.tools), definition.disallowed_tools
        )
        all_tools = {
            name: tool
            for name, tool in all_tools.items()
            if name in allowed_set
        }

    filtered = ToolRegistry()
    for tool in all_tools.values():
        filtered.register(tool)
    return filtered


def build_teammate_tools(
    parent_registry: ToolRegistry,
    team_manager: TeamManager,
    team_name: str,
    agent_id: str,
    agent_name: str,
    backend_type: str,
    definition: AgentDef | None = None,
) -> ToolRegistry:
    from birdcode.teams.models import BackendType
    from birdcode.tools.send_message import SendMessageTool
    from birdcode.tools.task_claim import TaskClaimTool
    from birdcode.tools.task_create import TaskCreateTool
    from birdcode.tools.task_get import TaskGetTool
    from birdcode.tools.task_list import TaskListTool
    from birdcode.tools.task_update import TaskUpdateTool

    if backend_type == BackendType.IN_PROCESS.value:
        all_tools = {t.name: t for t in parent_registry.list_tools()}
        filtered = {
            name: tool
            for name, tool in all_tools.items()
            if name in IN_PROCESS_TEAMMATE_ALLOWED_TOOLS
        }
    else:
        filtered = {t.name: t for t in parent_registry.list_tools()}
        filtered.pop("TeamCreate", None)
        filtered.pop("TeamDelete", None)

    # 应用 agent 定义中的工具限制
    if definition is not None:
        if definition.disallowed_tools:
            for name in definition.disallowed_tools:
                filtered.pop(name, None)
        if definition.tools:
            allowed_set = _allowed_with_companions(
                set(definition.tools), definition.disallowed_tools
            ) | TEAMMATE_COORDINATION_TOOLS
            filtered = {
                name: tool
                for name, tool in filtered.items()
                if name in allowed_set
            }

    coordination_tools = [
        TaskCreateTool(team_manager, team_name, agent_name),
        TaskGetTool(team_manager, team_name),
        TaskListTool(team_manager, team_name),
        TaskUpdateTool(team_manager, team_name, agent_name),
        TaskClaimTool(team_manager, team_name, agent_name),
        SendMessageTool(team_manager, team_name, agent_id, agent_name),
    ]

    registry = ToolRegistry()
    for tool in filtered.values():
        registry.register(tool)
    for tool in coordination_tools:
        registry.register(tool)

    return registry


def apply_coordinator_filter(registry: ToolRegistry) -> ToolRegistry:
    all_tools = {t.name: t for t in registry.list_tools()}
    filtered = ToolRegistry()
    for name, tool in all_tools.items():
        if name in COORDINATOR_MODE_ALLOWED_TOOLS:
            filtered.register(tool)
    return filtered
