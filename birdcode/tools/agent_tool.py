from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from birdcode.hooks import load_project_hooks
from birdcode.memory.instructions import load_instructions
from birdcode.runtime.cancellation import CancellationResult, CancellationStatus
from birdcode.runtime.trace import AgentTrace
from birdcode.tools.base import Tool, ToolExecutionContext, ToolResult

if TYPE_CHECKING:
    from birdcode.agents.loader import AgentLoader
    from birdcode.agents.parser import AgentDef
    from birdcode.agents.task_manager import TaskManager
    from birdcode.agents.trace import TraceManager
    from birdcode.runtime.agent_protocol import RuntimeAgent

log = logging.getLogger(__name__)

_INHERITED_MODEL_ALIASES = frozenset({"", "inherit", "haiku", "sonnet", "opus"})


class AgentToolParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(
        description=(
            "Concrete task instructions for the child agent. In fresh mode this is "
            "the first user task; in fork mode it is appended to the inherited "
            "conversation."
        ),
    )
    description: str = Field(
        description=(
            "Short human-readable summary of the delegated task. Keep it concise "
            "and distinct from the detailed prompt."
        ),
    )
    subagent_type: str = Field(
        default="general-purpose",
        min_length=1,
        description=(
            "Selects the child agent role only. Defaults to 'general-purpose'. "
            "Use context_mode to control whether the child starts fresh or forks "
            "the current conversation."
        ),
    )
    context_mode: Literal["fresh", "fork"] = Field(
        default="fresh",
        description=(
            "Child context mode: 'fresh' starts a new conversation with no parent "
            "history; 'fork' copies the current conversation and appends the task. "
            "Fork requires enable_fork and is unavailable for worktree isolation "
            "and pane-based teammates."
        ),
    )
    provider: str | None = Field(
        default=None,
        description=(
            "Optional configured provider name for the child agent. When omitted, "
            "inherit the parent provider. The name must refer to a provider from "
            "the user's configuration."
        ),
    )
    model: str | None = Field(
        default=None,
        description=(
            "Optional model override for the child agent. When omitted, use the "
            "selected role's configured model, or inherit the parent model."
        ),
    )
    run_in_background: bool | None = Field(
        default=None,
        description=(
            "Request asynchronous execution and return a task ID immediately. "
            "When None (omitted), use the selected role's background setting; an "
            "explicit true or false overrides that role default."
        ),
    )
    name: str | None = Field(
        default=None,
        description=(
            "Optional human-readable child name. It labels background tasks and "
            "is used as the base teammate name; otherwise subagent_type is used."
        ),
    )
    isolation: Literal["worktree"] | None = Field(
        default=None,
        description=(
            "Optional filesystem isolation. Set to 'worktree' to run in a separate "
            "Git worktree. Worktree isolation requires context_mode='fresh'; a role "
            "that requires worktree isolation cannot be downgraded here."
        ),
    )
    team_name: str | None = Field(
        default=None,
        description=(
            "Existing team name when creating a persistent teammate (create the team "
            "with TeamCreate first). Teammates take their work from the team task "
            "board and can communicate through SendMessage; "
            "their process or pane placement depends on the configured team backend. "
            "When omitted, create a regular one-shot sub-agent."
        ),
    )


PERMISSION_MODE_MAP = {
    "default": "DEFAULT",
    "acceptEdits": "ACCEPT_EDITS",
    "dontAsk": "DONT_ASK",
}


TEAMMATE_ADDENDUM = (
    "\n\nIMPORTANT: You are running as an agent in a team.\n"
    "The user interacts primarily with the team lead. Your final answer at the\n"
    "end of each turn is delivered to the lead automatically; other teammates\n"
    "only see what you send them with the SendMessage tool.\n"
    "Your work is coordinated through the team task board: when a task is\n"
    "assigned to you, TaskClaim it, do it, then TaskUpdate it to 'completed',\n"
    "or to 'failed' with the reason in error. Check TaskList for other tasks\n"
    "assigned to you before going idle."
)

# Shown to the lead when it spawns a teammate: reports arrive between turns.
TEAMMATE_SPAWNED_NOTE = (
    "Its reports reach you automatically and wake you up. Once the work is "
    "handed out, end your turn; do not sleep or poll TaskList to wait."
)

SHARED_WORKSPACE_ADDENDUM = (
    "\n\nYou share the project directory with the team lead and the other\n"
    "teammates: their edits are visible to you immediately and yours to them.\n"
    "Change only the files your task is about (its write scope, when the task\n"
    "lists one). If an edit is refused because the file changed since you read\n"
    "it, another teammate edited it: read it again and build on their change."
)

WORKTREE_ADDENDUM = (
    "\n\nYou are working in an isolated Git worktree. "
    "All file paths you use MUST be relative to your current working directory. "
    "Do NOT use absolute paths from the original project — they are outside your sandbox and will be rejected."
)


def compose_child_instructions(*sections: str | None) -> str:
    """Combine inherited project, role, and team instructions in order."""

    return "\n\n".join(
        section.strip()
        for section in sections
        if isinstance(section, str) and section.strip()
    )


def _parent_project_instructions(parent_agent: Any) -> str:
    project_instructions = getattr(
        parent_agent, "project_instructions_content", None
    )
    if isinstance(project_instructions, str):
        return project_instructions
    instructions = getattr(parent_agent, "instructions_content", "")
    return instructions if isinstance(instructions, str) else ""


def teammate_requested_permission_mode(parent_mode):
    """Preserve an explicitly bypassed parent; otherwise request non-interactive approval."""
    from birdcode.permissions import PermissionMode

    mode = PermissionMode(parent_mode)
    return (
        PermissionMode.BYPASS
        if mode is PermissionMode.BYPASS
        else PermissionMode.DONT_ASK
    )


class AgentTool(Tool[AgentToolParams]):
    name = "Agent"
    description = (
        "Launch a sub-agent to handle a task in an isolated context. "
        "Use subagent_type to select a predefined agent role (defaults to "
        "general-purpose). Use context_mode='fresh' for an independent child "
        "conversation or context_mode='fork' to inherit the current conversation. "
        "Fork requires enable_fork and cannot be combined with worktree isolation "
        "or pane-based teammates. "
        "Use provider to select another configured Provider and team_name to spawn "
        "a teammate in an existing team."
    )
    params_model = AgentToolParams
    category = "command"
    is_concurrency_safe = False

    def __init__(
        self,
        agent_loader: AgentLoader,
        task_manager: TaskManager,
        trace_manager: TraceManager,
        parent_agent: RuntimeAgent,
        enable_fork: bool = False,
        provider_config: Any = None,
        provider_configs: list[Any] | None = None,
        worktree_manager: Any = None,
        team_manager: Any = None,
    ) -> None:
        self._agent_loader = agent_loader
        self._task_manager = task_manager
        self._trace_manager = trace_manager
        self._parent_agent = parent_agent
        self._enable_fork = enable_fork
        self._provider_config = provider_config
        configured = list(provider_configs or [])
        if provider_config is not None and all(
            getattr(item, "name", None) != getattr(provider_config, "name", None)
            for item in configured
        ):
            configured.insert(0, provider_config)
        self._provider_configs = tuple(configured)
        self._worktree_manager = worktree_manager
        self._team_manager = team_manager
        self.last_cancellation: CancellationResult | None = None

    async def execute(self, params: BaseModel) -> ToolResult:
        return await self._execute(params, None)

    async def execute_authorized(
        self,
        params: BaseModel,
        context: ToolExecutionContext | None = None,
    ) -> ToolResult:
        """Keep the parent's authorized context for child scope creation."""
        return await self._execute(params, context)

    async def _execute(
        self,
        params: BaseModel,
        authorized_context: ToolExecutionContext | None,
    ) -> ToolResult:
        p: AgentToolParams = params  # type: ignore[assignment]
        self.last_cancellation = None

        if p.team_name:
            return await self._execute_as_teammate(p, authorized_context)

        definition = self._agent_loader.get(p.subagent_type)
        if definition is None:
            return ToolResult(
                output=f"Unknown agent type: '{p.subagent_type}'. "
                f"Available types: {', '.join(t for t, _ in self._agent_loader.list_agents())}",
                is_error=True,
            )
        try:
            self._resolve_provider(p, definition)
        except ValueError as error:
            return ToolResult(output=str(error), is_error=True)

        isolation = (
            "worktree"
            if p.isolation == "worktree" or definition.isolation == "worktree"
            else definition.isolation
        )
        is_fork = p.context_mode == "fork"
        if is_fork and not self._enable_fork:
            return ToolResult(
                output=(
                    "Fork mode is not enabled. Set 'enable_fork: true' in "
                    "config.yaml to use context_mode='fork'."
                ),
                is_error=True,
            )
        if is_fork and isolation == "worktree":
            return ToolResult(
                output=(
                    "Fork context is not supported with worktree isolation. "
                    "Use context_mode='fresh' for a worktree agent."
                ),
                is_error=True,
            )

        if isolation == "worktree":
            return await self._execute_with_worktree(p, authorized_context)

        from birdcode.agents.fork import ForkError, build_forked_messages
        from birdcode.agents.tool_filter import (
            get_file_state_cache,
            rebind_file_tools,
            resolve_agent_tools,
        )
        from birdcode.conversation import ConversationManager
        from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
        from birdcode.permissions import (
            PermissionMode,
        )
        from birdcode.permissions.child_policy import derive_child_permission_settings
        from birdcode.tools.file_state_cache import FileStateCache

        conversation: ConversationManager
        if is_fork:
            try:
                parent_conv = getattr(self._parent_agent, "_current_conversation", None)
                if parent_conv is None:
                    return ToolResult(
                        output="Cannot fork: no active conversation in parent agent.",
                        is_error=True,
                    )
                conversation = build_forked_messages(
                    parent_conv,
                    p.prompt,
                    child_instructions=definition.system_prompt,
                )
            except ForkError as e:
                return ToolResult(output=str(e), is_error=True)
        else:
            conversation = ConversationManager()

        # 选择 LLM 客户端
        selected_provider = self._resolve_provider(p, definition)

        # 判断是否后台运行：调用参数显式指定时覆盖角色默认值。
        is_background = (
            definition.background
            if p.run_in_background is None
            else p.run_in_background
        )
        if is_background:
            problem = self._concurrency_problem()
            if problem is not None:
                return ToolResult(output=problem, is_error=True)

        # 过滤工具（coordinator 模式可能缩减了注册表，这里用完整注册表）
        _base_registry = (
            getattr(self._parent_agent, "_full_registry", None)
            or self._parent_agent.registry
        )
        filtered_registry = resolve_agent_tools(
            _base_registry, definition, is_background
        )
        parent_file_state_cache = get_file_state_cache(_base_registry)
        child_file_state_cache = (
            parent_file_state_cache.clone()
            if is_fork and parent_file_state_cache is not None
            else FileStateCache()
        )
        filtered_registry = rebind_file_tools(filtered_registry, child_file_state_cache)

        # 为子 agent 创建权限检查器
        pm_str = definition.permission_mode
        pm_enum = getattr(
            PermissionMode,
            PERMISSION_MODE_MAP.get(pm_str, "DEFAULT"),
            PermissionMode.DEFAULT,
        )
        child_permissions = derive_child_permission_settings(
            self._parent_agent.permission_mode,
            self._parent_agent.permission_checker,
            pm_enum,
        )
        checker = self._build_child_checker(child_permissions)

        project_instructions = _parent_project_instructions(self._parent_agent)
        child_instructions = compose_child_instructions(
            project_instructions,
            definition.system_prompt,
        )

        child_hook_engine = None
        if self._parent_agent.hook_engine is not None:
            child_hook_engine = self._parent_agent.hook_engine.derive_for_agent(
                working_directory=self._parent_agent.work_dir,
            )

        # 创建子 agent
        sub_agent = LangChainRuntimeAgent(
            model=self._select_langchain_model(p, definition),
            registry=filtered_registry,
            protocol=getattr(selected_provider, "protocol", self._parent_agent.protocol),
            work_dir=self._parent_agent.work_dir,
            max_iterations=definition.iteration_limit(self._parent_agent.max_iterations),
            permission_checker=checker,
            context_window=self._parent_agent.context_window,
            compact_ratio=getattr(self._parent_agent, "compact_ratio", 0.0),
            loop_guard=getattr(self._parent_agent, "loop_guard", None),
            budget=getattr(self._parent_agent, "budget", None),
            completion_check=getattr(self._parent_agent, "completion_check", "annotate"),
            instructions_content=child_instructions,
            project_instructions_content=project_instructions,
            hook_engine=child_hook_engine,
            task_supervisor=self._parent_agent.task_supervisor,
        )
        sub_agent.parent_id = self._parent_agent.agent_id
        sub_agent.trace_id = self._parent_agent.trace_id or self._parent_agent.agent_id

        # 注册追踪节点
        trace_node = self._trace_manager.create(
            agent_type=definition.agent_type,
            parent_id=self._parent_agent.agent_id,
            trace_id=sub_agent.trace_id,
        )
        sub_agent.agent_id = trace_node.agent_id
        sub_agent.trace = AgentTrace.for_child(
            getattr(self._parent_agent, "trace", None),
            sub_agent.agent_id,
            definition.agent_type,
        )

        agent_name = p.name or p.subagent_type or f"agent-{trace_node.agent_id}"
        child_history = self._derive_child_file_history(
            sub_agent,
            task_id=agent_name,
        )
        if child_history is not None:
            sub_agent.registry = rebind_file_tools(
                sub_agent.registry,
                child_file_state_cache,
                file_history=child_history,
            )

        child_scope_context = self._context_for_agent(sub_agent, authorized_context)
        try:
            if is_fork or isinstance(self._parent_agent, LangChainRuntimeAgent):
                parent_scope_context = self._context_for_agent(
                    self._parent_agent, authorized_context
                )
                await self._ensure_agent_scope(
                    self._parent_agent,
                    parent_scope_context,
                    task_id="parent",
                )
            await self._ensure_agent_scope(
                sub_agent,
                child_scope_context,
                parent_scope_id=(
                    self._agent_scope_id(self._parent_agent) if is_fork else None
                ),
                task_id=agent_name,
                history_parent_scope_id=self._agent_scope_id(self._parent_agent),
            )
        except Exception as e:
            self._trace_manager.complete(trace_node.agent_id, "failed")
            await self._close_agent_scope_safely(
                sub_agent, "failed", child_scope_context
            )
            return ToolResult(
                output=f"Sub-agent execution scope initialization failed: {e}",
                is_error=True,
            )

        if is_background:
            if is_fork:
                sub_agent._fork_conversation = conversation
            task_id = self._task_manager.launch(
                agent=sub_agent,
                task="" if is_fork else p.prompt,
                name=agent_name,
                fork_conversation=conversation if is_fork else None,
            )
            return ToolResult(
                output=f"Sub-agent launched in background.\n"
                f"Task ID: {task_id}\n"
                f"Agent: {agent_name}\n"
                f"Type: {definition.agent_type}\n"
                f"Context: {p.context_mode}\n"
                f"The system will notify automatically when it completes.\n"
                f"Do NOT wait, sleep, or poll. Report the task ID to the user and move on.",
            )

        # 前台同步执行
        terminal_status = "completed"
        try:
            try:
                if is_fork:
                    result_text = await sub_agent.run_to_completion("", conversation)
                else:
                    result_text = await sub_agent.run_to_completion(p.prompt)
            except asyncio.CancelledError:
                terminal_status = "cancelled"
                raise
            except Exception as e:
                terminal_status = "failed"
                self._trace_manager.complete(trace_node.agent_id, "failed")
                return ToolResult(output=f"Sub-agent failed: {e}", is_error=True)

            self._trace_manager.update(
                trace_node.agent_id,
                input_tokens=sub_agent.total_input_tokens,
                output_tokens=sub_agent.total_output_tokens,
            )
            self._trace_manager.complete(trace_node.agent_id, "completed")

            return ToolResult(
                output=(
                    f"Context: {p.context_mode}\n"
                    f"{result_text or '(sub-agent returned no output)'}"
                )
            )
        finally:
            await self._close_agent_scope_safely(
                sub_agent, terminal_status, child_scope_context
            )

    def _concurrency_problem(self) -> str | None:
        check = getattr(self._task_manager, "concurrency_problem", None)
        problem = check() if callable(check) else None
        return problem if isinstance(problem, str) else None

    async def _execute_as_teammate(
        self,
        p: AgentToolParams,
        authorized_context: ToolExecutionContext | None = None,
    ) -> ToolResult:
        problem = self._concurrency_problem()
        if problem is not None:
            return ToolResult(output=problem, is_error=True)
        self._pending_teammate_worktree = None
        self._pending_teammate_registration = None
        self._pending_teammate_claimed = False
        try:
            result = await self._execute_as_teammate_inner(p, authorized_context)
        except asyncio.CancelledError:
            self._discard_pending_teammate_registration()
            await self._discard_pending_teammate_worktree()
            raise
        except Exception as error:
            if self._pending_teammate_worktree is None:
                if not self._pending_teammate_claimed:
                    self._discard_pending_teammate_registration()
                raise
            if self._pending_teammate_claimed:
                self._pending_teammate_worktree = None
                self._pending_teammate_registration = None
                return ToolResult(
                    output=f"Teammate launch failed and its resources were preserved: {error}",
                    is_error=True,
                )
            self._discard_pending_teammate_registration()
            await self._discard_pending_teammate_worktree()
            return ToolResult(
                output=f"Failed to initialize teammate worktree: {error}",
                is_error=True,
            )
        if result.is_error:
            if self._pending_teammate_claimed:
                self._pending_teammate_worktree = None
                self._pending_teammate_registration = None
            else:
                self._discard_pending_teammate_registration()
                await self._discard_pending_teammate_worktree()
        else:
            self._pending_teammate_worktree = None
            self._pending_teammate_registration = None
        return result

    def _discard_pending_teammate_registration(self) -> None:
        pending = getattr(self, "_pending_teammate_registration", None)
        self._pending_teammate_registration = None
        if pending is None:
            return
        team_name, member = pending
        team = self._team_manager.get_team(team_name)
        if team is not None and team.remove_member(member.agent_id):
            team.save()
        from birdcode.teams.registry import AgentNameRegistry

        AgentNameRegistry.instance().unregister(member.name)
        teammate_map = getattr(self._team_manager, "_teammate_team_map", None)
        if isinstance(teammate_map, dict):
            teammate_map.pop(member.agent_id, None)
        pane_ids = getattr(self._team_manager, "_pane_ids", None)
        if isinstance(pane_ids, dict):
            pane_ids.pop(member.agent_id, None)
        inprocess_handles = getattr(self._team_manager, "_inprocess_handles", None)
        if isinstance(inprocess_handles, dict):
            inprocess_handles.pop(member.agent_id, None)

    async def _discard_pending_teammate_worktree(self) -> None:
        worktree = getattr(self, "_pending_teammate_worktree", None)
        self._pending_teammate_worktree = None
        if worktree is None:
            return
        try:
            await self._worktree_manager.remove(worktree.id, force=True)
        except Exception as error:
            log.warning("Failed to discard unclaimed teammate worktree: %s", error)

    async def _execute_as_teammate_inner(
        self,
        p: AgentToolParams,
        authorized_context: ToolExecutionContext | None = None,
    ) -> ToolResult:
        del authorized_context
        if self._team_manager is None:
            return ToolResult(output="TeamManager not configured.", is_error=True)

        from birdcode.agents.fork import ForkError, build_forked_messages
        from birdcode.agents.tool_filter import (
            build_teammate_tools,
            rebind_file_tools,
        )
        from birdcode.conversation import ConversationManager
        from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
        from birdcode.permissions.child_policy import derive_child_permission_settings
        from birdcode.teams.models import BackendType, TeammateInfo, TeammateState

        team_name = p.team_name
        if team_name is None:
            return ToolResult(output="team_name is required for teammate mode", is_error=True)

        team = self._team_manager.get_team(team_name)
        if team is None:
            return ToolResult(
                output=f"Team '{p.team_name}' not found. Create it first with TeamCreate.",
                is_error=True,
            )

        base_name = p.name or p.subagent_type or "worker"
        existing_names = {m.name for m in team.members}
        teammate_name = base_name
        if teammate_name in existing_names:
            counter = 2
            while f"{base_name}-{counter}" in existing_names:
                counter += 1
            teammate_name = f"{base_name}-{counter}"

        # 1. 加载 agent 定义
        conversation: ConversationManager | None = None
        definition = self._agent_loader.get(p.subagent_type)
        if definition is None:
            return ToolResult(
                output=f"Unknown agent type: '{p.subagent_type}'. "
                f"Available: {', '.join(t for t, _ in self._agent_loader.list_agents())}",
                is_error=True,
            )

        try:
            self._resolve_provider(p, definition)
        except ValueError as error:
            return ToolResult(output=str(error), is_error=True)

        is_fork = p.context_mode == "fork"
        if is_fork and not self._enable_fork:
            return ToolResult(
                output=(
                    "Fork mode is not enabled. Set 'enable_fork: true' in "
                    "config.yaml to use context_mode='fork'."
                ),
                is_error=True,
            )

        if is_fork:
            try:
                parent_conv = getattr(self._parent_agent, "_current_conversation", None)
                if parent_conv is None:
                    return ToolResult(
                        output="Cannot fork: no active conversation.", is_error=True
                    )
                # Fork is in-process only, so the teammate shares the project.
                conversation = build_forked_messages(
                    parent_conv,
                    p.prompt,
                    child_instructions=(definition.system_prompt or "")
                    + TEAMMATE_ADDENDUM
                    + SHARED_WORKSPACE_ADDENDUM,
                )
            except ForkError as e:
                return ToolResult(output=str(e), is_error=True)

        # Detect the backend before creating the worktree. Pane teammates cannot
        # carry an in-process fork conversation into a separate terminal.
        backend = self._team_manager.detect_backend()
        if is_fork and backend in (BackendType.TMUX, BackendType.ITERM2):
            return ToolResult(
                output=(
                    f"Fork context is not supported for {backend.value} teammates. "
                    "Use context_mode='fresh' or teammate_mode='in-process'."
                ),
                is_error=True,
            )

        # 2. Workspace. In-process teammates work in the lead's project
        # directory so every member sees the others' edits and nothing has to
        # be merged back. A pane teammate is a separate process with its own
        # session and checkpoint files, so it still gets its own worktree.
        shared = backend == BackendType.IN_PROCESS
        wt: Any = None
        if shared:
            workspace = str(self._parent_agent.work_dir)
            target_hooks = None
        else:
            if self._worktree_manager is None:
                return ToolResult(
                    output="WorktreeManager not configured for team spawn.", is_error=True
                )
            wt_name = f"team-{team_name}/{teammate_name}"
            try:
                wt = await self._worktree_manager.create(wt_name, "HEAD")
            except Exception as e:
                return ToolResult(
                    output=f"Failed to create worktree for teammate: {e}", is_error=True
                )
            self._pending_teammate_worktree = wt
            workspace = wt.path
            target_hooks = load_project_hooks(wt.path)

        # 3. 选择 LLM
        selected_provider = self._resolve_provider(p, definition)

        # 5. 构建队友的工具集
        trace_node = self._trace_manager.create(
            agent_type=definition.agent_type,
            parent_id=self._parent_agent.agent_id,
            trace_id=self._parent_agent.trace_id or self._parent_agent.agent_id,
        )
        agent_id = trace_node.agent_id

        _has_full = getattr(self._parent_agent, "_full_registry", None) is not None
        full_registry = (
            getattr(self._parent_agent, "_full_registry", None)
            or self._parent_agent.registry
        )
        _full_tools = [t.name for t in full_registry.list_tools()]
        log.info(
            "[teammate] has_full_registry=%s full_tools=%d names=%s backend=%s def_tools=%s def_disallowed=%s",
            _has_full,
            len(_full_tools),
            _full_tools,
            backend.value,
            getattr(definition, "tools", []),
            getattr(definition, "disallowed_tools", []),
        )
        teammate_registry = build_teammate_tools(
            parent_registry=full_registry,
            team_manager=self._team_manager,
            team_name=team_name,
            agent_id=agent_id,
            agent_name=teammate_name,
            backend_type=backend.value,
            definition=definition,
        )
        _tm_tools = [t.name for t in teammate_registry.list_tools()]
        log.info("[teammate] result_tools=%d names=%s", len(_tm_tools), _tm_tools)

        child_file_state_cache = None
        if shared:
            from birdcode.tools.file_state_cache import FileStateCache

            # Same files and file worker as the lead, but the teammate's own
            # read records: a file another member changed after this teammate
            # read it must be read again before it can be edited.
            child_file_state_cache = FileStateCache()
            teammate_registry = rebind_file_tools(teammate_registry, child_file_state_cache)

        # 6. 创建子 agent 并附加项目、角色和队友专属指令
        if shared:
            project_instructions = _parent_project_instructions(self._parent_agent)
        else:
            project_instructions = load_instructions(
                workspace,
                fallback_root=self._parent_agent.work_dir,
            )
        instructions = compose_child_instructions(
            project_instructions,
            definition.system_prompt,
            TEAMMATE_ADDENDUM + (SHARED_WORKSPACE_ADDENDUM if shared else WORKTREE_ADDENDUM),
        )

        child_permissions = derive_child_permission_settings(
            self._parent_agent.permission_mode,
            self._parent_agent.permission_checker,
            teammate_requested_permission_mode(self._parent_agent.permission_mode),
        )
        checker = (
            self._build_child_checker(child_permissions)
            if shared
            else self._build_child_checker(child_permissions, worktree_path=workspace)
        )
        child_hook_engine = None
        if self._parent_agent.hook_engine is not None:
            if shared:
                child_hook_engine = self._parent_agent.hook_engine.derive_for_agent(
                    working_directory=workspace,
                )
            else:
                child_hook_engine = self._parent_agent.hook_engine.derive_for_agent(
                    working_directory=workspace,
                    project_root=workspace,
                    hooks=target_hooks,
                )
        elif target_hooks:
            from birdcode.hooks import HookEngine, HookStateStore

            permission_checker = self._parent_agent.permission_checker
            if permission_checker is None:
                raise RuntimeError("permission checker is unavailable")
            sandbox_manager = permission_checker.sandbox_manager
            if sandbox_manager is None:
                raise RuntimeError("OS sandbox manager is unavailable for Worktree Hooks")
            child_hook_engine = HookEngine(
                target_hooks,
                process_executor=sandbox_manager.executor,
                sandbox_policy=sandbox_manager.policy_for(
                    child_permissions.mode, workspace_root=wt.path
                ),
                working_directory=wt.path,
                shell_dialect=child_permissions.shell_dialect,
                authorization_required=True,
                project_root=wt.path,
                state_store=HookStateStore(),
            )
        sub_agent = LangChainRuntimeAgent(
            model=self._select_langchain_model(p, definition),
            registry=teammate_registry,
            protocol=getattr(selected_provider, "protocol", self._parent_agent.protocol),
            work_dir=workspace,
            max_iterations=definition.iteration_limit(self._parent_agent.max_iterations),
            permission_checker=checker,
            context_window=self._parent_agent.context_window,
            compact_ratio=getattr(self._parent_agent, "compact_ratio", 0.0),
            loop_guard=getattr(self._parent_agent, "loop_guard", None),
            budget=getattr(self._parent_agent, "budget", None),
            completion_check=getattr(self._parent_agent, "completion_check", "annotate"),
            instructions_content=instructions,
            project_instructions_content=project_instructions,
            hook_engine=child_hook_engine,
            task_supervisor=self._parent_agent.task_supervisor,
        )
        sub_agent.parent_id = self._parent_agent.agent_id
        sub_agent.trace_id = self._parent_agent.trace_id or self._parent_agent.agent_id
        sub_agent.agent_id = agent_id
        sub_agent.team_name = team_name
        sub_agent._team_manager = self._team_manager
        if shared:
            assert child_file_state_cache is not None
            # A view of the lead's history, like a one-shot sub-agent's.
            child_history = self._derive_child_file_history(
                sub_agent, task_id=teammate_name
            )
            if child_history is not None:
                sub_agent.registry = rebind_file_tools(
                    sub_agent.registry,
                    child_file_state_cache,
                    file_history=child_history,
                )
        member = TeammateInfo(
            name=teammate_name,
            agent_id=agent_id,
            agent_type=definition.agent_type,
            model=self._effective_model(p, definition, selected_provider)
            or p.model
            or (
                definition.model
                if definition.model != "inherit"
                else getattr(self._provider_config, "model", "")
            ),
            worktree_path="" if shared else workspace,
            backend_type=backend.value,
            state=TeammateState.RUNNING,
        )
        if shared:
            # Its checkpoints land in the lead project's database under this
            # random id; recording it lets deleting the team remove them.
            member.session_id = str(getattr(sub_agent, "session_id", "") or "")
            member.checkpoint_path = str(getattr(sub_agent, "checkpoint_path", "") or "")
            member.session_dir = str(getattr(sub_agent, "session_dir", "") or "")
        self._team_manager.register_member(team_name, member)
        self._pending_teammate_registration = (team_name, member)

        # 8. 按后端类型启动队友
        if backend in (BackendType.TMUX, BackendType.ITERM2):
            result = await self._spawn_pane_teammate(
                p,
                team,
                member,
                backend,
                wt,
                agent_id,
                teammate_name,
                definition,
                child_permissions.mode,
            )
            return result

        # 进程内模式：直接用 task_manager 执行并通知结果
        task_id = self._task_manager.launch(
            agent=sub_agent,
            task="" if is_fork else p.prompt,
            name=teammate_name,
            fork_conversation=conversation if is_fork else None,
        )
        background_task = self._task_manager.get(task_id)
        if background_task is not None:
            self._team_manager.register_inprocess_handle(agent_id, background_task)
        return ToolResult(
            output=(
                f"Teammate '{teammate_name}' spawned in team '{p.team_name}'.\n"
                f"Agent ID: {agent_id}\n"
                f"Backend: {backend.value}\n"
                f"Workspace: {workspace} (shared with the lead and other teammates)\n"
                f"Task ID: {task_id}\n"
                f"Context: {p.context_mode}\n"
                f"{TEAMMATE_SPAWNED_NOTE}"
            )
        )

    async def _spawn_pane_teammate(
        self,
        p: Any,
        team: Any,
        member: Any,
        backend: Any,
        wt: Any,
        agent_id: str,
        teammate_name: str,
        definition: Any,
        child_permission_mode: Any,
    ) -> ToolResult:
        from birdcode.teams.child_launch import prepare_team_child_launch
        from birdcode.teams.models import BackendType

        mailbox = self._team_manager.get_mailbox(p.team_name)
        if mailbox is None:
            return ToolResult(output="Team mailbox is unavailable.", is_error=True)
        sandbox_manager = getattr(
            self._parent_agent.permission_checker, "sandbox_manager", None
        )
        if sandbox_manager is None:
            return ToolResult(
                output="OS sandbox manager is unavailable.", is_error=True
            )

        provider = self._resolve_provider(p, definition)
        model = self._effective_model(p, definition, provider)

        launch = None
        try:
            launch = prepare_team_child_launch(
                sandbox_manager=sandbox_manager,
                parent_mode=self._parent_agent.permission_mode,
                requested_mode=child_permission_mode,
                worktree_path=wt.path,
                team_dir=mailbox._base_dir.parent,
                parent_project_root=self._worktree_manager.repo_root,
                team_name=p.team_name,
                teammate_name=teammate_name,
                agent_id=agent_id,
                agent_type=definition.agent_type,
                provider_name=getattr(provider, "name", ""),
                provider_protocol=getattr(provider, "protocol", ""),
                model=model,
                prompt=p.prompt,
                api_key=provider.resolve_api_key() if provider is not None else "",
            )
            if backend == BackendType.TMUX:
                from birdcode.teams.spawn_tmux import spawn_tmux_teammate

                pane_info = spawn_tmux_teammate(
                    team_name=p.team_name,
                    teammate_name=teammate_name,
                    launch_command=launch.command,
                )
                self._team_manager.register_pane_id(agent_id, pane_info.pane_id)
            elif backend == BackendType.ITERM2:
                from birdcode.teams.spawn_iterm2 import spawn_iterm2_teammate

                pane_info = spawn_iterm2_teammate(
                    team_name=p.team_name,
                    teammate_name=teammate_name,
                    launch_command=launch.command,
                )
                self._team_manager.register_pane_id(
                    agent_id, pane_info.session_id
                )

            for _ in range(100):
                if launch.ready_path.exists():
                    launch.ready_path.unlink(missing_ok=True)
                    break
                await __import__("asyncio").sleep(0.1)
            else:
                raise RuntimeError(
                    "independent teammate did not report ready within 10 seconds"
                )
        except Exception as e:
            if launch is not None:
                launch.spec_path.unlink(missing_ok=True)
                launch.ready_path.unlink(missing_ok=True)
            pane_id = self._team_manager.get_pane_id(agent_id)
            if pane_id:
                terminated = self._team_manager._kill_pane(
                    pane_id, member.backend_type
                )
                if not terminated:
                    from birdcode.teams.models import TeammateState

                    member.set_state(TeammateState.ORPHANED)
                    team.save()
                    self._pending_teammate_claimed = True
                    log.error(
                        "Pane spawn failed and pane %s could not be terminated; "
                        "preserving member and worktree",
                        pane_id,
                    )
                    return ToolResult(
                        output=(
                            f"Pane spawn failed ({e}) and the pane could not be "
                            "terminated. Team metadata and worktree were preserved "
                            "for retryable cleanup."
                        ),
                        is_error=True,
                    )
                self._team_manager._pane_ids.pop(agent_id, None)
                member.backend_handle = ""
            log.warning("Pane spawn failed closed: %s", e)
            return ToolResult(
                output=f"Pane spawn failed ({e}), teammate not started. Retry or set teammate_mode to in-process.",
                is_error=True,
            )

        return ToolResult(
            output=(
                f"Teammate '{teammate_name}' spawned in team '{p.team_name}'.\n"
                f"Agent ID: {agent_id}\n"
                f"Backend: {backend.value} (pane)\n"
                f"Worktree: {wt.path}\n"
                f"The teammate is running in an independent process.\n"
                f"{TEAMMATE_SPAWNED_NOTE}"
            )
        )

    def _build_child_checker(
        self,
        child_permissions: Any,
        *,
        worktree_path: str | Path | None = None,
    ) -> Any:
        """Create a child Agent's checker bounded by the parent's checker.

        Without ``worktree_path`` the child shares the parent's workspace and
        rule engine. In a worktree it gets rules derived for that worktree and
        the worktree's control files are protected as well.
        """
        from birdcode.permissions import (
            DangerousCommandDetector,
            PathSandbox,
            PermissionChecker,
            RuleEngine,
        )

        parent_checker = self._parent_agent.permission_checker
        parent_is_checker = isinstance(parent_checker, PermissionChecker)
        parent_rule_engine = getattr(parent_checker, "rule_engine", None)
        if worktree_path is None:
            root = self._parent_agent.work_dir
            rule_engine = parent_rule_engine
            control_roots = tuple(getattr(parent_checker, "control_roots", (root,)))
        else:
            root = str(worktree_path)
            rule_engine = (
                parent_rule_engine.derive_for_worktree(Path(root))
                if parent_rule_engine is not None
                else None
            )
            control_roots = (
                *getattr(
                    parent_checker,
                    "control_roots",
                    (self._worktree_manager.repo_root,),
                ),
                root,
            )
        if rule_engine is None:
            rule_engine = RuleEngine(
                project_rules_path=Path(root) / ".birdcode" / "rules.yaml"
            )
        return PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(root),
            rule_engine=rule_engine,
            mode=child_permissions.mode,
            parent_checker=parent_checker if parent_is_checker else None,
            mode_ceiling=None if parent_is_checker else self._parent_agent.permission_mode,
            shell_dialect=child_permissions.shell_dialect,
            mcp_policy=getattr(parent_checker, "mcp_policy", None),
            sandbox_manager=getattr(parent_checker, "sandbox_manager", None),
            control_roots=control_roots,
        )

    @staticmethod
    def _file_worker_for_agent(agent: Any) -> Any | None:
        values = vars(agent)
        for key in ("file_worker", "_file_worker"):
            worker = values.get(key)
            if worker is not None and callable(getattr(worker, "create_scope", None)):
                return worker

        registry = values.get("registry")
        list_tools = getattr(registry, "list_tools", None)
        if not callable(list_tools):
            return None
        for tool in cast(Any, list_tools)():
            worker = getattr(tool, "_file_worker", None)
            if worker is not None and callable(getattr(worker, "create_scope", None)):
                return worker
        return None

    def _derive_child_file_history(
        self,
        child_agent: Any,
        *,
        task_id: str | None = None,
    ) -> Any | None:
        """Bind a child to a new history view without copying parent state."""
        parent_history = getattr(self._parent_agent, "file_history", None)
        for_scope = getattr(parent_history, "for_scope", None)
        child_scope_id = self._agent_scope_id(child_agent)
        if not callable(for_scope) or child_scope_id is None:
            return None

        parent_scope_id = getattr(parent_history, "scope_id", None)
        kwargs: dict[str, Any] = {}
        if parent_scope_id is not None:
            kwargs["parent_scope_id"] = parent_scope_id
        if task_id:
            kwargs["task_id"] = task_id
        child_history = for_scope(child_scope_id, **kwargs)
        child_agent.file_history = child_history
        return child_history

    def _derive_worktree_file_worker(self, worktree_root: str | Path) -> Any | None:
        """Create a file worker whose process boundary is the child worktree.

        Its backups go under the session temp dir. Under an enforced sandbox
        the worker only accepts history in its own workspace's .birdcode or the
        session temp dir, so the lead's project .birdcode is refused; the
        worktree's own .birdcode would be an untracked change that keeps the
        worktree from being cleaned up. Backups only matter while the session
        runs, which is exactly how long the temp dir lives.
        """
        parent_worker = self._file_worker_for_agent(self._parent_agent)
        derive = getattr(parent_worker, "derive_for_worktree", None)
        if not callable(derive):
            return None
        checker = getattr(self._parent_agent, "permission_checker", None)
        session_tmp = getattr(getattr(checker, "sandbox_manager", None), "session_tmp", None)
        if not session_tmp:
            return derive(worktree_root)
        storage = Path(session_tmp).resolve(strict=False) / "worktree-file-history"
        return derive(worktree_root, storage_root=storage)

    def _create_worktree_history_root(
        self,
        worktree_root: str | Path,
        file_worker: Any | None,
        checker: Any,
    ) -> Any | None:
        """Create the child history root without sharing the parent's scope."""
        if file_worker is not None:
            from birdcode.file_worker.history import RemoteFileHistory

            context_provider = getattr(checker, "execution_context", None)
            if not callable(context_provider):
                context_provider = getattr(checker, "_execution_context", None)
            return RemoteFileHistory(
                file_worker,
                cast(Callable[[], ToolExecutionContext] | None, context_provider),
            )

        parent_history = getattr(self._parent_agent, "file_history", None)
        from birdcode.filehistory.history import ScopedFileHistory

        if not isinstance(parent_history, ScopedFileHistory):
            return None
        from birdcode.filehistory import derive_worktree_history

        return derive_worktree_history(parent_history, worktree_root)

    @classmethod
    def _worktree_history_view(
        cls,
        history_root: Any | None,
        child_agent: Any,
        *,
        task_id: str,
    ) -> Any | None:
        if history_root is None:
            return None
        scope_id = cls._agent_scope_id(child_agent)
        for_scope = getattr(history_root, "for_scope", None)
        if scope_id is None or not callable(for_scope):
            return None
        return for_scope(scope_id, task_id=task_id)

    @staticmethod
    def _agent_scope_id(agent: Any) -> str | None:
        scope_id = vars(agent).get("execution_scope_id")
        return scope_id if isinstance(scope_id, str) and scope_id else None

    async def _ensure_agent_scope(
        self,
        agent: Any,
        context: ToolExecutionContext | None,
        *,
        history_parent_scope_id: str | None = None,
        parent_scope_id: str | None = None,
        task_id: str | None = None,
    ) -> None:
        if context is None:
            return

        method = getattr(agent, "ensure_execution_scope", None)
        if callable(method):
            result = method(
                context,
                parent_scope_id=parent_scope_id,
                history_parent_scope_id=history_parent_scope_id,
                task_id=task_id,
            )
            if inspect.isawaitable(result):
                await result
                return

        worker = self._file_worker_for_agent(agent)
        if worker is None:
            return
        scope_id = self._agent_scope_id(agent)
        if scope_id is None:
            raise RuntimeError("child Agent has no execution scope id")
        try:
            created_id = await worker.create_scope(
                context,
                scope_id=scope_id,
                parent_scope_id=parent_scope_id,
                **(
                    {"history_parent_scope_id": history_parent_scope_id}
                    if history_parent_scope_id is not None
                    else {}
                ),
                task_id=task_id,
            )
        except TypeError as exc:
            if task_id is None or "task_id" not in str(exc):
                raise
            created_id = await worker.create_scope(
                context,
                scope_id=scope_id,
                parent_scope_id=parent_scope_id,
            )
        if created_id != scope_id:
            raise RuntimeError("file worker returned an invalid execution scope")

    async def _close_agent_scope(
        self,
        agent: Any,
        status: str = "completed",
        context: ToolExecutionContext | None = None,
    ) -> None:
        close_agent = getattr(agent, "close", None)
        if callable(close_agent):
            try:
                close_signature = inspect.signature(close_agent)
            except (TypeError, ValueError):
                close_signature = None
            if close_signature is None or "status" in close_signature.parameters:
                result = close_agent(status=status)
                if inspect.isawaitable(result):
                    await result
                return

        method = getattr(agent, "close_execution_scope", None)
        if callable(method):
            try:
                signature = inspect.signature(method)
            except (TypeError, ValueError):
                signature = None
            accepts_status = (
                signature is None
                or "status" in signature.parameters
                or any(
                    parameter.kind is inspect.Parameter.VAR_KEYWORD
                    for parameter in signature.parameters.values()
                )
            )
            if not accepts_status:
                result = method(context) if context is not None else method()
            else:
                kwargs: dict[str, Any] = {"status": status}
                if context is not None:
                    kwargs["context"] = context
                result = method(**kwargs)
            if inspect.isawaitable(result):
                await result
                return

        worker = self._file_worker_for_agent(agent)
        if worker is None or context is None:
            return
        scope_id = self._agent_scope_id(agent)
        if scope_id is None:
            return
        try:
            await worker.close_scope(scope_id, context, status=status)
        except TypeError as exc:
            if "status" not in str(exc):
                raise
            await worker.close_scope(scope_id, context)

    async def _close_agent_scope_safely(
        self,
        agent: Any,
        status: str = "completed",
        context: ToolExecutionContext | None = None,
    ) -> None:
        try:
            await self._close_agent_scope(agent, status, context)
        except Exception as exc:
            log.warning("Could not close sub-agent execution scope: %s", exc)

    @staticmethod
    def _context_for_agent(
        agent: Any,
        context: ToolExecutionContext | None,
    ) -> ToolExecutionContext | None:
        if context is None:
            return None
        values = vars(agent)
        work_dir = values.get("work_dir")
        if not work_dir:
            return context
        try:
            if Path(context.working_directory or ".").expanduser().resolve(
                strict=False
            ) == Path(work_dir).expanduser().resolve(strict=False):
                return context
        except (OSError, RuntimeError, ValueError):
            pass

        checker = values.get("permission_checker")
        builder = getattr(checker, "_execution_context", None)
        if inspect.ismethod(builder) or inspect.isfunction(builder):
            return builder()
        return replace(
            context,
            working_directory=str(Path(work_dir).expanduser().resolve(strict=False)),
        )

    async def _execute_with_worktree(
        self,
        p: AgentToolParams,
        authorized_context: ToolExecutionContext | None = None,
    ) -> ToolResult:
        if p.context_mode == "fork":
            return ToolResult(
                output=(
                    "Fork context is not supported with worktree isolation. "
                    "Use context_mode='fresh' for a worktree agent."
                ),
                is_error=True,
            )
        if self._worktree_manager is None:
            return ToolResult(
                output="Worktree isolation is not available: WorktreeManager not configured.",
                is_error=True,
            )

        from birdcode.agents.parser import AgentDef
        from birdcode.worktree.integration import generate_worktree_name

        definition: AgentDef | None = None
        if p.subagent_type:
            definition = self._agent_loader.get(p.subagent_type)
            if definition is None:
                return ToolResult(
                    output=f"Unknown agent type: '{p.subagent_type}'. "
                    f"Available types: {', '.join(t for t, _ in self._agent_loader.list_agents())}",
                    is_error=True,
                )
        else:
            definition = AgentDef(
                agent_type="worktree-agent",
                when_to_use="Isolated worktree agent",
                system_prompt="",
                disallowed_tools=[],
                model="inherit",
                max_turns=self._parent_agent.max_iterations,
                permission_mode="dontAsk",
                source="builtin",
            )

        wt_name = generate_worktree_name()
        try:
            wt = await self._worktree_manager.create(wt_name, "HEAD")
        except Exception as e:
            return ToolResult(
                output=f"Failed to create worktree: {e}",
                is_error=True,
            )
        claim_state = {"claimed": False}
        try:
            return await self._run_created_worktree_agent(
                p, definition, wt, claim_state
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if claim_state["claimed"]:
                raise
            try:
                await self._worktree_manager.remove(wt.id, force=True)
            except Exception as cleanup_error:
                log.warning("Failed to discard unclaimed worktree: %s", cleanup_error)
            return ToolResult(
                output=f"Failed to initialize worktree agent: {e}",
                is_error=True,
            )

    async def _run_created_worktree_agent(
        self,
        p: Any,
        definition: Any,
        wt: Any,
        claim_state: dict[str, bool],
    ) -> ToolResult:
        from birdcode.agents.tool_filter import rebind_file_tools, resolve_agent_tools
        from birdcode.hooks import HookEngine, HookStateStore
        from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
        from birdcode.permissions import (
            PermissionMode,
        )
        from birdcode.permissions.child_policy import derive_child_permission_settings
        from birdcode.tools.file_state_cache import FileStateCache
        from birdcode.worktree.integration import build_worktree_notice

        target_hooks = load_project_hooks(wt.path)
        notice = build_worktree_notice(self._parent_agent.work_dir, wt.path)
        task = notice + "\n\n" + p.prompt
        selected_provider = self._resolve_provider(p, definition)
        base_registry = (
            getattr(self._parent_agent, "_full_registry", None)
            or self._parent_agent.registry
        )
        filtered_registry = resolve_agent_tools(base_registry, definition, False)
        child_file_state_cache = FileStateCache()
        child_file_worker = self._derive_worktree_file_worker(wt.path)
        filtered_registry = rebind_file_tools(
            filtered_registry,
            child_file_state_cache,
            file_history=None,
            file_worker=child_file_worker,
        )
        permission_mode = getattr(
            PermissionMode,
            PERMISSION_MODE_MAP.get(definition.permission_mode, "DEFAULT"),
            PermissionMode.DEFAULT,
        )
        child_permissions = derive_child_permission_settings(
            self._parent_agent.permission_mode,
            self._parent_agent.permission_checker,
            permission_mode,
        )
        sandbox_manager = getattr(
            self._parent_agent.permission_checker, "sandbox_manager", None
        )
        checker = self._build_child_checker(
            child_permissions, worktree_path=wt.path
        )
        child_hook_engine = None
        if self._parent_agent.hook_engine is not None:
            child_hook_engine = self._parent_agent.hook_engine.derive_for_agent(
                working_directory=wt.path,
                project_root=wt.path,
                hooks=target_hooks,
            )
        elif target_hooks:
            if sandbox_manager is None:
                raise RuntimeError("OS sandbox manager is unavailable for Worktree Hooks")
            child_hook_engine = HookEngine(
                target_hooks,
                process_executor=sandbox_manager.executor,
                sandbox_policy=sandbox_manager.policy_for(
                    child_permissions.mode, workspace_root=wt.path
                ),
                working_directory=wt.path,
                shell_dialect=child_permissions.shell_dialect,
                authorization_required=True,
                project_root=wt.path,
                state_store=HookStateStore(),
            )
        child_history_root = self._create_worktree_history_root(
            wt.path, child_file_worker, checker
        )
        project_instructions = load_instructions(
            wt.path,
            fallback_root=self._parent_agent.work_dir,
        )
        sub_agent = LangChainRuntimeAgent(
            model=self._select_langchain_model(p, definition),
            registry=filtered_registry,
            protocol=getattr(selected_provider, "protocol", self._parent_agent.protocol),
            work_dir=wt.path,
            max_iterations=definition.iteration_limit(self._parent_agent.max_iterations),
            permission_checker=checker,
            context_window=self._parent_agent.context_window,
            compact_ratio=getattr(self._parent_agent, "compact_ratio", 0.0),
            loop_guard=getattr(self._parent_agent, "loop_guard", None),
            budget=getattr(self._parent_agent, "budget", None),
            completion_check=getattr(self._parent_agent, "completion_check", "annotate"),
            instructions_content=compose_child_instructions(
                project_instructions,
                definition.system_prompt,
            ),
            project_instructions_content=project_instructions,
            hook_engine=child_hook_engine,
            task_supervisor=self._parent_agent.task_supervisor,
        )
        sub_agent.parent_id = self._parent_agent.agent_id
        sub_agent.trace_id = self._parent_agent.trace_id or self._parent_agent.agent_id
        sub_agent._owned_file_worker = child_file_worker
        child_task_id = p.name or p.subagent_type or f"agent-{sub_agent.agent_id}"
        child_history = self._worktree_history_view(
            child_history_root, sub_agent, task_id=child_task_id
        )
        if child_history is not None:
            sub_agent.file_history = child_history
            sub_agent.registry = rebind_file_tools(
                sub_agent.registry,
                child_file_state_cache,
                file_history=child_history,
                file_worker=child_file_worker,
            )
        trace_node = self._trace_manager.create(
            agent_type=definition.agent_type,
            parent_id=self._parent_agent.agent_id,
            trace_id=sub_agent.trace_id,
        )
        sub_agent.agent_id = trace_node.agent_id
        sub_agent.trace = AgentTrace.for_child(
            getattr(self._parent_agent, "trace", None),
            sub_agent.agent_id,
            definition.agent_type,
        )

        terminal_status = "completed"
        try:
            try:
                claim_state["claimed"] = True
                result_text = await sub_agent.run_to_completion(task)
            except asyncio.CancelledError:
                terminal_status = "cancelled"
                await self._record_cancelled_worktree(wt)
                raise
            except Exception as e:
                terminal_status = "failed"
                self._trace_manager.complete(trace_node.agent_id, "failed")
                cleanup_result = await self._cleanup_worktree_after_terminal(wt)
                preservation = ""
                if cleanup_result.kept:
                    preservation = (
                        "\n[Worktree preserved"
                        f"{self._format_worktree_location(cleanup_result)}]"
                    )
                return ToolResult(
                    output=f"Sub-agent in worktree failed: {e}{preservation}",
                    is_error=True,
                )
            self._trace_manager.update(
                trace_node.agent_id,
                input_tokens=sub_agent.total_input_tokens,
                output_tokens=sub_agent.total_output_tokens,
            )
            self._trace_manager.complete(trace_node.agent_id, "completed")
            cleanup = await self._cleanup_worktree_after_terminal(wt)
            if cleanup.kept:
                result_text = (result_text or "") + f"\n[Worktree preserved{self._format_worktree_location(cleanup)}]"
            return ToolResult(output=result_text or "(sub-agent returned no output)")
        finally:
            await self._close_agent_scope_safely(sub_agent, terminal_status)

    async def _cleanup_worktree_after_terminal(self, wt: Any) -> Any:
        """Clean up a claimed worktree after success, failure, or cancellation."""
        try:
            return await self._worktree_manager.auto_cleanup(wt.id, wt.head_commit)
        except Exception as error:  # noqa: BLE001 - terminal cleanup must not mask result
            from birdcode.worktree.changes import CleanupResult

            log.warning("Failed to clean up worktree %s: %s", wt.id, error)
            return CleanupResult(kept=True, path=wt.path, branch=wt.branch)

    async def _record_cancelled_worktree(self, wt: Any) -> None:
        cleanup = await self._cleanup_worktree_after_terminal(wt)
        message = ""
        if cleanup.kept:
            message = f"Worktree preserved{self._format_worktree_location(cleanup)}"
        self.last_cancellation = CancellationResult(
            CancellationStatus.CONFIRMED,
            message=message,
        )

    @staticmethod
    def _format_worktree_location(cleanup: Any) -> str:
        location = f" at {cleanup.path}" if cleanup.path else ""
        if cleanup.branch:
            location += f", branch {cleanup.branch}"
        return location

    def _resolve_provider(self, params: AgentToolParams, definition: Any) -> Any:
        del definition
        requested = params.provider
        if requested:
            for provider in self._provider_configs:
                if provider.name == requested:
                    return provider
            raise ValueError(f"Unknown provider '{requested}' for child agent")
        if self._provider_config is not None:
            return self._provider_config
        if len(self._provider_configs) == 1:
            return self._provider_configs[0]
        return None

    def _effective_model(
        self, params: AgentToolParams, definition: Any, provider: Any
    ) -> str:
        requested = params.model or getattr(definition, "model", "inherit")
        if requested not in _INHERITED_MODEL_ALIASES:
            return requested
        return getattr(provider, "model", "") if provider is not None else ""

    def _select_langchain_model(self, params: AgentToolParams, definition: Any) -> Any:
        provider = self._resolve_provider(params, definition)
        model = self._effective_model(params, definition, provider)
        if (
            provider is not None
            and provider is self._provider_config
            and model == provider.model
        ):
            return self._parent_agent.model
        if provider is None or not model:
            return self._parent_agent.model

        from birdcode.langgraph_runtime.models import create_langchain_chat_model

        config = replace(
            provider,
            name=f"sub-{provider.name}-{model}",
            model=model,
            _fetched_context_window=0,
        )
        return create_langchain_chat_model(config)
