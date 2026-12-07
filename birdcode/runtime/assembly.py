"""Build the Agent runtime shared by every CLI entry point.

The line terminal and ``-p`` used to assemble the permission checker, tool
registry, session and Agent independently, and the copies drifted apart.
Everything that must behave the same now lives here; entry points only add
what is genuinely specific to them (interactive tools, slash commands, MCP).
"""

from __future__ import annotations

import asyncio
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from birdcode.agents.loader import AgentLoader
    from birdcode.agents.task_manager import TaskManager
    from birdcode.agents.trace import TraceManager
    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
    from birdcode.memory import SessionManager
    from birdcode.memory.store import MemoryStore
    from birdcode.permissions import PermissionChecker, PermissionMode
    from birdcode.runtime.background_tasks import BackgroundTaskSupervisor
    from birdcode.runtime.process_tasks import ProcessTaskManager
    from birdcode.sandbox import SandboxManager
    from birdcode.skills import SkillExecutor, SkillLoader
    from birdcode.teams.manager import TeamManager
    from birdcode.tools import ToolRegistry
    from birdcode.worktree import WorktreeManager
    from birdcode.worktree.launch import LaunchContext


@dataclass(frozen=True)
class WorkspaceRoots:
    """Directories one runtime is bound to.

    ``work_dir`` is where the Agent runs. ``source_root`` is the project that
    owns local rules and control files (the repository, not the managed
    worktree, and the lead's project for an independent teammate).
    ``source_workspace`` is the fallback for instructions, skills and agent
    definitions. ``target_control_root`` is the worktree whose control files
    are also protected.
    """

    work_dir: str
    source_root: str
    source_workspace: str
    target_control_root: str
    session_repository_root: str
    managed_worktree_id: str | None


def resolve_workspace_roots(
    work_dir: str,
    launch_context: LaunchContext | None,
    child_context: dict[str, Any] | None = None,
) -> WorkspaceRoots:
    managed = (
        launch_context is not None and launch_context.managed_worktree_id is not None
    )
    if child_context is not None:
        source_root = str(child_context["parent_project_root"])
    elif managed:
        assert launch_context is not None
        source_root = str(launch_context.repository_root)
    else:
        source_root = work_dir
    source_workspace = (
        str(launch_context.source_cwd)
        if managed
        and launch_context is not None
        and launch_context.source_cwd is not None
        else source_root
    )
    target_control_root = (
        str(launch_context.worktree_root)
        if launch_context is not None and launch_context.worktree_root is not None
        else work_dir
    )
    return WorkspaceRoots(
        work_dir=work_dir,
        source_root=source_root,
        source_workspace=source_workspace,
        target_control_root=target_control_root,
        session_repository_root=(
            str(launch_context.repository_root)
            if launch_context is not None
            else source_root
        ),
        managed_worktree_id=(
            launch_context.managed_worktree_id if launch_context is not None else None
        ),
    )


def build_permission_checker(
    config,
    permission_mode: PermissionMode,
    sandbox_manager: SandboxManager,
    roots: WorkspaceRoots,
    *,
    mode_ceiling: PermissionMode | None = None,
) -> PermissionChecker:
    """Create the root permission checker for one entry point."""
    from birdcode.permissions import (
        DangerousCommandDetector,
        MCPToolPolicy,
        PathSandbox,
        PermissionChecker,
        RuleEngine,
    )

    checker = PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(roots.work_dir),
        rule_engine=RuleEngine(
            project_rules_path=Path(roots.work_dir) / ".birdcode" / "rules.yaml",
            local_rules_path=Path(roots.source_root) / ".birdcode" / "rules.local.yaml",
        ),
        mode=permission_mode,
        mode_ceiling=mode_ceiling,
        shell_dialect=config.shell_dialect,
        mcp_policy=MCPToolPolicy(config.mcp_policy),
        sandbox_manager=sandbox_manager,
        control_roots=(roots.source_root, roots.target_control_root),
    )
    checker.approval_ttl_seconds = config.approval_ttl_seconds
    return checker


def configure_agent_notifications(
    agent,
    task_manager,
    team_manager,
    *,
    consume_lead_mailbox: bool,
) -> Callable[[], list[str]]:
    """Bind task notifications and, for the lead only, team mailbox delivery."""

    def drain_notifications() -> list[str]:
        notes = [
            f"<task-notification>\n<task_id>{task.id}</task_id>\n"
            f"<status>{task.status}</status>\n<result>{task.result}</result>\n"
            "</task-notification>"
            for task in task_manager.poll_completed()
        ]
        poll_stalled = getattr(task_manager, "poll_stalled", None)
        if callable(poll_stalled):
            stalled = poll_stalled()
            if isinstance(stalled, list):
                notes.extend(note for note in stalled if isinstance(note, str))
        if consume_lead_mailbox:
            notes.extend(team_manager.drain_lead_mailbox())
        return notes

    agent.notification_fn = drain_notifications
    return drain_notifications


class ExecutionBoundarySync:
    """Rebind MCP servers and the file worker to the Agent's latest boundary.

    Changes are coalesced: only the most recent (work_dir, mode) pair is applied.
    """

    def __init__(self, agent, sandbox_manager, *, file_worker=None, mcp_manager=None):
        self.agent = agent
        self.sandbox_manager = sandbox_manager
        self.file_worker = file_worker
        self.mcp_manager = mcp_manager
        self._pending: tuple[object, object] | None = None
        self._task: asyncio.Task | None = None

    def callback(self, work_dir, permission_mode) -> None:
        self._pending = (work_dir, permission_mode)
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while self._pending is not None:
            work_dir, permission_mode = self._pending
            self._pending = None
            policy = self.sandbox_manager.policy_for(
                permission_mode, workspace_root=work_dir
            )
            if self.mcp_manager is not None:
                await self.mcp_manager.rebind_sandbox(policy)
            if self.file_worker is not None:
                from birdcode.tools.base import ToolExecutionContext

                await self.file_worker.rebind(
                    ToolExecutionContext(
                        working_directory=str(work_dir),
                        sandbox_policy=policy,
                    )
                )

    async def drain(self) -> None:
        if self._task is not None:
            await self._task

    async def close(self) -> None:
        await self.drain()
        self._task = None


def install_execution_boundary_sync(
    agent, sandbox_manager, *, file_worker=None, mcp_manager=None
) -> ExecutionBoundarySync | None:
    """Install boundary sync when there is anything that must follow the Agent."""
    if file_worker is None and mcp_manager is None:
        return None
    tracker = ExecutionBoundarySync(
        agent,
        sandbox_manager,
        file_worker=file_worker,
        mcp_manager=mcp_manager,
    )
    agent.execution_boundary_changed = tracker.callback
    return tracker


@dataclass
class AgentRuntime:
    """Everything an entry point needs to drive and later shut down one Agent."""

    agent: LangChainRuntimeAgent
    registry: ToolRegistry
    checker: PermissionChecker
    roots: WorkspaceRoots
    session_manager: SessionManager
    session: Any
    file_history: Any
    skill_loader: SkillLoader
    skill_executor: SkillExecutor
    memory_manager: MemoryStore | None
    process_task_manager: ProcessTaskManager
    task_manager: TaskManager
    trace_manager: TraceManager
    worktree_manager: WorktreeManager
    team_manager: TeamManager
    agent_loader: AgentLoader
    drain_notifications: Callable[[], list[str]]


MEMORY_PIPELINE_TIMEOUT = 3600.0


def _start_memory_pipeline(
    store: MemoryStore,
    session_manager: SessionManager,
    agent: LangChainRuntimeAgent,
    task_supervisor: BackgroundTaskSupervisor,
    *,
    current_session_id: str,
    idle_minutes: int,
    max_unused_active_days: int | None,
) -> None:
    """Mine finished sessions in the background; never blocks the prompt."""
    from birdcode.memory.pipeline import MemoryPipeline, run_memory_pipeline
    from birdcode.memory.store import project_key
    from birdcode.runtime.background_tasks import TaskKind

    if agent.model is None:
        return
    pipeline = MemoryPipeline(
        store,
        session_manager,
        agent.model,
        current_session_id=current_session_id,
        idle_minutes=idle_minutes,
        max_unused_active_days=max_unused_active_days,
    )
    task_supervisor.start(
        lambda: run_memory_pipeline(pipeline),
        kind=TaskKind.MEMORY,
        name="memory-pipeline",
        key=f"memory-pipeline:{project_key(store.repository_root)}",
        timeout=MEMORY_PIPELINE_TIMEOUT,
    )


async def build_agent_runtime(
    config,
    permission_mode: PermissionMode,
    hook_engine,
    sandbox_manager: SandboxManager,
    file_worker,
    task_supervisor: BackgroundTaskSupervisor,
    *,
    work_dir: str,
    launch_context: LaunchContext | None,
    ownership_stack: ExitStack,
    interactive: bool,
    child_context: dict[str, Any] | None = None,
    chat_model: Any = None,
) -> AgentRuntime:
    """Assemble checker, tools, session, Agent and team tools for one entry point.

    ``interactive`` adds what only makes sense with a person at the terminal
    (questions, plan approval, auto memory, the sub-agent catalog).
    ``child_context`` turns the runtime into an independent teammate process.
    ``chat_model`` replaces the configured model (``birdcode tool`` drives one
    tool call with it); no provider is contacted and none needs to exist.
    """
    from birdcode.agents.loader import AgentLoader
    from birdcode.agents.task_manager import TaskManager
    from birdcode.agents.trace import TraceManager
    from birdcode.filehistory import rebind_session_file_runtime
    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
    from birdcode.langgraph_runtime.models import create_langchain_chat_model
    from birdcode.memory import SessionManager, cleanup_expired_sessions
    from birdcode.memory.instructions import load_instructions
    from birdcode.memory.store import MemoryStore
    from birdcode.runtime.process_tasks import ProcessTaskManager
    from birdcode.skills import SkillExecutor, SkillLoader
    from birdcode.model_metadata import resolve_context_window
    from birdcode.teams.manager import TeamManager
    from birdcode.tools import create_default_registry
    from birdcode.tools.agent_tool import AgentTool
    from birdcode.tools.base import ToolExecutionContext
    from birdcode.tools.impl.tool_search import ToolSearchTool
    from birdcode.tools.load_skill import LoadSkill, LoadSkillTools
    from birdcode.tools.lead_team_tools import build_lead_team_tools
    from birdcode.tools.task_stop import TaskStopTool
    from birdcode.tools.team_create import TeamCreateTool
    from birdcode.tools.team_delete import TeamDeleteTool
    from birdcode.worktree import WorktreeManager

    if chat_model is not None:
        from birdcode.config import ProviderConfig

        provider = (
            config.providers[0]
            if config.providers
            else ProviderConfig(name="none", protocol="anthropic", base_url="", model="none")
        )
    else:
        provider = config.providers[0]
    process_task_manager = ProcessTaskManager(sandbox_manager.executor)
    if chat_model is None:
        await resolve_context_window(provider)
    roots = resolve_workspace_roots(work_dir, launch_context, child_context)
    checker = build_permission_checker(
        config,
        permission_mode,
        sandbox_manager,
        roots,
        # An independent teammate may never widen the mode the lead gave it.
        mode_ceiling=permission_mode if child_context is not None else None,
    )
    project_instructions = load_instructions(
        work_dir, fallback_root=roots.source_workspace
    )

    registry = create_default_registry(
        shell_dialect=config.shell_dialect,
        process_executor=sandbox_manager.executor,
        process_task_manager=process_task_manager,
        file_worker=file_worker,
    )
    skill_loader = SkillLoader(work_dir, fallback_project_root=roots.source_workspace)
    skill_loader.load_all()
    load_skill = LoadSkill()
    load_skill_tools = LoadSkillTools(project_root=work_dir)
    registry.register(load_skill)
    registry.register(load_skill_tools)
    registry.register(ToolSearchTool(registry, protocol=provider.protocol))
    from birdcode.tools.todo_write import TodoWriteTool

    todo_write = TodoWriteTool()
    registry.register(todo_write)
    exit_plan = None
    if interactive:
        from birdcode.tools.ask_user import AskUserTool
        from birdcode.tools.exit_plan_mode import ExitPlanModeTool

        registry.register(AskUserTool())
        exit_plan = ExitPlanModeTool()
        registry.register(exit_plan)
    # Long-term memory is personal: only an interactive session reads it, and
    # worktrees of one repository share the project memory.
    memory_manager = (
        MemoryStore(roots.session_repository_root)
        if interactive and config.memory.enabled
        else None
    )
    if memory_manager is not None:
        from birdcode.tools.memory_note import MemoryNote
        from birdcode.tools.memory_read import MemoryRead

        registry.register(MemoryRead(memory_manager))
        registry.register(MemoryNote(memory_manager))

    session_manager = SessionManager(
        work_dir,
        repository_root=roots.session_repository_root,
        managed_worktree_id=roots.managed_worktree_id,
    )
    session = session_manager.create(interactive=interactive)
    ownership_stack.callback(session.close)

    worktree_manager = WorktreeManager(repo_root=work_dir)
    trace_manager = TraceManager()
    task_manager = TaskManager(
        task_supervisor,
        stall_after_minutes=config.subagent_stall_minutes,
        max_concurrent=config.max_concurrent_agents,
    )
    agent_loader = AgentLoader(
        work_dir,
        enable_verification=config.enable_verification_agent,
        fallback_project_root=roots.source_workspace,
    )
    agent_loader.load_all()
    team_manager = TeamManager(
        worktree_manager=worktree_manager, trace_manager=trace_manager
    )
    ownership_stack.callback(team_manager.close)
    task_manager.external_running = team_manager.live_pane_member_count

    instructions = project_instructions
    max_iterations = config.max_iterations
    if child_context is not None:
        registry, instructions, role_limit = _prepare_team_child(
            child_context,
            registry=registry,
            team_manager=team_manager,
            agent_loader=agent_loader,
            project_instructions=project_instructions,
        )
        if role_limit is not None:
            max_iterations = role_limit

    agent = LangChainRuntimeAgent(
        model=chat_model if chat_model is not None else create_langchain_chat_model(provider),
        registry=registry,
        protocol=provider.protocol,
        work_dir=work_dir,
        permission_checker=checker,
        context_window=provider.get_context_window(),
        compact_ratio=provider.auto_compact_ratio,
        instructions_content=instructions,
        project_instructions_content=project_instructions,
        hook_engine=hook_engine,
        memory_manager=memory_manager,
        task_supervisor=task_supervisor,
        session_id=session.session_id,
        max_iterations=max_iterations,
        loop_guard=config.loop_guard,
        budget=config.budget,
        completion_check=config.completion_check,
    )
    await cleanup_expired_sessions(
        session_manager,
        agent,
        config.session.retention_days,
        memory_store=memory_manager,
    )
    if memory_manager is not None:
        _start_memory_pipeline(
            memory_manager,
            session_manager,
            agent,
            task_supervisor,
            current_session_id=session.session_id,
            idle_minutes=config.memory.idle_minutes,
            max_unused_active_days=config.memory.max_unused_active_days,
        )
    file_runtime = rebind_session_file_runtime(
        agent=agent,
        registry=registry,
        workspace_root=work_dir,
        session_id=session.session_id,
        file_worker=file_worker,
        context_provider=lambda: ToolExecutionContext(
            working_directory=agent.work_dir,
            sandbox_policy=sandbox_manager.policy_for(
                agent.permission_mode, workspace_root=agent.work_dir
            ),
        ),
    )

    load_skill.set_loader(skill_loader)
    load_skill.set_agent(agent)
    load_skill_tools.set_loader(skill_loader)
    load_skill_tools.set_agent(agent)
    skill_executor = SkillExecutor(agent=agent, protocol=provider.protocol)
    # Skills added or removed later are announced in the conversation.
    agent.set_skill_catalog_source(skill_loader.get_catalog)
    todo_write._is_plan_mode = lambda: agent.plan_mode
    if exit_plan is not None:
        exit_plan._is_plan_mode = lambda: agent.plan_mode
        exit_plan._plan_exists = lambda: agent._get_plan_path().exists()

    from birdcode.tools.goal import GoalGetTool, GoalUpdateTool
    agent.goal_limits = config.goal
    if child_context is None:
        registry.register(GoalGetTool(lambda: agent.goal_store))
        registry.register(GoalUpdateTool(lambda: agent.goal_store))
    agent._team_manager = team_manager
    if child_context is not None:
        agent.agent_id = str(child_context["agent_id"])
        agent.team_name = str(child_context["team_name"])
    else:
        registry.register(AgentTool(
            agent_loader=agent_loader,
            task_manager=task_manager,
            trace_manager=trace_manager,
            parent_agent=agent,
            enable_fork=config.enable_fork,
            provider_config=provider,
            provider_configs=config.providers,
            worktree_manager=worktree_manager,
            team_manager=team_manager,
        ))
        registry.register(TeamCreateTool(
            team_manager=team_manager,
            parent_agent=agent,
            teammate_mode=config.teammate_mode,
            is_interactive=interactive,
            enable_coordinator_mode=config.enable_coordinator_mode,
            max_review_failures=config.team_max_review_failures,
        ))
        registry.register(TeamDeleteTool(team_manager=team_manager, parent_agent=agent))
        registry.register(TaskStopTool(team_manager, task_manager))
        for lead_tool in build_lead_team_tools(team_manager):
            if lead_tool.name == "SendMessage":
                lead_tool._task_manager = task_manager
            registry.register(lead_tool)
    drain_notifications = configure_agent_notifications(
        agent,
        task_manager,
        team_manager,
        consume_lead_mailbox=child_context is None,
    )

    if interactive:
        from birdcode.tools.synthetic_output import SyntheticOutputTool

        registry.register(SyntheticOutputTool())
        agent_catalog = agent_loader.list_agents()
        if agent_catalog:
            agent.set_agent_catalog(
                "## Available Sub-Agent Types\n\n"
                + "\n".join(f"- {name}: {desc}" for name, desc in agent_catalog)
                + "\n\nUse subagent_type to select a role. context_mode='fresh' "
                "(default) starts without parent conversation history; "
                "context_mode='fork' inherits the current conversation and requires "
                "enable_fork=true.",
                catalog_list=agent_catalog,
            )

    return AgentRuntime(
        agent=agent,
        registry=registry,
        checker=checker,
        roots=roots,
        session_manager=session_manager,
        session=session,
        file_history=file_runtime.root_history,
        skill_loader=skill_loader,
        skill_executor=skill_executor,
        memory_manager=memory_manager,
        process_task_manager=process_task_manager,
        task_manager=task_manager,
        trace_manager=trace_manager,
        worktree_manager=worktree_manager,
        team_manager=team_manager,
        agent_loader=agent_loader,
        drain_notifications=drain_notifications,
    )


def _prepare_team_child(
    child_context: dict[str, Any],
    *,
    registry: ToolRegistry,
    team_manager: TeamManager,
    agent_loader: AgentLoader,
    project_instructions: str,
) -> tuple[ToolRegistry, str, int | None]:
    """Restrict tools and instructions for an independent teammate process.

    The returned limit is the role's maxTurns, or None to keep the process's
    own ``max_iterations``.
    """
    from birdcode.agents.parser import AgentDef
    from birdcode.agents.tool_filter import build_teammate_tools
    from birdcode.teams.registry import AgentNameRegistry
    from birdcode.tools.agent_tool import (
        TEAMMATE_ADDENDUM,
        WORKTREE_ADDENDUM,
        compose_child_instructions,
    )

    loaded_team = team_manager.get_team(
        str(child_context["team_name"]), recover_orphans=False
    )
    if loaded_team is None:
        raise RuntimeError("independent teammate team metadata is unavailable")
    names = AgentNameRegistry.instance()
    names.register("lead", loaded_team.lead_agent_id)
    for loaded_member in loaded_team.members:
        names.register(loaded_member.name, loaded_member.agent_id)

    definition = agent_loader.get(str(child_context["agent_type"])) or AgentDef(
        agent_type=str(child_context["agent_type"]),
        when_to_use="Independent team member",
        system_prompt="",
        disallowed_tools=[],
        model="inherit",
        permission_mode="dontAsk",
        source="builtin",
    )
    child_registry = build_teammate_tools(
        parent_registry=registry,
        team_manager=team_manager,
        team_name=str(child_context["team_name"]),
        agent_id=str(child_context["agent_id"]),
        agent_name=str(child_context["teammate_name"]),
        backend_type="tmux",
        definition=definition,
    )
    instructions = compose_child_instructions(
        project_instructions,
        definition.system_prompt,
        # Pane teammates still run in their own worktree.
        TEAMMATE_ADDENDUM + WORKTREE_ADDENDUM,
    )
    return child_registry, instructions, definition.max_turns
