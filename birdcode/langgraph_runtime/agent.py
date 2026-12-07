"""The single production Agent implementation for BirdCode."""

from __future__ import annotations

from birdcode.teams.mailbox import consume_messages

import asyncio
import inspect
import logging
import os
import stat
import time
import uuid
from contextlib import aclosing
from datetime import datetime
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
)
from langgraph.errors import GraphRecursionError
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import Command

from birdcode.config import BudgetConfig, LoopGuardConfig
from birdcode.validator import DEFAULT_CONTEXT_WINDOW
from birdcode.context import (
    RECOVERY_STATE_FILENAME,
    CompactCircuitBreaker,
    CompactEvent,
    RecoveryState,
    auto_compact,
    cleanup_tool_results,
    ensure_session_dir,
)
from birdcode.conversation import ConversationManager, Message, ToolResultBlock
from birdcode.hooks import HookContext, HookEngine
from birdcode.permissions.unconfirmed import UNCONFIRMED_FILE_NAME, UnconfirmedOperations
from birdcode.shell_analysis import ShellDialect
from birdcode.runtime.goal import GoalStore
from birdcode.runtime.turn_evidence import (
    TurnEvidence,
    TurnEvidenceRecorder,
    current_turn_evidence,
)
from birdcode.hooks.loader import load_project_hooks
from birdcode.langgraph_runtime.graph import build_birdcode_graph
from birdcode.langgraph_runtime.skill_catalog import (
    announced_skill_catalog,
    skill_catalog_lines,
    skill_catalog_notice,
    skill_catalog_section,
)
from birdcode.langgraph_runtime.native_tool_search import (
    deferred_tools_prompt,
    native_tool_search_tool,
)
from birdcode.runtime.tool_journal import (
    JOURNAL_FILENAME,
    JournalUnavailableError,
    RecoveredResult,
    ToolJournal,
    effect_kind,
    not_run_result,
    read_only_interrupted_result,
    recorded_result,
    unknown_result,
)
from birdcode.runtime.trace import AgentTrace
from birdcode.langgraph_runtime.state import (
    PLAN_MODE_MESSAGE_KEY,
    RUNTIME_NOTIFICATION_MESSAGE_KEY,
)
from birdcode.langgraph_runtime.streaming import (
    _apply_update,
    _stop_reason_from_metadata,
    _StreamTranslator,
    announced_plan_mode,
    compacted_graph_messages,
    conversation_to_langchain_messages,
    langchain_messages_to_conversation,
    node_updates,
    normalize_usage_metadata,
    replaces_history,
    rewound_graph_messages,
)
from birdcode.langgraph_runtime.tools import (
    MODEL_DURATION_METADATA_KEY,
    OUTPUT_LIMIT_CONTINUATION,
    OUTPUT_LIMIT_RECOVERY_TOKENS,
    ModelCallLimitExceeded,
    ModelCompaction,
    RequestBudgetExceeded,
    RequestUsage,
    snapshot_permission_checker,
)
from birdcode.langgraph_runtime.loop_guard import (
    LOOP_GUARD_STOP_KEY,
    build_stuck_report,
    current_request,
    stop_reason,
    tool_steps,
)
from birdcode.memory.entries import CitationFilter, strip_citations
from birdcode.memory.instructions import (
    NESTED_INSTRUCTIONS_KEY,
    nested_agents_directories,
    read_nested_agents,
)
from birdcode.memory.store import MemoryStore
from birdcode.path_security import absolute_path, ensure_secure_directory, is_link_like
from birdcode.permissions import PermissionChecker, PermissionMode
from birdcode.permissions.rules import PermissionRulesChangedError
from birdcode.prompts import (
    build_environment_context,
    PLAN_MODE_EXIT_NOTICE,
    build_plan_mode_reminder,
    build_system_prompt,
)
from birdcode.runtime.background_tasks import BackgroundTaskSupervisor
from birdcode.runtime.cancellation import CancellationResult, CancellationStatus
from birdcode.runtime.events import (
    AskUserEvent,
    CompactNotification,
    ErrorEvent,
    HookEvent,
    LoopComplete,
    TurnEvidenceEvent,
    LoopGuardWarning,
    ModelUsageEvent,
    StuckReport,
    PermissionDecisionEvent,
    PermissionRequest,
    PermissionResponse,
    PermissionResponseEvent,
    PlanApprovalRequest,
    RetryEvent,
    RuntimeEvent,
    StreamText,
    ThinkingText,
    ToolResultEvent,
    ToolActivityEvent,
    ToolUseEvent,
    TurnComplete,
    UsageEvent,
    PermissionAnswer,
    approval_choice,
    approval_unattended,
)
from birdcode.tools import ToolRegistry
from birdcode.tools.base import (
    StreamEnd,
    TextDelta,
    ThinkingDelta,
    ToolExecutionContext,
)

log = logging.getLogger(__name__)

# File tools whose target directory may carry a nested AGENTS.md.
_FILE_TOOLS = frozenset({"ReadFile", "EditFile", "WriteFile"})

# 只有紧接着截断响应的恢复请求使用这个上限，见 BirdCodeOutputLimitRecoveryMiddleware。
MAX_TOKENS_CEILING = OUTPUT_LIMIT_RECOVERY_TOKENS
MAX_OUTPUT_TOKENS_RECOVERIES = 3
LANGGRAPH_RECURSION_LIMIT_FLOOR = 1_000
LANGGRAPH_RECURSION_STEPS_PER_MODEL_BUDGET = 20
LANGGRAPH_RECURSION_MARGIN = 100
# Graph-step ceiling when model calls are unlimited: a guard against a broken
# graph, far beyond any real request.
LANGGRAPH_RECURSION_LIMIT_UNLIMITED = 10_000_000


def _model_duration_ms(message: AIMessage) -> int:
    """Duration stamped on the response by the model-call middleware."""
    value = (message.response_metadata or {}).get(MODEL_DURATION_METADATA_KEY)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


# How often one request may go back to the model at the end of a turn because
# of the completion check or a turn_end hook.
MAX_TURN_END_CONTINUATIONS = 2
# Asking a receiver (an MCP server, the team board) what an interrupted call
# did must not hold up resuming the session.
RECOVERY_QUERY_TIMEOUT_SECONDS = 15.0


def noninteractive_permission_response(mode: PermissionMode) -> PermissionResponse:
    """Answer an approval request when no user can be asked (``-p`` runs)."""
    if mode is PermissionMode.DONT_ASK:
        return PermissionResponse.ALLOW
    return PermissionResponse.DENY


def unattended_permission_answer(
    mode: PermissionMode,
) -> PermissionResponse | PermissionAnswer:
    """:func:`noninteractive_permission_response`, with a rejection marked as
    made by BirdCode so the model is not told the user refused."""
    response = noninteractive_permission_response(mode)
    if response is PermissionResponse.DENY:
        return PermissionAnswer(response, unattended=True)
    return response


def _checkpoint_timestamp(snapshot: Any) -> float | None:
    created_at = getattr(snapshot, "created_at", None)
    if not isinstance(created_at, str) or not created_at:
        return None
    try:
        return datetime.fromisoformat(created_at).timestamp()
    except ValueError:
        return None


def _first_symlink_component(path: Path) -> Path | None:
    candidate = path.absolute()
    for component in (candidate, *candidate.parents):
        if is_link_like(component):
            return component
    return None


async def delete_checkpoint_thread(checkpoint_path: Path, thread_id: str) -> None:
    """Delete one thread from a checkpoint database that may be open elsewhere."""
    import aiosqlite
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    symlink = _first_symlink_component(checkpoint_path)
    if symlink is not None:
        raise OSError(f"checkpoint path cannot contain a symbolic link: {symlink}")
    if not checkpoint_path.is_file():
        return
    async with aiosqlite.connect(str(checkpoint_path)) as connection:
        await AsyncSqliteSaver(connection).adelete_thread(thread_id)


class LangChainRuntimeAgent:
    """LangChain ``create_agent`` runtime with BirdCode security semantics.

    LangGraph checkpoint state is the only authoritative conversation history.
    ``ConversationManager`` is retained as a transient frontend projection while
    the CLI and TUI are being kept deliberately UI-framework agnostic.
    """

    @property
    def permission_mode(self) -> PermissionMode:
        checker = getattr(self, "permission_checker", None)
        if isinstance(checker, PermissionChecker):
            return checker.mode
        return self._permission_mode

    @permission_mode.setter
    def permission_mode(self, mode: PermissionMode) -> None:
        self._permission_mode = PermissionMode(mode)
        checker = getattr(self, "permission_checker", None)
        if isinstance(checker, PermissionChecker):
            checker.mode = mode

    def __init__(
        self,
        *,
        model: Any = None,
        registry: ToolRegistry,
        protocol: str,
        work_dir: str = ".",
        max_iterations: int | None = None,
        permission_checker: PermissionChecker | None = None,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
        compact_ratio: float = 0.0,
        instructions_content: str = "",
        project_instructions_content: str | None = None,
        memory_manager: MemoryStore | None = None,
        hook_engine: HookEngine | None = None,
        task_supervisor: BackgroundTaskSupervisor | None = None,
        checkpointer: Any | None = None,
        checkpoint_path: str | Path | None = None,
        session_id: str | None = None,
        tool_journal: ToolJournal | None = None,
        loop_guard: LoopGuardConfig | None = None,
        budget: BudgetConfig | None = None,
        completion_check: str = "annotate",
    ) -> None:
        self.model = model
        self.completion_check = completion_check
        self.loop_guard = loop_guard or LoopGuardConfig()
        self.budget = budget or BudgetConfig()
        self._clock: Callable[[], float] = time.monotonic
        # Wall time of the current request, minus time spent waiting for the user.
        self._request_started = 0.0
        self._request_waited = 0.0
        self.registry = registry
        self.protocol = protocol
        self.work_dir = str(Path(work_dir).expanduser().resolve(strict=False))
        self.max_iterations = max_iterations
        self.permission_checker = permission_checker
        self.permission_mode = (
            permission_checker.mode if permission_checker else PermissionMode.DEFAULT
        )
        self.context_window = context_window
        self.compact_ratio = compact_ratio
        self.instructions_content = instructions_content
        self.project_instructions_content = (
            instructions_content
            if project_instructions_content is None
            else project_instructions_content
        )
        self.memory_manager = memory_manager
        self._memory_snapshot: str | None = None
        self.hook_engine = hook_engine
        self.task_supervisor = task_supervisor or BackgroundTaskSupervisor()
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.session_dir = ensure_session_dir(self.work_dir, self.session_id)
        self.goal_store = GoalStore(self.session_dir / "goal.json")
        self.goal_store.pause("会话已恢复，请用 /goal resume 明确继续")
        self._steering: list[HumanMessage] = []
        self._goal_notice_sent = False
        self._goal_running = False
        if (
            permission_checker is not None
            and hasattr(permission_checker, "unconfirmed_operations")
            and permission_checker.unconfirmed_operations is None
        ):
            # Child agents get a derived checker that already shares the
            # parent's record; a top-level agent keeps it with its session.
            permission_checker.unconfirmed_operations = UnconfirmedOperations(
                Path(self.session_dir) / UNCONFIRMED_FILE_NAME
            )
        self.checkpoint_path = Path(
            checkpoint_path
            or Path(self.work_dir) / ".birdcode" / "langgraph-checkpoints.sqlite"
        )
        self._provided_checkpointer = checkpointer
        self._checkpointer = checkpointer
        self._checkpoint_connection: Any | None = None
        self._graph: Any | None = None
        self._graph_signature: tuple[Any, ...] | None = None
        self._conversation_cursors: dict[int, int] = {}
        self._deferred_histories: dict[int, list[Any]] = {}
        self._pending_responses: dict[str, asyncio.Future[Any]] = {}
        self._active_permission_checker: Any | None = None
        self._active_permission_mode: PermissionMode | None = None
        self._checkpoint_id: str | None = None
        self._startup_hook_ran = False
        self._closed = False
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self._pending_skill_messages: list[str] = []
        # Plan mode last announced to the model (see _drain_model_notifications).
        self._announced_plan_mode = False
        # The Skill list in the system prompt, fixed for the session; later
        # changes are appended (see _skill_catalog_update).
        self._skill_catalog = ""
        self._prompt_skill_lines = ""
        self._skill_catalog_source: Callable[[], Iterable[tuple[str, str]]] | None = None
        self._agent_catalog = ""
        self._agent_catalog_list: list[tuple[str, str]] = []
        self._current_conversation: ConversationManager | None = None
        self._conversation: ConversationManager | None = None
        self._fork_conversation: ConversationManager | None = None
        self._loop_count = 0
        self._tool_cancellations: dict[
            str, tuple[str, CancellationResult]
        ] = {}
        self._cancellation_notifications: list[
            tuple[str, CancellationResult]
        ] = []
        self._cancel_reconciliation_timeout = 5.0
        self._cancel_history_timeout = 2.0
        self.agent_id = uuid.uuid4().hex[:12]
        self.parent_id: str | None = None
        self.trace_id: str | None = None
        self.coordinator_mode = False
        self.team_name = ""
        self._team_manager: Any = None
        self.notification_fn: Callable[[], list[str]] | None = None
        self.execution_boundary_changed: (
            Callable[[str, PermissionMode], None] | None
        ) = None
        self.file_history: Any = None
        self.execution_scope_id = f"agent-{uuid.uuid4().hex}"
        self._execution_scope_lock = asyncio.Lock()
        self._execution_scope_created = False
        self._execution_scope_closed = False
        self._execution_scope_parent_id: str | None = None
        self._execution_scope_history_parent_id: str | None = None
        self._execution_scope_context: ToolExecutionContext | None = None
        self._owned_file_worker: Any = None
        self._plan_path_cache: Path | None = None
        # 本地执行追踪；为 None 时不记录（见 birdcode/runtime/trace.py）。
        self.trace: AgentTrace | None = None
        self.compact_breaker = CompactCircuitBreaker()
        # 只有对应真实会话的 Agent 才落盘恢复快照；子 Agent 用临时 id，
        # 落盘只会在 .birdcode 里留下无人读取的文件内容副本。
        self._persist_recovery = session_id is not None
        self.recovery_state = self._load_recovery_state()
        # 模型发起、尚未拿到结果的工具调用参数，用于结果到达时记录恢复快照。
        # 权限中断可能让调用与结果分属两次 run()，所以放在实例上。
        self._recovery_calls: dict[str, tuple[str, dict[str, Any]]] = {}
        # Side-effecting tool calls are journaled for crash recovery only in
        # real sessions, which are the ones /resume can bring back.
        self._tool_journal = tool_journal
        self._owns_tool_journal = tool_journal is None
        self._recovery_notices: list[str] = []
        # Tools of recovered calls whose outcome is unknown, for the next turn's evidence.
        self._recovered_unknown_tools: list[str] = []
        self._full_access_rule_snapshot = (
            self.permission_checker.rule_engine.snapshot_sources()
            if self.permission_mode is PermissionMode.BYPASS and self.permission_checker is not None
            else None
        )
        self._pending_rule_review: dict[str, str] | None = None
        if self.hook_engine is not None:
            self.hook_engine.set_permission_mode(self.permission_mode)

    @property
    def plan_mode(self) -> bool:
        mode = self._active_permission_mode or self.permission_mode
        return mode == PermissionMode.PLAN

    def _recovery_state_path(self) -> Path:
        return self.session_dir / RECOVERY_STATE_FILENAME

    def _load_recovery_state(self) -> RecoveryState:
        if not self._persist_recovery:
            return RecoveryState()
        return RecoveryState.load(self._recovery_state_path())

    def _save_recovery_state(self) -> None:
        if not self._persist_recovery or not self.recovery_state.dirty:
            return
        try:
            self.recovery_state.save(self._recovery_state_path())
        except (OSError, ValueError):
            log.warning("Failed to save recovery state", exc_info=True)

    @staticmethod
    def _trace_event(trace: AgentTrace | None, event: RuntimeEvent) -> None:
        if trace is not None:
            trace.emit(event)

    @staticmethod
    def _latest_user_text(conversation: ConversationManager) -> str:
        for message in reversed(conversation.history):
            if message.role == "user" and not message.tool_results and message.content:
                return message.content
        return ""

    def _remember_tool_call(self, call_id: str, name: str, arguments: dict[str, Any]) -> None:
        if name in {"ReadFile", "TodoWrite"} and call_id:
            self._recovery_calls[call_id] = (name, arguments)

    def _nested_instruction_messages(
        self, history: Sequence[BaseMessage]
    ) -> list[HumanMessage]:
        """AGENTS.md of directories that file tools worked in, not yet attached.

        Derived from ``history`` alone: successful ReadFile, EditFile and
        WriteFile calls name the directories, and a directory whose message is
        already there is skipped. A compaction that summarized the instructions
        away re-attaches them the next time a file there is used; a restored
        session does not attach them twice.
        """
        present: set[str] = set()
        calls: dict[str, str] = {}
        pending: list[Path] = []
        for message in history:
            if isinstance(message, HumanMessage):
                marker = message.additional_kwargs.get(NESTED_INSTRUCTIONS_KEY)
                if isinstance(marker, str):
                    present.add(marker)
            elif isinstance(message, AIMessage):
                for call in message.tool_calls:
                    file_path = (call.get("args") or {}).get("file_path")
                    if call.get("name") in _FILE_TOOLS and isinstance(file_path, str) and file_path:
                        calls[str(call.get("id", ""))] = file_path
            elif isinstance(message, ToolMessage) and message.status != "error":
                file_path = calls.pop(message.tool_call_id, None)
                if file_path is None:
                    continue
                for directory in nested_agents_directories(file_path, self.work_dir):
                    if directory not in pending:
                        pending.append(directory)
        root = Path(self.work_dir)
        messages: list[HumanMessage] = []
        for directory in pending:
            if str(directory) in present:
                continue
            found = read_nested_agents(directory, root)
            if found is None:
                continue
            path, text = found
            relative = path.relative_to(absolute_path(root)).as_posix()
            scope = directory.relative_to(absolute_path(root)).as_posix()
            messages.append(
                HumanMessage(
                    content=(
                        f"<system-reminder>\nInstructions from {relative} apply to work "
                        f"in {scope}/, in addition to the project instructions:\n\n"
                        f"{text}\n</system-reminder>"
                    ),
                    additional_kwargs={
                        RUNTIME_NOTIFICATION_MESSAGE_KEY: True,
                        NESTED_INSTRUCTIONS_KEY: str(directory),
                    },
                )
            )
        return messages

    def _snapshot_for_recovery(self, call_id: str, output: str, is_error: bool) -> None:
        """Keep what the model just saw so it survives compaction and restarts.

        Only output the model already received through the authorized tool path
        is stored; files are never re-read here.
        """
        call = self._recovery_calls.pop(call_id, None)
        if call is None or is_error:
            return
        name, arguments = call
        if name == "ReadFile":
            path = arguments.get("file_path")
            if isinstance(path, str) and path:
                self.recovery_state.record_file_read(path, output)
        elif name == "TodoWrite":
            todos = arguments.get("todos")
            if isinstance(todos, list):
                self.recovery_state.record_todos(todos)

    def _config(self) -> dict[str, Any]:
        configurable: dict[str, Any] = {"thread_id": self.session_id}
        if self._checkpoint_id is not None:
            configurable["checkpoint_id"] = self._checkpoint_id
        return {
            "configurable": configurable,
            "recursion_limit": self._graph_recursion_limit(),
        }

    def _graph_recursion_limit(self) -> int:
        """Return a high safety ceiling, not the product model-call limit."""

        if self.max_iterations is None:
            return LANGGRAPH_RECURSION_LIMIT_UNLIMITED
        scaled = (
            LANGGRAPH_RECURSION_STEPS_PER_MODEL_BUDGET
            * max(self.max_iterations, 1)
            + LANGGRAPH_RECURSION_MARGIN
        )
        return max(scaled, LANGGRAPH_RECURSION_LIMIT_FLOOR)

    async def _ensure_checkpointer(self) -> Any:
        if self._checkpointer is not None:
            return self._checkpointer
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        checkpoint_parent = self.checkpoint_path.parent
        symlink = _first_symlink_component(checkpoint_parent)
        if symlink is not None:
            raise OSError(
                f"checkpoint directory cannot contain a symbolic link: {symlink}"
            )
        checkpoint_parent.mkdir(parents=True, exist_ok=True)
        symlink = _first_symlink_component(checkpoint_parent)
        if symlink is not None:
            raise OSError(
                f"checkpoint directory cannot contain a symbolic link: {symlink}"
            )
        if not checkpoint_parent.is_dir():
            raise OSError(f"checkpoint parent is not a directory: {checkpoint_parent}")
        symlink = _first_symlink_component(self.checkpoint_path)
        if symlink is not None:
            raise OSError(
                f"checkpoint database cannot contain a symbolic link: {symlink}"
            )

        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(self.checkpoint_path, flags, 0o600)
        connection: Any | None = None
        try:
            opened = os.fstat(descriptor)
            if not stat.S_ISREG(opened.st_mode):
                raise OSError(
                    "checkpoint database must be a regular file: "
                    f"{self.checkpoint_path}"
                )
            if os.name != "nt":
                os.fchmod(descriptor, 0o600)
            self._assert_checkpoint_file_identity(opened)

            connection = await aiosqlite.connect(str(self.checkpoint_path))
            self._assert_checkpoint_file_identity(opened)
            checkpointer = AsyncSqliteSaver(connection)
            await checkpointer.setup()
            self._assert_checkpoint_file_identity(opened)
            self._checkpoint_connection = connection
            self._checkpointer = checkpointer
            return checkpointer
        except BaseException:
            if connection is not None:
                await connection.close()
            raise
        finally:
            os.close(descriptor)

    def _assert_checkpoint_file_identity(self, opened: os.stat_result) -> None:
        current = self.checkpoint_path.lstat()
        if not stat.S_ISREG(current.st_mode):
            raise OSError(
                f"checkpoint database cannot be a symbolic link: {self.checkpoint_path}"
            )
        if (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino):
            raise OSError(
                "checkpoint database changed during initialization: "
                f"{self.checkpoint_path}"
            )

    def _memory_prompt(self) -> str:
        """Return the long-term memory read at the start of this session.

        Memory is consolidated in the background and may be rewritten while a
        session runs. Re-reading it for each request would change the system
        prompt and invalidate the provider's cached prefix for the whole
        conversation, so new memories take effect from the next session.
        """
        if self.memory_manager is None:
            return ""
        if self._memory_snapshot is None:
            self._memory_snapshot = self.memory_manager.load_prompt()
        return self._memory_snapshot

    def refresh_memory_snapshot(self) -> None:
        """Re-read long-term memory on the next request (explicit user change)."""
        self._memory_snapshot = None

    def _system_prompt(self) -> str:
        # Skill content, Hook prompts and Plan mode changes are appended to the
        # conversation instead (see _drain_model_notifications and the
        # lifecycle middleware): changing this prefix mid-session invalidates
        # the provider's cache for the whole history.
        parts = [
            build_system_prompt(
                coordinator_mode=self.coordinator_mode,
                agent_catalog=self._agent_catalog_list or None,
            ),
            build_environment_context(
                self.work_dir,
                self._skill_catalog,
                self._agent_catalog,
            ),
        ]
        if self.instructions_content:
            parts.append(self.instructions_content)
        memory = self._memory_prompt()
        if memory:
            parts.append("# Long-term memory\n" + memory)
        parts.append(
            deferred_tools_prompt(
                self.registry,
                native=native_tool_search_tool(self.model) is not None,
            )
        )
        return "\n\n".join(part for part in parts if part)

    async def _ensure_graph(self) -> Any:
        if self.model is None:
            raise RuntimeError("LangChainRuntimeAgent requires a LangChain chat model")
        checkpointer = await self._ensure_checkpointer()
        permission_checker = (
            self._active_permission_checker or self.permission_checker
        )
        signature = (
            tuple(
                (tool.name, self.registry.is_enabled(tool.name))
                for tool in self.registry.list_tools()
            ),
            self._system_prompt(),
            self.execution_scope_id,
            self.max_iterations,
            id(permission_checker),
            self.loop_guard,
            self.budget,
        )
        if self._graph is not None and signature == self._graph_signature:
            return self._graph
        self._graph = build_birdcode_graph(
            self.model,
            self.registry,
            permission_checker=permission_checker,
            hook_engine=self.hook_engine,
            system_prompt=signature[1],
            checkpointer=checkpointer,
            execution_scope_id=self.execution_scope_id,
            execution_scope_initializer=self._initialize_execution_scope,
            plan_path_provider=lambda: str(self._get_plan_path()),
            notification_provider=self._drain_model_notifications,
            system_prompt_provider=self._system_prompt,
            tool_result_session_dir=self.session_dir,
            compaction_handler=self._compact_before_model,
            max_model_calls=self.max_iterations,
            cancellation_reporter=self._report_tool_cancellation,
            tool_journal_provider=self._journal_for_execution,
            loop_guard=self.loop_guard,
            budget=self.budget,
            usage_provider=self._request_usage,
            team_handoff_provider=self._team_handoff_reason,
        )
        self._graph_signature = signature
        return self._graph

    async def _initialize_execution_scope(
        self, tool: Any, context: ToolExecutionContext | None
    ) -> None:
        del tool
        await self.ensure_execution_scope(context)

    supports_background_followup = True

    def steer(self, text: str) -> None:
        """Queue a real user message for the next safe model boundary."""
        if text.strip():
            self._steering.append(HumanMessage(content=text, id=uuid.uuid4().hex))
            self.goal_store.pause("用户插话，等待明确恢复")

    async def run(
        self, conversation: ConversationManager
    ) -> AsyncIterator[RuntimeEvent]:
        while True:
            goal_active = self.goal_store.should_continue
            self._goal_running = goal_active
            if goal_active:
                self.goal_store.begin_turn()
                self._goal_notice_sent = False
            evidence = None
            failed = False
            try:
                async with aclosing(self._run_once(conversation)) as events:
                    async for event in events:
                        if isinstance(event, ModelUsageEvent) and goal_active:
                            self.goal_store.add_usage(event.input_tokens + event.output_tokens
                                                      + event.cache_creation + int(event.cache_read * 0.1))
                        elif isinstance(event, TurnEvidenceEvent) and not event.continued:
                            evidence = event.evidence
                        elif isinstance(event, (ErrorEvent, StuckReport)):
                            failed = True
                        yield event
            except BaseException:
                self.goal_store.pause("当前一轮被中断")
                raise
            finally:
                self._goal_running = False
            if goal_active:
                if failed:
                    self.goal_store.pause("当前一轮执行失败，等待用户处理")
                self.goal_store.finish_turn(evidence)
                from birdcode.runtime.events import GoalEvent
                state = self.goal_store.state
                if state is not None:
                    notice = GoalEvent(state.status, self.goal_store.describe())
                    self._trace_event(self.trace, notice)
                    yield notice
            # A message arriving during the final model response still gets a
            # turn. The middleware drains it after all tool results, never
            # between an assistant tool call and its result.
            if not failed and self._steering:
                continue
            if failed or not self.goal_store.should_continue:
                break
            await asyncio.sleep(0)

    async def _run_once(
        self, conversation: ConversationManager
    ) -> AsyncIterator[RuntimeEvent]:
        self._current_conversation = conversation
        self._conversation = conversation
        self._active_permission_mode = self.permission_mode
        if self.plan_mode:
            # The checker only allows the plan file once it knows the path; the
            # per-run snapshot below must already carry it.
            self._get_plan_path()
        self._active_permission_checker = snapshot_permission_checker(
            self.permission_checker
        )
        self._graph_signature = None
        trace = self.trace if isinstance(self.trace, AgentTrace) else None
        trace_request = (
            trace.request_start(
                session_id=self.session_id if self._persist_recovery else "",
                prompt=self._latest_user_text(conversation),
            )
            if trace is not None
            else 0
        )
        trace_status = "ok"
        finished = False
        await self._begin_history_request(conversation)
        cancelled = False
        self._request_started = self._clock()
        self._request_waited = 0.0
        try:
            async for event in self._authorize_hooks(interactive=True):
                self._trace_event(trace, event)
                yield event
            async for event in self._run_graph(conversation):
                self._trace_event(trace, event)
                if isinstance(event, ErrorEvent):
                    trace_status = "error"
                yield event
            for event in await self._wrapped_up_events():
                trace_status = "error"
                self._trace_event(trace, event)
                yield event
            finished = True
        except asyncio.CancelledError:
            cancelled = True
            trace_status = "cancelled"
            try:
                async with asyncio.timeout(self._cancel_reconciliation_timeout):
                    await self._complete_cancelled_tool_calls(conversation)
            except TimeoutError:
                self._publish_unmatched_cancellations()
                log.warning("Timed out reconciling cancelled tool calls")
            raise
        except ModelCallLimitExceeded:
            trace_status = "error"
            for event in await self._stop_events("model_calls"):
                self._trace_event(trace, event)
                yield event
            finished = True
        except RequestBudgetExceeded as exc:
            trace_status = "error"
            for event in await self._stop_events(
                exc.reason, exc.detail, conversation=conversation
            ):
                self._trace_event(trace, event)
                yield event
            finished = True
        except GraphRecursionError:
            trace_status = "error"
            error = ErrorEvent("Agent graph reached its internal recursion safety limit")
            self._trace_event(trace, error)
            yield error
            finished = True
        except Exception as exc:
            log.exception("LangChain runtime failed")
            trace_status = "error"
            error = ErrorEvent(str(exc))
            self._trace_event(trace, error)
            yield error
            finished = True
        finally:
            if trace is not None:
                if not finished and trace_status == "ok":
                    # The consumer stopped iterating before the run ended.
                    trace_status = "interrupted"
                trace.request_end(trace_request, status=trace_status)
            self._restore_deferred_history(conversation)
            if cancelled:
                try:
                    async with asyncio.timeout(self._cancel_history_timeout):
                        await self._finish_history_request(conversation)
                except TimeoutError:
                    log.warning("Timed out finalizing cancelled history request")
            else:
                await self._finish_history_request(conversation)
            self._save_recovery_state()
            self._active_permission_checker = None
            self._active_permission_mode = None
            self._graph_signature = None

    def _request_elapsed(self) -> float:
        return max(self._clock() - self._request_started - self._request_waited, 0.0)

    def _request_usage(self) -> RequestUsage:
        return RequestUsage(elapsed_s=self._request_elapsed())

    async def _wrapped_up_events(self) -> list[RuntimeEvent]:
        """Report a request that ended with a tool-free wrap-up call."""

        graph = await self._ensure_graph()
        snapshot = await graph.aget_state(self._config())
        reason = stop_reason(list(snapshot.values.get("messages", [])))
        if reason not in ("model_calls", "loop"):
            return []
        return await self._stop_events(reason)

    async def _stop_events(
        self,
        reason: str,
        detail: str = "",
        *,
        conversation: ConversationManager | None = None,
    ) -> list[RuntimeEvent]:
        """The stuck report for a stopped request.

        With ``conversation`` the report is also appended to the history, so
        that a later "continue" sees why the request stopped.
        """

        if not detail:
            detail = (
                f"达到模型调用上限（{self.max_iterations} 次）"
                if reason == "model_calls"
                else "循环防护提醒用完后，仍在重复同样的操作"
            )
        graph = await self._ensure_graph()
        snapshot = await graph.aget_state(self._config())
        values = snapshot.values
        messages = list(values.get("messages", []))
        model_calls = int(values.get("model_call_count", 0) or 0)
        tokens = int(values.get("request_tokens", 0) or 0)
        elapsed = self._request_elapsed()
        report = build_stuck_report(
            messages,
            reason=reason,
            detail=detail,
            model_calls=model_calls,
            elapsed=elapsed,
            tokens=tokens,
        )
        if conversation is not None:
            notice = HumanMessage(
                content=(
                    "<system-reminder>\nBirdCode stopped the previous request.\n"
                    f"{report}\n</system-reminder>"
                ),
                additional_kwargs={
                    RUNTIME_NOTIFICATION_MESSAGE_KEY: True,
                    LOOP_GUARD_STOP_KEY: reason,
                },
                id=uuid.uuid4().hex,
            )
            await graph.aupdate_state(self._config(), {"messages": [notice]})
            self._checkpoint_id = None
            conversation.add_user_message(str(notice.content), message_id=notice.id)
            self._conversation_cursors[id(conversation)] = len(conversation.history)
        tool_calls = len(tool_steps(current_request(messages)))
        message = report
        if reason == "model_calls":
            # Keeps the wording evaluation reports classify a call-limit stop by.
            message = f"Agent reached maximum iterations ({self.max_iterations} model calls)\n{report}"
        return [
            StuckReport(reason, report, model_calls, tool_calls, elapsed, tokens),
            ErrorEvent(message),
        ]

    async def reconcile_interrupted_tool_calls(
        self, conversation: ConversationManager
    ) -> list[str]:
        """Complete calls a dead process left unanswered, in checkpoint and history.

        Returns the recovered tool call ids so the frontend can log them.
        """
        self._open_journal_quietly()
        recovered = await self._reconcile_interrupted_tool_calls()
        if recovered:
            self._insert_recovered_results(conversation, recovered)
        return [str(message.tool_call_id) for message in recovered]

    def _journal_for_execution(self) -> ToolJournal | None:
        """The journal for this session, opened on first use.

        Raises when a journal should exist but cannot be opened, so the
        execution middleware refuses side-effecting tools instead of running
        them without crash protection.
        """

        if self._tool_journal is not None:
            return self._tool_journal
        if not self._persist_recovery or not self._owns_tool_journal:
            return None
        self._tool_journal = ToolJournal(self.session_dir / JOURNAL_FILENAME)
        return self._tool_journal

    def _open_journal_quietly(self) -> ToolJournal | None:
        # Opened before the first tool batch so ``active_since`` predates every
        # checkpoint that could reference an operation of this session.
        try:
            return self._journal_for_execution()
        except (JournalUnavailableError, OSError):
            log.warning("Tool journal unavailable", exc_info=True)
            return None

    def _close_owned_journal(self) -> None:
        if self._tool_journal is not None and self._owns_tool_journal:
            self._tool_journal.close()
            self._tool_journal = None

    def take_recovery_notices(self) -> list[str]:
        """User-facing lines for tool calls completed by crash recovery."""

        notices = list(self._recovery_notices)
        self._recovery_notices.clear()
        return notices

    async def _reconcile_interrupted_tool_calls(self) -> list[ToolMessage]:
        """Give results to tool calls a dead process left unanswered.

        Only the trailing AI message is repaired: its missing results can be
        appended without reordering history. Pending approvals are left to the
        normal interrupt resume path. No tool is run here; each result says
        what is known from the checkpoint and the tool journal.
        """

        graph = await self._ensure_graph()
        snapshot = await graph.aget_state(self._config())
        if self._pending_snapshot_interrupts(snapshot):
            return []
        messages = list(snapshot.values.get("messages", []))
        index = next(
            (
                position
                for position in range(len(messages) - 1, -1, -1)
                if isinstance(messages[position], AIMessage)
            ),
            None,
        )
        if index is None or not messages[index].tool_calls:
            return []
        tail = messages[index + 1 :]
        answered = {
            str(message.tool_call_id)
            for message in tail
            if isinstance(message, ToolMessage)
        }
        missing = [
            (position, call)
            for position, call in enumerate(messages[index].tool_calls)
            if str(call.get("id", "")) not in answered
        ]
        if not missing:
            return []
        if any(not isinstance(message, ToolMessage) for message in tail):
            log.warning(
                "Session %s has unanswered tool calls followed by other "
                "messages; leaving the history unchanged",
                self.session_id,
            )
            return []

        prepared_calls = snapshot.values.get("prepared_calls") or {}
        journal = self._tool_journal
        checkpoint_time = _checkpoint_timestamp(snapshot)
        journal_trusted = (
            journal is not None
            and checkpoint_time is not None
            and journal.active_since <= checkpoint_time
        )
        tool_messages: list[ToolMessage] = []
        for position, call in missing:
            call_id = str(call.get("id", ""))
            tool_name = str(call.get("name", ""))
            prepared = prepared_calls.get(call_id)
            if not (
                isinstance(prepared, Mapping)
                and prepared.get("tool_name") == tool_name
                and prepared.get("call_index", position) == position
            ):
                prepared = None
            recovered, key = await self._recovered_result(
                call_id, tool_name, prepared, journal, journal_trusted, call.get("args")
            )
            self._recovery_notices.append(recovered.notice)
            if recovered.outcome == "unknown":
                self._recovered_unknown_tools.append(tool_name)
                self._record_unconfirmed(tool_name, call.get("args"), "unknown", key)
            elif key is not None:
                # The receiver proved the outcome; a repeat is a new operation.
                self._record_unconfirmed(tool_name, call.get("args"), None, key)
            tool_messages.append(
                ToolMessage(
                    content=recovered.content,
                    tool_call_id=call_id,
                    name=tool_name or None,
                    status="error" if recovered.is_error else "success",
                    artifact={
                        "elapsed": 0.0,
                        "executed": False,
                        "recovered": True,
                        **({"outcome": recovered.outcome} if recovered.outcome else {}),
                    },
                )
            )
        await graph.aupdate_state(
            self._config(),
            {"messages": tool_messages},
            as_node="tools",
        )
        self._checkpoint_id = None
        log.warning(
            "Recovered %d unanswered tool call(s) in session %s",
            len(tool_messages),
            self.session_id,
        )
        return tool_messages

    async def _recovered_result(
        self,
        call_id: str,
        tool_name: str,
        prepared: Mapping[str, Any] | None,
        journal: ToolJournal | None,
        journal_trusted: bool,
        arguments: Any,
    ) -> tuple[RecoveredResult, str | None]:
        """The result for an unanswered call, and the operation's idempotency key.

        The key is None when the call cannot have run.
        """

        if prepared is None or prepared.get("status") == "rejected":
            # Execution only starts from a prepared, non-rejected call.
            return not_run_result(tool_name), None
        tool = self.registry.get(tool_name)
        effect = effect_kind(tool) if tool is not None else "runtime"
        if effect is None:
            return read_only_interrupted_result(tool_name), None
        operation_id = str(prepared.get("internal_call_id") or call_id)
        record = journal.get(operation_id) if journal is not None else None
        if record is not None and record.tool_call_id == call_id:
            recovered = recorded_result(record)
            if recovered.outcome == "unknown" and tool is not None:
                resolved = await self._ask_receiver(tool, record.key, record.effect_ref)
                if resolved is not None:
                    return resolved, record.key
            return recovered, record.key
        if journal_trusted:
            # begin() is durable before a tool runs, so no row means no run.
            return not_run_result(tool_name), None
        key = self._repeated_key(tool, arguments) or operation_id
        if tool is not None:
            resolved = await self._ask_receiver(tool, key, None)
            if resolved is not None:
                return resolved, key
        return unknown_result(tool_name, effect), key

    async def _ask_receiver(
        self, tool: Any, key: str, effect_ref: Mapping[str, Any] | None
    ) -> RecoveredResult | None:
        """The receiver's account of an interrupted operation, if it has one."""

        recover = getattr(tool, "recover_operation", None)
        if recover is None:
            return None
        try:
            return await asyncio.wait_for(
                recover(key, effect_ref), timeout=RECOVERY_QUERY_TIMEOUT_SECONDS
            )
        except Exception:  # noqa: BLE001 - an unanswered query keeps the outcome unknown
            log.warning(
                "Could not ask %s about interrupted operation %s",
                getattr(tool, "name", "?"),
                key,
                exc_info=True,
            )
            return None

    def _repeated_key(self, tool: Any, arguments: Any) -> str | None:
        operations = getattr(self.permission_checker, "unconfirmed_operations", None)
        if not isinstance(operations, UnconfirmedOperations) or tool is None:
            return None
        try:
            return operations.idempotency_key(tool, dict(arguments or {}))
        except Exception:  # noqa: BLE001
            return None

    def _insert_recovered_results(
        self, conversation: ConversationManager, tool_messages: list[ToolMessage]
    ) -> None:
        """Mirror recovered results into the frontend history at the cursor."""

        cursor = self._conversation_cursors.get(id(conversation), 0)
        cursor = min(cursor, len(conversation.history))
        for offset, message in enumerate(tool_messages):
            conversation.history.insert(
                cursor + offset,
                Message(
                    role="user",
                    content="",
                    tool_results=[
                        ToolResultBlock(
                            str(message.tool_call_id),
                            str(message.content),
                            is_error=message.status == "error",
                        )
                    ],
                    message_id=f"tool-result:{message.tool_call_id}",
                ),
            )
        self._conversation_cursors[id(conversation)] = cursor + len(tool_messages)

    async def _complete_cancelled_tool_calls(
        self, conversation: ConversationManager
    ) -> None:
        """Close tool-call/result pairs before a cancelled run is abandoned."""

        graph = await self._ensure_graph()
        snapshot = await graph.aget_state(self._config())
        messages = snapshot.values.get("messages", [])
        pending: dict[str, str] = {}
        for message in messages:
            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    call_id = str(call.get("id", ""))
                    if call_id:
                        pending[call_id] = str(call.get("name", ""))
            elif isinstance(message, ToolMessage):
                pending.pop(str(message.tool_call_id), None)
        if not pending:
            self._publish_unmatched_cancellations()
            return

        contents: dict[str, str] = {}
        for call_id, tool_name in pending.items():
            reported_name, outcome = self._tool_cancellations.pop(
                call_id,
                (tool_name, CancellationResult(CancellationStatus.UNKNOWN)),
            )
            display_name = reported_name or tool_name
            contents[call_id] = outcome.llm_text(display_name)
            self._cancellation_notifications.append((display_name, outcome))
        tool_messages = [
            ToolMessage(
                content=contents[call_id],
                tool_call_id=call_id,
                name=tool_name or None,
                status="error",
            )
            for call_id, tool_name in pending.items()
        ]
        await graph.aupdate_state(
            self._config(),
            {"messages": tool_messages},
            as_node="tools",
        )

        existing_results = {
            result.tool_use_id
            for message in conversation.history
            for result in message.tool_results
        }
        missing_results = [
            ToolResultBlock(call_id, contents[call_id], is_error=True)
            for call_id in pending
            if call_id not in existing_results
        ]
        for result in missing_results:
            conversation.add_tool_results_message(
                [result],
                message_id=f"tool-result:{result.tool_use_id}",
            )
        self._checkpoint_id = None
        self._conversation_cursors[id(conversation)] = len(conversation.history)

    def _report_tool_cancellation(
        self,
        tool_id: str,
        tool_name: str,
        outcome: CancellationResult,
    ) -> None:
        self._tool_cancellations.setdefault(tool_id, (tool_name, outcome))

    def _publish_unmatched_cancellations(self) -> None:
        self._cancellation_notifications.extend(self._tool_cancellations.values())
        self._tool_cancellations.clear()

    def take_cancellation_notifications(
        self,
    ) -> list[tuple[str, CancellationResult]]:
        notifications = list(self._cancellation_notifications)
        self._cancellation_notifications.clear()
        return notifications

    async def _run_graph(
        self, conversation: ConversationManager
    ) -> AsyncIterator[RuntimeEvent]:
        graph = await self._ensure_graph()
        await self.reconcile_interrupted_tool_calls(conversation)
        snapshot = await graph.aget_state(self._config())
        pending_interrupts = self._pending_snapshot_interrupts(snapshot)
        await self._run_lifecycle_hook_once("startup")
        await self._run_lifecycle_hook("session_start")
        for event in self._drain_hook_events():
            yield event
        evidence_recorder = await self._start_turn_evidence()
        turn_end_continuations = 0
        completion_check_used = False

        cursor = self._conversation_cursors.get(id(conversation), 0)
        pending = ConversationManager(history=list(conversation.history[cursor:]))
        deferred_history: list[Any] = []
        if pending_interrupts:
            # New frontend messages must not be inserted between the persisted
            # AI tool call and the ToolMessage produced when the old interrupt
            # resumes. Hold them until that interrupted graph run has finished.
            deferred_history = list(pending.history)
            if deferred_history:
                self._deferred_histories[id(conversation)] = deferred_history
                conversation.replace_history(list(conversation.history[:cursor]))
            resume_values: dict[str, Any] = {}
            for interrupt_id, payload in pending_interrupts:
                event = self._interrupt_event(payload)
                future = asyncio.get_running_loop().create_future()
                self._pending_responses[event.request_id] = future
                waiting_since = self._clock()
                try:
                    yield event
                    response = await future
                finally:
                    self._request_waited += self._clock() - waiting_since
                    self._pending_responses.pop(event.request_id, None)
                resume_values[interrupt_id] = self._normalize_response(response)
                answer = self._permission_answer(event, response)
                if answer is not None:
                    yield answer
            graph_input: Any = Command(resume=resume_values)
        else:
            cursor = self._conversation_cursors.get(id(conversation), 0)
            pending = ConversationManager(history=list(conversation.history[cursor:]))
            graph_input = {
                "messages": conversation_to_langchain_messages(pending),
                "model_call_count": 0,
                "request_tokens": 0,
            }
        turn = 1
        max_tokens_escalated = False
        output_recoveries = 0
        while True:
            translator = _StreamTranslator()
            # Memory citations stay in history for the memory pipeline but are
            # never shown to the user.
            citations = CitationFilter()
            interrupted: list[tuple[str, Mapping[str, Any]]] = []
            streamed_text = False
            model_stop_reason: str | None = None
            complete_input_tokens = 0
            complete_output_tokens = 0
            complete_usage_messages: set[int] = set()
            # "sync": a step's checkpoint is on disk before the next step starts,
            # so a tool never runs before the model call that requested it (and
            # its approval) is durable. The default "async" lost both when the
            # process died during a fast tool, and the call was approved and
            # executed a second time after /resume.
            async for part in graph.astream(
                graph_input,
                config=self._config(),
                stream_mode=["messages", "updates", "custom"],
                version="v2",
                durability="sync",
            ):
                if not isinstance(part, Mapping):
                    continue
                for hook_event in self._drain_hook_events():
                    yield hook_event
                if part.get("type") == "custom":
                    custom_event = part.get("data")
                    if isinstance(
                        custom_event,
                        (
                            CompactNotification,
                            ErrorEvent,
                            RetryEvent,
                            ToolActivityEvent,
                            PermissionDecisionEvent,
                            LoopGuardWarning,
                        ),
                    ):
                        if isinstance(custom_event, RetryEvent):
                            # The model call is starting over; drop what the
                            # broken attempt left half-assembled.
                            translator.discard_partial()
                            citations = CitationFilter()
                        yield custom_event
                    continue
                for stream_event in translator.accept(part):
                    if isinstance(stream_event, TextDelta):
                        streamed_text = True
                        visible = citations.feed(stream_event.text)
                        if visible:
                            yield StreamText(visible)
                    elif isinstance(stream_event, ThinkingDelta):
                        yield ThinkingText(stream_event.text)
                data = part.get("data")
                if isinstance(data, Mapping):
                    for model_update in node_updates(data.get("model")):
                        raw_messages = model_update.get("messages", [])
                        if isinstance(raw_messages, BaseMessage):
                            raw_messages = [raw_messages]
                        if replaces_history(raw_messages):
                            # A compaction restating the history around this
                            # call's answer; the answer itself came before it.
                            continue
                        for message in raw_messages:
                            if not isinstance(message, AIMessage):
                                continue
                            tail = citations.flush()
                            if tail:
                                yield StreamText(tail)
                            message_key = id(message)
                            if (
                                message.usage_metadata is not None
                                and message_key not in complete_usage_messages
                            ):
                                complete_usage_messages.add(message_key)
                                complete_input_tokens += int(
                                    message.usage_metadata.get("input_tokens", 0)
                                )
                                complete_output_tokens += int(
                                    message.usage_metadata.get("output_tokens", 0)
                                )
                                # The completed message carries the aggregated
                                # usage of exactly one model call, streamed or not.
                                yield ModelUsageEvent(
                                    *normalize_usage_metadata(message.usage_metadata),
                                    duration_ms=_model_duration_ms(message),
                                )
                            # 以最后一次模型调用为准：前一次调用的截断标记不能
                            # 延续到之后没有携带停止原因的响应上。
                            model_stop_reason = _stop_reason_from_metadata(
                                message.response_metadata
                            )
                            if (
                                not streamed_text
                                and isinstance(message.content, str)
                                and message.content
                            ):
                                visible = strip_citations(message.content)
                                if visible:
                                    yield StreamText(visible)
                            for call in message.tool_calls:
                                call_id = str(call.get("id", ""))
                                call_name = str(call.get("name", ""))
                                call_args = dict(call.get("args") or {})
                                self._remember_tool_call(call_id, call_name, call_args)
                                if evidence_recorder is not None:
                                    evidence_recorder.record_call(call_id, call_name, call_args)
                                yield ToolUseEvent(call_name, call_id, call_args)
                        streamed_text = False
                for result in _apply_update(part, conversation):
                    self._snapshot_for_recovery(
                        result.tool_call_id, result.output, result.is_error
                    )
                    if evidence_recorder is not None:
                        await evidence_recorder.record_result(
                            result.tool_call_id,
                            result.tool_name,
                            is_error=result.is_error,
                            executed=result.executed,
                            exit_code=result.exit_code,
                            outcome=result.outcome,
                        )
                    yield ToolResultEvent(
                        result.tool_call_id,
                        result.tool_name,
                        result.output,
                        result.is_error,
                        result.elapsed,
                        exit_code=result.exit_code,
                        outcome=result.outcome,
                        executed=result.executed,
                    )
                    yield TurnComplete(turn)
                    turn += 1
                if isinstance(data, Mapping) and "__interrupt__" in data:
                    for item in data["__interrupt__"]:
                        value = getattr(item, "value", None)
                        if isinstance(value, Mapping):
                            interrupted.append((str(getattr(item, "id", "")), value))

                # LangGraph has already checkpointed every message represented by
                # this stream part. Keep the frontend cursor aligned even if a
                # later model call in the same run fails or is cancelled.
                self._conversation_cursors[id(conversation)] = len(
                    conversation.history
                )

            tail = citations.flush()
            if tail:
                yield StreamText(tail)
            stop_reason = model_stop_reason or "end_turn"
            usage_anchor: tuple[int, int, int, int] | None = None
            for stream_event in translator.finish():
                if isinstance(stream_event, StreamEnd):
                    if model_stop_reason is None:
                        stop_reason = stream_event.stop_reason
                    input_tokens = stream_event.input_tokens
                    output_tokens = stream_event.output_tokens
                    if input_tokens == 0 and output_tokens == 0:
                        input_tokens = complete_input_tokens
                        output_tokens = complete_output_tokens
                    self.total_input_tokens += input_tokens
                    self.total_output_tokens += output_tokens
                    usage_anchor = (
                        input_tokens,
                        output_tokens,
                        stream_event.cache_read,
                        stream_event.cache_creation,
                    )
                    yield UsageEvent(self.total_input_tokens, self.total_output_tokens)
            if translator.last_usage is not None:
                usage = translator.last_usage
                usage_anchor = (
                    usage.input_tokens,
                    usage.output_tokens,
                    usage.cache_read,
                    usage.cache_creation,
                )
            if usage_anchor is not None:
                conversation.record_usage_anchor(*usage_anchor)

            if interrupted:
                resume_values = {}
                for interrupt_id, payload in interrupted:
                    event = self._interrupt_event(payload)
                    future = asyncio.get_running_loop().create_future()
                    self._pending_responses[event.request_id] = future
                    waiting_since = self._clock()
                    try:
                        yield event
                        response = await future
                    finally:
                        self._request_waited += self._clock() - waiting_since
                        self._pending_responses.pop(event.request_id, None)
                    resume_values[interrupt_id] = self._resume_value(response)
                    answer = self._permission_answer(event, response)
                    if answer is not None:
                        yield answer
                graph_input = Command(resume=resume_values)
                continue

            if stop_reason == "max_tokens":
                retry_reason: str | None = None
                if not max_tokens_escalated:
                    max_tokens_escalated = True
                    retry_reason = "max_tokens escalation"
                elif output_recoveries < MAX_OUTPUT_TOKENS_RECOVERIES:
                    output_recoveries += 1
                    retry_reason = (
                        "max_tokens recovery "
                        f"{output_recoveries}/{MAX_OUTPUT_TOKENS_RECOVERIES}"
                    )
                if retry_reason is not None:
                    continuation = OUTPUT_LIMIT_CONTINUATION
                    if output_recoveries:
                        continuation += " Break remaining work into smaller pieces."
                    conversation.add_user_message(continuation)
                    graph_input = {
                        "messages": conversation_to_langchain_messages(
                            ConversationManager(history=[conversation.history[-1]])
                        )
                    }
                    graph = await self._ensure_graph()
                    yield RetryEvent(retry_reason)
                    continue
            else:
                output_recoveries = 0

            if deferred_history:
                self._deferred_histories.pop(id(conversation), None)
                conversation.history.extend(deferred_history)
                graph_input = {
                    "messages": conversation_to_langchain_messages(
                        ConversationManager(history=list(deferred_history))
                    ),
                    "model_call_count": 0,
                    "request_tokens": 0,
                }
                deferred_history = []
                continue

            evidence = (
                await evidence_recorder.current() if evidence_recorder is not None else None
            )
            continuation = await self._turn_end(
                evidence,
                continuations=turn_end_continuations,
                completion_check_used=completion_check_used,
            )
            if continuation is not None:
                source, prompt = continuation
                turn_end_continuations += 1
                completion_check_used = completion_check_used or source == "completion_check"
                for event in self._drain_hook_events():
                    yield event
                if evidence is not None:
                    yield TurnEvidenceEvent(evidence, continued=True, reason=source)
                conversation.add_user_message(prompt)
                graph_input = {
                    "messages": conversation_to_langchain_messages(
                        ConversationManager(history=[conversation.history[-1]])
                    )
                }
                graph = await self._ensure_graph()
                continue

            self._checkpoint_id = None
            self._conversation_cursors[id(conversation)] = len(conversation.history)
            self._loop_count += 1
            await self._run_lifecycle_hook("session_end")
            for event in self._drain_hook_events():
                yield event
            if evidence_recorder is not None:
                current_turn_evidence.set(None)
            if evidence is not None:
                yield TurnEvidenceEvent(evidence)
            yield LoopComplete(turn)
            break

    def _record_unconfirmed(
        self, tool_name: str, arguments: Any, outcome: str | None, key: str | None
    ) -> None:
        """A recovered call with an unknown outcome must not be repeated silently.

        Its idempotency key is kept so a confirmed repeat carries it; a known
        outcome forgets the operation.
        """
        operations = getattr(self.permission_checker, "unconfirmed_operations", None)
        tool = self.registry.get(tool_name)
        if not isinstance(operations, UnconfirmedOperations) or tool is None:
            return
        try:
            operations.record(tool, dict(arguments or {}), outcome, key)
        except Exception:  # noqa: BLE001 - bookkeeping never blocks recovery
            log.warning("Could not record unconfirmed operation %s", tool_name, exc_info=True)

    async def _start_turn_evidence(self) -> TurnEvidenceRecorder | None:
        """Begin this turn's evidence record, unless completion checks are off."""
        if self.completion_check == "off" and not self.goal_store.should_continue:
            return None
        bash = self.registry.get("Bash")
        dialect = getattr(bash, "dialect", None)
        options: dict[str, Any] = {}
        if isinstance(dialect, ShellDialect):
            options["shell_dialect"] = dialect
        tasks = getattr(bash, "process_task_manager", None)
        if tasks is not None:
            # ProcessOutput reports the exit code of a command that kept running.
            def process_command(task_id: str) -> str | None:
                task = tasks.get(task_id)
                return task.command if task is not None else None

            options["process_commands"] = process_command
        recorder = TurnEvidenceRecorder(Path(self.work_dir), **options)
        await recorder.start()
        goal = self.goal_store.state
        if self._goal_running and goal is not None:
            recorder.inherit_unverified_changes(goal.pending_files)
        for tool_name in self._recovered_unknown_tools:
            recorder.record_recovered_unknown(tool_name)
        self._recovered_unknown_tools.clear()
        # Tools of this turn (TaskUpdate) attach the evidence to work they report done.
        current_turn_evidence.set(recorder)
        return recorder

    async def _turn_end(
        self,
        evidence: TurnEvidence | None,
        *,
        continuations: int,
        completion_check_used: bool,
    ) -> tuple[str, str] | None:
        """Run ``turn_end`` hooks; return ``(source, prompt)`` to keep the turn going.

        A hook may send the model back with its reason; with ``completion_check:
        require`` an unverified, failed or unconfirmed change does so once. At
        most ``MAX_TURN_END_CONTINUATIONS`` continuations happen per request.
        """
        blocked: tuple[str, str] | None = None
        engine = self.hook_engine
        run_turn_end = getattr(engine, "run_turn_end_hooks", None)
        if engine is not None and callable(run_turn_end):
            blocked = await run_turn_end(
                HookContext(
                    event_name="turn_end",
                    evidence=evidence.to_dict() if evidence is not None else None,
                    stop_hook_active=continuations > 0,
                )
            )
        else:
            await self._run_lifecycle_hook("turn_end")
        if continuations >= MAX_TURN_END_CONTINUATIONS:
            return None
        if blocked is not None:
            hook_id, reason = blocked
            return f"hook:{hook_id}", f"[turn_end hook '{hook_id}'] {reason}"
        if (
            self.completion_check == "require"
            and not completion_check_used
            and evidence is not None
            and not evidence.settled
            and self.permission_mode != PermissionMode.PLAN
        ):
            return "completion_check", evidence.continuation_prompt()
        return None

    def _restore_deferred_history(
        self, conversation: ConversationManager
    ) -> None:
        deferred_history = self._deferred_histories.pop(id(conversation), [])
        if deferred_history:
            conversation.history.extend(deferred_history)

    @staticmethod
    def _normalize_response(response: Any) -> Any:
        return getattr(response, "value", response)

    @classmethod
    def _resume_value(cls, response: Any) -> Any:
        """What the graph resumes with; stored in the checkpoint, so plain data."""
        choice, feedback = approval_choice(response)
        if approval_unattended(response):
            return {"response": choice, "unattended": True}
        if feedback.strip():
            return {"response": choice, "feedback": feedback.strip()}
        return cls._normalize_response(response)

    @classmethod
    def _permission_answer(
        cls, event: RuntimeEvent, response: Any
    ) -> PermissionResponseEvent | None:
        """Describe the user's answer to a tool approval for the trace."""
        if not isinstance(event, PermissionRequest):
            return None
        return PermissionResponseEvent(
            event.request_id, event.tool_name, str(cls._normalize_response(response))
        )

    @staticmethod
    def _interrupt_event(
        payload: Mapping[str, Any],
    ) -> PermissionRequest | AskUserEvent | PlanApprovalRequest:
        request_id = str(payload.get("request_id", ""))
        kind = payload.get("kind")
        if kind == "ask_user":
            questions = payload.get("questions", [])
            return AskUserEvent(
                request_id,
                list(questions) if isinstance(questions, list) else [],
            )
        if kind == "plan_approval":
            return PlanApprovalRequest(
                request_id,
                str(payload.get("plan_path", "")),
                str(payload.get("plan_content", "")),
            )
        return PermissionRequest(
            request_id=request_id,
            tool_name=str(payload.get("tool_name", "")),
            description=str(payload.get("description", "")),
            arguments=dict(payload.get("arguments") or {}),
            allow_session=bool(payload.get("allow_session", False)),
            allow_always=bool(payload.get("allow_always", True)),
            requested_at=(
                float(payload["requested_at"])
                if isinstance(payload.get("requested_at"), (int, float))
                else None
            ),
        )

    def submit_interrupt_response(self, request_id: str, response: Any) -> None:
        future = self._pending_responses.get(request_id)
        if future is None or future.done():
            raise ValueError(f"no pending interrupt request: {request_id}")
        future.set_result(response)

    def submit_plan_approval(
        self,
        request_id: str,
        permission_mode: PermissionMode | None,
        feedback: str = "",
    ) -> None:
        """Apply an approved execution mode and resume the interrupted graph.

        ``None`` keeps planning: plan mode stays active and ``feedback`` (may be
        empty) goes back to the model.
        """

        if permission_mode is PermissionMode.PLAN:
            raise ValueError("an approved plan cannot be executed in plan mode")
        future = self._pending_responses.get(request_id)
        if future is None or future.done():
            raise ValueError(f"no pending interrupt request: {request_id}")
        if permission_mode is None:
            future.set_result({"approved": False, "feedback": feedback.strip()})
            return
        self.set_permission_mode(permission_mode)
        self._active_permission_mode = permission_mode
        if self._active_permission_checker is not None:
            self._active_permission_checker.mode = permission_mode
            if permission_mode != PermissionMode.PLAN:
                self._active_permission_checker.plan_file_path = ""
        future.set_result(
            {
                "approved": True,
                "permission_mode": permission_mode.value,
            }
        )

    def _pending_snapshot_interrupts(
        self, snapshot: Any
    ) -> list[tuple[str, Mapping[str, Any]]]:
        next_nodes = tuple(getattr(snapshot, "next", ()) or ())
        interrupts = tuple(getattr(snapshot, "interrupts", ()) or ())
        if interrupts and not next_nodes:
            log.error(
                "Inconsistent LangGraph checkpoint for session %s: next=%r, "
                "interrupt_count=%d",
                self.session_id,
                next_nodes,
                len(interrupts),
            )
            raise RuntimeError(
                "会话恢复失败：检测到不完整的 LangGraph checkpoint；"
                "为避免破坏消息历史，未继续执行"
            )
        pending: list[tuple[str, Mapping[str, Any]]] = []
        for item in interrupts:
            value = getattr(item, "value", None)
            interrupt_id = str(getattr(item, "id", ""))
            if not interrupt_id or not isinstance(value, Mapping):
                log.error(
                    "Invalid LangGraph interrupt for session %s: "
                    "has_id=%s, payload_type=%s",
                    self.session_id,
                    bool(interrupt_id),
                    type(value).__name__,
                )
                raise RuntimeError(
                    "会话恢复失败：待处理审批数据不完整；"
                    "为避免破坏消息历史，未继续执行"
                )
            pending.append((interrupt_id, value))
        return pending

    async def has_pending_interrupt(self) -> bool:
        graph = await self._ensure_graph()
        snapshot = await graph.aget_state(self._config())
        return bool(self._pending_snapshot_interrupts(snapshot))

    async def run_to_completion(
        self,
        task: str,
        conversation: ConversationManager | None = None,
        event_callback: Callable[[dict[str, Any]], None] | None = None,
        event_sink: Callable[[RuntimeEvent], None] | None = None,
    ) -> str:
        conversation = conversation or ConversationManager()
        if task:
            conversation.add_user_message(task)
        text: list[str] = []
        async for event in self.run(conversation):
            if event_sink is not None:
                event_sink(event)
            if isinstance(event, StreamText):
                text.append(event.text)
                if event_callback:
                    event_callback({"type": "stream_text", "text": event.text})
            elif isinstance(event, ErrorEvent):
                raise RuntimeError(event.message)  # noqa: TRY004 - runtime failure
            elif isinstance(event, PermissionRequest):
                response = unattended_permission_answer(
                    PermissionMode(self.permission_mode)
                )
                self.submit_interrupt_response(event.request_id, response)
            elif isinstance(event, AskUserEvent):
                self.submit_interrupt_response(event.request_id, {})
            elif isinstance(event, PlanApprovalRequest):
                self.submit_interrupt_response(event.request_id, {"approved": False})
            elif isinstance(event, UsageEvent) and event_callback:
                event_callback(
                    {
                        "type": "usage",
                        "usage": {
                            "inputTokens": event.input_tokens,
                            "outputTokens": event.output_tokens,
                        },
                    }
                )
        if text:
            return "".join(text)
        state = await self.get_state()
        for message in reversed(state.get("messages", [])):
            if getattr(message, "type", "") == "ai":
                content = message.content
                return content if isinstance(content, str) else str(content)
        return ""

    async def get_state(self) -> Mapping[str, Any]:
        graph = await self._ensure_graph()
        snapshot = await graph.aget_state(self._config())
        return snapshot.values

    async def replace_session(
        self,
        session_id: str,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        if not session_id:
            raise ValueError("session_id must not be empty")
        # 切换前先把当前会话尚未落盘的快照写回它自己的目录。
        self._save_recovery_state()
        self._close_owned_journal()
        self._recovery_notices.clear()
        self._persist_recovery = True
        self.session_id = session_id
        self.session_dir = ensure_session_dir(self.work_dir, session_id)
        self.goal_store = GoalStore(self.session_dir / "goal.json")
        self.goal_store.pause("会话已恢复，请用 /goal resume 明确继续")
        self._steering.clear()
        self.total_input_tokens = max(input_tokens, 0)
        self.total_output_tokens = max(output_tokens, 0)
        self._loop_count = 0
        self._checkpoint_id = None
        self._conversation_cursors.clear()
        self._deferred_histories.clear()
        self._current_conversation = None
        self._conversation = None
        self._fork_conversation = None
        self.recovery_state = self._load_recovery_state()
        self._recovery_calls.clear()
        self._pending_skill_messages.clear()
        self._announced_plan_mode = False
        self._plan_path_cache = None
        self._memory_snapshot = None
        if self.permission_checker is not None:
            self.permission_checker.plan_file_path = ""
        self._graph = None
        self._graph_signature = None

    async def clear_session(self) -> None:
        self.goal_store.clear()
        self._steering.clear()
        checkpointer = await self._ensure_checkpointer()
        delete = getattr(checkpointer, "adelete_thread", None)
        if callable(delete):
            await cast(Callable[[str], Awaitable[Any]], delete)(self.session_id)
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self._checkpoint_id = None
        self._conversation_cursors.clear()

    async def delete_session(self, session_id: str) -> bool:
        checkpointer = await self._ensure_checkpointer()
        delete = getattr(checkpointer, "adelete_thread", None)
        if not callable(delete):
            return False
        await cast(Callable[[str], Awaitable[Any]], delete)(session_id)
        cleanup_tool_results(ensure_session_dir(self.work_dir, session_id))
        return True

    async def has_session(self, session_id: str) -> bool:
        graph = await self._ensure_graph()
        snapshot = await graph.aget_state(
            {
                "configurable": {"thread_id": session_id},
                "recursion_limit": self._graph_recursion_limit(),
            }
        )
        return bool(snapshot.values.get("messages"))

    async def restore_conversation(self) -> ConversationManager:
        self._open_journal_quietly()
        await self._reconcile_interrupted_tool_calls()
        state = await self.get_state()
        conversation, _ = langchain_messages_to_conversation(
            state.get("messages", [])
        )
        self._conversation_cursors[id(conversation)] = len(conversation.history)
        return conversation

    async def rewind_conversation(
        self, conversation: ConversationManager, message_index: int
    ) -> None:
        """Replace the active checkpoint head and frontend projection together."""

        if not 0 <= message_index <= len(conversation.history):
            raise ValueError("message_index is outside the conversation history")
        history = list(conversation.history[:message_index])
        graph = await self._ensure_graph()
        snapshot = await graph.aget_state(self._config())
        original = list(snapshot.values.get("messages", []))
        replacement = None
        if message_index < len(conversation.history):
            replacement = rewound_graph_messages(
                original, conversation.history[message_index].message_id
            )
        if replacement is None:
            replacement = conversation_to_langchain_messages(
                ConversationManager(history=list(history))
            )
        await self._write_checkpoint_messages(replacement)
        # The cut may have removed the latest Plan mode notice.
        self._announced_plan_mode = announced_plan_mode(replacement)
        trace = self.trace if isinstance(self.trace, AgentTrace) else None
        if trace is not None:
            trace.rewind(dropped_messages=len(conversation.history) - message_index)
        conversation.replace_history(history)
        self._conversation_cursors[id(conversation)] = len(history)

    async def _replace_checkpoint_history(
        self,
        history: list[Any],
        *,
        original: Sequence[BaseMessage] = (),
        kept: int = 0,
    ) -> None:
        await self._write_checkpoint_messages(
            compacted_graph_messages(
                original, ConversationManager(history=list(history)), kept=kept
            )
        )

    async def _write_checkpoint_messages(self, messages: list[BaseMessage]) -> None:
        graph = await self._ensure_graph()
        await graph.aupdate_state(
            self._config(),
            {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *messages]},
        )
        self._checkpoint_id = None

    async def manual_compact(
        self, conversation: ConversationManager, focus: str = ""
    ) -> CompactNotification | ErrorEvent:
        if self.model is None:
            return ErrorEvent("压缩失败：当前运行时没有模型")
        result = await auto_compact(
            conversation,
            self.model,
            self.context_window,
            self.session_dir,
            protocol=self.protocol,
            manual=True,
            breaker=self.compact_breaker,
            recovery=self.recovery_state,
            compact_ratio=self.compact_ratio,
            tool_schemas=cast(
                list[Mapping[str, Any]],
                self.registry.get_all_schemas(self.protocol),
            ),
            focus=focus,
        )
        if not isinstance(result, CompactEvent):
            return ErrorEvent(result or "压缩失败：对话历史为空")
        graph = await self._ensure_graph()
        snapshot = await graph.aget_state(self._config())
        await self._replace_checkpoint_history(
            list(conversation.history),
            original=list(snapshot.values.get("messages", [])),
            kept=len(result.boundary.keep) if result.boundary is not None else 0,
        )
        # The next model call re-announces Plan mode if the summary absorbed it.
        self._announced_plan_mode = False
        self._conversation_cursors[id(conversation)] = len(conversation.history)
        notification = CompactNotification(
            result.before_tokens,
            f"上下文已压缩（压缩前 {result.before_tokens:,} tokens）",
            result.boundary,
            after_tokens=result.after_tokens,
            trigger="manual",
            transcript_path=result.transcript_path,
        )
        # /compact 不经过 run()，在这里单独记入执行追踪。
        self._trace_event(self.trace if isinstance(self.trace, AgentTrace) else None, notification)
        return notification

    async def _compact_before_model(
        self, messages: Sequence[BaseMessage], *, force: bool = False
    ) -> ModelCompaction | None:
        """Compact ``messages`` when they near the context window.

        ``force`` compacts regardless of the estimate: the provider has just
        rejected the request as larger than its context window.
        """
        if self.model is None:
            return None
        conversation, _ = langchain_messages_to_conversation(messages)
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if not isinstance(message, AIMessage) or not message.usage_metadata:
                continue
            usage = message.usage_metadata
            total_tokens = int(usage.get("total_tokens", 0) or 0)
            if total_tokens <= 0:
                total_tokens = int(usage.get("input_tokens", 0) or 0) + int(
                    usage.get("output_tokens", 0) or 0
                )
            if total_tokens > 0:
                anchored, _ = langchain_messages_to_conversation(messages[: index + 1])
                conversation.baseline_tokens = total_tokens
                conversation.last_input_tokens = total_tokens
                conversation.anchor_count = len(anchored.history)
            break
        result = await auto_compact(
            conversation,
            self.model,
            self.context_window,
            self.session_dir,
            protocol=self.protocol,
            manual=force,
            breaker=self.compact_breaker,
            recovery=self.recovery_state,
            compact_ratio=self.compact_ratio,
            tool_schemas=cast(
                list[Mapping[str, Any]],
                self.registry.get_all_schemas(self.protocol),
            ),
        )
        if isinstance(result, CompactEvent):
            kept = len(result.boundary.keep) if result.boundary is not None else 0
            replacement = self._after_compaction(
                compacted_graph_messages(messages, conversation, kept=kept)
            )
            reason = "模型报告超出上下文窗口，" if force else ""
            return ModelCompaction(
                messages=replacement,
                event=CompactNotification(
                    result.before_tokens,
                    f"{reason}上下文已压缩（压缩前 {result.before_tokens:,} tokens）",
                    result.boundary,
                    after_tokens=result.after_tokens,
                    trigger="overflow" if force else "auto",
                    transcript_path=result.transcript_path,
                ),
            )
        if isinstance(result, str):
            return ModelCompaction(messages=None, event=ErrorEvent(result))
        return None

    def set_work_dir(self, work_dir: str) -> None:
        resolved = str(Path(work_dir).expanduser().resolve())
        changed = resolved != self.work_dir
        loaded_hooks = None
        if (
            changed
            and self.hook_engine is not None
            and getattr(self.hook_engine, "authorization_required", False)
            and hasattr(self.hook_engine, "replace_hooks")
        ):
            loaded_hooks = load_project_hooks(resolved)
        if self.permission_checker is not None:
            self.permission_checker.set_project_root(resolved)
        self.work_dir = resolved
        self.session_dir = ensure_session_dir(
            resolved, getattr(self, "session_id", None)
        )
        if changed:
            self.goal_store = GoalStore(self.session_dir / "goal.json")
        if self.hook_engine is not None:
            if loaded_hooks is not None:
                self.hook_engine.replace_hooks(loaded_hooks, project_root=resolved)
            else:
                self.hook_engine.set_project_root(resolved)
        if changed:
            self._startup_hook_ran = False
            self._graph_signature = None
            self._plan_path_cache = None
            if self.permission_checker is not None:
                self.permission_checker.plan_file_path = ""
        self._sync_execution_boundary()

    def set_permission_mode(self, mode: PermissionMode) -> None:
        # Validate before changing any agent, permission or Hook state.
        if isinstance(self.permission_checker, PermissionChecker):
            self.permission_checker.validate_mode(mode)
            from birdcode.permissions.child_policy import permission_mode_widens
            from birdcode.teams.manager import TeamManager

            team_manager = getattr(self, "_team_manager", None)
            if (
                mode != self.permission_mode
                and permission_mode_widens(mode, self.permission_mode)
                and isinstance(team_manager, TeamManager)
                and team_manager.has_live_panes()
            ):
                raise ValueError("请先停止独立终端中的子 Agent，再降低父 Agent 权限")
            engine = self.permission_checker.rule_engine
            baseline = getattr(self, "_full_access_rule_snapshot", None)
            if self.permission_mode is PermissionMode.BYPASS and mode is not PermissionMode.BYPASS and baseline is not None:
                current = engine.snapshot_sources()
                if current != baseline:
                    self._pending_rule_review = current
                    raise PermissionRulesChangedError(
                        "Full Access 期间权限规则发生变化，请检查后确认：\n" + engine.source_diff(baseline, current)
                    )
        if self.permission_checker is not None and self.permission_checker.sandbox_manager is not None:
            self.permission_checker.sandbox_manager.policy_for(mode, workspace_root=self.work_dir)
        if isinstance(self.permission_checker, PermissionChecker):
            if mode is PermissionMode.BYPASS:
                if self.permission_mode is not PermissionMode.BYPASS:
                    self._full_access_rule_snapshot = self.permission_checker.rule_engine.snapshot_sources()
            else:
                self._full_access_rule_snapshot = None
            self._pending_rule_review = None
        self.permission_mode = mode
        if self.permission_checker is not None:
            self.permission_checker.mode = mode
        if self.hook_engine is not None:
            self.hook_engine.set_permission_mode(mode)
        if self.permission_checker is not None and mode != PermissionMode.PLAN:
            self.permission_checker.plan_file_path = ""
        self._sync_execution_boundary()

    def accept_permission_rule_changes(self) -> None:
        checker = self.permission_checker
        pending = getattr(self, "_pending_rule_review", None)
        if checker is None or pending is None:
            raise ValueError("请先尝试切换模式，查看权限规则差异")
        if checker.rule_engine.snapshot_sources() != pending:
            raise ValueError("权限规则再次变化，请重新查看差异后确认")
        checker.rule_engine._load_tiers()
        self._full_access_rule_snapshot = pending

    def _sync_execution_boundary(self) -> None:
        policy = None
        if (
            self.permission_checker is not None
            and self.permission_checker.sandbox_manager is not None
        ):
            policy = self.permission_checker.sandbox_manager.policy_for(
                self.permission_mode, workspace_root=self.work_dir
            )
        if self.hook_engine is not None:
            self.hook_engine.set_execution_boundary(
                working_directory=self.work_dir, sandbox_policy=policy
            )
        if self.execution_boundary_changed is not None:
            self.execution_boundary_changed(self.work_dir, self.permission_mode)

    def activate_skill(self, name: str, prompt_body: str) -> None:
        """Append the skill's instructions before the next model call."""
        self._pending_skill_messages.append(
            f'<skill_content name="{name}">\n{prompt_body}\n</skill_content>'
        )
        recovery = getattr(self, "recovery_state", None)
        if recovery is not None:
            recovery.record_skill_invocation(name, prompt_body)

    def clear_active_skills(self) -> None:
        self._pending_skill_messages.clear()

    def set_skill_catalog_source(
        self, source: Callable[[], Iterable[tuple[str, str]]]
    ) -> None:
        """List Skills from ``source``: its current entries go into the system
        prompt, and later changes are announced before the next model call."""
        self._skill_catalog_source = source
        self._prompt_skill_lines = skill_catalog_lines(source())
        self._skill_catalog = skill_catalog_section(self._prompt_skill_lines)
        self._graph_signature = None

    def _skill_catalog_update(
        self, history: Sequence[BaseMessage]
    ) -> HumanMessage | None:
        """A notice with the current Skill list if it differs from the last one
        the model saw in ``history``."""
        source = self._skill_catalog_source
        if source is None:
            return None
        try:
            current = skill_catalog_lines(source())
        except Exception:  # noqa: BLE001 - a broken Skill file must not stop the call
            log.warning("Could not read the current Skill list", exc_info=True)
            return None
        if announced_skill_catalog(history, self._prompt_skill_lines) == current:
            return None
        return skill_catalog_notice(current)

    def set_agent_catalog(
        self,
        catalog: str,
        catalog_list: list[tuple[str, str]] | None = None,
    ) -> None:
        self._agent_catalog = catalog
        if catalog_list is not None:
            self._agent_catalog_list = catalog_list
        self._graph_signature = None

    def _get_plan_path(self) -> Path:
        if self._plan_path_cache is None:
            root = absolute_path(self.work_dir)
            plans_dir = root / ".birdcode" / "plans"
            ensure_secure_directory(plans_dir, root=root)
            self._plan_path_cache = plans_dir / f"plan-{self.session_id}.md"
        if self.permission_checker is not None:
            self.permission_checker.plan_file_path = str(self._plan_path_cache)
        return self._plan_path_cache

    async def _authorize_hooks(
        self, *, interactive: bool
    ) -> AsyncIterator[PermissionRequest]:
        if self.hook_engine is None:
            return
        for hook in self.hook_engine.pending_authorizations():
            if self.permission_mode == PermissionMode.DONT_ASK:
                continue
            if not interactive:
                self.hook_engine.deny_for_session(hook.id)
                continue
            action = hook.action
            detail = action.command or action.message or action.url or action.type
            request_id = f"hook-{hook.id}-{uuid.uuid4().hex[:8]}"
            event = PermissionRequest(
                request_id,
                "Hook",
                f"Hook '{hook.id}' ({hook.event}): {detail}",
                {},
                allow_session=True,
                allow_always=True,
            )
            future = asyncio.get_running_loop().create_future()
            self._pending_responses[request_id] = future
            try:
                yield event
                response = self._normalize_response(await future)
            finally:
                self._pending_responses.pop(request_id, None)
            if response in {"allow", "allow_session", "allow_always"}:
                self.hook_engine.allow_for_session(hook.id)
                if response == "allow_always":
                    self.hook_engine.persist_allow(hook)
            else:
                self.hook_engine.deny_for_session(hook.id)

    async def _run_lifecycle_hook_once(self, event: str) -> None:
        if self._startup_hook_ran:
            return
        await self._run_lifecycle_hook(event)
        self._startup_hook_ran = True

    async def _run_lifecycle_hook(self, event: str) -> None:
        if self.hook_engine is None:
            return
        await self.hook_engine.run_hooks(event, HookContext(event_name=event))

    def _drain_hook_events(self) -> list[HookEvent]:
        if self.hook_engine is None:
            return []
        return [
            HookEvent(
                hook_id=notification.hook_id,
                event=notification.event,
                output=notification.output,
                success=notification.success,
            )
            for notification in self.hook_engine.drain_notifications()
        ]

    def _plan_mode_message(self, active: bool) -> HumanMessage:
        text = (
            build_plan_mode_reminder(str(self._get_plan_path()))
            if active
            else PLAN_MODE_EXIT_NOTICE
        )
        return HumanMessage(
            content=f"<system-reminder>\n{text}\n</system-reminder>",
            additional_kwargs={
                RUNTIME_NOTIFICATION_MESSAGE_KEY: True,
                PLAN_MODE_MESSAGE_KEY: active,
            },
        )

    def _after_compaction(self, replacement: list[BaseMessage]) -> list[BaseMessage]:
        # The summary may have absorbed the Plan mode announcement.
        if self.plan_mode:
            replacement = [*replacement, self._plan_mode_message(True)]
            self._announced_plan_mode = True
        if self.goal_store.should_continue:
            replacement = [*replacement, HumanMessage(content=self.goal_store.reminder(),
                additional_kwargs={RUNTIME_NOTIFICATION_MESSAGE_KEY: True})]
            self._goal_notice_sent = True
        # Or the latest Skill list notice.
        catalog = self._skill_catalog_update(replacement)
        if catalog is not None:
            replacement = [*replacement, catalog]
        return replacement

    def _team_handoff_reason(self) -> str:
        """Non-empty when this agent leads a team that only has to be waited on."""
        manager = getattr(self, "_team_manager", None)
        reason = getattr(manager, "lead_handoff_reason", None)
        if not callable(reason):
            return ""
        return str(reason(self.agent_id) or "")

    def _drain_model_notifications(
        self, history: Sequence[BaseMessage] = ()
    ) -> list[BaseMessage]:
        goal = self.goal_store.state
        if self._goal_running and goal is not None and goal.status == "budget_exhausted":
            raise RequestBudgetExceeded("tokens", "会话目标已达到用户设置的 token 预算")
        messages: list[BaseMessage] = list(self._steering)
        self._steering.clear()
        message_metadata = {RUNTIME_NOTIFICATION_MESSAGE_KEY: True}
        reminder = self.goal_store.reminder()
        if reminder and not self._goal_notice_sent:
            messages.append(HumanMessage(content=reminder, additional_kwargs=message_metadata))
            self._goal_notice_sent = True
        plan_mode = self.plan_mode
        if plan_mode != self._announced_plan_mode:
            messages.append(self._plan_mode_message(plan_mode))
            self._announced_plan_mode = plan_mode
        catalog = self._skill_catalog_update(history)
        if catalog is not None:
            messages.append(catalog)
        messages.extend(self._nested_instruction_messages(history))
        skills, self._pending_skill_messages = self._pending_skill_messages, []
        messages.extend(
            HumanMessage(content=skill, additional_kwargs=message_metadata)
            for skill in skills
        )
        if self.team_name and self._team_manager is not None:
            mailbox = self._team_manager.get_mailbox(self.team_name)
            if mailbox is not None:
                with consume_messages(mailbox, self.agent_id) as batch:
                    messages.extend(
                        HumanMessage(
                            content=(
                                f"[{message.message_type} from {message.from_agent}] "
                                f"{message.content}"
                            ),
                            additional_kwargs=message_metadata,
                        )
                        for message in batch
                    )
        if self.notification_fn:
            messages.extend(
                HumanMessage(
                    content=f"<system-reminder>\n{note}\n</system-reminder>",
                    additional_kwargs=message_metadata,
                )
                for note in self.notification_fn()
            )
        return messages

    async def _begin_history_request(self, conversation: ConversationManager) -> None:
        begin = getattr(self.file_history, "begin_request", None)
        if not callable(begin):
            return
        await self._ensure_history_scope()
        index = next(
            (
                i
                for i in range(len(conversation.history) - 1, -1, -1)
                if conversation.history[i].role == "user"
            ),
            len(conversation.history),
        )
        text = (
            str(conversation.history[index].content)[:120]
            if index < len(conversation.history)
            else "request"
        )
        result = begin(index, text)
        if inspect.isawaitable(result):
            await result

    async def _finish_history_request(self, conversation: ConversationManager) -> None:
        snapshot = getattr(self.file_history, "make_snapshot", None)
        if not callable(snapshot):
            return
        await self._ensure_history_scope()
        result = snapshot(len(conversation.history), "request completed or interrupted")
        if inspect.isawaitable(result):
            await result

    async def _ensure_history_scope(self) -> None:
        if (
            self.file_history is None
            or getattr(self.file_history, "_worker", None) is None
        ):
            return
        context = self._execution_scope_context
        if context is None and self.permission_checker is not None:
            build_context = getattr(self.permission_checker, "execution_context", None)
            if not callable(build_context):
                build_context = getattr(
                    self.permission_checker, "_execution_context", None
                )
            if callable(build_context):
                context = replace(
                    cast(ToolExecutionContext, build_context()),
                    execution_scope_id=self.execution_scope_id,
                )
        await self.ensure_execution_scope(context)

    def _file_worker(self) -> Any | None:
        for tool in self.registry.list_tools():
            worker = getattr(tool, "_file_worker", None)
            if worker is not None and callable(getattr(worker, "create_scope", None)):
                return worker
        return None

    async def ensure_execution_scope(
        self,
        context: ToolExecutionContext | None,
        *,
        parent_scope_id: str | None = None,
        history_parent_scope_id: str | None = None,
        task_id: str | None = None,
        allow_missing_context: bool = False,
    ) -> str:
        worker = self._file_worker()
        if worker is None:
            return self.execution_scope_id
        async with self._execution_scope_lock:
            if self._execution_scope_closed:
                raise RuntimeError("execution scope is closed")
            if self._execution_scope_created:
                if (
                    parent_scope_id is not None
                    and parent_scope_id != self._execution_scope_parent_id
                ):
                    raise RuntimeError("execution scope parent cannot change")
                if (
                    history_parent_scope_id is not None
                    and history_parent_scope_id
                    != self._execution_scope_history_parent_id
                ):
                    raise RuntimeError("execution scope history parent cannot change")
                return self.execution_scope_id
            if context is None:
                if allow_missing_context:
                    return self.execution_scope_id
                raise RuntimeError("file worker scope requires an authorized context")
            kwargs = {
                "scope_id": self.execution_scope_id,
                "parent_scope_id": parent_scope_id,
                "history_parent_scope_id": history_parent_scope_id,
                "task_id": task_id,
            }
            try:
                created = await worker.create_scope(context, **kwargs)
            except TypeError:
                created = await worker.create_scope(
                    context,
                    scope_id=self.execution_scope_id,
                    parent_scope_id=parent_scope_id,
                )
            if created != self.execution_scope_id:
                raise RuntimeError("file worker returned an invalid execution scope")
            self._execution_scope_created = True
            self._execution_scope_parent_id = parent_scope_id
            self._execution_scope_history_parent_id = history_parent_scope_id
            self._execution_scope_context = context
            return self.execution_scope_id

    async def close_execution_scope(
        self,
        status: str = "completed",
        context: ToolExecutionContext | None = None,
    ) -> None:
        worker = self._file_worker()
        if (
            worker is not None
            and self._execution_scope_created
            and not self._execution_scope_closed
        ):
            close_context = context or self._execution_scope_context
            if close_context is not None:
                try:
                    await worker.close_scope(
                        self.execution_scope_id, close_context, status=status
                    )
                except TypeError:
                    await worker.close_scope(self.execution_scope_id, close_context)
        self._execution_scope_closed = True
        owned = self._owned_file_worker
        self._owned_file_worker = None
        if owned is not None and callable(getattr(owned, "close", None)):
            result = owned.close()
            if inspect.isawaitable(result):
                await result

    async def close(self, status: str = "completed") -> None:
        if self._closed:
            return
        self._closed = True
        try:
            await asyncio.wait_for(
                self.close_execution_scope(status), timeout=5.0
            )
        except TimeoutError:
            log.warning("Timed out closing the agent execution scope")
        await self._run_lifecycle_hook("shutdown")
        self._close_owned_journal()
        if self._checkpoint_connection is not None:
            try:
                await asyncio.wait_for(
                    self._checkpoint_connection.close(), timeout=5.0
                )
            except TimeoutError:
                log.warning("Timed out closing the checkpoint connection")
            self._checkpoint_connection = None


__all__ = ["LangChainRuntimeAgent"]
