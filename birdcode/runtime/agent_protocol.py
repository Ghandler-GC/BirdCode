"""Frontend boundary implemented by the LangChain runtime."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from typing import Any, Protocol

from birdcode.conversation import ConversationManager
from birdcode.permissions import PermissionMode
from birdcode.runtime.events import RuntimeEvent


class RuntimeAgent(Protocol):
    model: Any
    registry: Any
    protocol: str
    session_id: str
    work_dir: str
    max_iterations: int | None
    permission_checker: Any
    context_window: int
    hook_engine: Any
    task_supervisor: Any
    recovery_state: Any
    agent_id: str
    parent_id: str | None
    trace_id: str | None
    team_name: str
    coordinator_mode: bool
    file_history: Any
    execution_scope_id: str
    _team_manager: Any
    _current_conversation: ConversationManager | None
    _conversation: ConversationManager | None
    _fork_conversation: ConversationManager | None
    _owned_file_worker: Any
    total_input_tokens: int
    total_output_tokens: int

    @property
    def permission_mode(self) -> PermissionMode: ...

    def run(
        self, conversation: ConversationManager
    ) -> AsyncIterator[RuntimeEvent]: ...

    async def run_to_completion(
        self,
        task: str,
        conversation: ConversationManager | None = None,
        event_callback: Callable[[dict[str, Any]], None] | None = None,
        event_sink: Callable[[RuntimeEvent], None] | None = None,
    ) -> str: ...

    def steer(self, text: str) -> None: ...

    def submit_interrupt_response(
        self, request_id: str, response: Any
    ) -> None: ...

    def submit_plan_approval(
        self,
        request_id: str,
        permission_mode: PermissionMode | None,
    ) -> None: ...

    async def manual_compact(
        self, conversation: ConversationManager, focus: str = ""
    ) -> Any: ...

    def set_work_dir(self, work_dir: str) -> None: ...

    def set_permission_mode(self, mode: PermissionMode) -> None: ...

    def set_skill_catalog_source(
        self, source: Callable[[], Iterable[tuple[str, str]]]
    ) -> None: ...

    def set_agent_catalog(
        self,
        catalog: str,
        catalog_list: list[tuple[str, str]] | None = None,
    ) -> None: ...

    async def replace_session(
        self,
        session_id: str,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None: ...

    async def clear_session(self) -> None: ...

    async def delete_session(self, session_id: str) -> bool: ...

    async def has_session(self, session_id: str) -> bool: ...

    async def has_pending_interrupt(self) -> bool: ...

    async def restore_conversation(self) -> ConversationManager: ...

    async def rewind_conversation(
        self, conversation: ConversationManager, message_index: int
    ) -> None: ...

    async def get_state(self) -> Mapping[str, Any]: ...

    def activate_skill(self, name: str, prompt_body: str) -> None: ...

    async def ensure_execution_scope(
        self,
        context: Any,
        *,
        parent_scope_id: str | None = None,
        history_parent_scope_id: str | None = None,
        task_id: str | None = None,
        allow_missing_context: bool = False,
    ) -> str: ...

    async def close_execution_scope(
        self, status: str = "completed", context: Any = None
    ) -> None: ...

    async def close(self, status: str = "completed") -> None: ...


__all__ = ["RuntimeAgent"]
