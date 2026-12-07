from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langchain.agents.middleware import AgentState

RUNTIME_NOTIFICATION_MESSAGE_KEY = "birdcode_runtime_notification"
# Set on Plan mode notices: True when entering, False when leaving.
PLAN_MODE_MESSAGE_KEY = "birdcode_plan_mode"
# Set on Skill list notices: the complete list the notice announced.
SKILL_CATALOG_MESSAGE_KEY = "birdcode_skill_catalog"


class ToolExecutionEvent(TypedDict):
    """Checkpoint-safe summary of one BirdCode tool execution."""

    tool_call_id: str
    tool_name: str
    output_preview: str
    is_error: bool
    elapsed: float
    phase: Literal["rejected", "completed"]


class PreparedToolCall(TypedDict):
    """Checkpoint-safe result of validation, Hooks, and policy evaluation."""

    tool_call_id: str
    internal_call_id: NotRequired[str]
    call_index: NotRequired[int]
    tool_name: str
    arguments: dict[str, Any]
    status: Literal["ready", "approval", "input", "plan", "rejected"]
    reason: str
    description: str
    allow_session: bool
    allow_always: bool
    input_payload: dict[str, Any]
    batch_index: int
    execution_context: dict[str, Any] | None
    # Set for approvals: when the request was made and, for a push, the commit.
    approval_binding: NotRequired[dict[str, Any]]


class BirdCodeState(AgentState[Any]):
    """Persistent state owned by the LangGraph runtime."""

    model_call_count: int
    # Tokens of this request's model calls, cache reads at a tenth.
    request_tokens: int
    tool_events: Annotated[list[ToolExecutionEvent], operator.add]
    prepared_calls: dict[str, PreparedToolCall]
    prepared_batch_id: str
    interrupt_responses: dict[str, Any]
