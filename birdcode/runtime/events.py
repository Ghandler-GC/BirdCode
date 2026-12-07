"""UI-facing events emitted by the BirdCode runtime.

These values are transport objects only.  LangGraph checkpoints persist the
interrupt payload and graph state; asyncio primitives deliberately never cross
this boundary.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, TypeAlias

from birdcode.context import CompactBoundary

if TYPE_CHECKING:
    from birdcode.runtime.turn_evidence import TurnEvidence


@dataclass(frozen=True)
class StreamText:
    text: str


@dataclass(frozen=True)
class ThinkingText:
    text: str


@dataclass(frozen=True)
class RetryEvent:
    reason: str
    wait: float = 0.0


@dataclass(frozen=True)
class LoopGuardWarning:
    """The loop guard appended a reminder: ``kind`` is repeat, failure, cycle or tool_calls."""

    kind: str
    tool_name: str
    count: int
    threshold: int


_LOOP_GUARD_LABELS = {
    "repeat": "重复调用",
    "failure": "同样的失败",
    "cycle": "调用循环",
    "tool_calls": "工具调用较多",
}


def loop_guard_notice(event: LoopGuardWarning) -> str:
    """One line for the user: what the loop guard noticed and reminded."""

    label = _LOOP_GUARD_LABELS.get(event.kind, event.kind)
    subject = f" {event.tool_name}" if event.tool_name else ""
    return f"循环防护：{label}{subject}（{event.count} 次），已提醒模型换个做法"


@dataclass(frozen=True)
class StuckReport:
    """A request was stopped; ``reason`` is model_calls, loop, time or tokens."""

    reason: str
    report: str
    model_calls: int
    tool_calls: int
    elapsed_s: float
    tokens: int


@dataclass(frozen=True)
class ToolUseEvent:
    tool_name: str
    tool_id: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolActivityEvent:
    tool_id: str
    message: str = ""


@dataclass(frozen=True)
class ToolResultEvent:
    tool_id: str
    tool_name: str
    output: str
    is_error: bool
    elapsed: float
    exit_code: int | None = None
    # "unknown" when the tool could not tell whether it finished.
    outcome: str | None = None
    # False when the call was refused or never ran.
    executed: bool = True


@dataclass(frozen=True)
class TurnComplete:
    turn: int


@dataclass(frozen=True)
class LoopComplete:
    total_turns: int


@dataclass(frozen=True)
class TurnEvidenceEvent:
    """What the turn changed and how it was checked, built by the runtime.

    ``continued`` is set when the turn did not end here: the completion check
    or a ``turn_end`` hook sent the model back with ``reason``.
    """

    evidence: TurnEvidence
    continued: bool = False
    reason: str = ""


@dataclass(frozen=True)
class GoalEvent:
    status: str
    message: str


@dataclass(frozen=True)
class UsageEvent:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class ModelUsageEvent:
    """Usage of one model call.

    ``input_tokens`` excludes cached prompt tokens, as elsewhere in BirdCode, so
    the full prompt is ``input_tokens + cache_read + cache_creation``.
    """

    input_tokens: int
    output_tokens: int
    cache_read: int = 0
    cache_creation: int = 0
    # Wall time of the model call, including automatic retries inside it.
    duration_ms: int = 0


@dataclass(frozen=True)
class ErrorEvent:
    message: str


@dataclass(frozen=True)
class CompactNotification:
    before_tokens: int
    message: str
    boundary: CompactBoundary | None = None
    after_tokens: int = 0
    # "auto" before a model call, "manual" for /compact, "overflow" after the
    # provider rejected a request as larger than its context window.
    trigger: str = "auto"
    transcript_path: str = ""


@dataclass(frozen=True)
class PermissionDecisionEvent:
    """Outcome of a permission check for one tool call.

    ``stage`` is ``"check"`` for the decision made when the call is prepared and
    ``"recheck"`` when revalidation right before execution blocks it.
    """

    tool_id: str
    tool_name: str
    effect: str
    reason: str
    stage: str = "check"


@dataclass(frozen=True)
class PermissionResponseEvent:
    """The user's answer to a :class:`PermissionRequest`."""

    request_id: str
    tool_name: str
    response: str


@dataclass(frozen=True)
class HookEvent:
    hook_id: str
    event: str
    output: str
    success: bool


class PermissionResponse(Enum):
    ALLOW = "allow"
    ALLOW_SESSION = "allow_session"
    DENY = "deny"
    ALLOW_ALWAYS = "allow_always"


@dataclass(frozen=True)
class PermissionAnswer:
    """An approval answer with the user's own words, e.g. why they rejected it.

    ``value`` matches :class:`PermissionResponse`, so code that only needs the
    choice reads it the same way.
    """

    response: PermissionResponse
    feedback: str = ""
    # Answered by BirdCode because no one can be asked (a -p run, a background
    # agent, a forked skill), not by the user.
    unattended: bool = False

    @property
    def value(self) -> str:
        return self.response.value


def approval_choice(response: Any) -> tuple[Any, str]:
    """The choice and the user's feedback of an approval answer.

    Accepts a :class:`PermissionResponse`, a :class:`PermissionAnswer`, a plain
    value, or the ``{"response", "feedback"}`` mapping a checkpoint stores.
    """
    if isinstance(response, Mapping):
        feedback = response.get("feedback")
        return response.get("response"), feedback if isinstance(feedback, str) else ""
    feedback = getattr(response, "feedback", "")
    return getattr(response, "value", response), feedback if isinstance(feedback, str) else ""


UNATTENDED_DENIAL = (
    "Permission denied: this call needs approval, but no one can approve it in this "
    "run (a non-interactive run or a background agent), so it was not executed. Do "
    "not retry it; do the work another way, or report that it needs approval."
)


def approval_unattended(response: Any) -> bool:
    """Whether BirdCode answered the approval itself because no one could be asked."""
    if isinstance(response, Mapping):
        return response.get("unattended") is True
    return getattr(response, "unattended", False) is True


def denial_message(response: Any, default: str) -> str:
    """The tool result for a call whose approval was not granted."""
    if approval_unattended(response):
        return UNATTENDED_DENIAL
    _choice, feedback = approval_choice(response)
    return rejection_message(feedback, default)


def rejection_message(feedback: str, default: str) -> str:
    """The tool result for a rejected call; the user's words are quoted as theirs."""
    feedback = feedback.strip()
    if not feedback:
        return default
    return (
        "Permission denied: the user rejected this tool call and said:\n"
        f"<user-feedback>\n{feedback}\n</user-feedback>\n"
        "Do not retry the same call; follow the user's instruction instead."
    )


@dataclass(frozen=True)
class PermissionRequest:
    request_id: str
    tool_name: str
    description: str
    arguments: dict[str, Any]
    allow_session: bool = False
    allow_always: bool = True
    # Wall-clock time the approval was requested; approvals expire.
    requested_at: float | None = None


@dataclass(frozen=True)
class AskUserEvent:
    request_id: str
    questions: list[dict[str, Any]]


@dataclass(frozen=True)
class PlanApprovalRequest:
    request_id: str
    plan_path: str
    plan_content: str


RuntimeEvent: TypeAlias = (
    StreamText
    | ThinkingText
    | RetryEvent
    | LoopGuardWarning
    | StuckReport
    | ToolUseEvent
    | ToolActivityEvent
    | ToolResultEvent
    | TurnComplete
    | LoopComplete
    | TurnEvidenceEvent
    | GoalEvent
    | UsageEvent
    | ModelUsageEvent
    | ErrorEvent
    | PermissionRequest
    | AskUserEvent
    | PlanApprovalRequest
    | CompactNotification
    | HookEvent
    | PermissionDecisionEvent
    | PermissionResponseEvent
)


__all__ = [
    "AskUserEvent",
    "CompactNotification",
    "ErrorEvent",
    "LoopGuardWarning",
    "loop_guard_notice",
    "StuckReport",
    "HookEvent",
    "LoopComplete",
    "GoalEvent",
    "TurnEvidenceEvent",
    "ModelUsageEvent",
    "PermissionDecisionEvent",
    "PermissionRequest",
    "PermissionResponse",
    "PermissionResponseEvent",
    "PlanApprovalRequest",
    "RetryEvent",
    "RuntimeEvent",
    "StreamText",
    "ThinkingText",
    "ToolActivityEvent",
    "ToolResultEvent",
    "ToolUseEvent",
    "TurnComplete",
    "UsageEvent",
]
