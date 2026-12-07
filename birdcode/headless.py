"""The machine-facing command line: run results, exit codes, single tool runs.

Exit codes are shared by ``birdcode -p`` and ``birdcode tool``:

* ``EXIT_OK`` (0): the run completed, or the tool ran and succeeded.
* ``EXIT_ERROR`` (1): the run failed, or the tool ran and reported an error.
* ``EXIT_USAGE`` (2): bad command line, unknown tool or invalid arguments.
* ``EXIT_STOPPED`` (3): BirdCode stopped the work by policy: a time, token or
  model-call limit, the loop guard or an unfinished goal ended the run, or
  the tool call was denied and never ran.

A zero exit code only says the work finished; scripts that need to know what
was done should read the JSON result and check the artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage

from birdcode.runtime.events import (
    GoalEvent,
    PermissionDecisionEvent,
    PermissionRequest,
    StuckReport,
    ToolResultEvent,
    TurnEvidenceEvent,
)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_STOPPED = 3


@dataclass
class RunOutcome:
    """What a ``-p`` run ended with, collected from its runtime events."""

    stuck: StuckReport | None = None
    evidence: Any = None
    goal_status: str | None = None
    error: str | None = None
    # Set when BirdCode gave up on the work itself, e.g. stopped waiting for
    # teammates at team_wait_timeout.
    gave_up: str | None = None

    def give_up(self, reason: str) -> None:
        self.gave_up = reason

    def observe(self, event: Any) -> None:
        if isinstance(event, StuckReport):
            self.stuck = event
        elif isinstance(event, TurnEvidenceEvent) and not event.continued:
            self.evidence = event.evidence
        elif isinstance(event, GoalEvent):
            self.goal_status = event.status

    @property
    def status(self) -> str:
        if self.error is not None:
            return "error"
        if self.stuck is not None or self.gave_up is not None:
            return "stopped"
        if self.goal_status not in (None, "completed"):
            return "stopped"
        return "completed"

    @property
    def stop_reason(self) -> str | None:
        if self.error is not None:
            return None
        if self.stuck is not None:
            return self.stuck.reason
        if self.gave_up is not None:
            return self.gave_up
        if self.goal_status not in (None, "completed"):
            return f"goal_{self.goal_status}"
        return None

    def exit_code(self) -> int:
        return {"error": EXIT_ERROR, "stopped": EXIT_STOPPED}.get(self.status, EXIT_OK)

    def payload(
        self,
        result: str,
        *,
        input_tokens: int,
        output_tokens: int,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        to_dict = getattr(self.evidence, "to_dict", None)
        return {
            "status": self.status,
            "stop_reason": self.stop_reason,
            "stop_report": self.stuck.report if self.stuck is not None else None,
            "error": self.error,
            "result": result,
            "evidence": to_dict() if callable(to_dict) else None,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
            "session_id": session_id,
        }


TOOL_CALL_ID = "cli-tool-call"


class SingleToolCallModel:
    """A stand-in chat model for ``birdcode tool``: it asks for one tool call,
    then ends the turn. The call goes through the same permission checks,
    hooks, approval and sandbox as one the real model makes."""

    def __init__(self) -> None:
        self.name = ""
        self.arguments: dict[str, Any] = {}
        self.calls = 0

    def arm(self, name: str, arguments: dict[str, Any]) -> None:
        self.name, self.arguments = name, arguments

    def bind(self, **kwargs: Any) -> SingleToolCallModel:
        del kwargs
        return self

    def bind_tools(self, tools: Any, **kwargs: Any) -> SingleToolCallModel:
        del tools, kwargs
        return self

    async def ainvoke(self, messages: Any, **kwargs: Any) -> AIMessage:
        del messages, kwargs
        self.calls += 1
        usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        if self.calls == 1 and self.name:
            return AIMessage(
                content="",
                tool_calls=[{"id": TOOL_CALL_ID, "name": self.name, "args": self.arguments}],
                usage_metadata=usage,
            )
        return AIMessage(content="Tool run finished.", usage_metadata=usage)


@dataclass
class ToolRun:
    """The permission decision and result of the one call ``birdcode tool`` makes."""

    decision: PermissionDecisionEvent | None = None
    result: ToolResultEvent | None = None
    approval_requested: bool = False

    def observe(self, event: Any) -> None:
        if isinstance(event, PermissionDecisionEvent) and event.tool_id == TOOL_CALL_ID:
            self.decision = event
        elif isinstance(event, PermissionRequest):
            self.approval_requested = True
        elif isinstance(event, ToolResultEvent) and event.tool_id == TOOL_CALL_ID:
            self.result = event

    @property
    def status(self) -> str:
        if self.result is None:
            return "error"
        if not self.result.executed:
            return "denied"
        return "error" if self.result.is_error else "ok"

    def exit_code(self) -> int:
        return {"ok": EXIT_OK, "denied": EXIT_STOPPED}.get(self.status, EXIT_ERROR)

    def payload(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = self.result
        decision = self.decision
        return {
            "tool": name,
            "arguments": arguments,
            "status": self.status,
            "executed": bool(result and result.executed),
            "is_error": bool(result and result.is_error),
            "exit_code": result.exit_code if result else None,
            "outcome": result.outcome if result else None,
            "output": result.output if result else "",
            "elapsed_s": round(result.elapsed, 3) if result else None,
            "permission": (
                {"effect": decision.effect, "reason": decision.reason, "stage": decision.stage}
                if decision is not None
                else None
            ),
            "approval_requested": self.approval_requested,
        }
