from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Any

from birdcode.hooks.conditions import ConditionGroup


HookIdentity = tuple[str, str, str]


def validate_command_hook(command: str) -> None:
    """Reject the retired interpolation contract before any process starts."""
    placeholders = ("$EVENT", "$TOOL_NAME", "$FILE_PATH", "$MESSAGE", "$ERROR", "$TOOL_ARGS.")
    if any(placeholder in command for placeholder in placeholders):
        raise ValueError(
            "Command Hook context placeholders are no longer supported; "
            "migrate to a fixed command that reads context JSON from stdin"
        )


class HookSessionState:
    """Thread-safe in-memory decisions shared by derived Hook engines."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._allowed: set[HookIdentity] = set()
        self._denied: set[HookIdentity] = set()
        self._once_executed: set[HookIdentity] = set()

    def is_allowed(self, identity: HookIdentity) -> bool:
        with self._lock:
            return identity in self._allowed

    def is_denied(self, identity: HookIdentity) -> bool:
        with self._lock:
            return identity in self._denied

    def allow(self, identity: HookIdentity) -> None:
        with self._lock:
            self._denied.discard(identity)
            self._allowed.add(identity)

    def deny(self, identity: HookIdentity) -> None:
        with self._lock:
            self._allowed.discard(identity)
            self._denied.add(identity)

    def once_executed(self, identity: HookIdentity) -> bool:
        with self._lock:
            return identity in self._once_executed

    def claim_once(self, identity: HookIdentity) -> bool:
        """Atomically claim a once Hook; return False after the first claim."""
        with self._lock:
            if identity in self._once_executed:
                return False
            self._once_executed.add(identity)
            return True


@dataclass
class Action:
    type: str
    command: str = ""
    message: str = ""
    url: str = ""
    method: str = "POST"
    body: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    timeout: int = 30


@dataclass
class ActionResult:
    output: str = ""
    success: bool = True


@dataclass
class Hook:
    id: str
    event: str
    action: Action
    condition: ConditionGroup | None = None
    reject: bool = False
    once: bool = False
    async_exec: bool = False
    executed: bool = False


    def should_run(self) -> bool:
        if self.once and self.executed:
            return False
        return True


    def mark_executed(self) -> None:
        self.executed = True


@dataclass
class HookContext:
    event_name: str = ""
    tool_name: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)
    file_path: str = ""
    message: str = ""
    error: str = ""
    # turn_end only: the turn's evidence (TurnEvidence.to_dict()) and whether
    # this turn already went back to the model once because of a hook.
    evidence: dict[str, Any] | None = None
    stop_hook_active: bool = False

    def get_field(self, name: str) -> str:
        if name == "tool":
            return self.tool_name
        if name == "event":
            return self.event_name
        if name.startswith("args."):
            key = name[5:]
            value = self.tool_args.get(key, "")
            return str(value) if value else ""
        return ""

    def expand(self, template: str) -> str:
        result = template
        result = result.replace("$EVENT", self.event_name)
        result = result.replace("$TOOL_NAME", self.tool_name)
        result = result.replace("$FILE_PATH", self.file_path)
        result = result.replace("$MESSAGE", self.message)
        result = result.replace("$ERROR", self.error)
        result = result.replace(
            "$EVIDENCE_STATUS", str((self.evidence or {}).get("status", ""))
        )
        for key, value in self.tool_args.items():
            result = result.replace(f"$TOOL_ARGS.{key}", str(value))
        return result


class ToolRejectedError(Exception):
    def __init__(self, tool: str, reason: str, hook_id: str) -> None:
        self.tool = tool
        self.reason = reason
        self.hook_id = hook_id
        super().__init__(f"Tool '{tool}' rejected by hook '{hook_id}': {reason}")
