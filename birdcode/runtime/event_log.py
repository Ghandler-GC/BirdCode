"""JSON Lines execution trace.

Each line is one JSON object with ``seq``, ``ts`` (UTC ISO-8601), ``t_ms`` (time
since the writer opened) and ``type``.  The log records one ``model_call`` per
model request, including cached prompt tokens and duration, plus tool calls,
tool results, permission decisions and answers, compactions and a ``run_end``
summary, so evaluations can compute cost and prompt-cache hit rate without
parsing terminal output.

Records produced by an Agent carry ``agent_id``; ``agent_start`` records link a
sub-agent to its parent and to the Agent tool call that created it, so the log
can be read back as a tree (see :mod:`birdcode.trace_view`).  Totals in
``run_end`` include every Agent, with a per-Agent breakdown.

The file may contain tool arguments and output, so it is created with mode
0600 and never overwrites an existing path.  Long strings are truncated.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from birdcode.permissions import PermissionMode
from birdcode.runtime.events import (
    GoalEvent,
    CompactNotification,
    ErrorEvent,
    HookEvent,
    LoopGuardWarning,
    ModelUsageEvent,
    PermissionDecisionEvent,
    PermissionRequest,
    PermissionResponseEvent,
    RetryEvent,
    RuntimeEvent,
    StuckReport,
    ToolResultEvent,
    ToolUseEvent,
    TurnEvidenceEvent,
)

EVENT_LOG_VERSION = 2
MAX_STRING_CHARS = 2000


def _truncate(value: Any, limit: int = MAX_STRING_CHARS) -> Any:
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + f"…[+{len(value) - limit} chars]"
    if isinstance(value, dict):
        return {str(key): _truncate(item, limit) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_truncate(item, limit) for item in value]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _truncate(str(value), limit)


def _empty_usage() -> dict[str, int]:
    return {
        "input_tokens": 0,
        "cache_read_tokens": 0,
        "cache_creation_tokens": 0,
        "output_tokens": 0,
        "prompt_tokens": 0,
    }


def _hit_rate(cache_read: int, prompt_tokens: int) -> float | None:
    return cache_read / prompt_tokens if prompt_tokens > 0 else None


class JsonlEventWriter:
    def __init__(
        self,
        path: str | Path,
        *,
        permission_mode: PermissionMode | str,
        interactive: bool = False,
    ) -> None:
        self.path = Path(path)
        self.permission_mode = PermissionMode(permission_mode)
        # Interactive answers come from the user and are logged as
        # permission_response; only -p runs answer approvals automatically.
        self.interactive = interactive
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
        fd = os.open(self.path, flags, 0o600)
        self._file = os.fdopen(fd, "w", encoding="utf-8", buffering=1)
        self._started = time.monotonic()
        self._seq = 0
        self._model_calls = 0
        self._tool_calls = 0
        self._tool_errors = 0
        self._usage = _empty_usage()
        self._usage_by_agent: dict[str, dict[str, int]] = {}
        self._closed = False
        # Sub-agents and background tasks write through the same writer.
        self._lock = threading.Lock()

    def _emit(self, record: dict[str, Any]) -> None:
        with self._lock:
            if self._closed:
                return
            line = {
                "seq": self._seq,
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "t_ms": round((time.monotonic() - self._started) * 1000),
                **record,
            }
            self._seq += 1
            self._file.write(json.dumps(line, ensure_ascii=False) + "\n")
            self._file.flush()

    def write_record(self, record: dict[str, Any]) -> None:
        """Write a record that is not a runtime event (Agent and request bounds)."""
        self._emit(_truncate(record))

    def start(
        self,
        *,
        model: str,
        provider: str,
        workspace: str,
        sandbox_backend: str,
        sandbox_enforced: bool,
    ) -> None:
        self._emit(
            {
                "type": "run_start",
                "version": EVENT_LOG_VERSION,
                "model": model,
                "provider": provider,
                "permission_mode": self.permission_mode.value,
                "workspace": workspace,
                "sandbox_backend": sandbox_backend,
                "sandbox_enforced": sandbox_enforced,
            }
        )

    def write_event(self, event: RuntimeEvent, *, agent_id: str | None = None) -> None:
        with self._lock:
            record = self._record(event, agent_id)
        if record is not None:
            if agent_id is not None:
                record["agent_id"] = agent_id
            self._emit(record)

    def _record(self, event: RuntimeEvent, agent_id: str | None) -> dict[str, Any] | None:
        if isinstance(event, ModelUsageEvent):
            self._model_calls += 1
            prompt = event.input_tokens + event.cache_read + event.cache_creation
            per_agent = self._usage_by_agent.setdefault(
                agent_id or "", {**_empty_usage(), "model_calls": 0}
            )
            per_agent["model_calls"] += 1
            for usage in (self._usage, per_agent):
                usage["input_tokens"] += event.input_tokens
                usage["cache_read_tokens"] += event.cache_read
                usage["cache_creation_tokens"] += event.cache_creation
                usage["output_tokens"] += event.output_tokens
                usage["prompt_tokens"] += prompt
            return {
                "type": "model_call",
                "index": self._model_calls,
                "input_tokens": event.input_tokens,
                "cache_read_tokens": event.cache_read,
                "cache_creation_tokens": event.cache_creation,
                "output_tokens": event.output_tokens,
                "prompt_tokens": prompt,
                "cache_hit_rate": _hit_rate(event.cache_read, prompt),
                "duration_ms": event.duration_ms,
            }
        if isinstance(event, ToolUseEvent):
            self._tool_calls += 1
            return {
                "type": "tool_call",
                "tool_id": event.tool_id,
                "tool_name": event.tool_name,
                "arguments": _truncate(event.arguments),
            }
        if isinstance(event, ToolResultEvent):
            if event.is_error:
                self._tool_errors += 1
            return {
                "type": "tool_result",
                "tool_id": event.tool_id,
                "tool_name": event.tool_name,
                "is_error": event.is_error,
                **({"exit_code": event.exit_code} if event.exit_code is not None else {}),
                **({"outcome": event.outcome} if event.outcome is not None else {}),
                "elapsed_s": round(event.elapsed, 3),
                "output_chars": len(event.output),
                "output_truncated": len(event.output) > MAX_STRING_CHARS,
                "output": _truncate(event.output),
            }
        if isinstance(event, PermissionRequest):
            # Imported lazily: the runtime agent module is heavy.
            from birdcode.langgraph_runtime.agent import noninteractive_permission_response

            record: dict[str, Any] = {
                "type": "permission_request",
                "tool_name": event.tool_name,
                "description": _truncate(event.description),
            }
            if not self.interactive:
                record["auto_response"] = noninteractive_permission_response(
                    self.permission_mode
                ).value
            return record
        if isinstance(event, PermissionDecisionEvent):
            return {
                "type": "permission_decision",
                "tool_id": event.tool_id,
                "tool_name": event.tool_name,
                "effect": event.effect,
                "reason": _truncate(event.reason),
                "stage": event.stage,
            }
        if isinstance(event, PermissionResponseEvent):
            return {
                "type": "permission_response",
                "request_id": event.request_id,
                "tool_name": event.tool_name,
                "response": event.response,
            }
        if isinstance(event, CompactNotification):
            return {
                "type": "compaction",
                "before_tokens": event.before_tokens,
                "after_tokens": event.after_tokens,
                "trigger": event.trigger,
                "transcript_path": event.transcript_path,
                "message": _truncate(event.message),
            }
        if isinstance(event, RetryEvent):
            return {"type": "retry", "reason": _truncate(event.reason), "wait_s": event.wait}
        if isinstance(event, StuckReport):
            return {
                "type": "stuck_report",
                "reason": event.reason,
                "model_calls": event.model_calls,
                "tool_calls": event.tool_calls,
                "elapsed_s": round(event.elapsed_s, 3),
                "tokens": event.tokens,
                "report": _truncate(event.report),
            }
        if isinstance(event, LoopGuardWarning):
            return {
                "type": "loop_guard_warning",
                "kind": event.kind,
                "tool_name": event.tool_name,
                "count": event.count,
                "threshold": event.threshold,
            }
        if isinstance(event, GoalEvent):
            return {"type": "goal", "status": event.status, "message": _truncate(event.message)}
        if isinstance(event, TurnEvidenceEvent):
            return {
                "type": "turn_evidence",
                **_truncate(event.evidence.to_dict()),
                "continued": event.continued,
                "reason": event.reason,
            }
        if isinstance(event, ErrorEvent):
            return {"type": "error", "message": _truncate(event.message)}
        if isinstance(event, HookEvent):
            return {
                "type": "hook",
                "hook_id": event.hook_id,
                "event": event.event,
                "success": event.success,
            }
        return None

    def finish(self, *, status: str, error: str | None = None) -> None:
        if self._closed:
            return
        self._emit(
            {
                "type": "run_end",
                "status": status,
                "error": _truncate(error) if error else None,
                "duration_ms": round((time.monotonic() - self._started) * 1000),
                "model_calls": self._model_calls,
                "tool_calls": self._tool_calls,
                "tool_errors": self._tool_errors,
                "usage": dict(self._usage),
                "usage_by_agent": {
                    agent: dict(usage) for agent, usage in self._usage_by_agent.items()
                },
                "cache_hit_rate": _hit_rate(
                    self._usage["cache_read_tokens"], self._usage["prompt_tokens"]
                ),
            }
        )
        with self._lock:
            self._closed = True
            self._file.close()


__all__ = ["EVENT_LOG_VERSION", "JsonlEventWriter"]
