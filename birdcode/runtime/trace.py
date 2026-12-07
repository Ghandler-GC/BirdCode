"""Local execution trace shared by the main Agent and its sub-agents.

An :class:`AgentTrace` binds one Agent to a :class:`JsonlEventWriter`. Every
record it writes carries the Agent id; ``agent_start`` links a sub-agent to its
parent and to the Agent tool call that created it, which is read from
:data:`current_tool_call_id` (set by the tool execution middleware, so parallel
Agent calls are attributed correctly).

Tracing is off unless the user passes ``--events-jsonl`` or enables
``trace.enabled`` in user configuration. Logs contain code and tool output, so
they are private files that expire after ``trace.retention_days``.
"""

from __future__ import annotations

import logging
import os
import stat
import time
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from birdcode.path_security import absolute_path, ensure_secure_directory

if TYPE_CHECKING:
    from birdcode.runtime.event_log import JsonlEventWriter
    from birdcode.runtime.events import RuntimeEvent

log = logging.getLogger(__name__)

TRACE_SUBDIR = Path(".birdcode") / "traces"
PROMPT_PREVIEW_CHARS = 200

# The tool call currently executing in this task. Sub-agents read it to record
# which Agent tool call created them.
current_tool_call_id: ContextVar[str] = ContextVar("birdcode_tool_call_id", default="")


class AgentTrace:
    """Write one Agent's records into a shared execution trace."""

    def __init__(
        self,
        writer: JsonlEventWriter,
        agent_id: str,
        parent_agent_id: str | None = None,
    ) -> None:
        self.writer = writer
        self.agent_id = agent_id
        self.parent_agent_id = parent_agent_id
        self._requests = 0
        self._request_started: dict[int, float] = {}

    def _write_record(self, record: dict[str, Any]) -> None:
        # The trace is diagnostic: a full disk never stops the Agent.
        try:
            self.writer.write_record(record)
        except (OSError, ValueError):
            log.warning("Failed to write execution trace", exc_info=True)

    @classmethod
    def root(cls, writer: JsonlEventWriter, agent_id: str) -> AgentTrace:
        trace = cls(writer, agent_id)
        trace._write_record(
            {
                "type": "agent_start",
                "agent_id": agent_id,
                "parent_agent_id": None,
                "agent_type": "main",
            }
        )
        return trace

    def child(self, agent_id: str, agent_type: str) -> AgentTrace:
        self._write_record(
            {
                "type": "agent_start",
                "agent_id": agent_id,
                "parent_agent_id": self.agent_id,
                "agent_type": agent_type,
                "parent_tool_id": current_tool_call_id.get(),
            }
        )
        return AgentTrace(self.writer, agent_id, self.agent_id)

    @staticmethod
    def for_child(parent_trace: Any, agent_id: str, agent_type: str) -> AgentTrace | None:
        """Derive a child trace, or ``None`` when the parent is not traced."""
        if not isinstance(parent_trace, AgentTrace):
            return None
        return parent_trace.child(agent_id, agent_type)

    def emit(self, event: RuntimeEvent) -> None:
        try:
            self.writer.write_event(event, agent_id=self.agent_id)
        except (OSError, ValueError):
            log.warning("Failed to write execution trace", exc_info=True)

    def request_start(self, *, session_id: str, prompt: str) -> int:
        self._requests += 1
        preview = prompt.strip()
        if len(preview) > PROMPT_PREVIEW_CHARS:
            preview = preview[:PROMPT_PREVIEW_CHARS] + "…"
        self._write_record(
            {
                "type": "request_start",
                "agent_id": self.agent_id,
                "request": self._requests,
                "session_id": session_id,
                "prompt": preview,
            }
        )
        self._request_started[self._requests] = time.monotonic()
        return self._requests

    def rewind(self, *, dropped_messages: int) -> None:
        """Record a /rewind: the user took back the latest messages."""

        self._write_record(
            {
                "type": "rewind",
                "agent_id": self.agent_id,
                "dropped_messages": dropped_messages,
            }
        )

    def request_end(self, request: int, *, status: str) -> None:
        started = self._request_started.pop(request, None)
        duration = round((time.monotonic() - started) * 1000) if started is not None else 0
        self._write_record(
            {
                "type": "request_end",
                "agent_id": self.agent_id,
                "request": request,
                "status": status,
                "duration_ms": duration,
            }
        )


def trace_directory(work_dir: str) -> Path:
    return absolute_path(work_dir) / TRACE_SUBDIR


def open_launch_trace(
    work_dir: str,
    *,
    enabled: bool,
    explicit_path: Path | None,
    session_id: str,
    permission_mode: Any,
    interactive: bool = True,
) -> tuple[JsonlEventWriter, Path] | None:
    """Open the trace for this launch, or return ``None`` when tracing is off.

    An explicit ``--events-jsonl`` path wins; otherwise ``trace.enabled`` writes
    ``.birdcode/traces/<time>-<session>.jsonl``. The writer never overwrites an
    existing file and creates it with mode 0600.
    """
    from birdcode.runtime.event_log import JsonlEventWriter

    if explicit_path is not None:
        path = explicit_path
    elif enabled:
        root = absolute_path(work_dir)
        directory = ensure_secure_directory(root / TRACE_SUBDIR, root=root, mode=0o700)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = directory / f"{stamp}-{session_id}.jsonl"
        suffix = 1
        while path.exists():
            suffix += 1
            path = directory / f"{stamp}-{suffix}-{session_id}.jsonl"
    else:
        return None
    return (
        JsonlEventWriter(path, permission_mode=permission_mode, interactive=interactive),
        path,
    )


def cleanup_traces(work_dir: str, retention_days: int, *, now: float | None = None) -> int:
    """Delete trace logs older than ``retention_days``; return how many were removed.

    Only regular ``*.jsonl`` files directly inside ``.birdcode/traces`` are
    touched; links and other entries are left alone.
    """
    directory = trace_directory(work_dir)
    try:
        info = directory.lstat()
    except FileNotFoundError:
        return 0
    if not stat.S_ISDIR(info.st_mode):
        return 0
    cutoff = (now if now is not None else time.time()) - retention_days * 86_400
    removed = 0
    try:
        entries = list(os.scandir(directory))
    except OSError:
        log.warning("Failed to list trace directory %s", directory, exc_info=True)
        return 0
    for entry in entries:
        if not entry.name.endswith(".jsonl"):
            continue
        try:
            if not entry.is_file(follow_symlinks=False):
                continue
            if entry.stat(follow_symlinks=False).st_mtime >= cutoff:
                continue
            os.unlink(entry.path)
            removed += 1
        except OSError:
            log.warning("Failed to remove expired trace %s", entry.path, exc_info=True)
    return removed


__all__ = [
    "AgentTrace",
    "TRACE_SUBDIR",
    "cleanup_traces",
    "current_tool_call_id",
    "open_launch_trace",
    "trace_directory",
]
