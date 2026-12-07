"""Durable record of side-effecting tool executions.

LangGraph checkpoints say which tool calls the model made and which results it
has received, but a process can die after a tool changed the workspace and
before its result reached a checkpoint. The journal closes that gap:

1. ``begin`` is committed (fsync) before the tool runs;
2. the tool runs;
3. ``finish`` records the outcome before the result is returned to LangGraph.

So an operation with no journal row never started, a finished row carries the
result the model never saw, and a row that only has ``begin`` is an operation
whose outcome must be verified rather than repeated. Each operation id is
executed at most once: callers must not run a tool when ``begin`` reports an
existing row.

The journal stores an argument digest instead of the arguments themselves
(WriteFile content, shell commands with secrets, ...); the arguments remain in
the checkpoint next to the tool call.

Two identities belong to an operation:

- the **operation id** names one tool call and keys the journal row, so a call
  never runs twice;
- the **idempotency key** names the intended effect. It equals the operation id
  unless the call repeats an operation whose outcome is unknown (same tool and
  arguments), in which case it is that operation's key. A receiver that
  deduplicates by this key applies a confirmed retry at most once; one that does
  not may apply it twice, which is why such a retry needs the user.

While a call runs, :data:`current_operation` carries both. A tool that changes
state outside the workspace records an effect reference (what it is about to
create, or the remote id it got) with :meth:`OperationContext.record_ref`, so
that after a crash :meth:`Tool.recover_operation` can ask the receiver what
actually happened instead of reporting an unknown outcome.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import stat
import threading
import time
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from birdcode.path_security import absolute_path, is_link_like

log = logging.getLogger(__name__)

JOURNAL_FILENAME = "tool-journal.sqlite"
# Recovered results are shown to the model again; keep them bounded.
MAX_RECORDED_OUTPUT_CHARS = 32_000
# Hashing a target before every edit must not turn into reading huge files.
MAX_HASHED_FILE_BYTES = 64 * 1024 * 1024
# Effect references hold identifiers, never payloads.
MAX_EFFECT_REF_CHARS = 16_000

EffectKind = Literal["file", "shell", "mcp", "runtime"]
JournalStatus = Literal["started", "succeeded", "failed", "cancelled"]

_SHELL_TOOLS = frozenset({"Bash"})
_SCHEMA_VERSION = 2
# Columns added after schema version 1, in order.
_ADDED_COLUMNS = (
    ("idempotency_key", "TEXT"),
    ("outcome", "TEXT"),
    ("effect_ref", "TEXT"),
)


def derived_id(key: str, *parts: str) -> str:
    """A stable identifier for one part of an operation (one recipient, ...).

    The same key and parts always give the same id, so a repeated operation
    addresses the same records instead of creating new ones.
    """

    payload = json.dumps([key, *parts], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


@dataclass(frozen=True)
class OperationContext:
    """The operation a side-effecting tool call is executing."""

    operation_id: str
    idempotency_key: str
    # Durably stores what the call is about to change; raises
    # JournalUnavailableError when that cannot be recorded, and the tool must
    # then not make the change.
    record_ref: Callable[[Mapping[str, Any]], None]


current_operation: ContextVar[OperationContext | None] = ContextVar(
    "birdcode_current_operation", default=None
)


def current_idempotency_key() -> str | None:
    operation = current_operation.get()
    return operation.idempotency_key if operation is not None else None


def record_effect_ref(ref: Mapping[str, Any]) -> None:
    """Record *ref* for the running operation; a no-op outside one."""

    operation = current_operation.get()
    if operation is not None:
        operation.record_ref(ref)


@dataclass(frozen=True)
class FileState:
    """What a file target looked like at one moment.

    ``sha256`` is ``None`` when the target exists but could not be hashed
    (not a regular file, too large, unreadable); such a state can never prove
    that a file is unchanged.
    """

    path: str
    exists: bool
    sha256: str | None

    def to_json(self) -> str:
        return json.dumps(
            {"path": self.path, "exists": self.exists, "sha256": self.sha256},
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, raw: str | None) -> FileState | None:
        if not raw:
            return None
        try:
            data = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(data, dict) or not isinstance(data.get("path"), str):
            return None
        sha = data.get("sha256")
        return cls(
            path=data["path"],
            exists=bool(data.get("exists")),
            sha256=sha if isinstance(sha, str) else None,
        )

    def same_content(self, other: FileState) -> bool | None:
        """``True``/``False`` when comparable, ``None`` when it cannot be known."""

        if not self.exists and not other.exists:
            return True
        if self.exists != other.exists:
            return False
        if self.sha256 is None or other.sha256 is None:
            return None
        return self.sha256 == other.sha256


@dataclass(frozen=True)
class OperationIntent:
    operation_id: str
    tool_call_id: str
    tool_name: str
    effect: EffectKind
    arguments_digest: str
    pre_state: FileState | None = None
    # Empty means the operation id is the key.
    idempotency_key: str = ""


@dataclass(frozen=True)
class JournalRecord:
    operation_id: str
    tool_call_id: str
    tool_name: str
    effect: EffectKind
    arguments_digest: str
    status: JournalStatus
    pre_state: FileState | None
    output: str
    started_at: float
    finished_at: float | None
    idempotency_key: str = ""
    # "unknown" when the call finished without knowing whether it took effect.
    outcome: str | None = None
    effect_ref: dict[str, Any] | None = None

    @property
    def key(self) -> str:
        return self.idempotency_key or self.operation_id


def arguments_digest(arguments: Any) -> str:
    encoded = json.dumps(
        arguments, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8", errors="surrogatepass")
    return hashlib.sha256(encoded).hexdigest()


def effect_kind(tool: Any) -> EffectKind | None:
    """Classify a tool's side effects; ``None`` means it has none to journal."""

    if getattr(tool, "category", "read") == "read":
        return None
    if getattr(tool, "authorization_kind", "generic") == "mcp":
        return "mcp"
    if getattr(tool, "name", "") in _SHELL_TOOLS:
        return "shell"
    if getattr(tool, "category", "") == "write":
        return "file"
    return "runtime"


def capture_file_state(path: Path) -> FileState:
    """Hash *path* without following links or blocking on special files."""

    candidate = absolute_path(path)
    try:
        before = candidate.lstat()
    except FileNotFoundError:
        return FileState(str(candidate), exists=False, sha256=None)
    except OSError:
        return FileState(str(candidate), exists=True, sha256=None)
    if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_HASHED_FILE_BYTES:
        return FileState(str(candidate), exists=True, sha256=None)
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        descriptor = os.open(candidate, flags)
    except FileNotFoundError:
        return FileState(str(candidate), exists=False, sha256=None)
    except OSError:
        return FileState(str(candidate), exists=True, sha256=None)
    try:
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISREG(opened.st_mode)
            or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino)
        ):
            return FileState(str(candidate), exists=True, sha256=None)
        digest = hashlib.sha256()
        total = 0
        while chunk := os.read(descriptor, 1024 * 1024):
            total += len(chunk)
            if total > MAX_HASHED_FILE_BYTES:
                return FileState(str(candidate), exists=True, sha256=None)
            digest.update(chunk)
        return FileState(str(candidate), exists=True, sha256=digest.hexdigest())
    except OSError:
        return FileState(str(candidate), exists=True, sha256=None)
    finally:
        os.close(descriptor)


class JournalUnavailableError(RuntimeError):
    """The journal could not durably record an operation."""


class ToolJournal:
    """SQLite-backed, per-session operation journal.

    Calls are synchronous: each write is a few milliseconds and must be on
    disk before the tool runs, so it is not deferred to a background thread.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = absolute_path(path)
        self._lock = threading.Lock()
        self._connection = self._open()
        self.active_since = self._load_active_since()

    def _open(self) -> sqlite3.Connection:
        for component in (self.path, *self.path.parents):
            if is_link_like(component):
                raise JournalUnavailableError(
                    f"tool journal path cannot contain a symbolic link: {component}"
                )
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(self.path, flags, 0o600)
        try:
            opened = os.fstat(descriptor)
            if not stat.S_ISREG(opened.st_mode):
                raise JournalUnavailableError(
                    f"tool journal must be a regular file: {self.path}"
                )
            if os.name != "nt":
                os.fchmod(descriptor, 0o600)
        finally:
            os.close(descriptor)
        connection = sqlite3.connect(
            str(self.path), isolation_level=None, check_same_thread=False
        )
        current = self.path.lstat()
        if (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino):
            connection.close()
            raise JournalUnavailableError(
                f"tool journal changed while opening: {self.path}"
            )
        connection.execute("PRAGMA journal_mode=WAL")
        # FULL: a committed begin() survives power loss, not just process death.
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS operations (
                operation_id TEXT PRIMARY KEY,
                tool_call_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                effect TEXT NOT NULL,
                arguments_digest TEXT NOT NULL,
                status TEXT NOT NULL,
                pre_state TEXT,
                output TEXT NOT NULL DEFAULT '',
                started_at REAL NOT NULL,
                finished_at REAL
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS operations_by_call "
            "ON operations (tool_call_id, started_at)"
        )
        existing = {
            str(row[1])
            for row in connection.execute("PRAGMA table_info(operations)")
        }
        for column, kind in _ADDED_COLUMNS:
            if column not in existing:
                connection.execute(
                    f"ALTER TABLE operations ADD COLUMN {column} {kind}"
                )
        connection.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)",
            (str(_SCHEMA_VERSION),),
        )
        connection.execute(
            "INSERT OR IGNORE INTO meta (key, value) VALUES ('active_since', ?)",
            (repr(time.time()),),
        )
        return connection

    def _load_active_since(self) -> float:
        row = self._connection.execute(
            "SELECT value FROM meta WHERE key = 'active_since'"
        ).fetchone()
        try:
            return float(row[0])
        except (TypeError, ValueError):
            return time.time()

    def begin(self, intent: OperationIntent) -> JournalRecord | None:
        """Durably record that *intent* is about to run.

        Returns ``None`` when the caller may execute the tool, or the existing
        record when this operation id was already started: the tool must not
        run again.
        """

        with self._lock:
            try:
                cursor = self._connection.execute(
                    """
                    INSERT OR IGNORE INTO operations (
                        operation_id, tool_call_id, tool_name, effect,
                        arguments_digest, status, pre_state, started_at,
                        idempotency_key
                    ) VALUES (?, ?, ?, ?, ?, 'started', ?, ?, ?)
                    """,
                    (
                        intent.operation_id,
                        intent.tool_call_id,
                        intent.tool_name,
                        intent.effect,
                        intent.arguments_digest,
                        intent.pre_state.to_json() if intent.pre_state else None,
                        time.time(),
                        intent.idempotency_key or intent.operation_id,
                    ),
                )
            except sqlite3.Error as exc:
                raise JournalUnavailableError(str(exc)) from exc
            if cursor.rowcount == 1:
                return None
        existing = self.get(intent.operation_id)
        if existing is None:  # pragma: no cover - INSERT OR IGNORE invariant
            raise JournalUnavailableError("tool journal lost an operation row")
        return existing

    def set_effect_ref(self, operation_id: str, ref: Mapping[str, Any]) -> None:
        """Durably attach *ref* to a running operation before its effect.

        Raises JournalUnavailableError when the reference cannot be stored:
        the caller must then not make the change it describes.
        """

        encoded = json.dumps(dict(ref), sort_keys=True, ensure_ascii=False, default=str)
        if len(encoded) > MAX_EFFECT_REF_CHARS:
            raise JournalUnavailableError("effect reference is too large to journal")
        with self._lock:
            try:
                cursor = self._connection.execute(
                    "UPDATE operations SET effect_ref = ? "
                    "WHERE operation_id = ? AND status = 'started'",
                    (encoded, operation_id),
                )
            except sqlite3.Error as exc:
                raise JournalUnavailableError(str(exc)) from exc
        if cursor.rowcount != 1:
            raise JournalUnavailableError(
                f"operation {operation_id} is not running; its effect cannot be recorded"
            )

    def finish(
        self,
        operation_id: str,
        status: JournalStatus,
        output: str,
        outcome: str | None = None,
    ) -> None:
        if len(output) > MAX_RECORDED_OUTPUT_CHARS:
            output = (
                output[:MAX_RECORDED_OUTPUT_CHARS]
                + "\n[output truncated in the tool journal]"
            )
        with self._lock:
            try:
                self._connection.execute(
                    """
                    UPDATE operations
                    SET status = ?, output = ?, finished_at = ?, outcome = ?
                    WHERE operation_id = ? AND status = 'started'
                    """,
                    (status, output, time.time(), outcome, operation_id),
                )
            except sqlite3.Error:
                log.warning("Failed to finish tool journal entry", exc_info=True)

    def get(self, operation_id: str) -> JournalRecord | None:
        with self._lock:
            row = self._connection.execute(
                f"SELECT {_COLUMNS} FROM operations WHERE operation_id = ?",
                (operation_id,),
            ).fetchone()
        return _record(row) if row else None

    def latest_for_call(self, tool_call_id: str) -> JournalRecord | None:
        with self._lock:
            row = self._connection.execute(
                f"SELECT {_COLUMNS} FROM operations WHERE tool_call_id = ? "
                "ORDER BY started_at DESC LIMIT 1",
                (tool_call_id,),
            ).fetchone()
        return _record(row) if row else None

    def close(self) -> None:
        with self._lock:
            try:
                self._connection.close()
            except sqlite3.Error:
                log.debug("Failed to close tool journal", exc_info=True)


@dataclass(frozen=True)
class RecoveredResult:
    """A tool result reconstructed after an interruption.

    ``content`` goes to the model; ``notice`` is the short user-facing line.
    """

    content: str
    is_error: bool
    notice: str
    # "unknown" when the call may or may not have taken effect.
    outcome: str | None = None


def recorded_result(record: JournalRecord) -> RecoveredResult:
    """The result of a journaled operation, without running it again."""

    if record.status in {"succeeded", "failed"} and record.outcome == "unknown":
        return RecoveredResult(
            content=(
                "[Recovered from BirdCode's tool journal: this call had already "
                "returned before the interruption without knowing whether it "
                "took effect, and was not run again.]\n" + record.output
            ),
            is_error=True,
            notice=f"{record.tool_name} · 中断前已返回但结果未知，需核实",
            outcome="unknown",
        )
    if record.status in {"succeeded", "failed"}:
        succeeded = record.status == "succeeded"
        return RecoveredResult(
            content=(
                "[Recovered from BirdCode's tool journal: this call had already "
                "finished before the interruption and was not run again.]\n"
                + record.output
            ),
            is_error=not succeeded,
            notice=(
                f"{record.tool_name} · 中断前已{'完成' if succeeded else '失败'}，"
                "已补回结果"
            ),
        )
    return unknown_result(
        record.tool_name,
        record.effect,
        record.pre_state,
        cancelled=record.status == "cancelled",
    )


def unknown_result(
    tool_name: str,
    effect: EffectKind,
    pre_state: FileState | None = None,
    *,
    cancelled: bool = False,
) -> RecoveredResult:
    what = "was cancelled" if cancelled else "was interrupted"
    content = (
        f"BirdCode {what} while tool '{tool_name}' was running, so its outcome "
        "is unknown; it was not run again."
    )
    notice = f"{tool_name} · 中断时状态未知，需核实"
    if effect == "file":
        if pre_state is None:
            content += (
                " Read the target file to confirm its current content before "
                "retrying."
            )
        else:
            same = pre_state.same_content(capture_file_state(Path(pre_state.path)))
            if same is True:
                content += (
                    f" The file {pre_state.path} is identical to before the call, "
                    "so the change did not take effect. Read the file before "
                    "retrying."
                )
                notice = f"{tool_name} · 中断时未生效：文件与调用前一致"
            elif same is False:
                content += (
                    f" The file {pre_state.path} has changed since before the call, "
                    "so the change was probably applied (or the file was modified "
                    "elsewhere). Read the file to confirm before editing it again; "
                    "do not blindly repeat the same change."
                )
                notice = f"{tool_name} · 中断时状态未知：文件已变化，可能已生效"
            else:
                content += (
                    f" The state of {pre_state.path} could not be compared with "
                    "its state before the call; read it before retrying."
                )
    elif effect == "shell":
        content += (
            " The command may have run fully or partially. Check the workspace "
            "(for example git status and the affected files) before retrying, "
            "and do not rerun commands that are unsafe to repeat."
        )
    elif effect == "mcp":
        content += (
            " The external operation may have taken effect. Check its current "
            "state before retrying."
        )
    else:
        content += (
            " It may already have taken effect (for example a task was created, "
            "an agent started or a message sent). Check with the relevant status "
            "tool, such as TaskList, before retrying."
        )
    return RecoveredResult(content=content, is_error=True, notice=notice, outcome="unknown")


def not_run_result(tool_name: str) -> RecoveredResult:
    return RecoveredResult(
        content=(
            f"BirdCode restarted after an interruption before tool '{tool_name}' "
            "ran. It did not run; call it again if it is still needed."
        ),
        is_error=True,
        notice=f"{tool_name} · 中断前未执行",
    )


def read_only_interrupted_result(tool_name: str) -> RecoveredResult:
    return RecoveredResult(
        content=(
            f"BirdCode was interrupted before tool '{tool_name}' returned. It has "
            "no side effects and was not run again; call it again if the result "
            "is still needed."
        ),
        is_error=True,
        notice=f"{tool_name} · 中断前未返回结果（只读，可重试）",
    )


_COLUMNS = (
    "operation_id, tool_call_id, tool_name, effect, arguments_digest, status, "
    "pre_state, output, started_at, finished_at, idempotency_key, outcome, "
    "effect_ref"
)


def _effect_ref(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _record(row: tuple[Any, ...]) -> JournalRecord:
    return JournalRecord(
        operation_id=row[0],
        tool_call_id=row[1],
        tool_name=row[2],
        effect=row[3],
        arguments_digest=row[4],
        status=row[5],
        pre_state=FileState.from_json(row[6]),
        output=row[7] or "",
        started_at=float(row[8]),
        finished_at=float(row[9]) if row[9] is not None else None,
        idempotency_key=row[10] or "",
        outcome=row[11] or None,
        effect_ref=_effect_ref(row[12]),
    )


__all__ = [
    "JOURNAL_FILENAME",
    "EffectKind",
    "FileState",
    "JournalRecord",
    "JournalUnavailableError",
    "OperationContext",
    "OperationIntent",
    "RecoveredResult",
    "ToolJournal",
    "arguments_digest",
    "capture_file_state",
    "current_idempotency_key",
    "current_operation",
    "derived_id",
    "effect_kind",
    "not_run_result",
    "read_only_interrupted_result",
    "record_effect_ref",
    "recorded_result",
    "unknown_result",
]
