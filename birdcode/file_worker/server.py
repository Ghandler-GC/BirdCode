from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import sys
import threading
from collections.abc import Iterator
from typing import Any

from birdcode.cache import FileCache
from birdcode.filehistory import FileHistory, ScopedFileHistory
from birdcode.permissions.protected import project_hook_config_path
from birdcode.sandbox import SandboxMode, SandboxPolicy
from birdcode.sandbox.output_logs import is_session_output_log
from birdcode.tools.base import ToolExecutionContext, ToolResult
from birdcode.tools.edit_file import EditFile
from birdcode.tools.file_state_cache import FileStateCache
from birdcode.file_access import FileVersion, read_snapshot
from birdcode.tools.glob import Glob
from birdcode.tools.grep import Grep
from birdcode.tools.read_file import ReadFile
from birdcode.tools.write_file import WriteFile

PROTOCOL_VERSION = 2
FILE_TOOLS = frozenset({"ReadFile", "WriteFile", "EditFile", "Glob", "Grep"})
_SCOPE_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,128}\Z")
_SCOPE_CLOSE_STATUSES = frozenset({"completed", "failed", "cancelled"})


@dataclass
class _ScopeBundle:
    state: FileStateCache
    tools: dict[str, Any]
    history: ScopedFileHistory | None
    condition: threading.Condition
    active_requests: int = 0
    closing: bool = False


# Read records carried per scope across a boundary restart. Older records are
# dropped first; the model simply reads those files again.
MAX_CARRIED_READ_RECORDS = 2000
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")

# JSON-RPC error code for a scope this worker process does not have. A restarted
# worker starts without scopes; the client recreates the scope and retries.
UNKNOWN_SCOPE_CODE = -32004


class UnknownScopeError(ValueError):
    """The request names a scope that this worker process never created."""


class BoundaryValidator:
    def __init__(self, data: dict[str, Any]) -> None:
        self.cwd = Path(self._string(data, "cwd")).resolve(strict=False)
        self.mode = self._string(data, "mode")
        self.workspace_roots = self._paths(data, "workspace_roots")
        self.writable_roots = self._paths(data, "writable_roots")
        self.protected_paths = self._paths(data, "protected_paths")
        self.protected_directories = self._paths(
            data, "protected_directories", default=[]
        )
        self.additional_writable_paths = self._paths(
            data, "additional_writable_paths", default=[]
        )
        self.git_readable_paths = self._paths(data, "git_readable_paths", default=[])
        self.git_writable_paths = self._paths(data, "git_writable_paths", default=[])
        self.deny_read = self._paths(data, "deny_read")
        self.session_tmp = Path(self._string(data, "session_tmp")).resolve(strict=False)
        if self.mode not in {"read-only", "workspace-write", "full-access"}:
            raise ValueError("invalid sandbox mode")
        if self.mode != "full-access" and not self._inside(self.cwd, self.workspace_roots):
            raise ValueError("working directory is outside workspace roots")
        if any(
            not self._inside(path, self.writable_roots)
            for path in self.additional_writable_paths
        ):
            raise ValueError("additional writable path is outside writable roots")

    def validate_tool(self, tool: str, arguments: dict[str, Any]) -> None:
        if tool not in FILE_TOOLS:
            raise ValueError(f"unsupported tool: {tool}")
        field = "file_path" if tool in {"ReadFile", "WriteFile", "EditFile"} else "path"
        raw_path = arguments.get(field, ".")
        if not isinstance(raw_path, str) or not raw_path or "\x00" in raw_path:
            raise ValueError(f"invalid {field}")
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = self.cwd / path
        path = path.resolve(strict=False)
        write = tool in {"WriteFile", "EditFile"}
        if self.mode != "full-access":
            allowed = self.writable_roots if write else self.workspace_roots
            log_read = not write and is_session_output_log(path, self.session_tmp)
            if not self._inside(path, allowed) and not log_read:
                raise ValueError(f"path is outside the worker boundary: {raw_path}")
        if write and self._inside(path, self.protected_paths):
            if not self._is_exact_hook_config_write(path):
                raise ValueError(f"path is protected by the worker boundary: {raw_path}")
        if (
            write and self.mode != "full-access"
            and self._inside(path, self.protected_directories)
            and path not in self.additional_writable_paths
            and not self._inside(path, (self.session_tmp,))
        ):
            raise ValueError(f"path is protected by the worker boundary: {raw_path}")
        if not write and self._inside(path, self.deny_read):
            raise ValueError(f"path is unreadable in the worker boundary: {raw_path}")
        if tool in {"Glob", "Grep"}:
            # Only file-name globs select paths: Glob's pattern and Grep's
            # include filter. Grep's pattern is a regular expression matched
            # against file contents, so "// TODO" or "/api/users" are not paths.
            globs = (
                (arguments.get("pattern", ""),)
                if tool == "Glob"
                else (arguments.get("include", ""),)
            )
            for candidate in globs:
                if isinstance(candidate, str) and (
                    Path(candidate).is_absolute() or ".." in Path(candidate).parts
                ):
                    raise ValueError("glob patterns may not escape the base path")

    @staticmethod
    def _inside(path: Path, roots: tuple[Path, ...]) -> bool:
        return any(path == root or path.is_relative_to(root) for root in roots)

    @staticmethod
    def _string(data: dict[str, Any], key: str) -> str:
        value = data.get(key)
        if not isinstance(value, str) or not value or "\x00" in value:
            raise ValueError(f"invalid boundary field: {key}")
        return value

    @staticmethod
    def _paths(
        data: dict[str, Any], key: str, *, default: list[Any] | None = None
    ) -> tuple[Path, ...]:
        values = data.get(key, default)
        if not isinstance(values, list):
            raise ValueError(f"invalid boundary field: {key}")
        paths: list[Path] = []
        for value in values:
            if not isinstance(value, str) or not value or "\x00" in value:
                raise ValueError(f"invalid boundary field: {key}")
            paths.append(Path(value).resolve(strict=False))
        return tuple(paths)

    def _is_exact_hook_config_write(self, path: Path) -> bool:
        if path not in self.additional_writable_paths:
            return False
        return any(path == project_hook_config_path(root) for root in self.workspace_roots)


class FileWorkerServer:
    def __init__(self, boundary: dict[str, Any], max_message_bytes: int) -> None:
        self.boundary = BoundaryValidator(boundary)
        self.max_message_bytes = max_message_bytes
        self.file_cache = FileCache()
        state = FileStateCache()
        if self.boundary.mode == "read-only":
            session_tmp = Path(
                BoundaryValidator._string(boundary, "session_tmp")
            ).resolve(strict=False)
            for path in self.boundary.writable_roots:
                if path == session_tmp or not path.is_file():
                    continue
                try:
                    snapshot = read_snapshot(path)
                    if not snapshot.data:
                        state.record(str(path), snapshot.version)
                except (OSError, RuntimeError):
                    continue
        for path in self.boundary.additional_writable_paths:
            if not path.is_file():
                continue
            try:
                snapshot = read_snapshot(path)
                if not snapshot.data:
                    state.record(str(path), snapshot.version)
            except (OSError, RuntimeError):
                continue
        self.history: FileHistory | None = None
        history = boundary.get("history")
        if history is not None:
            if not isinstance(history, dict):
                raise ValueError("invalid history configuration")
            workspace = BoundaryValidator._string(history, "workspace_root")
            session_id = BoundaryValidator._string(history, "session_id")
            storage_root = BoundaryValidator._string(history, "storage_root")
            if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", session_id):
                raise ValueError("invalid history session id")
            workspace_path = Path(workspace).resolve(strict=False)
            storage_path = Path(storage_root).resolve(strict=False)
            session_tmp = Path(BoundaryValidator._string(boundary, "session_tmp")).resolve(strict=False)
            if workspace_path not in self.boundary.workspace_roots:
                raise ValueError("history workspace is outside worker roots")
            stable_candidate = workspace_path / ".birdcode"
            if stable_candidate.is_symlink():
                raise ValueError("history storage root cannot be a symbolic link")
            stable_storage = stable_candidate.resolve(strict=False)
            if (
                stable_storage != workspace_path
                and not stable_storage.is_relative_to(workspace_path)
            ):
                raise ValueError("history storage escaped workspace")
            legacy_temporary_storage = (
                storage_path == session_tmp
                or storage_path.is_relative_to(session_tmp)
            )
            if storage_path != stable_storage and not legacy_temporary_storage:
                raise ValueError("history storage is not a managed history root")
            self.history = FileHistory(
                workspace,
                session_id,
                storage_root=storage_root,
            )
        self._initial_state = state
        self._scopes: dict[str, _ScopeBundle] = {}
        self._closed_scopes: set[str] = set()
        self._scope_lock = threading.RLock()
        # Retain the attribute for embedders that inspected the old server,
        # but file.execute never falls back to this unscoped bundle.
        self.tools = self._build_tools(state, self.history)
        self.context = ToolExecutionContext(
            working_directory=str(self.boundary.cwd),
            sandbox_policy=SandboxPolicy(
                workspace_roots=self.boundary.workspace_roots,
                session_tmp=Path(BoundaryValidator._string(boundary, "session_tmp")),
                protected_paths=self.boundary.protected_paths,
                protected_directories=self.boundary.protected_directories,
                additional_writable_paths=tuple(
                    path for path in self.boundary.writable_roots
                    if path not in self.boundary.workspace_roots
                    and path not in self.boundary.git_writable_paths
                    and str(path) != boundary["session_tmp"]
                ),
                git_readable_paths=self.boundary.git_readable_paths,
                git_writable_paths=self.boundary.git_writable_paths,
                mode=SandboxMode(self.boundary.mode),
            ),
        )
        self.tasks: dict[int, asyncio.Task[None]] = {}
        self.write_lock = asyncio.Lock()

    def _build_tools(
        self,
        state: FileStateCache,
        history: FileHistory | ScopedFileHistory | None = None,
    ) -> dict[str, Any]:
        if history is None:
            history = self.history
        return {
            "ReadFile": ReadFile(
                file_cache=self.file_cache, file_state_cache=state
            ),
            "WriteFile": WriteFile(
                file_cache=self.file_cache,
                file_history=history,
                file_state_cache=state,
            ),
            "EditFile": EditFile(
                file_cache=self.file_cache,
                file_history=history,
                file_state_cache=state,
            ),
            "Glob": Glob(),
            "Grep": Grep(),
        }

    async def run(self) -> None:
        reader = asyncio.StreamReader(limit=self.max_message_bytes + 1)
        protocol = asyncio.StreamReaderProtocol(reader)
        await asyncio.get_running_loop().connect_read_pipe(lambda: protocol, sys.stdin.buffer)
        while True:
            try:
                line = await reader.readline()
            except ValueError:
                await self._write_error(None, -32600, "message exceeds configured limit")
                return
            if not line:
                return
            if len(line) > self.max_message_bytes:
                await self._write_error(None, -32600, "message exceeds configured limit")
                return
            try:
                message = json.loads(line)
                self._validate_frame(message)
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                await self._write_error(None, -32600, f"invalid request: {exc}")
                continue
            if message.get("method") == "$/cancelRequest":
                request_id = message["params"].get("id")
                task = self.tasks.get(request_id)
                if task is not None:
                    task.cancel()
                continue
            request_id = message["id"]
            task = asyncio.create_task(self._handle(request_id, message["method"], message["params"]))
            self.tasks[request_id] = task
            task.add_done_callback(lambda _task, rid=request_id: self.tasks.pop(rid, None))

    @staticmethod
    def _validate_frame(message: Any) -> None:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            raise ValueError("expected JSON-RPC 2.0 object")
        method = message.get("method")
        params = message.get("params")
        if not isinstance(method, str) or not isinstance(params, dict):
            raise ValueError("method and params have invalid types")
        if method != "$/cancelRequest" and not isinstance(message.get("id"), int):
            raise ValueError("request id must be an integer")

    async def _handle(self, request_id: int, method: str, params: dict[str, Any]) -> None:
        try:
            if method == "worker.ping":
                result: Any = {"protocol_version": PROTOCOL_VERSION}
            elif method == "test.sleep":
                seconds = params.get("seconds")
                if not isinstance(seconds, (int, float)) or not 0 <= seconds <= 60:
                    raise ValueError("invalid sleep duration")
                await asyncio.sleep(seconds)
                result = None
            else:
                result = await asyncio.to_thread(self._dispatch_sync, method, params)
            await self._write({"jsonrpc": "2.0", "id": request_id, "result": result})
        except asyncio.CancelledError:
            return
        except UnknownScopeError as exc:
            await self._write_error(request_id, UNKNOWN_SCOPE_CODE, str(exc))
        except Exception as exc:
            await self._write_error(request_id, -32602, str(exc))

    @staticmethod
    def _validate_scope_id(value: Any) -> str:
        if (
            not isinstance(value, str)
            or _SCOPE_ID_RE.fullmatch(value) is None
            or value in {".", ".."}
        ):
            raise ValueError("invalid execution scope id")
        return value

    @staticmethod
    def _validate_task_id(value: Any) -> str:
        if not isinstance(value, str) or not value or "\x00" in value:
            raise ValueError("invalid task id")
        return value

    def _required_scope_id(self, params: dict[str, Any]) -> str:
        if "scope_id" not in params:
            raise ValueError("execution scope id is required")
        return self._validate_scope_id(params["scope_id"])

    def _create_scope(self, params: dict[str, Any]) -> dict[str, str]:
        scope_id = self._required_scope_id(params)
        parent_scope_id = params.get("parent_scope_id")
        if parent_scope_id is not None:
            parent_scope_id = self._validate_scope_id(parent_scope_id)
        history_parent_scope_id = params.get(
            "history_parent_scope_id", parent_scope_id
        )
        if history_parent_scope_id is not None:
            history_parent_scope_id = self._validate_scope_id(history_parent_scope_id)
        task_id = params.get("task_id")
        if task_id is not None:
            task_id = self._validate_task_id(task_id)
        if history_parent_scope_id == scope_id:
            raise ValueError("scope cannot parent itself")

        with self._scope_lock:
            if scope_id in self._scopes or scope_id in self._closed_scopes:
                raise ValueError("execution scope id is already used")
            carried = params.get("read_state")
            if carried is not None:
                # Records exported by the previous worker for this very scope,
                # before a boundary restart. Each keeps the exact version that
                # was read, so a file changed meanwhile is still rejected.
                state = self._carried_state(carried)
            elif parent_scope_id is None:
                state = self._initial_state.clone()
            else:
                parent = self._scopes.get(parent_scope_id)
                if parent is None:
                    if parent_scope_id in self._closed_scopes:
                        raise ValueError("parent execution scope is closed")
                    raise UnknownScopeError("parent execution scope is unknown")
                # FileStateCache.clone() is lock-protected; keeping the
                # lookup and snapshot under the scope lock makes fork
                # creation atomic with respect to close/create operations.
                state = parent.state.clone()
            scope_history = (
                self.history.for_scope(
                    scope_id,
                    parent_scope_id=history_parent_scope_id,
                    task_id=task_id,
                )
                if self.history is not None
                else None
            )
            self._scopes[scope_id] = _ScopeBundle(
                state=state,
                tools=self._build_tools(state, scope_history),
                history=scope_history,
                condition=threading.Condition(),
            )
        return {"scope_id": scope_id}

    def _export_state(self) -> dict[str, Any]:
        with self._scope_lock:
            scopes = dict(self._scopes)
        return {
            "scopes": {
                scope_id: [
                    [path, v.device, v.inode, v.mtime_ns, v.size, v.digest]
                    for path, v in bundle.state.export_versions(MAX_CARRIED_READ_RECORDS)
                ]
                for scope_id, bundle in scopes.items()
            }
        }

    def _carried_state(self, rows: Any) -> FileStateCache:
        if not isinstance(rows, list) or len(rows) > MAX_CARRIED_READ_RECORDS:
            raise ValueError("invalid carried read state")
        # Start from this worker's own initial records (empty authorized write
        # placeholders) and add what the scope had read before the restart.
        state = self._initial_state.clone()
        for row in rows:
            if (
                not isinstance(row, list)
                or len(row) != 6
                or not isinstance(row[0], str)
                or not row[0]
                or "\x00" in row[0]
                or not all(isinstance(value, int) and not isinstance(value, bool) for value in row[1:5])
                or not isinstance(row[5], str)
                or _DIGEST_RE.fullmatch(row[5]) is None
            ):
                raise ValueError("invalid carried read state")
            state.record(row[0], FileVersion(*row[1:5], row[5]))
        return state

    def _close_scope(self, params: dict[str, Any]) -> None:
        scope_id = self._required_scope_id(params)
        status = params.get("status", "completed")
        if status not in _SCOPE_CLOSE_STATUSES:
            raise ValueError("invalid scope close status")
        with self._scope_lock:
            scope = self._scopes.get(scope_id)
            if scope is None:
                if scope_id in self._closed_scopes:
                    raise ValueError("execution scope is closed")
                raise UnknownScopeError("execution scope is unknown")
            with scope.condition:
                if scope.closing:
                    raise ValueError("execution scope is closing")
                scope.closing = True

        # Do not hold the global scope lock while an active file/history
        # request drains or while history persists the terminal status.
        with scope.condition:
            while scope.active_requests:
                scope.condition.wait()
        try:
            if scope.history is not None:
                scope.history.close_scope(status)
        except BaseException:
            with scope.condition:
                scope.closing = False
                scope.condition.notify_all()
            raise

        with self._scope_lock:
            if self._scopes.get(scope_id) is not scope:
                raise RuntimeError("execution scope changed while closing")
            del self._scopes[scope_id]
            self._closed_scopes.add(scope_id)

    def _acquire_scope(self, params: dict[str, Any]) -> _ScopeBundle:
        scope_id = self._required_scope_id(params)
        with self._scope_lock:
            scope = self._scopes.get(scope_id)
            if scope is None:
                if scope_id in self._closed_scopes:
                    raise ValueError("execution scope is closed")
                raise UnknownScopeError("execution scope is unknown")
            with scope.condition:
                if scope.closing:
                    raise ValueError("execution scope is closing")
                scope.active_requests += 1
            return scope

    @staticmethod
    def _release_scope(scope: _ScopeBundle) -> None:
        with scope.condition:
            scope.active_requests -= 1
            if scope.active_requests < 0:
                scope.active_requests = 0
                raise RuntimeError("execution scope lease underflow")
            if scope.active_requests == 0:
                scope.condition.notify_all()

    @contextmanager
    def _scope_lease(self, params: dict[str, Any]) -> Iterator[_ScopeBundle]:
        scope = self._acquire_scope(params)
        try:
            yield scope
        finally:
            self._release_scope(scope)

    def _dispatch_sync(self, method: str, params: dict[str, Any]) -> Any:
        if method == "scope.create":
            return self._create_scope(params)
        if method == "scope.close":
            return self._close_scope(params)
        if method == "scope.export_state":
            return self._export_state()
        if method == "file.execute":
            with self._scope_lease(params) as scope:
                tool_name = params.get("tool")
                arguments = params.get("arguments")
                if not isinstance(tool_name, str) or not isinstance(arguments, dict):
                    raise ValueError("invalid file.execute parameters")
                self.boundary.validate_tool(tool_name, arguments)
                tool = scope.tools[tool_name]
                validated = tool.params_model.model_validate(arguments)
                context = self.context.with_path_bindings(params.get("authorized_paths", []))
                result: ToolResult = asyncio.run(
                    tool.execute_authorized(validated, context)
                )
                return {
                    "output": result.output,
                    "is_error": result.is_error,
                    "identity_changes": [
                        [change.path, *change.before, *change.after]
                        for change in result.identity_changes
                    ],
                }
        if not method.startswith("history."):
            raise ValueError(f"unsupported method: {method}")
        with self._scope_lease(params) as scope:
            history = scope.history
            if history is None:
                raise ValueError("file history is not configured")
            if method == "history.begin_request":
                index = params.get("message_index")
                text = params.get("user_text")
                if not isinstance(index, int) or isinstance(index, bool) or index < 0:
                    raise ValueError("invalid request message index")
                if not isinstance(text, str):
                    raise ValueError("invalid request text")
                return history.begin_request(index, text)
            if method == "history.set_limit":
                limit = params.get("limit")
                if not isinstance(limit, int) or isinstance(limit, bool):
                    raise ValueError("invalid history limit")
                history.set_limit(limit)
                return None
            if method == "history.info":
                return history.info()
            if method == "history.make_snapshot":
                index = params.get("message_index")
                text = params.get("user_text")
                if not isinstance(index, int) or index < 0 or not isinstance(text, str):
                    raise ValueError("invalid snapshot parameters")
                history.make_snapshot(index, text)
                return None
            if method == "history.get_snapshots":
                return [
                    self._snapshot_payload(snapshot)
                    for snapshot in history.get_snapshots()
                ]
            if method == "history.has_snapshots":
                return history.has_snapshots()
            if method == "history.rewind":
                index = params.get("index")
                if isinstance(index, bool) or not isinstance(index, int):
                    raise ValueError("invalid rewind index")
                sequence = params.get("expected_sequence")
                if sequence is not None and (isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 1):
                    raise ValueError("invalid checkpoint sequence")
                return history.rewind(
                    index, expected_sequence=sequence,
                    validate_path=lambda path: self.boundary.validate_tool(
                        "WriteFile", {"file_path": path, "content": ""}
                    ),
                )
            raise ValueError(f"unsupported method: {method}")

    @staticmethod
    def _snapshot_payload(snapshot: Any) -> dict[str, Any]:
        payload = asdict(snapshot)
        payload["sequence"] = snapshot.sequence
        payload["pending_paths"] = sorted(snapshot.pending_paths)
        return payload

    async def _write_error(self, request_id: int | None, code: int, message: str) -> None:
        await self._write(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": code, "message": message[:2000]},
            }
        )

    async def _write(self, message: dict[str, Any]) -> None:
        payload = json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
        if len(payload) > self.max_message_bytes:
            payload = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": message.get("id"),
                    "error": {"code": -32001, "message": "response exceeds configured limit; use a smaller read range"},
                },
                separators=(",", ":"),
            ).encode("utf-8") + b"\n"
        async with self.write_lock:
            sys.stdout.buffer.write(payload)
            sys.stdout.buffer.flush()


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--boundary-json", required=True)
    parser.add_argument("--max-message-bytes", required=True, type=int)
    args = parser.parse_args()
    if not 128 <= args.max_message_bytes <= 64 * 1024 * 1024:
        raise SystemExit("invalid message limit")
    try:
        boundary = json.loads(args.boundary_json)
        if not isinstance(boundary, dict):
            raise ValueError("boundary must be an object")
        server = FileWorkerServer(boundary, args.max_message_bytes)
    except (json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(f"invalid worker boundary: {exc}") from exc
    asyncio.run(server.run())


if __name__ == "__main__":
    main()
