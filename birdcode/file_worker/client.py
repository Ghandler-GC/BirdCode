from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import re
import sys
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from birdcode.permissions.protected import is_exact_project_hook_config_path
from birdcode.path_security import ensure_secure_directory
from birdcode.sandbox.backend import SandboxBackend
from birdcode.sandbox.executor import (
    close_process_status,
    close_process_tree_handle,
    spawn_process,
    terminate_process_tree,
    terminate_process_tree_nowait,
)
from birdcode.sandbox.policy import SandboxMode, SandboxPolicy
from birdcode.tools.base import FileIdentityChange, ToolExecutionContext, ToolResult
from birdcode.locking import async_state_file_lock

log = logging.getLogger(__name__)

PROTOCOL_VERSION = 2
DEFAULT_MAX_MESSAGE_BYTES = 8 * 1024 * 1024
FILE_TOOLS = frozenset({"ReadFile", "WriteFile", "EditFile", "Glob", "Grep"})
READ_TOOLS = frozenset({"ReadFile", "Glob", "Grep"})
_SCOPE_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,128}\Z")
_SCOPE_CLOSE_STATUSES = frozenset({"completed", "failed", "cancelled"})
_MISSING = object()


def _validate_scope_id(value: Any, *, allow_none: bool = False) -> str | None:
    if value is None and allow_none:
        return None
    if (
        not isinstance(value, str)
        or _SCOPE_ID_RE.fullmatch(value) is None
        or value in {".", ".."}
    ):
        raise FileWorkerProtocolError("invalid execution scope id")
    return value


def _validate_task_id(value: Any) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise FileWorkerProtocolError("invalid task id")
    return value


class FileWorkerError(RuntimeError):
    pass


class FileWorkerProtocolError(FileWorkerError):
    pass


def _identity_changes(rows: object) -> tuple[FileIdentityChange, ...]:
    """Validate the worker's report of files it replaced or created itself."""
    if not isinstance(rows, list):
        raise FileWorkerProtocolError("worker returned invalid file identity changes")
    changes = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 5:
            raise FileWorkerProtocolError("worker returned an invalid file identity change")
        path, before_device, before_inode, after_device, after_inode = row
        before_absent = before_device is None and before_inode is None
        if (
            not isinstance(path, str)
            or not Path(path).is_absolute()
            or not (before_absent or (type(before_device) is int and type(before_inode) is int))
            or type(after_device) is not int
            or type(after_inode) is not int
        ):
            raise FileWorkerProtocolError("worker returned an invalid file identity change")
        changes.append(
            FileIdentityChange(path, (before_device, before_inode), (after_device, after_inode))
        )
    return tuple(changes)


class FileWorkerRemoteError(FileWorkerProtocolError):
    def __init__(self, message: str, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


# Same value as birdcode.file_worker.server.UNKNOWN_SCOPE_CODE; the client does
# not import the server module.
_UNKNOWN_SCOPE_CODE = -32004
# file.execute retries in _execute_unlocked instead, where each attempt binds
# the authorized files again (a restarted worker may have new placeholders).
_SCOPED_METHODS = ("scope.close",)


class FileWorkerCrashedError(FileWorkerError):
    pass


class FileWorkerOutcomeUnknownError(FileWorkerError):
    pass


@dataclass(frozen=True)
class _HistoryConfig:
    workspace_root: str
    session_id: str
    storage_root: str
    runtime_generation: str


@dataclass(frozen=True)
class _Boundary:
    cwd: str
    mode: str
    workspace_roots: tuple[str, ...]
    writable_roots: tuple[str, ...]
    protected_paths: tuple[str, ...]
    protected_directories: tuple[str, ...]
    deny_read: tuple[str, ...]
    session_tmp: str
    history: _HistoryConfig | None
    network_access: bool = False
    additional_writable_paths: tuple[str, ...] = ()
    # Kept apart from the late "additional" binds: an ordinary repository's
    # .git is writable but its config and hooks stay protected on top of it.
    git_readable_paths: tuple[str, ...] = ()
    git_writable_paths: tuple[str, ...] = ()

    @classmethod
    def from_context(
        cls,
        context: ToolExecutionContext,
        history: _HistoryConfig | None,
    ) -> _Boundary:
        if context.sandbox_policy is None:
            raise FileWorkerProtocolError("file worker requires a sandbox policy")
        policy = context.sandbox_policy
        cwd = str(Path(context.working_directory).expanduser().resolve(strict=False))
        if history is not None:
            history = replace(history, workspace_root=cwd)
        return cls(
            cwd=cwd,
            mode=policy.mode.value,
            workspace_roots=tuple(str(path) for path in policy.workspace_roots),
            writable_roots=tuple(str(path) for path in policy.writable_roots),
            protected_paths=tuple(str(path) for path in policy.protected_paths),
            protected_directories=tuple(
                str(path) for path in policy.protected_directories
            ),
            deny_read=tuple(str(path) for path in policy.deny_read),
            session_tmp=str(policy.session_tmp),
            history=history,
            network_access=policy.network_access,
            additional_writable_paths=tuple(
                str(path) for path in policy.additional_writable_paths
            ),
            git_readable_paths=tuple(str(path) for path in policy.git_readable_paths),
            git_writable_paths=tuple(str(path) for path in policy.git_writable_paths),
        )

    def to_json(self) -> str:
        history = None
        if self.history is not None:
            history = {
                "workspace_root": self.history.workspace_root,
                "session_id": self.history.session_id,
                "storage_root": self.history.storage_root,
            }
        return json.dumps(
            {
                "cwd": self.cwd,
                "mode": self.mode,
                "workspace_roots": self.workspace_roots,
                "writable_roots": self.writable_roots,
                "protected_paths": self.protected_paths,
                "protected_directories": self.protected_directories,
                "deny_read": self.deny_read,
                "session_tmp": self.session_tmp,
                "history": history,
                "network_access": self.network_access,
                "additional_writable_paths": self.additional_writable_paths,
                "git_readable_paths": self.git_readable_paths,
                "git_writable_paths": self.git_writable_paths,
            },
            separators=(",", ":"),
        )


class FileWorkerClient:
    """Multiplexed JSON-RPC client for one sandboxed, long-lived file process."""

    def __init__(
        self,
        backend: SandboxBackend,
        *,
        request_timeout: float = 30.0,
        startup_timeout: float = 5.0,
        close_timeout: float = 5.0,
        max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES,
    ) -> None:
        self.backend = backend
        self.request_timeout = request_timeout
        self.startup_timeout = startup_timeout
        self.close_timeout = close_timeout
        self.max_message_bytes = max_message_bytes
        self.start_count = 0
        self._process: asyncio.subprocess.Process | None = None
        self._process_tree_handle: int | None = None
        self._boundary: _Boundary | None = None
        self._history: _HistoryConfig | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._next_id = 1
        self._lifecycle_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self._boundary_condition = asyncio.Condition()
        self._active_requests = 0
        self._switching_boundary = False
        self._known_scopes: set[str] = set()
        self._scope_specs: dict[str, tuple[str | None, str | None, str | None]] = {}
        # Read records exported from the previous worker at a boundary switch,
        # handed to the next worker when it recreates each scope.
        self._carried_state: dict[str, list[Any]] = {}
        self._scope_recovery_locks: dict[str, asyncio.Lock] = {}
        self._materialized_files: dict[str, tuple[int, int]] = {}

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    def configure_history(
        self,
        *,
        workspace_root: str | Path,
        session_id: str,
        storage_root: str | Path,
    ) -> None:
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", session_id) or session_id in {".", ".."}:
            raise ValueError("invalid file history session id")
        self._history = _HistoryConfig(
            workspace_root=str(Path(workspace_root).resolve(strict=False)),
            session_id=session_id,
            storage_root=str(Path(storage_root).resolve(strict=False)),
            runtime_generation=uuid.uuid4().hex,
        )

    def derive_for_worktree(
        self,
        workspace_root: str | Path,
        *,
        session_id: str | None = None,
        storage_root: str | Path | None = None,
    ) -> FileWorkerClient:
        """Create an independent worker for a physical worktree.

        A worker's boundary is process-wide.  Rebinding this client would
        stop the parent's process and discard its scope state, so worktree
        children always receive a fresh client with the same backend and
        timeout limits.  History uses a unique session namespace even when
        both clients share the same sandbox temporary root.
        """
        child = type(self)(
            self.backend,
            request_timeout=self.request_timeout,
            startup_timeout=self.startup_timeout,
            close_timeout=self.close_timeout,
            max_message_bytes=self.max_message_bytes,
        )
        if self._history is not None:
            parent_session = self._history.session_id
            derived_session = session_id or (
                f"{parent_session[:80]}-wt-{uuid.uuid4().hex}"
            )
            child.configure_history(
                workspace_root=workspace_root,
                session_id=derived_session,
                storage_root=storage_root or self._history.storage_root,
            )
        elif session_id is not None:
            if storage_root is None:
                raise ValueError("storage_root is required for a new history namespace")
            child.configure_history(
                workspace_root=workspace_root,
                session_id=session_id,
                storage_root=storage_root,
            )
        return child

    async def create_scope(
        self,
        context: ToolExecutionContext,
        *,
        scope_id: str | None = None,
        parent_scope_id: str | None = None,
        history_parent_scope_id: str | None = None,
        task_id: str | None = None,
    ) -> str:
        """Create an isolated file-state scope in the current worker."""
        if scope_id is None:
            scope_id = f"scope-{uuid.uuid4().hex}"
        _validate_scope_id(scope_id)
        boundary = _Boundary.from_context(context, self._history)
        _validate_scope_id(parent_scope_id, allow_none=True)
        _validate_scope_id(history_parent_scope_id, allow_none=True)
        if task_id is not None:
            _validate_task_id(task_id)
        if (
            scope_id in self._known_scopes
            and self.is_running
            and self._boundary == boundary
        ):
            return scope_id
        params: dict[str, Any] = {"scope_id": scope_id}
        if parent_scope_id is not None:
            params["parent_scope_id"] = parent_scope_id
        if history_parent_scope_id is not None:
            params["history_parent_scope_id"] = history_parent_scope_id
        if task_id is not None:
            params["task_id"] = task_id
        carried = self._carried_state.pop(scope_id, None)
        if carried:
            params["read_state"] = carried
        result = await self.request("scope.create", params, context)
        if not isinstance(result, dict) or result.get("scope_id") != scope_id:
            raise FileWorkerProtocolError("worker returned an invalid scope result")
        self._known_scopes.add(scope_id)
        self._scope_specs[scope_id] = (parent_scope_id, task_id, history_parent_scope_id)
        return scope_id

    async def close_scope(
        self,
        scope_id: str,
        context: ToolExecutionContext,
        status: str = "completed",
    ) -> None:
        """Close a scope and reject any subsequent requests using it."""
        _validate_scope_id(scope_id)
        if status not in _SCOPE_CLOSE_STATUSES:
            raise FileWorkerProtocolError("invalid scope close status")
        await self._ensure_scope_available(context, scope_id)
        await self.request(
            "scope.close", {"scope_id": scope_id, "status": status}, context
        )
        self._known_scopes.discard(scope_id)
        self._scope_specs.pop(scope_id, None)
        self._carried_state.pop(scope_id, None)

    async def execute(
        self, tool_name: str, arguments: dict[str, Any], context: ToolExecutionContext,
    ) -> ToolResult:
        try:
            context = self._materialized_context(context)
        except (OSError, PermissionError) as exc:
            return ToolResult(f"Error: {exc}", True)
        if (tool_name not in {"WriteFile", "EditFile"} or context is None
                or not isinstance(arguments.get("file_path"), str)):
            return await self._execute_unlocked(tool_name, arguments, context)
        path = context.resolve_path(arguments.get("file_path", ""))
        # Workers intentionally have a private HOME. Coordinate their writes
        # in the host's shared lock namespace, without granting sandbox access
        # to the user's control files or lock directory.
        try:
            async with async_state_file_lock(path):
                try:
                    return await self._execute_unlocked(tool_name, arguments, context)
                except (asyncio.CancelledError, FileWorkerOutcomeUnknownError):
                    # A cancelled RPC may still have a thread writing remotely.
                    # Stop it before releasing the host's ownership of the path.
                    await self._stop_after_requests()
                    raise
        except TimeoutError as error:
            return ToolResult(output=f"Error: {error}", is_error=True)

    async def _execute_unlocked(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        context: ToolExecutionContext,
    ) -> ToolResult:
        if tool_name not in FILE_TOOLS:
            raise FileWorkerProtocolError(f"unsupported tool: {tool_name}")
        try:
            scope_id = _validate_scope_id(
                context.execution_scope_id if context is not None else None
            )
        except FileWorkerProtocolError as exc:
            return ToolResult(output=f"Error: {exc}", is_error=True)
        attempts = 2 if tool_name in READ_TOOLS else 1
        attempt = 0
        scope_recreated = False
        while True:
            try:
                await self._ensure_scope_available(context, scope_id)
                context = self._materialized_context(context)
                result = await self.request(
                    "file.execute",
                    {
                        "tool": tool_name,
                        "arguments": arguments,
                        "scope_id": scope_id,
                        "authorized_paths": [list(row) for row in context.authorized_paths],
                    },
                    context,
                )
                if not isinstance(result, dict):
                    raise FileWorkerProtocolError("worker returned a non-object result")
                output = result.get("output")
                is_error = result.get("is_error")
                if not isinstance(output, str) or not isinstance(is_error, bool):
                    raise FileWorkerProtocolError("worker returned an invalid tool result")
                return ToolResult(
                    output=output,
                    is_error=is_error,
                    identity_changes=_identity_changes(result.get("identity_changes", [])),
                )
            except FileWorkerCrashedError as exc:
                if tool_name not in READ_TOOLS:
                    raise FileWorkerOutcomeUnknownError(
                        "file worker stopped during a write; the operation may have completed"
                    ) from exc
                if attempt + 1 >= attempts:
                    raise
                attempt += 1
                await self._stop_after_requests()
            except TimeoutError as exc:
                if tool_name not in READ_TOOLS:
                    raise FileWorkerOutcomeUnknownError(
                        "file worker timed out during a write; the operation may have completed"
                    ) from exc
                raise
            except FileWorkerRemoteError as exc:
                if (
                    exc.code == _UNKNOWN_SCOPE_CODE
                    and not scope_recreated
                    and scope_id in self._scope_specs
                ):
                    # The request switched the worker to another boundary
                    # after the scope check had passed. The worker rejects an
                    # unknown scope before doing anything, so recreating the
                    # scope and sending the request again repeats no effect.
                    scope_recreated = True
                    self._known_scopes.discard(scope_id)
                    continue
                return ToolResult(output=f"Error: {exc}", is_error=True)

    async def request(
        self,
        method: str,
        params: dict[str, Any],
        context: ToolExecutionContext,
    ) -> Any:
        try:
            return await self._request_once(method, params, context)
        except FileWorkerRemoteError as exc:
            if exc.code == _UNKNOWN_SCOPE_CODE and method == "scope.create":
                parents = {
                    params.get("parent_scope_id"),
                    params.get("history_parent_scope_id"),
                } & set(self._scope_specs)
                if not parents:
                    raise
                # Creating this scope switched the worker to another boundary,
                # so its parents are gone; nothing was created. Restore the
                # parents in the new worker and create the scope once more.
                for parent in sorted(parents):
                    self._known_scopes.discard(parent)
                    await self._ensure_scope_available(context, parent)
                return await self._request_once(method, params, context)
            scope_id = self._scope_of(method, params, context)
            if exc.code != _UNKNOWN_SCOPE_CODE or scope_id not in self._scope_specs:
                raise
        # The request switched the worker to another boundary, which started a
        # new process without our scopes after the scope check had passed. The
        # worker rejects an unknown scope before doing anything, so recreating
        # the scope and sending the request again cannot repeat an effect.
        self._known_scopes.discard(scope_id)
        await self._ensure_scope_available(context, scope_id)
        return await self._request_once(method, params, context)

    @staticmethod
    def _scope_of(method: str, params: dict[str, Any], context: ToolExecutionContext) -> Any:
        if method in _SCOPED_METHODS:
            return params.get("scope_id")
        if method.startswith("history."):
            return params.get("scope_id", getattr(context, "execution_scope_id", None))
        return None

    async def _request_once(
        self,
        method: str,
        params: dict[str, Any],
        context: ToolExecutionContext,
    ) -> Any:
        request_params = params
        if method.startswith("history."):
            request_params = self._history_params(params, context)
            await self._ensure_scope_available(
                context, request_params["scope_id"]
            )
        boundary = _Boundary.from_context(context, self._history)
        request_id: int | None = None
        acquired = False
        try:
            await asyncio.wait_for(
                self._acquire_boundary(boundary), timeout=self.startup_timeout
            )
            acquired = True
            async with asyncio.timeout(self.request_timeout):
                request_id = self._next_id
                self._next_id += 1
                message = {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": method,
                    "params": request_params,
                }
                payload = self._encode(message)
                loop = asyncio.get_running_loop()
                future: asyncio.Future[Any] = loop.create_future()
                self._pending[request_id] = future
                await self._send(payload)
                return await future
        except (TimeoutError, asyncio.CancelledError):
            if request_id is not None:
                self._pending.pop(request_id, None)
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(
                        self._send(
                            self._encode(
                                {
                                    "jsonrpc": "2.0",
                                    "method": "$/cancelRequest",
                                    "params": {"id": request_id},
                                }
                            )
                        ),
                        timeout=1.0,
                    )
            raise
        finally:
            if request_id is not None:
                self._pending.pop(request_id, None)
            if acquired:
                await self._release_boundary()

    @staticmethod
    def _history_params(
        params: dict[str, Any], context: ToolExecutionContext
    ) -> dict[str, Any]:
        if context is None:
            raise FileWorkerProtocolError(
                "history RPC requires an execution context"
            )
        scope_id = _validate_scope_id(context.execution_scope_id)
        request_params = dict(params)
        explicit_scope_id = request_params.get("scope_id", _MISSING)
        if explicit_scope_id is not _MISSING:
            explicit_scope_id = _validate_scope_id(explicit_scope_id)
            if explicit_scope_id != scope_id:
                raise FileWorkerProtocolError(
                    "history RPC scope does not match execution context"
                )
        else:
            request_params["scope_id"] = scope_id
        return request_params

    async def _ensure_scope_available(
        self, context: ToolExecutionContext, scope_id: Any
    ) -> None:
        """Recreate known scopes after a worker process boundary restart."""
        recovery_lock = self._scope_recovery_locks.setdefault(
            scope_id, asyncio.Lock()
        )
        async with recovery_lock:
            if scope_id in self._known_scopes:
                return
            spec = self._scope_specs.get(scope_id)
            if spec is None:
                return

            parent_scope_id, task_id, history_parent_scope_id = spec
            if parent_scope_id is not None:
                await self._ensure_scope_available(context, parent_scope_id)
            if history_parent_scope_id is not None and history_parent_scope_id != parent_scope_id:
                await self._ensure_scope_available(context, history_parent_scope_id)
            kwargs: dict[str, Any] = {
                "scope_id": scope_id,
                "parent_scope_id": parent_scope_id,
                "task_id": task_id,
            }
            try:
                supports_history_parent = (
                    "history_parent_scope_id"
                    in inspect.signature(self.create_scope).parameters
                )
            except (TypeError, ValueError):
                supports_history_parent = True
            if supports_history_parent:
                kwargs["history_parent_scope_id"] = history_parent_scope_id
            await self.create_scope(context, **kwargs)
    async def rebind(self, context: ToolExecutionContext) -> None:
        """Eagerly invalidate the current process after an execution-boundary change."""
        del context
        async with asyncio.timeout(self.close_timeout):
            await self._stop_after_requests(carry_state=True)

    async def close(self) -> None:
        try:
            async with asyncio.timeout(self.close_timeout):
                await self._stop_after_requests()
        except TimeoutError:
            self.terminate_nowait()
        self._known_scopes.clear()
        self._scope_specs.clear()
        self._carried_state.clear()

    def terminate_nowait(self) -> None:
        """Best-effort emergency cleanup when the owning event loop has exited."""
        process = self._process
        if process is not None and process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                terminate_process_tree_nowait(
                    process,
                    process_tree_handle=self._process_tree_handle,
                )
        close_process_tree_handle(self._process_tree_handle)
        if process is not None:
            close_process_status(process)
        self._process_tree_handle = None

    async def _acquire_boundary(self, boundary: _Boundary) -> None:
        should_start = False
        async with self._boundary_condition:
            while self._switching_boundary or (
                self._active_requests > 0
                and (self._boundary != boundary or not self.is_running)
            ):
                await self._boundary_condition.wait()
            if self._active_requests == 0 and (
                self._boundary != boundary or not self.is_running
            ):
                self._switching_boundary = True
                should_start = True
            else:
                self._active_requests += 1
                return
        if should_start:
            error: BaseException | None = None
            try:
                await self._ensure_started(boundary)
            except BaseException as exc:
                error = exc
            async with self._boundary_condition:
                self._switching_boundary = False
                if error is None:
                    self._active_requests += 1
                self._boundary_condition.notify_all()
            if error is not None:
                raise error

    async def _release_boundary(self) -> None:
        async with self._boundary_condition:
            self._active_requests -= 1
            if self._active_requests < 0:
                self._active_requests = 0
                raise RuntimeError("file worker boundary lease underflow")
            if self._active_requests == 0:
                self._boundary_condition.notify_all()

    async def _stop_after_requests(self, *, carry_state: bool = False) -> None:
        async with self._boundary_condition:
            while self._switching_boundary or self._active_requests > 0:
                await self._boundary_condition.wait()
            self._switching_boundary = True
        try:
            await self._discard_process(carry_state=carry_state)
        finally:
            async with self._boundary_condition:
                self._switching_boundary = False
                self._boundary_condition.notify_all()

    async def _ensure_started(self, boundary: _Boundary) -> None:
        async with self._lifecycle_lock:
            if self.is_running and self._boundary == boundary:
                return
            await self._stop_locked(carry_state=True)
            await self._start_locked(boundary)

    async def _start_locked(self, boundary: _Boundary) -> None:
        policy = self._policy_from_boundary(boundary)
        launch_policy = self._worker_launch_policy(policy, boundary.history)
        self._prepare_additional_write_paths(launch_policy)
        argv = (
            sys.executable,
            # `-m` would put the working directory, the user's project, first
            # on sys.path, so a project file named like an imported module
            # (argparse.py, birdcode/) would run inside the worker.
            "-P",
            "-m",
            "birdcode.file_worker.server",
            "--boundary-json",
            boundary.to_json(),
            "--max-message-bytes",
            str(self.max_message_bytes),
        )
        command = self.backend.build_command(
            argv, policy=launch_policy, cwd=boundary.cwd
        )
        self._process, self._process_tree_handle = await spawn_process(
            command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=boundary.cwd,
            env=self._worker_environment(boundary),
        )
        self._boundary = boundary
        self.start_count += 1
        self._reader_task = asyncio.create_task(self._read_responses())
        self._stderr_task = asyncio.create_task(self._drain_stderr())
        try:
            result = await asyncio.wait_for(
                self._request_started("worker.ping", {}),
                timeout=self.startup_timeout,
            )
        except Exception:
            await self._stop_locked()
            raise
        if result != {"protocol_version": PROTOCOL_VERSION}:
            await self._stop_locked()
            raise FileWorkerProtocolError("file worker protocol version mismatch")

    async def _request_started(self, method: str, params: dict[str, Any]) -> Any:
        request_id = self._next_id
        self._next_id += 1
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            await self._send(
                self._encode(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "method": method,
                        "params": params,
                    }
                )
            )
            return await future
        finally:
            self._pending.pop(request_id, None)

    async def _send(self, payload: bytes) -> None:
        process = self._process
        if process is None or process.stdin is None or process.returncode is not None:
            raise FileWorkerCrashedError("file worker is not running")
        async with self._write_lock:
            try:
                process.stdin.write(payload)
                await process.stdin.drain()
            except (BrokenPipeError, ConnectionError) as exc:
                raise FileWorkerCrashedError("file worker connection closed") from exc

    def _encode(self, message: dict[str, Any]) -> bytes:
        try:
            payload = json.dumps(
                message, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8") + b"\n"
        except (TypeError, ValueError) as exc:
            raise FileWorkerProtocolError(f"message is not JSON serializable: {exc}") from exc
        if len(payload) > self.max_message_bytes:
            raise FileWorkerProtocolError(
                f"message exceeds {self.max_message_bytes} byte limit"
            )
        return payload

    async def _read_responses(self) -> None:
        process = self._process
        assert process is not None and process.stdout is not None
        try:
            while True:
                line = await process.stdout.readline()
                if not line:
                    raise FileWorkerCrashedError("file worker exited")
                if len(line) > self.max_message_bytes:
                    raise FileWorkerProtocolError("worker response exceeds message limit")
                try:
                    message = json.loads(line)
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise FileWorkerProtocolError("worker returned invalid JSON") from exc
                if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
                    raise FileWorkerProtocolError("worker returned an invalid JSON-RPC frame")
                request_id = message.get("id")
                if not isinstance(request_id, int):
                    raise FileWorkerProtocolError("worker response has an invalid id")
                future = self._pending.get(request_id)
                if future is None or future.done():
                    continue
                if "error" in message:
                    error = message["error"]
                    detail = error.get("message", "unknown error") if isinstance(error, dict) else "unknown error"
                    code = error.get("code") if isinstance(error, dict) else None
                    future.set_exception(
                        FileWorkerRemoteError(str(detail), code if isinstance(code, int) else None)
                    )
                elif "result" in message:
                    future.set_result(message["result"])
                else:
                    future.set_exception(
                        FileWorkerProtocolError("worker response has no result or error")
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            error = exc if isinstance(exc, FileWorkerError) else FileWorkerCrashedError(str(exc))
            for future in list(self._pending.values()):
                if not future.done():
                    future.set_exception(error)

    async def _drain_stderr(self) -> None:
        process = self._process
        assert process is not None and process.stderr is not None
        while True:
            line = await process.stderr.readline()
            if not line:
                return
            log.warning("file worker: %s", line.decode(errors="replace").rstrip())

    async def _discard_process(self, *, carry_state: bool = False) -> None:
        async with self._lifecycle_lock:
            await self._stop_locked(carry_state=carry_state)

    async def _export_read_state(self) -> None:
        """Keep each scope's read records before a deliberate boundary restart.

        Only a healthy worker is asked, briefly; crashes, timeouts and normal
        shutdown skip this, so a stuck worker never delays recovery. Losing the
        records only means the model reads those files again. Scopes the old
        worker never recreated keep the records carried from the switch before.
        """
        if not self.is_running or not self._known_scopes:
            return
        try:
            result = await asyncio.wait_for(
                self._request_started("scope.export_state", {}), timeout=2.0
            )
        except Exception:
            return
        scopes = result.get("scopes") if isinstance(result, dict) else None
        if not isinstance(scopes, dict):
            return
        for scope_id, rows in scopes.items():
            if scope_id in self._scope_specs and isinstance(rows, list):
                self._carried_state[scope_id] = rows

    async def _stop_locked(self, *, carry_state: bool = False) -> None:
        if carry_state:
            await self._export_read_state()
        process = self._process
        process_tree_handle = self._process_tree_handle
        reader = self._reader_task
        stderr = self._stderr_task
        self._process = None
        self._process_tree_handle = None
        self._reader_task = None
        self._stderr_task = None
        self._boundary = None
        self._known_scopes.clear()
        try:
            if process is not None and process.returncode is None:
                await terminate_process_tree(
                    process,
                    process_tree_handle=process_tree_handle,
                )
        finally:
            close_process_tree_handle(process_tree_handle)
            if process is not None:
                close_process_status(process)
        current = asyncio.current_task()
        for task in (reader, stderr):
            if task is not None and task is not current:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        error = FileWorkerCrashedError("file worker stopped")
        for future in list(self._pending.values()):
            if not future.done():
                future.set_exception(error)
        self._pending.clear()

    @staticmethod
    def _policy_from_boundary(boundary: _Boundary) -> SandboxPolicy:
        session_tmp = Path(boundary.session_tmp)
        writable = tuple(Path(path) for path in boundary.writable_roots)
        git_writable = tuple(Path(path) for path in boundary.git_writable_paths)
        if boundary.additional_writable_paths:
            additional = tuple(Path(path) for path in boundary.additional_writable_paths)
        elif boundary.mode == SandboxMode.READ_ONLY.value:
            additional = tuple(path for path in writable if path != session_tmp)
        else:
            standard = {
                session_tmp,
                *(Path(path) for path in boundary.workspace_roots),
                *git_writable,
            }
            additional = tuple(path for path in writable if path not in standard)
        return SandboxPolicy(
            workspace_roots=tuple(Path(path) for path in boundary.workspace_roots),
            session_tmp=session_tmp,
            protected_paths=tuple(Path(path) for path in boundary.protected_paths),
            protected_directories=tuple(
                Path(path) for path in boundary.protected_directories
            ),
            deny_read=tuple(Path(path) for path in boundary.deny_read),
            additional_writable_paths=additional,
            git_readable_paths=tuple(Path(path) for path in boundary.git_readable_paths),
            git_writable_paths=git_writable,
            network_access=boundary.network_access,
            mode=SandboxMode(boundary.mode),
        )

    @staticmethod
    def _worker_environment(boundary: _Boundary) -> dict[str, str]:
        """Do not copy provider keys, credentials, or other Agent secrets."""
        return {
            "HOME": boundary.session_tmp,
            "LANG": os.environ.get("LANG", "C.UTF-8"),
            "PATH": os.defpath,
            "PYTHONIOENCODING": "utf-8",
            "TMPDIR": boundary.session_tmp,
            "TMP": boundary.session_tmp,
            "TEMP": boundary.session_tmp,
        }

    def _worker_launch_policy(
        self, policy: SandboxPolicy, history: _HistoryConfig | None = None,
    ) -> SandboxPolicy:
        if history is None or policy.mode is SandboxMode.FULL_ACCESS:
            return policy
        workspace = Path(history.workspace_root).resolve(strict=False)
        storage = Path(history.storage_root)
        stable = workspace / ".birdcode"
        if workspace not in policy.workspace_roots:
            raise FileWorkerProtocolError("history workspace is outside worker roots")
        if storage == stable:
            anchor = workspace
        elif storage == policy.session_tmp or storage.is_relative_to(policy.session_tmp):
            anchor = policy.session_tmp
        else:
            raise FileWorkerProtocolError("history storage is not a managed history root")
        directory = ensure_secure_directory(
            storage / "file-history" / history.session_id, root=anchor,
        )
        # Only the internal worker process receives this bind. Its RPC tool
        # contexts retain the original policy, as do all model Shell calls.
        return replace(policy, additional_writable_paths=(
            *policy.additional_writable_paths, directory,
        ))

    def _materialized_context(self, context: ToolExecutionContext) -> ToolExecutionContext:
        bindings = []
        for raw, resolved, device, inode in context.authorized_paths:
            if device is None and resolved in self._materialized_files:
                path = Path(resolved)
                observed = path.stat(follow_symlinks=False)
                identity = observed.st_dev, observed.st_ino
                if identity != self._materialized_files[resolved] or observed.st_size != 0:
                    raise PermissionError("Authorized placeholder changed; request new approval")
                device, inode = identity
            bindings.append((raw, resolved, device, inode))
        return replace(context, authorized_paths=tuple(bindings))

    def _create_write_placeholder(self, path: Path) -> None:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            observed = os.fstat(fd)
            self._materialized_files[str(path)] = observed.st_dev, observed.st_ino
        finally:
            os.close(fd)

    def _prepare_additional_write_paths(self, policy: SandboxPolicy) -> None:
        for path in policy.additional_writable_paths:
            if path.is_symlink():
                raise FileWorkerProtocolError(
                    f"authorized write path may not be a symlink: {path}"
                )
            if path.exists():
                continue
            is_hook_config = any(
                is_exact_project_hook_config_path(root, path)
                for root in policy.workspace_roots
            )
            if is_hook_config:
                # The parent tree is itself protected by the sandbox.  Create
                # only the approved leaf's directory scaffolding before the
                # final bind; sibling files remain protected in the worker.
                for parent in (path.parent.parent, path.parent):
                    if parent.exists():
                        if parent.is_symlink() or not parent.is_dir():
                            raise FileWorkerProtocolError(
                                f"authorized write parent is not a directory: {parent}"
                            )
                        continue
                    parent.mkdir()
                self._create_write_placeholder(path)
                continue
            if not path.parent.is_dir():
                raise FileWorkerProtocolError(
                    f"authorized write parent does not exist: {path.parent}"
                )
            self._create_write_placeholder(path)
