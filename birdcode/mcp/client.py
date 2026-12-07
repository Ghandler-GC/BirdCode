from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Callable
from contextlib import AsyncExitStack, suppress
from typing import Any

import httpx
from mcp import ClientSession, types
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

from birdcode.config import MCPServerConfig, build_child_env, resolve_env_vars
from birdcode.runtime.cancellation import CancellationResult, CancellationStatus
from birdcode.sandbox import SandboxBackend, SandboxPolicy

logger = logging.getLogger(__name__)

DEFAULT_TOOL_DISCOVERY_TIMEOUT = 30.0
DEFAULT_CONNECT_TIMEOUT = 30.0
DEFAULT_CLOSE_TIMEOUT = 5.0
DEFAULT_CANCEL_TIMEOUT = 3.0


class MCPClient:
    def __init__(
        self,
        config: MCPServerConfig,
        *,
        sandbox_backend: SandboxBackend | None = None,
        sandbox_policy: SandboxPolicy | None = None,
        tool_discovery_timeout: float = DEFAULT_TOOL_DISCOVERY_TIMEOUT,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        close_timeout: float = DEFAULT_CLOSE_TIMEOUT,
        cancel_timeout: float = DEFAULT_CANCEL_TIMEOUT,
    ) -> None:
        if config.is_stdio and sandbox_backend is None and sandbox_policy is None:
            raise ValueError("stdio MCP requires an explicit sandbox boundary")
        if (sandbox_backend is None) != (sandbox_policy is None):
            raise ValueError(
                "stdio MCP sandbox requires both a backend and a policy"
            )
        self.config = config
        self.name = config.name
        self._session: ClientSession | None = None
        self._stack: AsyncExitStack | None = None
        self._alive = False
        self._sandbox_backend = sandbox_backend
        self._sandbox_policy = sandbox_policy
        self._tool_discovery_timeout = tool_discovery_timeout
        self._connect_timeout = connect_timeout
        self._close_timeout = close_timeout
        self._cancel_timeout = cancel_timeout
        self._orphaned_calls: set[asyncio.Task[types.CallToolResult]] = set()
        self._task_tools_supported = False
        self._task_cancel_supported = False
        self._remote_tasks: dict[str, types.Task] = {}
        self.last_cancellation: CancellationResult | None = None


    @property
    def is_alive(self) -> bool:
        return self._alive

    @property
    def supports_task_tools(self) -> bool:
        """The server accepts tool calls as tasks (``tasks.requests.tools.call``)."""
        return self._task_tools_supported

    @property
    def supports_task_cancel(self) -> bool:
        """The server accepts ``tasks/cancel`` (``tasks.cancel``)."""
        return self._task_cancel_supported

    def mark_unavailable(self) -> None:
        self._alive = False

    def _forget_orphaned_call(
        self, task: asyncio.Task[types.CallToolResult]
    ) -> None:
        self._orphaned_calls.discard(task)
        with suppress(asyncio.CancelledError, Exception):
            task.exception()


    async def connect(self) -> None:
        if self._alive:
            return

        if self._stack is not None:
            # 被标记为不可用的旧连接仍持有服务进程和传输任务。必须在当前任务中
            # 显式关闭；直接覆盖会让垃圾回收在其他任务里退出 anyio 取消范围，
            # 进而把 CancelledError 注入后续工具调用。
            self._session = None
            await self._cleanup_stack(timeout=self._close_timeout)

        self._stack = AsyncExitStack()
        await self._stack.__aenter__()

        try:
            async with asyncio.timeout(self._connect_timeout):
                if self.config.is_stdio:
                    read, write = await self._connect_stdio()
                else:
                    read, write = await self._connect_http()

                session = await self._stack.enter_async_context(
                    ClientSession(read, write)
                )
                initialized = await session.initialize()
                self._session = session
                tasks = getattr(initialized.capabilities, "tasks", None)
                requests = getattr(tasks, "requests", None)
                tools = getattr(requests, "tools", None)
                self._task_tools_supported = (
                    getattr(tools, "call", None) is not None
                )
                self._task_cancel_supported = (
                    getattr(tasks, "cancel", None) is not None
                )
                self._alive = True
                logger.info("MCP server '%s' connected", self.name)
        except BaseException:
            self._alive = False
            self._session = None
            await self._cleanup_stack(timeout=self._close_timeout)
            raise


    async def _connect_stdio(self) -> tuple[Any, Any]:
        assert self._stack is not None
        assert self.config.command is not None

        params = self._stdio_parameters()
        devnull = open(os.devnull, "w")
        self._stack.callback(devnull.close)
        read, write = await self._stack.enter_async_context(
            stdio_client(params, errlog=devnull)
        )
        return read, write

    def _stdio_parameters(self) -> StdioServerParameters:
        assert self.config.command is not None
        argv = (self.config.command, *self.config.args)
        cwd = None
        if self._sandbox_policy is not None and self._sandbox_backend is not None:
            workspace = self._sandbox_policy.workspace_roots[0]
            argv = self._sandbox_backend.build_command(
                argv,
                policy=self._sandbox_policy,
                cwd=workspace,
            )
            cwd = str(workspace)
        return StdioServerParameters(
            command=argv[0],
            args=list(argv[1:]),
            env=build_child_env(self.config.env),
            cwd=cwd,
        )

    def set_sandbox_boundary(
        self,
        backend: SandboxBackend | None,
        policy: SandboxPolicy | None,
    ) -> None:
        if (backend is None) != (policy is None):
            raise ValueError(
                "stdio MCP sandbox requires both a backend and a policy"
            )
        if self._alive:
            raise RuntimeError(
                "cannot replace the stdio MCP sandbox while the client is connected"
            )
        self._sandbox_backend = backend
        self._sandbox_policy = policy

    def validate_execution_policy(self, policy: SandboxPolicy) -> None:
        """A queued boundary update must not leave a live host client usable."""
        if self.config.is_stdio and self._sandbox_policy != policy:
            raise RuntimeError("MCP sandbox boundary update is pending; retry after synchronization")

    async def _connect_http(self) -> tuple[Any, Any]:
        assert self._stack is not None
        assert self.config.url is not None

        resolved_headers = {
            k: resolve_env_vars(v) for k, v in self.config.headers.items()
        }
        http_client = httpx.AsyncClient(
            headers=resolved_headers,
            follow_redirects=True,
            timeout=httpx.Timeout(
                connect=self._connect_timeout,
                read=None,
                write=30.0,
                pool=30.0,
            ),
        )
        await self._stack.enter_async_context(http_client)

        result = await self._stack.enter_async_context(
            streamable_http_client(self.config.url, http_client=http_client)
        )
        read, write = result[0], result[1]
        return read, write


    async def list_tools(self) -> list[types.Tool]:
        assert self._session is not None
        tools: list[types.Tool] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        async with asyncio.timeout(self._tool_discovery_timeout):
            while True:
                result = await self._session.list_tools(cursor=cursor)
                tools.extend(result.tools)
                next_cursor = result.nextCursor
                if next_cursor is None:
                    return tools
                if next_cursor in seen_cursors:
                    raise RuntimeError(
                        f"MCP server '{self.name}' returned a repeated cursor "
                        "while listing tools"
                    )
                seen_cursors.add(next_cursor)
                cursor = next_cursor


    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        progress_callback: Any = None,
        meta: dict[str, Any] | None = None,
        on_task_created: Callable[[str], None] | None = None,
        task_support: str | None = None,
    ) -> types.CallToolResult:
        """Call *name*; *meta* goes into the request's ``_meta``.

        *task_support* is the tool's ``execution.taskSupport``. The call runs
        as a task only when the server accepts task tool calls and the tool
        allows it ("optional" or "required"); a tool that declares nothing is
        "forbidden" and must be called plainly. *on_task_created* receives the
        remote task id as soon as the server has created the task.
        """
        assert self._session is not None
        self.last_cancellation = None
        if self._task_tools_supported and task_support in (
            types.TASK_OPTIONAL,
            types.TASK_REQUIRED,
        ):
            return await self._call_tool_as_task(
                name,
                arguments,
                progress_callback=progress_callback,
                meta=meta,
                on_task_created=on_task_created,
            )
        options: dict[str, Any] = {}
        if progress_callback is not None:
            options["progress_callback"] = progress_callback
        if meta:
            options["meta"] = meta
        request = self._session.call_tool(name, arguments, **options)
        call_task = asyncio.create_task(request)
        try:
            return await asyncio.shield(call_task)
        except asyncio.CancelledError:
            call_task.cancel()
            try:
                await asyncio.wait_for(
                    asyncio.shield(call_task), timeout=self._cancel_timeout
                )
            except asyncio.CancelledError:
                pass
            except TimeoutError:
                self.mark_unavailable()
                self._orphaned_calls.add(call_task)
                call_task.add_done_callback(self._forget_orphaned_call)
                logger.warning(
                    "MCP tool call '%s' on '%s' did not cancel within %.1fs",
                    name,
                    self.name,
                    self._cancel_timeout,
                )
            self.last_cancellation = CancellationResult(
                CancellationStatus.UNKNOWN,
                message="The MCP server did not provide a durable task handle",
                remote=True,
            )
            raise

    def get_remote_task(self, task_id: str) -> types.Task | None:
        return self._remote_tasks.get(task_id)

    async def _call_tool_as_task(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        progress_callback: Any = None,
        meta: dict[str, Any] | None = None,
        on_task_created: Callable[[str], None] | None = None,
    ) -> types.CallToolResult:
        assert self._session is not None
        created = await self._session.send_request(
            types.ClientRequest(
                types.CallToolRequest(
                    params=types.CallToolRequestParams(
                        name=name,
                        arguments=arguments,
                        task=types.TaskMetadata(),
                        _meta=types.RequestParams.Meta(**meta) if meta else None,
                    )
                )
            ),
            types.CreateTaskResult,
            progress_callback=progress_callback,
        )
        remote = created.task
        self._remote_tasks[remote.taskId] = remote
        if on_task_created is not None:
            on_task_created(remote.taskId)
        try:
            while True:
                finished = await self._finished_task_result(remote)
                if finished is not None:
                    return finished
                status = str(remote.status)
                if progress_callback is not None:
                    await progress_callback(
                        0,
                        None,
                        f"remote task {remote.taskId}: {status}",
                    )
                poll_ms = remote.pollInterval or 1000
                await asyncio.sleep(max(0.1, min(float(poll_ms) / 1000.0, 30.0)))
                remote = await self.query_remote_task(remote.taskId)
        except asyncio.CancelledError:
            self.last_cancellation = await self._cancel_remote_after_interrupt(
                remote.taskId
            )
            raise

    async def query_remote_task(self, task_id: str) -> types.GetTaskResult:
        assert self._session is not None
        async with asyncio.timeout(self._tool_discovery_timeout):
            result = await self._session.send_request(
                types.ClientRequest(
                    types.GetTaskRequest(
                        params=types.GetTaskRequestParams(taskId=task_id)
                    )
                ),
                types.GetTaskResult,
            )
        self._remote_tasks[task_id] = types.Task.model_validate(
            result.model_dump(by_alias=True)
        )
        return result

    async def _task_result(self, task_id: str) -> types.GetTaskPayloadResult:
        assert self._session is not None
        async with asyncio.timeout(self._tool_discovery_timeout):
            return await self._session.send_request(
                types.ClientRequest(
                    types.GetTaskPayloadRequest(
                        params=types.GetTaskPayloadRequestParams(taskId=task_id)
                    )
                ),
                types.GetTaskPayloadResult,
            )

    async def _finished_task_result(self, remote: Any) -> types.CallToolResult | None:
        """The tool result of a remote task in a final state; None while it runs."""

        status = str(remote.status)
        if status == "completed":
            payload = await self._task_result(remote.taskId)
            return types.CallToolResult.model_validate(
                payload.model_dump(by_alias=True)
            )
        if status == "failed":
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=(
                            remote.statusMessage
                            or f"Remote MCP task {remote.taskId} failed"
                        ),
                    )
                ],
                isError=True,
            )
        if status == "cancelled":
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=f"Remote MCP task {remote.taskId} was cancelled",
                    )
                ],
                isError=True,
            )
        return None

    async def remote_task_outcome(self, task_id: str) -> types.CallToolResult | None:
        """The result of a task this server ran for an earlier call.

        Used after a restart to learn what an interrupted call did. Returns None
        while the task is still running; raises when the server cannot answer.
        """

        if self._session is None or not self._alive:
            raise RuntimeError(f"MCP server '{self.name}' is not connected")
        remote = await self.query_remote_task(task_id)
        return await self._finished_task_result(remote)

    async def _cancel_remote_after_interrupt(
        self, task_id: str
    ) -> CancellationResult:
        return await self.cancel_remote_task(task_id)

    async def cancel_remote_task(self, task_id: str) -> CancellationResult:
        assert self._session is not None
        if not self._task_cancel_supported:
            # A server that does not declare tasks.cancel must not be sent one.
            return CancellationResult(
                CancellationStatus.UNKNOWN,
                task_id=task_id,
                message=(
                    f"MCP server '{self.name}' does not support tasks/cancel; "
                    f"remote task {task_id} may still be running"
                ),
                remote=True,
            )
        try:
            result = await asyncio.wait_for(
                self._session.send_request(
                    types.ClientRequest(
                        types.CancelTaskRequest(
                            params=types.CancelTaskRequestParams(taskId=task_id)
                        )
                    ),
                    types.CancelTaskResult,
                ),
                timeout=self._cancel_timeout,
            )
        except Exception as exc:
            return CancellationResult(
                CancellationStatus.UNKNOWN,
                task_id=task_id,
                message=f"Remote cancellation was not confirmed: {exc}",
                remote=True,
            )
        self._remote_tasks[task_id] = types.Task.model_validate(
            result.model_dump(by_alias=True)
        )
        status = str(result.status)
        mapped = {
            "cancelled": CancellationStatus.CONFIRMED,
            "completed": CancellationStatus.COMPLETED,
            "working": CancellationStatus.STILL_RUNNING,
            "input_required": CancellationStatus.STILL_RUNNING,
            "failed": CancellationStatus.FAILED,
        }.get(status, CancellationStatus.UNKNOWN)
        return CancellationResult(
            mapped,
            task_id=task_id,
            message=result.statusMessage or "",
            remote=True,
        )

    async def close(self) -> None:
        self._alive = False
        self._session = None
        await self._cleanup_stack(timeout=self._close_timeout)

    async def _cleanup_stack(self, *, timeout: float | None = None) -> None:
        stack = self._stack
        self._stack = None
        if stack is not None:
            try:
                async with asyncio.timeout(
                    self._close_timeout if timeout is None else timeout
                ):
                    await stack.__aexit__(None, None, None)
            except TimeoutError:
                logger.warning(
                    "Timed out closing MCP server '%s' after %.1fs",
                    self.name,
                    self._close_timeout if timeout is None else timeout,
                )
            except RuntimeError as e:
                if "cancel scope" in str(e):
                    logger.debug("Cancel scope cleanup (expected during shutdown): %s", e)
                else:
                    raise
            except Exception:
                logger.debug("Error closing stack for '%s'", self.name, exc_info=True)
