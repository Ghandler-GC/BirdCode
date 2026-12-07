from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

import anyio
from jsonschema import ValidationError as JSONSchemaValidationError
from jsonschema.validators import validator_for
import httpx
from mcp import types as mcp_types
from mcp.shared.exceptions import McpError
from pydantic import BaseModel, ConfigDict, create_model, model_validator

from birdcode.mcp.client import MCPClient
from birdcode.runtime.cancellation import CancellationResult, CancellationStatus
from birdcode.permissions.mcp_policy import (
    MCPToolAssessment,
    MCPToolHints,
    MCPToolIdentity,
    canonical_mcp_tool_name,
    mcp_server_fingerprint,
    mcp_tool_definition_fingerprint,
)
from birdcode.runtime.tool_journal import (
    RecoveredResult,
    current_idempotency_key,
    record_effect_ref,
)
from birdcode.tools.base import Tool, ToolExecutionContext, ToolResult

log = logging.getLogger(__name__)

# Request ``_meta`` entry carrying the operation's idempotency key. MCP defines
# no standard key, so only a server that knows this one can deduplicate; a
# confirmed repeat of an unconfirmed call carries the original key.
IDEMPOTENCY_META_KEY = "birdcode/idempotency-key"
# Raised by the transport before a request is handed over: nothing was sent.
_NOT_SENT_ERRORS = (anyio.ClosedResourceError, anyio.BrokenResourceError)


# 只有这两类协议错误说明连接本身已失效；其他 JSON-RPC 错误（如参数无效、
# 未知工具）由仍然健康的服务返回，不应触发重连。
_CONNECTION_FAILURE_CODES = frozenset(
    {mcp_types.CONNECTION_CLOSED, httpx.codes.REQUEST_TIMEOUT}
)


def _is_connection_failure(error: McpError) -> bool:
    return error.error.code in _CONNECTION_FAILURE_CODES


def _compat_field(
    value: Any,
    snake_name: str,
    camel_name: str,
    default: Any = None,
) -> Any:
    """Read MCP SDK fields across snake_case and legacy camelCase versions."""
    return getattr(value, snake_name, getattr(value, camel_name, default))


def _build_params_model(
    tool_name: str, input_schema: dict[str, Any]
) -> type[BaseModel]:
    properties = input_schema.get("properties", {})
    required = set(input_schema.get("required", []))

    validator_class = validator_for(input_schema)
    validator_class.check_schema(input_schema)
    schema_validator = validator_class(input_schema)

    @model_validator(mode="after")
    def validate_json_schema(model: BaseModel) -> BaseModel:
        try:
            schema_validator.validate(model.model_dump(exclude_unset=True))
        except JSONSchemaValidationError as exc:
            raise ValueError(exc.message) from exc
        return model

    field_definitions: dict[str, Any] = {}
    for name in properties:
        if name in required:
            field_definitions[name] = (Any, ...)
        else:
            field_definitions[name] = (Any, None)

    validators: Any = {"validate_json_schema": validate_json_schema}
    return create_model(
        f"{tool_name}Params",
        __config__=ConfigDict(extra="allow", json_schema_extra=input_schema),
        __validators__=validators,
        **field_definitions,
    )


def _extract_text(content: list[Any]) -> str:
    parts: list[str] = []
    for block in content:
        if isinstance(block, mcp_types.TextContent):
            parts.append(block.text)
        elif isinstance(block, mcp_types.ImageContent):
            mime_type = _compat_field(block, "mime_type", "mimeType", "unknown")
            parts.append(f"[image: {mime_type}]")
        elif isinstance(block, mcp_types.EmbeddedResource):
            resource = block.resource
            text = getattr(resource, "text", None)
            if isinstance(text, str):
                parts.append(text)
            else:
                parts.append(f"[binary resource: {resource.uri}]")
    return "\n".join(parts) if parts else "(no output)"


class MCPToolWrapper(Tool[BaseModel]):
    def __init__(
        self,
        server_name: str,
        tool_def: mcp_types.Tool,
        client: MCPClient,
        server_fingerprint: str | None = None,
        assessment: MCPToolAssessment | None = None,
    ) -> None:
        self._server_name = server_name
        self._tool_def = tool_def
        self._client = client
        client_config = getattr(client, "config", None)
        fingerprint = server_fingerprint or (
            mcp_server_fingerprint(client_config)
            if client_config is not None
            else f"unbound:{server_name}"
        )
        self.name = canonical_mcp_tool_name(server_name, tool_def.name)
        self.description = tool_def.description or tool_def.name
        self.category = "command"
        self.authorization_kind = "mcp"
        self.is_concurrency_safe = False
        self.should_defer = True
        input_schema = _compat_field(tool_def, "input_schema", "inputSchema", {})
        self.params_model = _build_params_model(tool_def.name, input_schema)
        self._input_schema = input_schema
        self.mcp_identity = MCPToolIdentity(
            server=server_name,
            tool=tool_def.name,
            server_fingerprint=fingerprint,
            tool_definition_fingerprint=mcp_tool_definition_fingerprint(tool_def),
        )
        self.mcp_assessment = assessment or MCPToolAssessment()
        annotations = tool_def.annotations
        self.mcp_hints = MCPToolHints(
            read_only=(
                _compat_field(annotations, "read_only_hint", "readOnlyHint")
                if annotations is not None
                else None
            ),
            destructive=(
                _compat_field(annotations, "destructive_hint", "destructiveHint")
                if annotations is not None
                else None
            ),
            idempotent=(
                _compat_field(annotations, "idempotent_hint", "idempotentHint")
                if annotations is not None
                else None
            ),
            open_world=(
                _compat_field(annotations, "open_world_hint", "openWorldHint")
                if annotations is not None
                else None
            ),
        )

    @property
    def mcp_tool_name(self) -> str:
        return self._tool_def.name

    @property
    def last_cancellation(self) -> CancellationResult | None:
        return self._client.last_cancellation


    def get_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self._input_schema,
        }


    async def execute(self, params: BaseModel) -> ToolResult:
        return await self.execute_authorized(params)

    async def execute_authorized(
        self,
        params: BaseModel,
        context: ToolExecutionContext | None = None,
    ) -> ToolResult:
        if context is not None and context.sandbox_policy is not None:
            try:
                self._client.validate_execution_policy(context.sandbox_policy)
            except RuntimeError as exc:
                return ToolResult(output=str(exc), is_error=True)
        if not self._client.is_alive:
            try:
                await self._client.connect()
            except Exception as e:
                return ToolResult(
                    output=f"MCP server '{self._server_name}' reconnect failed: {e}",
                    is_error=True,
                )

        remote_task_ids: list[str] = []
        try:
            progress_callback: Callable[
                [float, float | None, str | None], Awaitable[None]
            ] | None = None
            if context is not None and context.activity_callback is not None:
                activity_callback = context.activity_callback

                async def report_progress(
                    progress: float,
                    total: float | None,
                    message: str | None,
                ) -> None:
                    detail = message or (
                        f"progress {progress:g}/{total:g}"
                        if total is not None
                        else f"progress {progress:g}"
                    )
                    reported = activity_callback(detail)
                    if reported is not None:
                        await reported

                progress_callback = report_progress

            arguments = params.model_dump(exclude_unset=True)
            options: dict[str, Any] = {}
            if progress_callback is not None:
                options["progress_callback"] = progress_callback
            key = current_idempotency_key()
            if key:
                options["meta"] = {IDEMPOTENCY_META_KEY: key}

                def task_created(task_id: str) -> None:
                    remote_task_ids.append(task_id)
                    try:
                        record_effect_ref(
                            {"server": self._server_name, "mcp_task_id": task_id}
                        )
                    except Exception:  # noqa: BLE001 - the task already exists
                        log.warning(
                            "Could not journal remote task %s of %s",
                            task_id,
                            self.name,
                            exc_info=True,
                        )

                options["on_task_created"] = task_created
            task_support = getattr(
                getattr(self._tool_def, "execution", None), "taskSupport", None
            )
            if task_support:
                options["task_support"] = task_support
            result = await self._client.call_tool(
                self._tool_def.name, arguments, **options
            )
        except asyncio.CancelledError:
            if self._client.last_cancellation is None:
                self._client.last_cancellation = CancellationResult(
                    CancellationStatus.UNKNOWN,
                    message="The MCP cancellation result was not confirmed",
                    remote=True,
                )
            raise
        except McpError as e:
            if not _is_connection_failure(e):
                # The server answered with an error: it did not run the call.
                return ToolResult(output=f"MCP tool call failed: {e}", is_error=True)
            self._client.mark_unavailable()
            return self._unknown_after_send(e, remote_task_ids)
        except Exception as e:
            self._client.mark_unavailable()
            if isinstance(e, _NOT_SENT_ERRORS) and not remote_task_ids:
                return ToolResult(output=f"MCP tool call failed: {e}", is_error=True)
            return self._unknown_after_send(e, remote_task_ids)

        text = _extract_text(result.content)
        is_error = _compat_field(result, "is_error", "isError", False)
        return ToolResult(output=text, is_error=bool(is_error))

    def _unknown_after_send(self, error: BaseException, task_ids: list[str]) -> ToolResult:
        """The connection failed after the request left: the server may have run it."""

        output = (
            f"MCP tool call failed: {error}. The request had already been sent, so "
            f"server '{self._server_name}' may have run it; its outcome is unknown. "
            "Check the external state before calling it again."
        )
        if task_ids:
            output += (
                f" The server is running it as remote task {task_ids[-1]}; query it "
                f"with {canonical_mcp_tool_name(self._server_name, 'task_status')}."
            )
        return ToolResult(output=output, is_error=True, outcome="unknown")

    async def recover_operation(
        self,
        idempotency_key: str,
        effect_ref: Mapping[str, Any] | None,
    ) -> RecoveredResult | None:
        """Ask the server about a call that ran as a remote task.

        MCP has no standard way to look a call up by idempotency key, so only a
        call that recorded its remote task id can be resolved.
        """

        del idempotency_key
        task_id = effect_ref.get("mcp_task_id") if effect_ref else None
        if not isinstance(task_id, str) or not task_id:
            return None
        status_tool = canonical_mcp_tool_name(self._server_name, "task_status")
        try:
            finished = await self._client.remote_task_outcome(task_id)
        except Exception as exc:  # noqa: BLE001 - the server could not answer
            return RecoveredResult(
                content=(
                    f"BirdCode was interrupted while MCP tool '{self.name}' ran as remote "
                    f"task {task_id}, and the server could not be asked about it "
                    f"({exc}). It was not run again. Query the task with {status_tool} "
                    "before calling the tool again."
                ),
                is_error=True,
                notice=f"{self.name} · 远程任务 {task_id} 状态未知，需核实",
                outcome="unknown",
            )
        if finished is None:
            return RecoveredResult(
                content=(
                    f"BirdCode was interrupted while MCP tool '{self.name}' ran as remote "
                    f"task {task_id}. The task is still running on the server and was "
                    f"not started again; query it with {status_tool}."
                ),
                is_error=True,
                notice=f"{self.name} · 远程任务 {task_id} 仍在运行",
                outcome="unknown",
            )
        is_error = bool(_compat_field(finished, "is_error", "isError", False))
        return RecoveredResult(
            content=(
                f"[Recovered from MCP server '{self._server_name}': remote task "
                f"{task_id} had {'failed' if is_error else 'completed'} before "
                "BirdCode was interrupted. It was not run again.]\n"
                + _extract_text(finished.content)
            ),
            is_error=is_error,
            notice=(
                f"{self.name} · 已从服务器取回远程任务 {task_id} 的"
                f"{'失败' if is_error else '完成'}结果"
            ),
        )


class _RemoteTaskParams(BaseModel):
    task_id: str


class MCPRemoteTaskStatusTool(Tool[_RemoteTaskParams]):
    category = "read"
    is_concurrency_safe = False

    def __init__(self, server_name: str, client: MCPClient) -> None:
        self.name = canonical_mcp_tool_name(server_name, "task_status")
        self.description = (
            f"Query a persistent remote task on MCP server '{server_name}'."
        )
        self.params_model = _RemoteTaskParams
        self._client = client

    async def execute(self, params: _RemoteTaskParams) -> ToolResult:
        result = await self._client.query_remote_task(params.task_id)
        message = f"Task {result.taskId}: {result.status}"
        if result.statusMessage:
            message += f"\n{result.statusMessage}"
        return ToolResult(message)


class MCPRemoteTaskCancelTool(Tool[_RemoteTaskParams]):
    category = "command"
    is_concurrency_safe = False

    def __init__(self, server_name: str, client: MCPClient) -> None:
        self.name = canonical_mcp_tool_name(server_name, "task_cancel")
        self.description = (
            f"Request cancellation of a persistent remote task on MCP server "
            f"'{server_name}'."
        )
        self.params_model = _RemoteTaskParams
        self._client = client

    async def execute(self, params: _RemoteTaskParams) -> ToolResult:
        outcome = await self._client.cancel_remote_task(params.task_id)
        return ToolResult(
            outcome.llm_text(self.name),
            is_error=outcome.status
            not in {CancellationStatus.CONFIRMED, CancellationStatus.COMPLETED},
        )
