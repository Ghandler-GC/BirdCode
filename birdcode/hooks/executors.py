from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit
from urllib.request import urlopen  # noqa: F401 - patched to verify no host fallback

from birdcode.hooks.models import Action, ActionResult, HookContext, validate_command_hook
from birdcode.permissions.dangerous import DangerousCommandDetector
from birdcode.sandbox import (
    ProcessExecutor,
    SandboxPolicy,
)
from birdcode.shell_analysis import (
    ShellDialect,
    default_shell_dialect,
    shell_argv,
    shell_environment,
)

log = logging.getLogger(__name__)


async def execute_command(
    action: Action,
    ctx: HookContext,
    *,
    process_executor: ProcessExecutor | None = None,
    sandbox_policy: SandboxPolicy | None = None,
    working_directory: str | Path = ".",
    shell_dialect: ShellDialect | str | None = None,
    environment: Mapping[str, str] | None = None,
) -> ActionResult:
    command = action.command
    try:
        validate_command_hook(command)
    except ValueError as exc:
        return ActionResult(output=str(exc), success=False)
    dangerous, reason = DangerousCommandDetector().detect(command)
    if dangerous:
        return ActionResult(
            output=f"Hook command blocked: {reason}",
            success=False,
        )
    dialect = ShellDialect(shell_dialect or default_shell_dialect())
    cwd = Path(working_directory).expanduser().resolve(strict=False)
    if process_executor is None:
        return ActionResult(
            output="Command execution boundary unavailable: ProcessExecutor is required",
            success=False,
        )
    if sandbox_policy is None:
        return ActionResult(
            output="Command execution boundary unavailable: SandboxPolicy is required",
            success=False,
        )
    policy = sandbox_policy
    executor = process_executor
    child_environment = dict(environment or shell_environment(dialect))
    if policy.mode.value != "full-access":
        session_tmp = str(policy.session_tmp)
        child_environment.update(
            {"TMPDIR": session_tmp, "TMP": session_tmp, "TEMP": session_tmp}
        )
    try:
        stdin_data = (
            json.dumps(
                {
                    "event_name": ctx.event_name,
                    "tool_name": ctx.tool_name,
                    "tool_args": ctx.tool_args,
                    "file_path": ctx.file_path,
                    "message": ctx.message,
                    "error": ctx.error,
                    **(
                        {"evidence": ctx.evidence, "stop_hook_active": ctx.stop_hook_active}
                        if ctx.evidence is not None
                        else {}
                    ),
                },
                ensure_ascii=True,
                allow_nan=False,
            ) + "\n"
        ).encode("utf-8")
        completed = await executor.run(
            shell_argv(dialect, command),
            policy=policy,
            cwd=cwd,
            env=child_environment,
            timeout=action.timeout,
            stdin_data=stdin_data,
        )
        output = b"\n".join(
            part for part in (completed.stdout, completed.stderr) if part
        ).decode(errors="replace").strip()
        return ActionResult(output=output, success=completed.returncode == 0)
    except asyncio.TimeoutError:
        return ActionResult(
            output=f"Command timed out after {action.timeout}s: {command}",
            success=False,
        )
    except Exception as e:
        return ActionResult(output=f"Command execution error: {e}", success=False)


async def execute_prompt(action: Action, ctx: HookContext) -> ActionResult:
    message = ctx.expand(action.message)
    return ActionResult(output=message, success=True)


async def execute_http(
    action: Action,
    ctx: HookContext,
    *,
    process_executor: ProcessExecutor | None = None,
    sandbox_policy: SandboxPolicy | None = None,
    working_directory: str | Path = ".",
) -> ActionResult:
    if process_executor is None or sandbox_policy is None:
        return ActionResult(
            output="HTTP execution boundary unavailable: ProcessExecutor and SandboxPolicy are required",
            success=False,
        )
    if not sandbox_policy.network_access:
        return ActionResult(output="HTTP Hook network access is disabled", success=False)

    url = ctx.expand(action.url)
    body = ctx.expand(action.body) if action.body else None
    method = (action.method or "POST").upper()
    if urlsplit(url).scheme.lower() not in {"http", "https"}:
        return ActionResult(output="HTTP Hook only supports http/https URLs", success=False)
    if method not in {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}:
        return ActionResult(output=f"HTTP Hook method is not allowed: {method}", success=False)
    if not 1 <= action.timeout <= 120:
        return ActionResult(output="HTTP Hook timeout must be between 1 and 120 seconds", success=False)

    headers = dict(action.headers)
    for k, v in headers.items():
        headers[k] = ctx.expand(v)
    if body and not any(key.lower() == "content-type" for key in headers):
        headers["Content-Type"] = "application/json"

    payload = {
        "url": url,
        "method": method,
        "body": body,
        "headers": headers,
        "timeout": action.timeout,
        "response_limit": 64 * 1024,
    }
    session_tmp = Path(sandbox_policy.session_tmp).expanduser().resolve(strict=False)
    try:
        stdin_data = (json.dumps(payload, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
        environment = {
            key: value for key, value in os.environ.items() if key == "PATH"
        }
        temp_path = str(session_tmp)
        environment.update(
            {"TMPDIR": temp_path, "TMP": temp_path, "TEMP": temp_path}
        )
        worker_path = Path(__file__).with_name("http_worker.py").resolve(strict=True)
        completed = await process_executor.run(
            [sys.executable, "-I", str(worker_path)],
            policy=sandbox_policy,
            cwd=Path(working_directory).expanduser().resolve(strict=False),
            env=environment,
            timeout=action.timeout,
            stdin_data=stdin_data,
        )
        if completed.returncode != 0:
            detail = completed.stderr.decode(errors="replace").strip()
            return ActionResult(
                output=f"HTTP worker failed: {detail or completed.returncode}",
                success=False,
            )
        result = json.loads(completed.stdout.decode("utf-8"))
        if not isinstance(result, dict):
            raise ValueError("worker response is not an object")
        return ActionResult(
            output=str(result.get("output", "")),
            success=result.get("success") is True,
        )
    except asyncio.TimeoutError:
        return ActionResult(
            output=f"HTTP Hook timed out after {action.timeout}s", success=False
        )
    except Exception as e:
        return ActionResult(output=f"HTTP worker error: {e}", success=False)


_EXECUTOR_MAP = {
    "command": execute_command,
    "prompt": execute_prompt,
    "http": execute_http,
}


async def execute_action(
    action: Action,
    ctx: HookContext,
    *,
    process_executor: ProcessExecutor | None = None,
    sandbox_policy: SandboxPolicy | None = None,
    working_directory: str | Path = ".",
    shell_dialect: ShellDialect | str | None = None,
) -> ActionResult:
    executor = _EXECUTOR_MAP.get(action.type)
    if executor is None:
        return ActionResult(
            output=f"Unknown action type: {action.type}",
            success=False,
        )
    if action.type == "command":
        return await execute_command(
            action,
            ctx,
            process_executor=process_executor,
            sandbox_policy=sandbox_policy,
            working_directory=working_directory,
            shell_dialect=shell_dialect,
        )
    if action.type == "http":
        return await execute_http(
            action,
            ctx,
            process_executor=process_executor,
            sandbox_policy=sandbox_policy,
            working_directory=working_directory,
        )
    return await executor(action, ctx)
