from __future__ import annotations

import asyncio
import inspect
import time
from pathlib import Path
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from birdcode.git_status import guard_git_reads
from birdcode.runtime.process_tasks import (
    ManagedProcessTask,
    ProcessStartOutcomeUnknownError,
    ProcessTaskManager,
    ProcessTaskStatus,
)
from birdcode.runtime.cancellation import CancellationResult, CancellationStatus
from birdcode.sandbox import (
    ProcessCancellationError,
    ProcessExecutor,
    SandboxExecutor,
    SandboxPolicy,
)
from birdcode.shell_analysis import (
    ShellDialect,
    analyze_shell_command,
    default_shell_dialect,
    shell_argv,
    shell_environment,
)
from birdcode.tools.base import Tool, ToolExecutionContext, ToolResult


# Like Codex's exec_command: a command still running after this long hands its
# output so far back to the model and keeps running as a managed task.
DEFAULT_YIELD_SECONDS = 10
MAX_YIELD_SECONDS = 30
# ProcessOutput waits at most this long per call.
MAX_WAIT_SECONDS = 300
# ToolResult.outcome of a command that is still running in the background.
RUNNING = "running"


class Params(BaseModel):
    command: str = Field(description="Shell command to execute")
    execution_mode: Literal[
        "foreground", "managed_background", "detached_background"
    ] = Field(
        default="foreground",
        description=(
            "foreground waits until completion; managed_background remains owned "
            "by this BirdCode session; detached_background is only for a user-requested "
            "independent process that survives BirdCode exit"
        ),
    )
    timeout: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Optional foreground deadline in seconds: wait up to this long, then "
            "stop the command. Omit it to get the output back after yield_seconds "
            "while a slow command keeps running"
        ),
    )
    yield_seconds: int | None = Field(
        default=None,
        ge=1,
        le=MAX_YIELD_SECONDS,
        description=(
            f"Without a timeout: seconds to wait (default {DEFAULT_YIELD_SECONDS}, "
            f"at most {MAX_YIELD_SECONDS}) before returning the output so far of a "
            "command that is still running; it keeps running in the background"
        ),
    )
    task_name: str = Field(
        default="shell task",
        description="Short display name for a managed task or independent service",
    )


class Bash(Tool[Params]):
    name = "Bash"
    description = (
        "Execute a shell command and return stdout and stderr. A command still "
        f"running after yield_seconds (default {DEFAULT_YIELD_SECONDS}) returns its "
        "output so far and a task_id, and keeps running; wait for it with "
        "ProcessOutput (wait_seconds) or stop it with ProcessStop. When the OS "
        "sandbox is active, commands run inside it without network access and "
        "cannot write outside the workspace or change .birdcode, .git/config "
        "or .git/hooks; if the sandbox blocks an operation, report it instead "
        "of retrying another way."
    )
    params_model = Params
    category = "command"

    def __init__(
        self,
        dialect: ShellDialect | str | None = None,
        *,
        process_executor: ProcessExecutor | None = None,
        process_task_manager: ProcessTaskManager | None = None,
    ) -> None:
        self.dialect = ShellDialect(dialect or default_shell_dialect())
        self.process_executor = process_executor or SandboxExecutor()
        self.process_task_manager = process_task_manager or ProcessTaskManager(
            self.process_executor
        )
        self.last_cancellation: CancellationResult | None = None

    async def execute(self, params: Params) -> ToolResult:
        return await self.execute_authorized(params)

    async def execute_authorized(
        self,
        params: Params,
        context: ToolExecutionContext | None = None,
    ) -> ToolResult:
        self.last_cancellation = None
        environment = (
            context.environment_dict()
            if context is not None
            else shell_environment(self.dialect)
        )
        working_directory = Path(
            str(context.resolve_path("."))
            if context is not None and context.working_directory
            else "."
        )
        policy = (
            context.sandbox_policy
            if context is not None and context.sandbox_policy is not None
            else SandboxPolicy.unrestricted(working_directory)
        )

        try:
            if self.dialect is ShellDialect.BASH:
                analysis = analyze_shell_command(params.command, self.dialect)
                if (
                    analysis.ast is not None
                    and "background" in analysis.ast.constructs
                ):
                    return ToolResult(
                        output=(
                            "Error: shell background syntax is not allowed; "
                            "select execution_mode instead"
                        ),
                        is_error=True,
                    )
            command = params.command
            if context is not None:
                command = await guard_git_reads(
                    command, dialect=self.dialect, executor=self.process_executor,
                    policy=policy, cwd=working_directory, environment=environment,
                )
            argv = shell_argv(self.dialect, command)
            if params.execution_mode == "managed_background":
                record = await self.process_task_manager.start_managed(
                    argv,
                    command=params.command,
                    name=params.task_name,
                    policy=policy,
                    cwd=working_directory,
                    env=environment,
                    activity_callback=(
                        context.activity_callback if context is not None else None
                    ),
                )
                return ToolResult(
                    output=(
                        f"Managed background task started: {record.name} "
                        f"(task_id={record.id})\n"
                        f"Output logs (capture in progress): stdout: {record.stdout_log or 'unavailable'}; "
                        f"stderr: {record.stderr_log or 'unavailable'}; retained until session cleanup"
                    )
                )
            if params.execution_mode == "detached_background":
                service = await self.process_task_manager.start_detached(
                    argv,
                    policy=policy,
                    cwd=working_directory,
                    env=environment,
                    command=params.command,
                    name=params.task_name,
                )
                return ToolResult(output=(
                    f"Independent service started: {service.name} (service_id={service.id})\n"
                    f"Persistent run directory: {service.run_directory}\n"
                    "Survives BirdCode exit. Use ProcessList, ProcessOutput and ProcessStop, "
                    "or /processes, to inspect and stop it."
                ))

            if params.timeout is None:
                return await self._run_yielding(
                    argv, params, policy=policy, cwd=working_directory,
                    env=environment, context=context,
                )
            run_kwargs = {
                "policy": policy,
                "cwd": working_directory,
                "env": environment,
                "timeout": params.timeout,
            }
            activity_callback = (
                context.activity_callback if context is not None else None
            )
            if activity_callback is not None:
                try:
                    supports_activity = (
                        "activity_callback"
                        in inspect.signature(self.process_executor.run).parameters
                    )
                except (TypeError, ValueError):
                    supports_activity = False
                if supports_activity:
                    run_kwargs["activity_callback"] = activity_callback
            completed = await self.process_executor.run(argv, **run_kwargs)
        except ProcessCancellationError as exc:
            self.last_cancellation = CancellationResult(
                (
                    CancellationStatus.CONFIRMED
                    if exc.confirmed
                    else CancellationStatus.UNKNOWN
                ),
                message=(
                    "The owned local process tree exited"
                    if exc.confirmed
                    else "The owned local process tree did not confirm exit"
                ),
                task_id=getattr(exc, "task_id", None),
            )
            raise
        except asyncio.CancelledError:
            if self.last_cancellation is None:
                self.last_cancellation = CancellationResult(
                    CancellationStatus.UNKNOWN,
                    message="Local cancellation did not report process-tree exit",
                )
            raise
        except ProcessStartOutcomeUnknownError as exc:
            return ToolResult(output=f"Error: {exc}", is_error=True, outcome="unknown")
        except TimeoutError as exc:
            capture = getattr(exc, "output_logs", None)
            detail = "\n" + capture.notice() if capture is not None else ""
            retained_task_id = getattr(exc, "task_id", None)
            if retained_task_id:
                detail += f"\nCleanup unconfirmed; retained task_id={retained_task_id}"
            return ToolResult(
                output=(
                    f"Error: command timed out after {params.timeout}s and was "
                    f"stopped; its result is unconfirmed{detail}"
                ),
                is_error=True,
                outcome="unknown",
            )
        except Exception as e:  # noqa: BLE001 - tool failures become ToolResult
            capture = getattr(e, "output_logs", None)
            detail = "\n" + capture.notice() if capture is not None else ""
            return ToolResult(output=f"Error executing command: {e}{detail}", is_error=True)

        return _completed_result(
            completed.returncode, completed.stdout, completed.stderr,
            truncated=getattr(completed, "output_truncated", False),
            stdout_log=getattr(completed, "stdout_log", None),
            stderr_log=getattr(completed, "stderr_log", None),
            logs_complete=getattr(completed, "logs_complete", True),
            log_error=getattr(completed, "log_error", ""),
        )

    async def _run_yielding(
        self,
        argv: Sequence[str],
        params: Params,
        *,
        policy: SandboxPolicy,
        cwd: Path,
        env: dict[str, str],
        context: ToolExecutionContext | None,
    ) -> ToolResult:
        """Wait a few seconds; hand back a still-running command as a task."""
        manager = self.process_task_manager
        started = time.monotonic()
        record = await manager.start_managed(
            argv,
            command=params.command,
            name=params.task_name,
            policy=policy,
            cwd=cwd,
            env=env,
            activity_callback=context.activity_callback if context is not None else None,
            keep_head=True,
        )
        window = params.yield_seconds or DEFAULT_YIELD_SECONDS
        try:
            finished = await manager.wait(record.id, window)
        except asyncio.CancelledError:
            # Interrupted while waiting: stop it, as a foreground command is.
            confirmed = await asyncio.shield(manager.cancel(record.id))
            self.last_cancellation = CancellationResult(
                CancellationStatus.CONFIRMED if confirmed else CancellationStatus.UNKNOWN,
                message=(
                    "The owned local process tree exited"
                    if confirmed
                    else "The owned local process tree did not confirm exit"
                ),
                task_id=None if confirmed else record.id,
            )
            raise
        if finished:
            return _finished_task_result(manager, record)
        record._report_activity = False
        record._head = None
        stdout, skipped_out = manager.read_new(record.id, "stdout")
        stderr, skipped_err = manager.read_new(record.id, "stderr")
        elapsed = round(time.monotonic() - started)
        parts = [
            f"Command still running after {elapsed}s; it keeps running in the "
            f"background (task_id={record.id})."
        ]
        parts += new_output_parts(
            stdout, stderr, skipped_out + skipped_err, record,
            label="so far", empty="(no output yet)",
        )
        parts.append(
            f'Wait for its exit code and new output with ProcessOutput(process_id="{record.id}", '
            f"wait_seconds=<up to {MAX_WAIT_SECONDS}>), or stop it with ProcessStop."
        )
        return ToolResult(output="\n".join(parts), outcome=RUNNING)


def _finished_task_result(manager: ProcessTaskManager, record: ManagedProcessTask) -> ToolResult:
    """A task that ended within the wait, reported like a foreground command."""
    stdout, stderr, truncated = record.head_output
    manager.forget(record.id)
    if record.status is ProcessTaskStatus.CANCELLED or record.returncode is None:
        detail = record.cleanup_error or record.log_error
        return ToolResult(
            output="Error: command did not finish normally; its result is unconfirmed"
            + (f" ({detail})" if detail else ""),
            is_error=True,
            outcome="unknown",
        )
    return _completed_result(
        record.returncode, stdout, stderr,
        truncated=truncated,
        stdout_log=record.stdout_log,
        stderr_log=record.stderr_log,
        logs_complete=record.logs_complete,
        log_error=record.log_error,
    )


def _completed_result(
    returncode: int,
    stdout: bytes,
    stderr: bytes,
    *,
    truncated: bool,
    stdout_log: str | None,
    stderr_log: str | None,
    logs_complete: bool,
    log_error: str,
) -> ToolResult:
    # The exit code leads the output so truncation never drops it.
    parts: list[str] = [f"Exit code: {returncode}"]
    if stdout:
        parts.append(f"STDOUT:\n{stdout.decode(errors='replace')}")
    if stderr:
        parts.append(f"STDERR:\n{stderr.decode(errors='replace')}")
    if len(parts) == 1:
        parts.append("(no output)")
    if truncated:
        parts.append("[Output truncated: process output exceeded the capture limit]")
    if stdout_log or stderr_log or log_error:
        label = "Output logs" if logs_complete else "Output logs incomplete"
        paths = "; ".join(f"{name}: {path}" for name, path in
                          (("stdout", stdout_log), ("stderr", stderr_log)) if path)
        parts.append(f"[{label}: {paths or 'unavailable'}"
                     f"{'; ' + log_error if log_error else ''}; retained until session cleanup]")
    return ToolResult(
        output="\n".join(parts),
        is_error=returncode != 0,
        exit_code=returncode,
    )


def new_output_parts(
    stdout: str, stderr: str, skipped: int, record: ManagedProcessTask,
    *, label: str, empty: str,
) -> list[str]:
    """Output a running task produced since it was last shown."""
    parts: list[str] = []
    if skipped:
        logs = "; ".join(
            f"{name}: {path}"
            for name, path in (("stdout", record.stdout_log), ("stderr", record.stderr_log))
            if path
        )
        parts.append(
            f"[{skipped} earlier bytes not shown; full logs: {logs or 'unavailable'}]"
        )
    if stdout:
        parts.append(f"STDOUT {label}:\n{stdout}")
    if stderr:
        parts.append(f"STDERR {label}:\n{stderr}")
    if not stdout and not stderr:
        parts.append(empty)
    return parts
