"""Inspect/stop shell processes without confusing them with team tasks."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from birdcode.runtime.process_tasks import (
    ManagedProcessTask,
    ProcessTaskManager,
    ProcessTaskStatus,
)
from birdcode.sandbox.policy import SandboxMode
from birdcode.tools.base import Tool, ToolExecutionContext, ToolResult


class ListParams(BaseModel):
    process_id: str | None = Field(default=None, description="Optional task/service ID to inspect; omit to list.")


MAX_WAIT_SECONDS = 300


class OutputParams(BaseModel):
    process_id: str = Field(min_length=1, description="Managed task or independent service ID.")
    wait_seconds: int = Field(
        default=0,
        ge=0,
        le=MAX_WAIT_SECONDS,
        description=(
            "Wait up to this many seconds for a running managed task to finish "
            f"(at most {MAX_WAIT_SECONDS}); returns as soon as it exits."
        ),
    )
    stream: Literal["stdout", "stderr"] | None = Field(
        default=None,
        description=(
            "Omit to get a managed task's status, exit code and the output since the "
            "last read; stdout or stderr returns the last 64 KiB of that stream."
        ),
    )


class StopParams(BaseModel):
    process_id: str = Field(min_length=1, description="Managed task or independent service ID to stop.")


def records(manager: ProcessTaskManager) -> list[dict]:
    return [
        {
            "id": record.id, "name": record.name, "command": record.command,
            "cwd": record.cwd, "mode": "managed_background", "status": record.status.value,
            "returncode": record.returncode, "cleanup_error": record.cleanup_error,
            "stdout_log": record.stdout_log, "stderr_log": record.stderr_log,
            "logs_complete": record.logs_complete, "log_error": record.log_error,
        }
        for record in manager.list_tasks()
    ] + [{**record, "mode": "detached_background"} for record in manager.services.list()]


def permitted(record: dict, context: ToolExecutionContext | None) -> bool:
    if context is None:
        return True
    policy = context.sandbox_policy
    if policy is not None and policy.mode is SandboxMode.FULL_ACCESS:
        return True
    cwd = record.get("cwd")
    if not cwd:
        return False
    roots = policy.workspace_roots if policy is not None else (Path(context.working_directory),)
    return any(Path(cwd).resolve().is_relative_to(root.resolve()) for root in roots)


class ProcessList(Tool[ListParams]):
    name = "ProcessList"
    description = "List or inspect managed shell tasks and persistent independent services for this workspace."
    category = "read"
    params_model = ListParams
    is_concurrency_safe = True

    def __init__(self, manager: ProcessTaskManager) -> None:
        self.manager = manager

    async def execute(self, params: ListParams) -> ToolResult:
        return await self.execute_authorized(params)

    async def execute_authorized(self, params: ListParams, context: ToolExecutionContext | None = None) -> ToolResult:
        try:
            selected = [
                record for record in records(self.manager)
                if permitted(record, context) and (params.process_id is None or record["id"] == params.process_id)
            ]
            return ToolResult(output=json.dumps(selected, ensure_ascii=False, indent=2))
        except (OSError, ValueError) as exc:
            return ToolResult(output=f"Cannot inspect processes: {exc}", is_error=True)


class ProcessOutput(Tool[OutputParams]):
    name = "ProcessOutput"
    description = (
        "Wait for and read a managed task or independent service. For a managed task "
        "(including a Bash command still running after its yield), returns its status, "
        "its exit code once finished and the output since the last read; use "
        "wait_seconds to wait for it instead of calling repeatedly."
    )
    category = "read"
    params_model = OutputParams
    is_concurrency_safe = True

    def __init__(self, manager: ProcessTaskManager) -> None:
        self.manager = manager

    async def execute(self, params: OutputParams) -> ToolResult:
        return await self.execute_authorized(params)

    async def execute_authorized(self, params: OutputParams, context: ToolExecutionContext | None = None) -> ToolResult:
        try:
            record = next((r for r in records(self.manager) if r["id"] == params.process_id), None)
            if record is None or not permitted(record, context):
                return ToolResult(output="Process not found in this workspace", is_error=True)
            managed = self.manager.get(params.process_id)
            if managed is not None and params.wait_seconds:
                await self.manager.wait(managed.id, params.wait_seconds)
            if managed is not None and params.stream is None:
                return self._progress(managed)
            stream = params.stream or "stdout"
            output = getattr(managed, stream) if managed else self.manager.service_output(params.process_id, stream)
            detail = record.get("log_error") or record.get("cleanup_error")
            if detail:
                output += f"\n[Process diagnostic: {detail}]"
            return ToolResult(output=output or "(no output)")
        except (OSError, ValueError) as exc:
            return ToolResult(output=f"Cannot read process output: {exc}", is_error=True)

    def _progress(self, task: ManagedProcessTask) -> ToolResult:
        from birdcode.tools.bash import RUNNING, new_output_parts

        stdout, skipped_out = self.manager.read_new(task.id, "stdout")
        stderr, skipped_err = self.manager.read_new(task.id, "stderr")
        end = task.finished_at or datetime.now(UTC)
        elapsed = max(0, round((end - task.started_at).total_seconds()))
        running = task.status is ProcessTaskStatus.RUNNING
        if running:
            # The elapsed time also keeps repeated waits from looking identical.
            header = f"Status: running for {elapsed}s (task_id={task.id})"
        elif task.status is ProcessTaskStatus.CANCELLED or task.returncode is None:
            header = f"Status: stopped after {elapsed}s; its result is unconfirmed"
        else:
            header = f"Status: exited with code {task.returncode} after {elapsed}s"
        parts = [header] + new_output_parts(
            stdout, stderr, skipped_out + skipped_err, task,
            label="(new)", empty="(no new output)",
        )
        detail = task.log_error or task.cleanup_error
        if detail:
            parts.append(f"[Process diagnostic: {detail}]")
        if running:
            return ToolResult(output="\n".join(parts), outcome=RUNNING)
        if task.status is ProcessTaskStatus.CANCELLED or task.returncode is None:
            return ToolResult(output="\n".join(parts), is_error=True, outcome="unknown")
        return ToolResult(
            output="\n".join(parts),
            is_error=task.returncode != 0,
            exit_code=task.returncode,
        )


class ProcessStop(Tool[StopParams]):
    name = "ProcessStop"
    description = "Stop a managed shell task or independent service and confirm its owned processes exited."
    category = "command"
    params_model = StopParams
    is_concurrency_safe = False

    def __init__(self, manager: ProcessTaskManager) -> None:
        self.manager = manager

    async def execute(self, params: StopParams) -> ToolResult:
        return await self.execute_authorized(params)

    async def execute_authorized(self, params: StopParams, context: ToolExecutionContext | None = None) -> ToolResult:
        try:
            record = next((r for r in records(self.manager) if r["id"] == params.process_id), None)
            if record is None or not permitted(record, context):
                return ToolResult(output="Process not found in this workspace", is_error=True)
            managed = self.manager.get(params.process_id)
            if managed is not None:
                confirmed = managed.status is not ProcessTaskStatus.RUNNING or await self.manager.cancel(params.process_id)
            else:
                confirmed = await self.manager.stop_service(params.process_id)
            return ToolResult(
                output=("Owned processes stopped" if confirmed else "Process exit not confirmed; management record retained"),
                is_error=not confirmed,
            )
        except (OSError, ValueError) as exc:
            return ToolResult(output=f"Cannot stop process: {exc}", is_error=True)
