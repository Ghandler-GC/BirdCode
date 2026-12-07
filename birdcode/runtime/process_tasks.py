"""Session-owned and detached shell process lifecycle management."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path

from birdcode.sandbox import (
    ProcessExecutor,
    SandboxPolicy,
    SandboxExecutor,
    SpawnedProcess,
    close_process_tree_handle,
    terminate_process_tree,
)
from birdcode.sandbox.executor import (
    IO_DRAIN_TIMEOUT, MAX_PROCESS_OUTPUT_BYTES, close_process_status,
    notify_process_activity, process_root_returncode, wait_process_tree_exit,
)
from birdcode.sandbox.output_logs import OutputCapture, OutputLogStore
from birdcode.runtime.services import DetachedService, ServiceStore

ActivityCallback = Callable[[str], Awaitable[None] | None]


class ProcessStartOutcomeUnknownError(RuntimeError):
    """A launch deadline expired after the OS start request began."""


class ProcessTaskStatus(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class ManagedProcessTask:
    id: str
    name: str
    command: str
    cwd: str = ""
    status: ProcessTaskStatus = ProcessTaskStatus.RUNNING
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None
    last_activity_at: datetime = field(
        default_factory=lambda: datetime.now(UTC)
    )
    returncode: int | None = None
    stdout: str = ""
    stderr: str = ""
    stdout_log: str | None = None
    stderr_log: str | None = None
    logs_complete: bool = False
    log_error: str = ""
    cleanup_error: str = ""
    _output_capture: OutputCapture | None = field(default=None, repr=False, compare=False)
    _process: asyncio.subprocess.Process | None = field(
        default=None, repr=False, compare=False
    )
    _process_tree_handle: int | None = field(
        default=None, repr=False, compare=False
    )
    _watcher: asyncio.Task[None] | None = field(
        default=None, repr=False, compare=False
    )
    _cancel_requested: bool = field(default=False, repr=False, compare=False)
    _owner_exited: bool = field(default=False, repr=False, compare=False)
    _cancel_waiters: int = field(default=0, repr=False, compare=False)
    _cancel_confirmed: asyncio.Event = field(default_factory=asyncio.Event, repr=False, compare=False)
    # Bytes each stream produced so far, the last bytes of each stream, and
    # how far ProcessOutput has already shown them.
    _total: dict[str, int] = field(
        default_factory=lambda: {"stdout": 0, "stderr": 0}, repr=False, compare=False
    )
    _tail: dict[str, bytearray] = field(
        default_factory=lambda: {"stdout": bytearray(), "stderr": bytearray()},
        repr=False, compare=False,
    )
    _shown: dict[str, int] = field(
        default_factory=lambda: {"stdout": 0, "stderr": 0}, repr=False, compare=False
    )
    # The first bytes of output, kept like a foreground command keeps them,
    # when the task started as a foreground command that may finish in time.
    _head: dict[str, bytearray] | None = field(default=None, repr=False, compare=False)
    _head_truncated: bool = field(default=False, repr=False, compare=False)
    # The activity callback stops once the foreground call hands the task over.
    _report_activity: bool = field(default=True, repr=False, compare=False)

    @property
    def head_output(self) -> tuple[bytes, bytes, bool]:
        """stdout, stderr and whether they were cut at the foreground limit."""
        head = self._head or {"stdout": b"", "stderr": b""}
        return bytes(head["stdout"]), bytes(head["stderr"]), self._head_truncated


class ProcessTaskManager:
    """Own managed user processes for this BirdCode session only."""

    def __init__(
        self,
        executor: ProcessExecutor,
        *,
        start_timeout: float = 10.0,
        detached_start_timeout: float = 30.0,
        cancel_grace: float = 3.0,
        cleanup_timeout: float = 5.0,
        max_output_bytes: int = 64 * 1024,
        services_root: str | Path | None = None,
    ) -> None:
        self._executor = executor
        self.start_timeout = start_timeout
        self.detached_start_timeout = detached_start_timeout
        self.cancel_grace = cancel_grace
        self.cleanup_timeout = cleanup_timeout
        self.max_output_bytes = max(1024, max_output_bytes)
        self._tasks: dict[str, ManagedProcessTask] = {}
        self._closing = False
        self.services = ServiceStore(services_root)
        if isinstance(executor, SandboxExecutor) and executor._process_task_manager is None:
            executor._process_task_manager = self
        self.output_logs: OutputLogStore = getattr(executor, "output_logs", None) or OutputLogStore()

    @property
    def active_tasks(self) -> list[ManagedProcessTask]:
        return [
            task
            for task in self._tasks.values()
            if task.status is ProcessTaskStatus.RUNNING
        ]

    def get(self, task_id: str) -> ManagedProcessTask | None:
        return self._tasks.get(task_id)

    def list_tasks(self) -> list[ManagedProcessTask]:
        return list(self._tasks.values())

    def forget(self, task_id: str) -> None:
        """Drop the record of a finished task whose result was already returned."""
        record = self._tasks.get(task_id)
        if record is not None and record.status is not ProcessTaskStatus.RUNNING:
            watcher = record._watcher
            if watcher is None or watcher.done():
                self._tasks.pop(task_id, None)

    async def wait(self, task_id: str, timeout: float) -> bool:
        """Wait until the task's output is final, at most ``timeout`` seconds.

        True when it finished. Cancelling the wait leaves the task running.
        """
        record = self._tasks.get(task_id)
        if record is None:
            return True
        watcher = record._watcher
        if watcher is None:
            return record.status is not ProcessTaskStatus.RUNNING
        if not watcher.done():
            await asyncio.wait({watcher}, timeout=max(timeout, 0.0))
        return watcher.done()

    def read_new(self, task_id: str, stream: str) -> tuple[str, int]:
        """Output not shown yet, and how many earlier unshown bytes are gone."""
        record = self._tasks[task_id]
        total, shown = record._total[stream], record._shown[stream]
        tail = record._tail[stream]
        new = total - shown
        record._shown[stream] = total
        if new <= 0:
            return "", 0
        kept = bytes(tail[-new:]) if new <= len(tail) else bytes(tail)
        return kept.decode(errors="replace"), new - len(kept)

    async def start_managed(
        self,
        argv: Sequence[str],
        *,
        command: str,
        name: str,
        policy: SandboxPolicy,
        cwd: str | Path,
        env: Mapping[str, str],
        activity_callback: ActivityCallback | None = None,
        keep_head: bool = False,
    ) -> ManagedProcessTask:
        if self._closing:
            raise RuntimeError("managed process supervisor is shutting down")
        record = ManagedProcessTask(
            id=uuid.uuid4().hex[:12], name=name, command=command,
            cwd=str(Path(cwd).resolve()),
            _head={"stdout": bytearray(), "stderr": bytearray()} if keep_head else None,
        )
        self._tasks[record.id] = record
        if isinstance(self._executor, SandboxExecutor):
            self._executor._owned_task_dirs[(id(self), record.id)] = policy.session_tmp
        launch = asyncio.create_task(self._executor.start(argv, policy=policy, cwd=cwd, env=env))

        def adopt_late_start(task: asyncio.Task[SpawnedProcess]) -> None:
            if task.cancelled() or task.exception() is not None:
                record.status = ProcessTaskStatus.FAILED
                record.finished_at = datetime.now(UTC)
                self._release_directory(record)
                return
            self._adopt(record, task.result(), policy, activity_callback)
            asyncio.create_task(self.cancel(record.id))

        try:
            spawned = await asyncio.wait_for(
                asyncio.shield(launch),
                timeout=self.start_timeout,
            )
        except TimeoutError as exc:
            record._cancel_requested = True
            record.cleanup_error = "launch outcome pending; late starts remain owned and will be stopped"
            launch.add_done_callback(adopt_late_start)
            raise ProcessStartOutcomeUnknownError(
                f"managed process start timed out; launch outcome is unknown (task_id={record.id})"
            ) from exc
        except asyncio.CancelledError:
            record._cancel_requested = True
            record.cleanup_error = "launch cancelled before ownership handoff; late starts will be stopped"
            launch.add_done_callback(adopt_late_start)
            raise
        except Exception:
            record.status = ProcessTaskStatus.FAILED
            record.finished_at = datetime.now(UTC)
            self._release_directory(record)
            raise
        self._adopt(record, spawned, policy, activity_callback)
        if self._closing or record._cancel_requested:
            await self.cancel(record.id)
            raise RuntimeError("managed process startup was cancelled during shutdown")
        return record

    def _adopt(
        self, record: ManagedProcessTask, spawned: SpawnedProcess,
        policy: SandboxPolicy, activity_callback: ActivityCallback | None,
        capture: OutputCapture | None = None,
    ) -> None:
        record._process = spawned.process
        record._process_tree_handle = spawned.process_tree_handle
        capture = capture or self.output_logs.capture(policy.session_tmp)
        record._output_capture = capture
        record.stdout_log = capture.paths.get("stdout")
        record.stderr_log = capture.paths.get("stderr")
        record._watcher = asyncio.create_task(
            self._watch(record, activity_callback),
            name=f"birdcode:process:{record.id}",
        )

    def retain_for_cleanup(
        self, spawned: SpawnedProcess, *, policy: SandboxPolicy,
        cwd: str | Path, command: str, capture: OutputCapture,
    ) -> ManagedProcessTask:
        record = ManagedProcessTask(
            id=uuid.uuid4().hex[:12], name="pending foreground cleanup", command=command,
            cwd=str(Path(cwd).resolve()), _cancel_requested=True,
            cleanup_error="foreground exit unconfirmed; ownership retained for cleanup",
        )
        self._tasks[record.id] = record
        if isinstance(self._executor, SandboxExecutor):
            self._executor._owned_task_dirs[(id(self), record.id)] = policy.session_tmp
        self._adopt(record, spawned, policy, None, capture)
        asyncio.create_task(self.cancel(record.id))
        return record

    async def start_detached(
        self,
        argv: Sequence[str],
        *,
        policy: SandboxPolicy,
        cwd: str | Path,
        env: Mapping[str, str],
        command: str = "",
        name: str = "service",
    ) -> DetachedService:
        if self._closing:
            raise RuntimeError("managed process supervisor is shutting down")
        try:
            return await asyncio.wait_for(
                self._executor.start_detached(
                    argv, policy=policy, cwd=cwd, env=env,
                    services_root=self.services.root, command=command, name=name,
                ),
                timeout=self.detached_start_timeout,
            )
        except TimeoutError as exc:
            service_id = getattr(exc.__cause__, "service_id", "unknown")
            raise ProcessStartOutcomeUnknownError(
                f"detached process start timed out; stop requested; launch outcome is unknown (service_id={service_id})"
            ) from exc

    def get_service(self, service_id: str) -> dict:
        return self.services.get(service_id)

    def service_output(self, service_id: str, stream: str = "stdout") -> str:
        return self.services.output(service_id, stream)

    async def stop_service(self, service_id: str) -> bool:
        return await self.services.stop(service_id)

    async def _watch(
        self,
        record: ManagedProcessTask,
        activity_callback: ActivityCallback | None,
    ) -> None:
        process = record._process
        assert process is not None
        stdout_task = asyncio.create_task(
            self._read_stream(record, process.stdout, "stdout", activity_callback)
        )
        stderr_task = asyncio.create_task(
            self._read_stream(record, process.stderr, "stderr", activity_callback)
        )
        try:
            while process_root_returncode(process) is None:
                await asyncio.sleep(0.02)
            record.returncode = process_root_returncode(process)
            await wait_process_tree_exit(process, process_tree_handle=record._process_tree_handle)
            record._owner_exited = True
            try:
                reader_results = await asyncio.wait_for(
                    asyncio.gather(stdout_task, stderr_task, return_exceptions=True),
                    timeout=IO_DRAIN_TIMEOUT,
                )
            except TimeoutError:
                reader_results = []
                if record._output_capture is not None:
                    record._output_capture.mark_incomplete("output pipes did not close after process-tree exit")
            for result in reader_results:
                if isinstance(result, BaseException) and record._output_capture is not None:
                    record._output_capture.mark_incomplete(f"output reader failed: {result}")
            if record._cancel_requested:
                # Keep the owner handle valid while cancellation verifies the
                # actual member exits, rather than just the Job/group count.
                await record._cancel_confirmed.wait()
                record.status = ProcessTaskStatus.CANCELLED
            elif record.returncode == 0:
                record.status = ProcessTaskStatus.COMPLETED
            else:
                record.status = ProcessTaskStatus.FAILED
        except asyncio.CancelledError:
            record._cancel_requested = True
            record._owner_exited = await terminate_process_tree(
                process, process_tree_handle=record._process_tree_handle,
                wait_timeout=self.cleanup_timeout,
            )
            if record._owner_exited:
                record.status = ProcessTaskStatus.CANCELLED
            else:
                record.cleanup_error = "output watcher cancelled; owned processes did not confirm exit"
            raise
        except Exception as exc:
            record._owner_exited = await terminate_process_tree(
                process, process_tree_handle=record._process_tree_handle,
                wait_timeout=self.cleanup_timeout,
            )
            if record._owner_exited:
                record.status = ProcessTaskStatus.FAILED
            else:
                record.cleanup_error = f"process observer failed; exit unconfirmed: {exc}"
        finally:
            for reader in (stdout_task, stderr_task):
                if not reader.done():
                    reader.cancel()
            await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
            if record._owner_exited:
                self._finish_owner(record)
            if record._output_capture is not None:
                if record._cancel_requested or record.returncode is None:
                    record._output_capture.mark_incomplete("task interrupted; captured output may be partial")
                record._output_capture.finish()
                record.stdout_log = record._output_capture.paths.get("stdout")
                record.stderr_log = record._output_capture.paths.get("stderr")
                record.logs_complete = record._output_capture.complete
                record.log_error = record._output_capture.error

    def _release_directory(self, record: ManagedProcessTask) -> None:
        if isinstance(self._executor, SandboxExecutor):
            self._executor._owned_task_dirs.pop((id(self), record.id), None)

    def _finish_owner(self, record: ManagedProcessTask) -> None:
        if record._cancel_waiters:
            return
        close_process_tree_handle(record._process_tree_handle)
        if record._process is not None:
            close_process_status(record._process)
        record._process_tree_handle = None
        record.finished_at = datetime.now(UTC)
        self._release_directory(record)

    async def _read_stream(
        self,
        record: ManagedProcessTask,
        stream: asyncio.StreamReader | None,
        target: str,
        activity_callback: ActivityCallback | None,
    ) -> None:
        if stream is None:
            return
        while True:
            chunk = await stream.read(65536)
            if not chunk:
                return
            record.last_activity_at = datetime.now(UTC)
            if record._output_capture is not None:
                record._output_capture.write(target, chunk)
            record._total[target] += len(chunk)
            tail = record._tail[target]
            tail += chunk
            del tail[: max(0, len(tail) - self.max_output_bytes)]
            if record._head is not None:
                retained = sum(len(part) for part in record._head.values())
                kept = chunk[: max(0, MAX_PROCESS_OUTPUT_BYTES - retained)]
                record._head[target] += kept
                record._head_truncated = record._head_truncated or len(kept) != len(chunk)
            text = chunk.decode(errors="replace")
            current = getattr(record, target) + text
            encoded = current.encode(errors="replace")[-self.max_output_bytes :]
            setattr(record, target, encoded.decode(errors="replace"))
            if activity_callback is not None and record._report_activity:
                if not await notify_process_activity(activity_callback, text.rstrip()):
                    activity_callback = None

    async def cancel(self, task_id: str) -> bool:
        record = self._tasks.get(task_id)
        if record is None or record.status is not ProcessTaskStatus.RUNNING:
            return False
        process = record._process
        record._cancel_requested = True
        if process is None:
            record.cleanup_error = "process startup is still pending; cancellation remains requested"
            return False
        record._cancel_waiters += 1
        try:
            confirmed = False
            if os.name == "nt":
                confirmed = await terminate_process_tree(
                    process, process_tree_handle=record._process_tree_handle,
                    wait_timeout=self.cleanup_timeout,
                )
            else:
                self._request_graceful_stop(process)
                try:
                    await asyncio.wait_for(
                        wait_process_tree_exit(process, process_tree_handle=record._process_tree_handle),
                        timeout=self.cancel_grace,
                    )
                    confirmed = True
                except TimeoutError:
                    confirmed = await terminate_process_tree(
                        process, process_tree_handle=record._process_tree_handle,
                        wait_timeout=self.cleanup_timeout,
                    )
            if not confirmed:
                record.cleanup_error = "owned process range did not confirm exit; task remains managed"
                return False
            record._owner_exited = True
            record._cancel_confirmed.set()
            watcher = record._watcher
            if watcher is not None and not watcher.done():
                try:
                    await asyncio.wait_for(asyncio.shield(watcher), timeout=self.cleanup_timeout)
                except TimeoutError:
                    record.cleanup_error = "processes exited but output finalization did not finish"
                    return False
            elif record.status is ProcessTaskStatus.RUNNING:
                record.returncode = process_root_returncode(process)
                record.status = ProcessTaskStatus.CANCELLED
            record.cleanup_error = ""
            return record.status is ProcessTaskStatus.CANCELLED
        finally:
            record._cancel_waiters -= 1
            if not record._cancel_waiters and record.status is not ProcessTaskStatus.RUNNING and record._owner_exited:
                self._finish_owner(record)

    @staticmethod
    def _request_graceful_stop(process: asyncio.subprocess.Process) -> None:
        try:
            if os.name == "nt":
                if process.returncode is None:
                    process.terminate()
            else:
                os.killpg(process.pid, signal.SIGTERM)
        except (OSError, ProcessLookupError):
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.terminate()

    async def shutdown(self) -> list[ManagedProcessTask]:
        self._closing = True
        active = list(self.active_tasks)
        if not active:
            return []
        try:
            await asyncio.wait_for(
                asyncio.gather(
                    *(self.cancel(task.id) for task in active),
                    return_exceptions=True,
                ),
                timeout=2 * self.cleanup_timeout + self.cancel_grace + IO_DRAIN_TIMEOUT,
            )
        except TimeoutError:
            pass
        return self.active_tasks
