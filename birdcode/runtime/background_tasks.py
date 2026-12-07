"""Central ownership and shutdown for fire-and-forget asyncio tasks."""

from __future__ import annotations

import asyncio
import logging
import math
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_BACKGROUND_TASK_TIMEOUT = 30 * 60.0
# Pass as ``timeout`` for a task whose lifetime is owned elsewhere (a teammate
# lives until its team shuts it down), so the default limit never applies.
NO_TIMEOUT = math.inf


class TaskKind(str, Enum):
    MEMORY = "memory"
    HOOK = "hook"
    SUBAGENT = "subagent"
    TEAMMATE = "teammate"
    SYSTEM = "system"


class TaskStatus(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class ManagedTask:
    id: str
    kind: TaskKind
    name: str
    owner: str = ""
    key: str | None = None
    status: TaskStatus = TaskStatus.RUNNING
    started_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    finished_at: datetime | None = None
    result: Any = None
    error: str = ""
    timeout: float | None = None
    _async_task: asyncio.Task[None] | None = field(
        default=None, repr=False, compare=False
    )

    @property
    def done(self) -> bool:
        return self.status is not TaskStatus.RUNNING

    @property
    def asyncio_task(self) -> asyncio.Task[None] | None:
        return self._async_task


class BackgroundTaskSupervisor:
    """Own every coroutine that is allowed to outlive its caller.

    Callers pass a coroutine factory rather than a coroutine object. This lets
    keyed tasks be coalesced without creating an un-awaited coroutine for a
    duplicate request.
    """

    def __init__(
        self,
        *,
        max_history: int = 1000,
        default_timeout: float = DEFAULT_BACKGROUND_TASK_TIMEOUT,
    ) -> None:
        self._records: dict[str, ManagedTask] = {}
        self._active: dict[str, asyncio.Task[None]] = {}
        self._active_keys: dict[str, str] = {}
        self._closing = False
        self._max_history = max(1, max_history)
        self._default_timeout = max(0.0, default_timeout)

    @property
    def closing(self) -> bool:
        return self._closing

    @property
    def active_count(self) -> int:
        return len(self._active)

    def start(
        self,
        factory: Callable[[], Awaitable[Any]],
        *,
        kind: TaskKind | str,
        name: str,
        owner: str = "",
        key: str | None = None,
        task_id: str | None = None,
        allow_during_shutdown: bool = False,
        timeout: float | None = None,
    ) -> ManagedTask:
        if self._closing and not allow_during_shutdown:
            raise RuntimeError("background task supervisor is shutting down")

        if key is not None:
            active_id = self._active_keys.get(key)
            if active_id is not None:
                existing = self._records.get(active_id)
                if existing is not None and not existing.done:
                    return existing
                self._active_keys.pop(key, None)

        record_id = task_id or uuid.uuid4().hex[:12]
        if record_id in self._records:
            raise ValueError(f"background task id already exists: {record_id}")

        self._prune_finished_for_new_record()

        record = ManagedTask(
            id=record_id,
            kind=TaskKind(kind),
            name=name,
            owner=owner,
            key=key,
            timeout=self._default_timeout if timeout is None else max(0.0, timeout),
        )
        self._records[record_id] = record
        if key is not None:
            self._active_keys[key] = record_id

        async def _run() -> None:
            try:
                assert record.timeout is not None
                limit = None if math.isinf(record.timeout) else record.timeout
                async with asyncio.timeout(limit):
                    record.result = await factory()
                record.status = TaskStatus.COMPLETED
            except asyncio.CancelledError:
                record.status = TaskStatus.CANCELLED
                raise
            except TimeoutError:
                record.status = TaskStatus.FAILED
                record.error = f"Task timed out after {record.timeout:.1f}s"
                log.warning(
                    "Background task '%s' (%s) timed out after %.1fs",
                    record.name,
                    record.id,
                    record.timeout,
                )
            except Exception as exc:
                record.status = TaskStatus.FAILED
                record.error = f"{type(exc).__name__}: {exc}"
                log.exception(
                    "Background task '%s' (%s) failed",
                    record.name,
                    record.id,
                )
            finally:
                self._finalize(record)

        async_task = asyncio.create_task(_run(), name=f"birdcode:{record.name}")
        record._async_task = async_task
        self._active[record.id] = async_task
        async_task.add_done_callback(
            lambda task: self._on_task_done(record, task)
        )
        return record

    def _on_task_done(
        self, record: ManagedTask, task: asyncio.Task[None]
    ) -> None:
        """Finalize bookkeeping even when cancellation precedes coroutine start."""
        if task.cancelled() and record.status is TaskStatus.RUNNING:
            record.status = TaskStatus.CANCELLED
        self._finalize(record)

    def _finalize(self, record: ManagedTask) -> None:
        """Idempotently mark a record finished and release active indexes."""
        if record.finished_at is None:
            record.finished_at = datetime.now(timezone.utc)

        active_task = self._active.get(record.id)
        if active_task is record._async_task:
            self._active.pop(record.id, None)

        if (
            record.key is not None
            and self._active_keys.get(record.key) == record.id
        ):
            self._active_keys.pop(record.key, None)

    def _prune_finished_for_new_record(self) -> None:
        remove_count = len(self._records) - self._max_history + 1
        if remove_count <= 0:
            return
        for task_id, record in list(self._records.items()):
            if remove_count <= 0:
                break
            if record.done:
                self._records.pop(task_id, None)
                remove_count -= 1

    def get(self, task_id: str) -> ManagedTask | None:
        return self._records.get(task_id)

    def list_tasks(self, *, kind: TaskKind | str | None = None) -> list[ManagedTask]:
        records = list(self._records.values())
        if kind is None:
            return records
        wanted = TaskKind(kind)
        return [record for record in records if record.kind is wanted]

    async def wait(self, task_id: str) -> ManagedTask | None:
        record = self._records.get(task_id)
        if record is None:
            return None
        task = record._async_task
        if task is not None and not task.done():
            # asyncio.wait 只观察任务结束：调用方被取消（包括 wait_for 超时）时
            # 取消信号只作用于调用方，不会顺带取消后台任务，也不会被这里吞掉。
            await asyncio.wait({task})
        return record

    def cancel(self, task_id: str) -> bool:
        task = self._active.get(task_id)
        if task is None or task.done():
            return False
        task.cancel()
        return True

    async def shutdown(self, *, timeout: float = 3.0) -> list[ManagedTask]:
        """Cancel all active tasks and wait up to ``timeout`` seconds.

        Returns records for tasks that did not finish cancellation before the
        deadline. Calling shutdown repeatedly is safe.
        """
        self._closing = True
        tasks = list(self._active.values())
        if not tasks:
            return []

        for task in tasks:
            task.cancel()

        done, pending = await asyncio.wait(tasks, timeout=max(timeout, 0.0))
        for task in done:
            try:
                task.result()
            except asyncio.CancelledError:
                pass

        pending_records: list[ManagedTask] = []
        pending_set = set(pending)
        for record in self._records.values():
            if record._async_task in pending_set:
                pending_records.append(record)
                log.warning(
                    "Background task '%s' (%s) did not stop within %.2fs",
                    record.name,
                    record.id,
                    timeout,
                )
        return pending_records
