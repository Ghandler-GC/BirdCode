from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from collections.abc import Callable, Mapping
import re
from typing import TYPE_CHECKING

from birdcode.filehistory.history import Backup, Snapshot
from birdcode.tools.base import ToolExecutionContext

if TYPE_CHECKING:
    from birdcode.file_worker.client import FileWorkerClient


_SCOPE_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,128}\Z")


def _validate_scope_id(value: str) -> str:
    if (
        not isinstance(value, str)
        or _SCOPE_ID_RE.fullmatch(value) is None
        or value in {".", ".."}
    ):
        raise ValueError("invalid execution scope id")
    return value


def _validate_task_id(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError("invalid task id")
    return value


class RemoteFileHistory:
    def __init__(
        self,
        worker: FileWorkerClient,
        context_provider: Callable[[], ToolExecutionContext] | None = None,
        *,
        scope_id: str | None = None,
        parent_scope_id: str | None = None,
        task_id: str | None = None,
    ) -> None:
        self._worker = worker
        self._context_provider = context_provider
        self._scope_id = (
            _validate_scope_id(scope_id) if scope_id is not None else None
        )
        self._parent_scope_id = (
            _validate_scope_id(parent_scope_id)
            if parent_scope_id is not None
            else None
        )
        self._task_id = _validate_task_id(task_id)

    @property
    def scope_id(self) -> str | None:
        return self._scope_id

    @property
    def parent_scope_id(self) -> str | None:
        return self._parent_scope_id

    @property
    def task_id(self) -> str | None:
        return self._task_id

    def for_scope(
        self,
        scope_id: str,
        parent_scope_id: str | None = None,
        task_id: str | None = None,
    ) -> "RemoteFileHistory":
        """Return a history view whose RPCs are bound to one worker scope."""
        return type(self)(
            self._worker,
            self._context_provider,
            scope_id=scope_id,
            parent_scope_id=parent_scope_id,
            task_id=task_id,
        )

    def configure(
        self,
        *,
        workspace_root: str | Path,
        session_id: str,
        storage_root: str | Path,
    ) -> None:
        self._worker.configure_history(
            workspace_root=workspace_root,
            session_id=session_id,
            storage_root=storage_root,
        )

    async def begin_request(self, message_index: int, user_text: str, context: ToolExecutionContext | None = None) -> int:
        return await self._worker.request(
            "history.begin_request", self._params({"message_index": message_index, "user_text": user_text}),
            self._context(context),
        )

    async def set_limit(self, limit: int, context: ToolExecutionContext | None = None) -> None:
        await self._worker.request("history.set_limit", self._params({"limit": limit}), self._context(context))

    async def info(self, context: ToolExecutionContext | None = None) -> dict:
        return await self._worker.request("history.info", self._params({}), self._context(context))

    async def make_snapshot(
        self,
        message_index: int,
        user_text: str,
        context: ToolExecutionContext | None = None,
    ) -> None:
        context = self._context(context)
        await self._worker.request(
            "history.make_snapshot",
            self._params({"message_index": message_index, "user_text": user_text}),
            context,
        )

    async def get_snapshots(
        self, context: ToolExecutionContext | None = None
    ) -> list[Snapshot]:
        context = self._context(context)
        raw = await self._worker.request(
            "history.get_snapshots", self._params({}), context
        )
        snapshots: list[Snapshot] = []
        for item in raw:
            backups = {
                path: Backup(**backup) for path, backup in item["backups"].items()
            }
            snapshots.append(
                Snapshot(
                    message_index=item["message_index"],
                    user_text=item["user_text"],
                    backups=backups,
                    timestamp=item["timestamp"],
                    sequence=item.get("sequence", 0),
                    modern=item.get("modern", False), owner_done=item.get("owner_done", True),
                    after=item.get("after", {}), git_before=item.get("git_before", {}),
                    committed_paths=item.get("committed_paths", {}), pending_paths=set(item.get("pending_paths", [])),
                )
            )
        return snapshots

    async def has_snapshots(
        self, context: ToolExecutionContext | None = None
    ) -> bool:
        context = self._context(context)
        return bool(
            await self._worker.request(
                "history.has_snapshots", self._params({}), context
            )
        )

    async def rewind(
        self, index: int, context: ToolExecutionContext | None = None, *, expected_sequence: int | None = None
    ) -> list[str]:
        context = self._context(context)
        params = {"index": index}
        if expected_sequence is not None:
            params["expected_sequence"] = expected_sequence
        result = await self._worker.request("history.rewind", self._params(params), context)
        return [str(path) for path in result]

    def _params(self, params: Mapping[str, object]) -> dict[str, object]:
        if self._scope_id is None:
            return dict(params)
        return {"scope_id": self._scope_id, **params}

    def _context(
        self, context: ToolExecutionContext | None
    ) -> ToolExecutionContext:
        if context is not None:
            resolved = context
        else:
            if self._context_provider is None:
                raise RuntimeError("remote file history requires an execution context")
            resolved = self._context_provider()
        if self._scope_id is not None:
            return replace(resolved, execution_scope_id=self._scope_id)
        return resolved
