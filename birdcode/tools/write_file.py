from __future__ import annotations

import asyncio
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from pydantic import BaseModel, Field

from birdcode.file_access import FileVersion, detect_newline, encode_text, locked_file
from birdcode.tools.base import FileIdentity, FileIdentityChange, Tool, ToolExecutionContext, ToolResult

if TYPE_CHECKING:
    from birdcode.cache import FileCache
    from birdcode.file_worker import FileWorkerClient
    from birdcode.tools.file_state_cache import FileStateCache


_INHERIT_FILE_HISTORY = object()
_INHERIT_FILE_WORKER = object()
_INHERIT_FILE_CACHE = object()


class Params(BaseModel):
    file_path: str = Field(description="Path to the file to write")
    content: str = Field(description="Content to write to the file")


class WriteFile(Tool[Params]):
    name = "WriteFile"
    description = (
        "Write content to a file, creating parent directories if needed. Overwrites existing files.\n"
        "You MUST read existing files with ReadFile before overwriting them. This tool will fail otherwise."
    )
    params_model = Params
    category = "write"


    def __init__(self, file_cache: FileCache | None = None, file_history: Any = None, file_state_cache: FileStateCache | None = None, file_worker: FileWorkerClient | None = None) -> None:
        self._cache = file_cache
        self.file_history = file_history
        self._state_cache = file_state_cache
        self._file_worker = file_worker

    def clone_with_state_cache(
        self,
        file_state_cache: FileStateCache | None,
        *,
        file_cache: FileCache | None | object = _INHERIT_FILE_CACHE,
        file_history: Any = _INHERIT_FILE_HISTORY,
        file_worker: FileWorkerClient | None | object = _INHERIT_FILE_WORKER,
    ) -> "WriteFile":
        """Create a tool with the same I/O dependencies and a new state cache."""
        if file_cache is _INHERIT_FILE_CACHE:
            file_cache = self._cache
        if file_history is _INHERIT_FILE_HISTORY:
            file_history = self.file_history
        if file_worker is _INHERIT_FILE_WORKER:
            file_worker = self._file_worker
        return type(self)(
            file_cache=file_cache,  # type: ignore[arg-type]
            file_history=file_history,
            file_state_cache=file_state_cache,
            file_worker=file_worker,  # type: ignore[arg-type]
        )


    async def execute(self, params: Params) -> ToolResult:
        return await self.execute_authorized(params)

    async def execute_authorized(
        self, params: Params, context: ToolExecutionContext | None = None
    ) -> ToolResult:
        if self._file_worker is not None:
            if context is None:
                return ToolResult("Error: file worker requires an authorized execution context", True)
            return await self._file_worker.execute(self.name, params.model_dump(), context)
        path = context.resolve_path(params.file_path) if context else Path(params.file_path).expanduser().resolve()
        expected = self._state_cache.observed(str(path)) if self._state_cache else None
        had_record = self._state_cache.has_record(str(path)) if self._state_cache else False
        preserve_identity = context.requires_file_identity(path) if context else False
        return await asyncio.to_thread(self._write_local, path, params, expected, had_record, preserve_identity,
                                       context.authorized_identity(path) if context else None)

    def _write_local(self, path: Path, params: Params, expected: FileVersion | None,
                     had_record: bool, preserve_identity: bool = False,
                     authorized_identity: tuple[int | None, int | None] | None = None) -> ToolResult:
        try:
            create = authorized_identity == (None, None) or not path.exists()
            if create and had_record:
                return ToolResult("Error: file has been modified since last read (deleted). Read it again before writing.", True)
            if not create and self._state_cache and expected is None:
                return ToolResult("Error: file has not been read yet. Read it first before editing.", True)
            if create:
                path.parent.mkdir(parents=True, exist_ok=True)
            with locked_file(path, exclusive=True, create=create, preserve_identity=preserve_identity,
                             authorized_identity=authorized_identity) as target:
                snapshot = target.snapshot()
                # A created file is published from a private staged file.
                before: FileIdentity = (None, None) if create else snapshot.version.identity
                if create:
                    if snapshot.data:
                        return ToolResult("Error: newly created file changed before writing. Read it again.", True)
                elif self._state_cache:
                    ok, err_msg = self._state_cache.check(str(path), snapshot.version, expected=expected)
                    if not ok:
                        return ToolResult(output=err_msg, is_error=True)
                # Overwrites keep the existing file's line-ending style; new
                # files (and files without line breaks) use the platform default.
                data = encode_text(
                    params.content, None if create else detect_newline(snapshot.data)
                )
                history_snapshot = getattr(self.file_history, "edit_snapshot", None)
                history_edit = getattr(self.file_history, "edit", None)
                if callable(history_snapshot):
                    lease = history_snapshot(str(path), data, None if create else snapshot.data)
                elif callable(history_edit):
                    lease = history_edit(str(path), data)
                else:
                    if self.file_history is not None:
                        self.file_history.track_edit(str(path))
                    lease = nullcontext()
                with cast(AbstractContextManager[Any], lease):
                    version = target.write(data, expected=snapshot.version)
                if self._cache is not None:
                    self._cache.invalidate(str(path))
                if self._state_cache:
                    self._state_cache.update(str(path), version)
        except FileExistsError:
            return ToolResult("Error: file was created by another writer. Read it before overwriting.", True)
        except FileNotFoundError:
            return ToolResult("Error: file disappeared before writing. Read it again.", True)
        except Exception as e:
            return ToolResult(output=f"Error writing file: {e}", is_error=True)
        changes = ()
        if version.identity != before:
            changes = (FileIdentityChange(str(path), before, version.identity),)
        return ToolResult(output=f"Successfully wrote to {params.file_path}", identity_changes=changes)
