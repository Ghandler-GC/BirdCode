from __future__ import annotations

import asyncio
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from pydantic import BaseModel, Field

from birdcode.file_access import FileVersion, locked_file, replace_preserving_newlines
from birdcode.tools.base import FileIdentityChange, Tool, ToolExecutionContext, ToolResult

if TYPE_CHECKING:
    from birdcode.cache import FileCache
    from birdcode.file_worker import FileWorkerClient
    from birdcode.tools.file_state_cache import FileStateCache


_INHERIT_FILE_HISTORY = object()
_INHERIT_FILE_WORKER = object()
_INHERIT_FILE_CACHE = object()


class Params(BaseModel):
    file_path: str = Field(description="Path to the file to edit")
    old_string: str = Field(description="The exact string to find and replace (must be unique in file)")
    new_string: str = Field(description="The replacement string")


class EditFile(Tool[Params]):
    name = "EditFile"
    description = (
        "Replace an exact string in a file. The old_string must appear exactly once in the file.\n"
        "You MUST read the file with ReadFile before editing. This tool will fail otherwise."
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
    ) -> "EditFile":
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
        # Capture the calling scope's version before waiting for another write.
        expected = self._state_cache.observed(str(path)) if self._state_cache else None
        preserve_identity = context.requires_file_identity(path) if context else False
        return await asyncio.to_thread(self._edit_local, path, params, expected, preserve_identity,
                                       context.authorized_identity(path) if context else None)

    def _edit_local(self, path: Path, params: Params, expected: FileVersion | None, preserve_identity: bool = False,
                    authorized_identity: tuple[int | None, int | None] | None = None) -> ToolResult:
        try:
            with locked_file(path, exclusive=True, preserve_identity=preserve_identity,
                             authorized_identity=authorized_identity) as target:
                snapshot = target.snapshot()
                if self._state_cache:
                    ok, err_msg = self._state_cache.check(str(path), snapshot.version, expected=expected)
                    if not ok:
                        return ToolResult(output=err_msg, is_error=True)
                # Match against the text the model read (universal newlines),
                # then splice only that region into the original bytes so other
                # lines keep their line endings.
                content = snapshot.text
                old_string = params.old_string.replace("\r\n", "\n")
                count = content.count(old_string)
                if count == 0:
                    return ToolResult(output="Error: old_string not found in file", is_error=True)
                if count > 1:
                    return ToolResult(output=f"Error: old_string found {count} times, must be unique", is_error=True)
                start = content.index(old_string)
                new_content = replace_preserving_newlines(
                    snapshot, start, start + len(old_string), params.new_string
                )
                history_snapshot = getattr(self.file_history, "edit_snapshot", None)
                history_edit = getattr(self.file_history, "edit", None)
                if callable(history_snapshot):
                    lease = history_snapshot(str(path), new_content, snapshot.data)
                elif callable(history_edit):
                    lease = history_edit(str(path), new_content)
                else:
                    if self.file_history is not None:
                        self.file_history.track_edit(str(path))
                    lease = nullcontext()
                with cast(AbstractContextManager[Any], lease):
                    version = target.write(new_content, expected=snapshot.version)
                if self._cache is not None:
                    self._cache.invalidate(str(path))
                if self._state_cache:
                    self._state_cache.update(str(path), version)
        except FileNotFoundError:
            return ToolResult(output=f"Error: file not found: {params.file_path}. Read it again before editing.", is_error=True)
        except Exception as e:
            return ToolResult(output=f"Error editing file: {e}", is_error=True)

        changes = ()
        if version.identity != snapshot.version.identity:
            changes = (FileIdentityChange(str(path), snapshot.version.identity, version.identity),)
        return ToolResult(output=f"Successfully edited {params.file_path}", identity_changes=changes)
