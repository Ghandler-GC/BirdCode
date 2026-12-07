from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from birdcode.file_access import read_snapshot
from birdcode.tools.base import Tool, ToolExecutionContext, ToolResult

if TYPE_CHECKING:
    from birdcode.cache import FileCache
    from birdcode.file_worker import FileWorkerClient
    from birdcode.tools.file_state_cache import FileStateCache


_INHERIT_FILE_WORKER = object()
_INHERIT_FILE_CACHE = object()

# Longer lines (minified code, data files) are cut and marked.
MAX_LINE_CHARS = 2_000
# Kept below the spill limit (``context.manager.SINGLE_RESULT_CHAR_LIMIT``):
# a read always reaches the model, so reading a spilled result back works.
MAX_READ_CHARS = 40_000


class Params(BaseModel):
    file_path: str = Field(description="Absolute or relative path to the file to read")
    offset: int = Field(default=0, ge=0, description="Line offset to start reading from (0-based)")
    limit: int = Field(default=2000, ge=1, description="Maximum number of lines to read")


def format_lines(lines: list[str], offset: int, limit: int) -> str:
    """Numbered lines from ``offset``, within the size limit, with a note on
    which lines were shown whenever the read did not cover the whole file."""
    total = len(lines)
    if offset > 0 and offset >= total:
        return f"[The file has {total} lines; offset={offset} is past the end.]"
    rows: list[str] = []
    size = 0
    end = offset
    for index in range(offset, min(total, offset + limit)):
        line = lines[index]
        if len(line) > MAX_LINE_CHARS:
            line = (
                f"{line[:MAX_LINE_CHARS]} … [line truncated, "
                f"{len(line) - MAX_LINE_CHARS} more characters]"
            )
        row = f"{index + 1}\t{line}"
        if rows and size + len(row) + 1 > MAX_READ_CHARS:
            break
        rows.append(row)
        size += len(row) + 1
        end = index + 1
    text = "\n".join(rows)
    if offset == 0 and end == total:
        return text
    if end < total:
        note = f"[Showing lines {offset + 1}-{end} of {total}. Use offset={end} to read more.]"
    else:
        note = f"[Showing lines {offset + 1}-{end} of {total} (end of file).]"
    return f"{text}\n\n{note}"


class ReadFile(Tool[Params]):
    name = "ReadFile"
    description = (
        "Read a file and return its contents with line numbers. A read stops at "
        f"{MAX_READ_CHARS} characters; when it does not reach the end, a final "
        "note gives the lines shown and the offset to continue from."
    )
    params_model = Params
    category = "read"
    is_concurrency_safe = True


    def __init__(self, file_cache: FileCache | None = None, file_state_cache: FileStateCache | None = None, file_worker: FileWorkerClient | None = None) -> None:
        self._cache = file_cache
        self._state_cache = file_state_cache
        self._file_worker = file_worker

    def clone_with_state_cache(
        self,
        file_state_cache: FileStateCache | None,
        *,
        file_cache: FileCache | None | object = _INHERIT_FILE_CACHE,
        file_worker: FileWorkerClient | None | object = _INHERIT_FILE_WORKER,
    ) -> "ReadFile":
        """Create a tool with the same I/O dependencies and a new state cache."""
        if file_cache is _INHERIT_FILE_CACHE:
            file_cache = self._cache
        if file_worker is _INHERIT_FILE_WORKER:
            file_worker = self._file_worker
        return type(self)(
            file_cache=file_cache,  # type: ignore[arg-type]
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
        return await asyncio.to_thread(self._read_local, path, params, context)

    def _read_local(self, path: Path, params: Params,
                    context: ToolExecutionContext | None) -> ToolResult:
        if not path.exists():
            return ToolResult(output=f"Error: file not found: {params.file_path}", is_error=True)
        if not path.is_file():
            return ToolResult(output=f"Error: not a file: {params.file_path}", is_error=True)

        resolved = str(path.resolve())
        boundary_key = context.execution_boundary_key if context else None

        try:
            # Always observe the bytes under a shared target lock. A metadata
            # cache hit cannot prove freshness when timestamps are restored.
            snapshot = read_snapshot(path, authorized_identity=context.authorized_identity(path) if context else None)
            text = (
                self._cache.get(resolved, boundary_key=boundary_key, version=snapshot.version)
                if self._cache is not None and boundary_key is not None
                else None
            )
            if text is None:
                text = snapshot.text
                if self._cache is not None and boundary_key is not None:
                    self._cache.put(resolved, text, boundary_key=boundary_key, version=snapshot.version)
        except Exception as e:
            return ToolResult(output=f"Error reading file: {e}", is_error=True)

        if self._state_cache:
            self._state_cache.record(resolved, snapshot.version)

        return ToolResult(output=format_lines(text.splitlines(), params.offset, params.limit))
