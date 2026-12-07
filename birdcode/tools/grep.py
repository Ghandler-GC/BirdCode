from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

from birdcode.permissions.sandbox import PathAccessPolicy
from birdcode.sandbox.policy import SandboxMode
from birdcode.tools.base import Tool, ToolExecutionContext, ToolResult
from birdcode.tools.file_search import (
    DEFAULT_HEAD_LIMIT,
    MAX_HEAD_LIMIT,
    MAX_OUTPUT_CHARS,
    BoundedOutput,
    WalkStats,
    glob_regex,
    ignored_note,
    walk_files,
)

__all__ = ["MAX_OUTPUT_CHARS", "Grep", "Params", "format_results"]

if TYPE_CHECKING:
    from birdcode.file_worker import FileWorkerClient


MAX_CONTEXT_LINES = 10
# Matching and context lines longer than this are cut and marked.
MAX_LINE_CHARS = 500
_NARROW = "pattern, path or include"


class Params(BaseModel):
    pattern: str = Field(description="Regex pattern to search for")
    path: str = Field(default=".", description="Base directory to search from")
    include: str = Field(default="", description="Glob filter for filenames (e.g. '*.py')")
    output_mode: Literal["files_with_matches", "content", "count"] = Field(
        default="files_with_matches",
        description=(
            "files_with_matches (default): the matching files; content: matching "
            "lines as path:line:text; count: matching lines per file"
        ),
    )
    context: int = Field(
        default=0,
        ge=0,
        le=MAX_CONTEXT_LINES,
        description="content mode only: lines to show before and after each match",
    )
    head_limit: int = Field(
        default=DEFAULT_HEAD_LIMIT,
        ge=1,
        le=MAX_HEAD_LIMIT,
        description="Maximum files, matching lines or count rows to return",
    )


def _cut(line: str) -> str:
    if len(line) <= MAX_LINE_CHARS:
        return line
    return (
        f"{line[:MAX_LINE_CHARS]} … [line truncated, "
        f"{len(line) - MAX_LINE_CHARS} more characters]"
    )


def _file_rows(
    relative: str, lines: list[str], matches: list[int], context: int
) -> list[tuple[bool, str] | None]:
    """Rows of one file: (is_match, text), with None between separate groups."""
    rows: list[tuple[bool, str] | None] = []
    matched = set(matches)
    previous = -1
    for start, end in _windows(matches, context, len(lines)):
        if rows and start > previous + 1:
            rows.append(None)
        for index in range(start, end):
            is_match = index in matched
            mark = ":" if is_match else "-"
            rows.append((is_match, f"{relative}{mark}{index + 1}{mark}{_cut(lines[index])}"))
        previous = end - 1
    return rows


def _windows(matches: list[int], context: int, total: int) -> list[tuple[int, int]]:
    """Merged [start, end) line ranges around the matches."""
    windows: list[tuple[int, int]] = []
    for index in matches:
        start, end = max(0, index - context), min(total, index + context + 1)
        if windows and start <= windows[-1][1]:
            windows[-1] = (windows[-1][0], max(windows[-1][1], end))
        else:
            windows.append((start, end))
    return windows


# Per matching file: relative path, matching line count, and the rows to show
# (content mode only).
_Found = tuple[str, int, list[tuple[bool, str] | None]]


def format_results(found: list[_Found], params: Params) -> str:
    found = sorted(found, key=lambda item: item[0])
    limit = params.head_limit
    output = BoundedOutput(_NARROW)
    if params.output_mode != "content":
        shown = 0
        for relative, count, _rows in found[:limit]:
            line = relative if params.output_mode == "files_with_matches" else f"{relative}:{count}"
            if not output.add(line):
                break
            shown += 1
        text = output.finish(len(found) - shown, "files")
        if params.output_mode == "count":
            total = sum(count for _relative, count, _rows in found)
            text += f"\n[{total} matching lines in {len(found)} files]"
        return text
    total = sum(count for _relative, count, _rows in found)
    shown_matches = 0
    for _relative, _count, rows in found:
        if shown_matches >= limit or output.full:
            break
        if output.lines and params.context and rows:
            output.add("--")
        for row in rows:
            if row is None:
                output.add("--")
                continue
            is_match, text = row
            if is_match and shown_matches >= limit:
                break
            if not output.add(text):
                break
            if is_match:
                shown_matches += 1
    return output.finish(total - shown_matches, "matching lines")


class Grep(Tool[Params]):
    name = "Grep"
    description = (
        "Search file contents with a regex. By default returns only the matching "
        "files; use output_mode='content' for path:line:text lines (with optional "
        "context lines) or 'count' for matches per file. Results stop at head_limit "
        "and say how many more there are. Files ignored by .gitignore are skipped "
        "unless path names an ignored directory."
    )
    params_model = Params
    category = "read"
    is_concurrency_safe = True

    def __init__(self, file_worker: FileWorkerClient | None = None) -> None:
        self._file_worker = file_worker

    def clone_with_file_worker(
        self, file_worker: FileWorkerClient | None
    ) -> "Grep":
        return type(self)(file_worker=file_worker)

    async def execute(self, params: Params) -> ToolResult:
        return await self.execute_authorized(params)

    async def execute_authorized(
        self, params: Params, context: ToolExecutionContext | None = None
    ) -> ToolResult:
        if self._file_worker is not None:
            if context is None:
                return ToolResult("Error: file worker requires an authorized execution context", True)
            return await self._file_worker.execute(self.name, params.model_dump(), context)
        base = context.resolve_path(params.path) if context else Path(params.path)
        if not base.exists():
            return ToolResult(output=f"Error: path not found: {params.path}", is_error=True)

        try:
            regex = re.compile(params.pattern)
        except re.error as e:
            return ToolResult(output=f"Error: invalid regex: {e}", is_error=True)

        glob_pattern = params.include if params.include else "**/*"
        if not glob_pattern.startswith("**/"):
            glob_pattern = "**/" + glob_pattern
        try:
            include = glob_regex(glob_pattern)
        except ValueError as e:
            return ToolResult(output=f"Error: invalid include: {e}", is_error=True)
        stats = WalkStats()

        found: list[_Found] = []
        for file_path, relative in walk_files(base, stats):
            if not include.match(relative) or not file_path.is_file():
                continue
            if context is not None and not self._may_read(file_path, context):
                continue
            try:
                text = file_path.read_text(encoding="utf-8", errors="ignore")
            except (OSError, UnicodeDecodeError):
                continue
            lines = text.splitlines()
            if params.output_mode == "files_with_matches":
                if any(regex.search(line) for line in lines):
                    found.append((relative, 1, []))
                continue
            matches = [index for index, line in enumerate(lines) if regex.search(line)]
            if not matches:
                continue
            rows = (
                _file_rows(relative, lines, matches, params.context)
                if params.output_mode == "content"
                else []
            )
            found.append((relative, len(matches), rows))

        if not found:
            return ToolResult(output="No matches found." + ignored_note(stats))
        return ToolResult(output=format_results(found, params))

    @staticmethod
    def _may_read(file_path: Path, context: ToolExecutionContext) -> bool:
        policy = context.sandbox_policy
        if policy is None or policy.mode is SandboxMode.FULL_ACCESS:
            return True
        try:
            resolved = file_path.resolve(strict=True)
        except OSError:
            return False
        if not any(
            resolved == root or resolved.is_relative_to(root)
            for root in policy.workspace_roots
        ):
            return False
        if any(
            resolved == denied or resolved.is_relative_to(denied)
            for denied in policy.deny_read
        ):
            return False
        project_root = policy.workspace_roots[0]
        return not PathAccessPolicy(str(project_root)).is_sensitive(str(resolved))
