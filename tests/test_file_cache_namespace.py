from __future__ import annotations

import os
from pathlib import Path

import pytest

from birdcode.cache import FileCache
from birdcode.tools.base import ToolExecutionContext
from birdcode.tools.edit_file import EditFile
from birdcode.tools.edit_file import Params as EditParams
from birdcode.tools.read_file import Params as ReadParams
from birdcode.tools.read_file import ReadFile
from birdcode.tools.write_file import Params as WriteParams
from birdcode.tools.write_file import WriteFile


def _context(root: Path, boundary_key: str) -> ToolExecutionContext:
    return ToolExecutionContext(
        working_directory=str(root),
        execution_scope_id=boundary_key,
    )


def test_file_cache_shares_a_resolved_path_within_one_boundary(tmp_path: Path):
    file_path = tmp_path / "shared.txt"
    file_path.write_text("cached", encoding="utf-8")
    path = str(file_path.resolve())
    cache = FileCache()

    cache.put(path, "cached", boundary_key="boundary-a")

    assert cache.get(path, boundary_key="boundary-a") == "cached"


def test_file_cache_does_not_cross_boundary_keys(tmp_path: Path):
    file_path = tmp_path / "isolated.txt"
    file_path.write_text("parent", encoding="utf-8")
    path = str(file_path.resolve())
    cache = FileCache()

    cache.put(path, "parent", boundary_key="boundary-parent")

    assert cache.get(path, boundary_key="boundary-child") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["mtime", "size"])
async def test_read_file_invalidates_cache_after_external_change(
    tmp_path: Path, mutation: str
):
    path = tmp_path / "external.txt"
    path.write_text("old", encoding="utf-8")
    old_stat = path.stat()
    cache = FileCache()
    # Keep the legacy cache truthy so this RED test reaches the stale-hit path.
    cache.put(str((tmp_path / "cache-seed.txt").resolve()), "seed")
    reader = ReadFile(file_cache=cache)
    context = _context(tmp_path, "boundary-a")

    first = await reader.execute_authorized(ReadParams(file_path=str(path)), context)
    assert "old" in first.output

    if mutation == "mtime":
        path.write_text("new", encoding="utf-8")
        os.utime(
            path,
            ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns + 1_000_000),
        )
    else:
        path.write_text("new-content", encoding="utf-8")
        os.utime(path, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))

    second = await reader.execute_authorized(ReadParams(file_path=str(path)), context)
    assert "old" not in second.output
    assert "new" in second.output


@pytest.mark.asyncio
@pytest.mark.parametrize("writer", ["write", "edit"])
async def test_write_and_edit_invalidate_all_cache_boundaries(
    tmp_path: Path, writer: str
):
    path = tmp_path / "invalidate.txt"
    path.write_text("old", encoding="utf-8")
    resolved = str(path.resolve())
    cache = FileCache()
    cache.put(resolved, "old", boundary_key="boundary-a")
    cache.put(resolved, "old", boundary_key="boundary-b")

    if writer == "write":
        tool = WriteFile(file_cache=cache)
        params = WriteParams(file_path=str(path), content="new")
    else:
        tool = EditFile(file_cache=cache)
        params = EditParams(
            file_path=str(path), old_string="old", new_string="new"
        )

    result = await tool.execute_authorized(params, _context(tmp_path, "boundary-a"))

    assert result.is_error is False
    assert cache.get(resolved, boundary_key="boundary-a") is None
    assert cache.get(resolved, boundary_key="boundary-b") is None
