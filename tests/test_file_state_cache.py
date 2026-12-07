from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from birdcode.file_access import read_snapshot

from birdcode.tools.edit_file import EditFile, Params as EditParams
from birdcode.tools.file_state_cache import FileStateCache
from birdcode.tools.read_file import Params as ReadParams, ReadFile
from birdcode.tools.write_file import Params as WriteParams, WriteFile


def test_update_committed_version_does_not_read_file_contents(tmp_path: Path) -> None:
    path = tmp_path / "target.txt"
    path.write_text("content", encoding="utf-8")
    cache = FileStateCache()
    version = read_snapshot(path).version

    with patch("birdcode.tools.file_state_cache.read_snapshot", side_effect=AssertionError("unexpected read")):
        cache.update(str(path), version)

    assert cache.check(str(path)) == (True, "")


@pytest.mark.parametrize("error", [FileNotFoundError, PermissionError])
def test_update_stat_failure_removes_old_state(tmp_path: Path, error: type[OSError]) -> None:
    path = tmp_path / "target.txt"
    path.write_text("content", encoding="utf-8")
    cache = FileStateCache()
    cache.update(str(path))

    with patch.object(Path, "stat", side_effect=error):
        cache.update(str(path))

    ok, message = cache.check(str(path))
    assert not ok
    assert "not been read" in message


def test_zero_mtime_is_a_valid_read_record(tmp_path: Path) -> None:
    path = tmp_path / "target.txt"
    path.write_text("content", encoding="utf-8")
    os.utime(path, ns=(0, 0))
    cache = FileStateCache()
    cache.record(str(path), path.stat().st_mtime_ns)

    assert cache.check(str(path)) == (True, "")


def test_deleted_recorded_file_is_a_version_conflict(tmp_path: Path) -> None:
    path = tmp_path / "target.txt"
    path.write_text("content", encoding="utf-8")
    cache = FileStateCache()
    cache.record(str(path), path.stat().st_mtime_ns)
    path.unlink()

    ok, message = cache.check(str(path))
    assert not ok
    assert "modified since last read" in message


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_kind", ["edit", "write"])
async def test_read_before_write_gates_and_no_readback(
    tmp_path: Path, tool_kind: str
) -> None:
    path = tmp_path / "target.txt"
    path.write_text("before", encoding="utf-8")
    cache = FileStateCache()
    reader = ReadFile(file_state_cache=cache)
    tool = (
        EditFile(file_state_cache=cache)
        if tool_kind == "edit"
        else WriteFile(file_state_cache=cache)
    )

    async def replace(old: str, new: str):
        params = (
            EditParams(file_path=str(path), old_string=old, new_string=new)
            if tool_kind == "edit"
            else WriteParams(file_path=str(path), content=new)
        )
        return await tool.execute_authorized(params)

    unread = await replace("before", "after")
    assert unread.is_error
    assert "not been read" in unread.output
    assert not (await reader.execute_authorized(ReadParams(file_path=str(path)))).is_error
    read_mtime = path.stat().st_mtime_ns
    path.write_text("external", encoding="utf-8")
    os.utime(path, ns=(read_mtime + 1_000_000, read_mtime + 1_000_000))

    stale = await replace("external", "after")
    assert stale.is_error
    assert "modified since last read" in stale.output
    assert path.read_text(encoding="utf-8") == "external"
    assert not (await reader.execute_authorized(ReadParams(file_path=str(path)))).is_error

    # Committed fingerprints are supplied by the transaction; updating the
    # scope must not reopen the file after releasing its write lock.
    with patch("birdcode.tools.file_state_cache.read_snapshot",
               side_effect=AssertionError("unexpected post-write readback")):
        assert not (await replace("external", "after")).is_error
        assert not (await replace("after", "final")).is_error

    assert path.read_text(encoding="utf-8") == "final"
    assert cache.check(str(path)) == (True, "")
