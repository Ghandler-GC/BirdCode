from __future__ import annotations

import os
from pathlib import Path

import pytest

from birdcode.tools.edit_file import EditFile, Params as EditParams
from birdcode.tools.file_state_cache import FileStateCache
from birdcode.tools.write_file import Params as WriteParams, WriteFile


class RecordingHistory:
    def __init__(self, *, fail: bool = False) -> None:
        self.paths: list[str] = []
        self.contents_at_track: list[str] = []
        self.fail = fail

    def track_edit(self, path: str) -> None:
        self.paths.append(path)
        self.contents_at_track.append(Path(path).read_text(encoding="utf-8"))
        if self.fail:
            raise RuntimeError("history tracking failed")


def _record_read(state_cache: FileStateCache, path: Path) -> None:
    resolved = str(path.resolve())
    state_cache.record(resolved, path.stat().st_mtime_ns)


@pytest.mark.asyncio
async def test_write_existing_unread_file_does_not_track(tmp_path: Path) -> None:
    path = tmp_path / "target.txt"
    path.write_text("before", encoding="utf-8")
    history = RecordingHistory()
    state_cache = FileStateCache()

    result = await WriteFile(
        file_history=history, file_state_cache=state_cache
    ).execute_authorized(WriteParams(file_path=str(path), content="after"))

    assert result.is_error
    assert history.paths == []
    assert path.read_text(encoding="utf-8") == "before"


@pytest.mark.asyncio
async def test_write_stale_file_does_not_track(tmp_path: Path) -> None:
    path = tmp_path / "target.txt"
    path.write_text("before", encoding="utf-8")
    state_cache = FileStateCache()
    _record_read(state_cache, path)
    read_mtime = path.stat().st_mtime_ns
    path.write_text("changed externally", encoding="utf-8")
    os.utime(path, ns=(read_mtime + 1, read_mtime + 1))
    history = RecordingHistory()

    result = await WriteFile(
        file_history=history, file_state_cache=state_cache
    ).execute_authorized(WriteParams(file_path=str(path), content="after"))

    assert result.is_error
    assert history.paths == []
    assert path.read_text(encoding="utf-8") == "changed externally"


@pytest.mark.asyncio
async def test_edit_missing_file_does_not_track(tmp_path: Path) -> None:
    path = tmp_path / "missing.txt"
    history = RecordingHistory()

    result = await EditFile(file_history=history).execute_authorized(
        EditParams(file_path=str(path), old_string="before", new_string="after")
    )

    assert result.is_error
    assert history.paths == []


@pytest.mark.asyncio
async def test_edit_unread_file_does_not_track(tmp_path: Path) -> None:
    path = tmp_path / "target.txt"
    path.write_text("before", encoding="utf-8")
    history = RecordingHistory()
    state_cache = FileStateCache()

    result = await EditFile(
        file_history=history, file_state_cache=state_cache
    ).execute_authorized(
        EditParams(file_path=str(path), old_string="before", new_string="after")
    )

    assert result.is_error
    assert history.paths == []
    assert path.read_text(encoding="utf-8") == "before"


@pytest.mark.asyncio
@pytest.mark.parametrize("old_string", ["absent", "duplicate"])
async def test_edit_invalid_old_string_does_not_track(
    tmp_path: Path, old_string: str
) -> None:
    path = tmp_path / "target.txt"
    content = "before duplicate duplicate" if old_string == "duplicate" else "before"
    path.write_text(content, encoding="utf-8")
    state_cache = FileStateCache()
    _record_read(state_cache, path)
    history = RecordingHistory()

    result = await EditFile(
        file_history=history, file_state_cache=state_cache
    ).execute_authorized(
        EditParams(file_path=str(path), old_string=old_string, new_string="after")
    )

    assert result.is_error
    assert history.paths == []
    assert path.read_text(encoding="utf-8") == content


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_kind", ["write", "edit"])
async def test_successful_edit_tracks_before_writing(
    tmp_path: Path, tool_kind: str
) -> None:
    path = tmp_path / "target.txt"
    path.write_text("before", encoding="utf-8")
    history = RecordingHistory()
    state_cache = FileStateCache()
    _record_read(state_cache, path)

    if tool_kind == "write":
        result = await WriteFile(
            file_history=history, file_state_cache=state_cache
        ).execute_authorized(WriteParams(file_path=str(path), content="after"))
    else:
        result = await EditFile(
            file_history=history, file_state_cache=state_cache
        ).execute_authorized(
            EditParams(file_path=str(path), old_string="before", new_string="after")
        )

    assert not result.is_error
    assert history.paths == [str(path)]
    assert history.contents_at_track == ["before"]
    assert path.read_text(encoding="utf-8") == "after"


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_kind", ["write", "edit"])
async def test_history_tracking_failure_prevents_writing(
    tmp_path: Path, tool_kind: str
) -> None:
    path = tmp_path / "target.txt"
    path.write_text("before", encoding="utf-8")
    history = RecordingHistory(fail=True)
    state_cache = FileStateCache()
    _record_read(state_cache, path)

    if tool_kind == "write":
        result = await WriteFile(
            file_history=history, file_state_cache=state_cache
        ).execute_authorized(WriteParams(file_path=str(path), content="after"))
    else:
        result = await EditFile(
            file_history=history, file_state_cache=state_cache
        ).execute_authorized(
            EditParams(file_path=str(path), old_string="before", new_string="after")
        )

    assert result.is_error
    assert path.read_text(encoding="utf-8") == "before"
