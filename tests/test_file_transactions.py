from __future__ import annotations

import asyncio
from contextlib import contextmanager
import multiprocessing
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from birdcode.cache import FileCache
from birdcode.file_access import FileConflictError, locked_file, read_snapshot
from birdcode.filehistory import FileHistory
from birdcode.tools.base import ToolExecutionContext
from birdcode.tools.edit_file import EditFile, Params as EditParams
from birdcode.tools.file_state_cache import FileStateCache
from birdcode.tools.read_file import ReadFile, Params as ReadParams
from birdcode.tools.write_file import WriteFile, Params as WriteParams


def _replace(path: Path, state: FileStateCache, kind: str, value: str, history=None):
    if kind == "edit":
        return asyncio.run(
            EditFile(file_state_cache=state, file_history=history).execute(
                EditParams(file_path=str(path), old_string="before", new_string=value)
            )
        )
    return asyncio.run(
        WriteFile(file_state_cache=state, file_history=history).execute(
            WriteParams(file_path=str(path), content=value)
        )
    )


class _PausedHistory:
    def __init__(self, connection):
        self.connection = connection

    @contextmanager
    def edit(self, path, content):
        self.connection.send("inside-write")
        assert self.connection.poll(10), "parent did not release writer"
        assert self.connection.recv() == "release"
        yield


def _writer_process(path_text, kind, connection, pause=False, read=True):
    try:
        path = Path(path_text)
        state = FileStateCache()
        if read:
            result = asyncio.run(
                ReadFile(file_state_cache=state).execute(
                    ReadParams(file_path=str(path))
                )
            )
            assert not result.is_error, result.output
        connection.send("ready")
        assert connection.poll(10), "parent did not start writer"
        assert connection.recv() == "start"
        result = _replace(
            path,
            state,
            kind,
            "first" if pause else "second",
            _PausedHistory(connection) if pause else None,
        )
        connection.send((result.is_error, result.output))
    except BaseException as exc:
        connection.send(("exception", repr(exc)))
    finally:
        connection.close()


@pytest.mark.parametrize(
    "first_kind,second_kind",
    [("edit", "edit"), ("edit", "write"), ("write", "edit"), ("write", "write")],
)
def test_independent_processes_do_not_overwrite_a_stale_version(
    tmp_path: Path, first_kind: str, second_kind: str
):
    path = tmp_path / "shared.py"
    path.write_text("before", encoding="utf-8")
    context = multiprocessing.get_context("spawn")
    first, first_child = context.Pipe()
    second, second_child = context.Pipe()
    processes = [
        context.Process(
            target=_writer_process, args=(str(path), first_kind, first_child, True)
        ),
        context.Process(
            target=_writer_process, args=(str(path), second_kind, second_child)
        ),
    ]
    for process in processes:
        process.start()
    try:
        for connection in (first, second):
            assert connection.poll(10)
            assert connection.recv() == "ready"
        first.send("start")
        assert first.poll(10)
        assert first.recv() == "inside-write"
        second.send("start")
        # The first process deliberately holds the transaction open.
        second_finished_while_locked = second.poll(0.3)
        first.send("release")
        assert first.poll(10)
        assert first.recv()[0] is False
        assert second.poll(10)
        failed, output = second.recv()
        assert failed is True, output
        assert not second_finished_while_locked
        assert path.read_text(encoding="utf-8") == "first"
        assert sorted(item.name for item in tmp_path.iterdir()) == ["shared.py"]
    finally:
        for process in processes:
            process.join(10)
            if process.is_alive():
                process.terminate()
                process.join(5)
        first.close()
        second.close()
        first_child.close()
        second_child.close()


def test_concurrent_creation_does_not_overwrite_the_winner(tmp_path: Path):
    path = tmp_path / "new.py"
    context = multiprocessing.get_context("spawn")
    first, first_child = context.Pipe()
    process = context.Process(
        target=_writer_process, args=(str(path), "write", first_child, True, False)
    )
    process.start()
    try:
        assert first.poll(10)
        assert first.recv() == "ready"
        first.send("start")
        assert first.poll(10)
        assert first.recv() == "inside-write"
        # A fresh scope has not read the file that the first creator owns.
        result = _replace(path, FileStateCache(), "write", "second")
        first.send("release")
        assert first.poll(10)
        assert first.recv()[0] is False
        assert result.is_error
        assert path.read_text(encoding="utf-8") == "first"
    finally:
        process.join(10)
        if process.is_alive():
            process.terminate()
            process.join(5)
        first.close()
        first_child.close()


@pytest.mark.parametrize("kind", ["edit", "write"])
def test_changed_content_with_restored_mtime_is_rejected(tmp_path: Path, kind: str):
    path = tmp_path / "stale.py"
    path.write_text("before", encoding="utf-8")
    state = FileStateCache()
    assert not asyncio.run(
        ReadFile(file_state_cache=state).execute(ReadParams(file_path=str(path)))
    ).is_error
    observed = path.stat()
    path.write_text("others", encoding="utf-8")
    os.utime(path, ns=(observed.st_atime_ns, observed.st_mtime_ns))
    if kind == "edit":
        result = asyncio.run(
            EditFile(file_state_cache=state).execute(
                EditParams(file_path=str(path), old_string="others", new_string="wrong")
            )
        )
    else:
        result = asyncio.run(
            WriteFile(file_state_cache=state).execute(
                WriteParams(file_path=str(path), content="wrong")
            )
        )
    assert result.is_error
    assert "modified since last read" in result.output
    assert path.read_text(encoding="utf-8") == "others"


def test_replaced_file_with_identical_content_and_mtime_is_rejected(tmp_path: Path):
    path = tmp_path / "replaced.py"
    path.write_text("before", encoding="utf-8")
    state = FileStateCache()
    asyncio.run(
        ReadFile(file_state_cache=state).execute(ReadParams(file_path=str(path)))
    )
    observed = path.stat()
    replacement = tmp_path / "replacement"
    replacement.write_text("before", encoding="utf-8")
    os.utime(replacement, ns=(observed.st_atime_ns, observed.st_mtime_ns))
    replacement.replace(path)
    result = asyncio.run(
        EditFile(file_state_cache=state).execute(
            EditParams(file_path=str(path), old_string="before", new_string="wrong")
        )
    )
    assert result.is_error
    assert path.read_text(encoding="utf-8") == "before"


def test_deleted_read_file_is_not_silently_recreated(tmp_path: Path):
    path = tmp_path / "deleted.py"
    path.write_text("before", encoding="utf-8")
    state = FileStateCache()
    asyncio.run(
        ReadFile(file_state_cache=state).execute(ReadParams(file_path=str(path)))
    )
    path.unlink()
    result = asyncio.run(
        WriteFile(file_state_cache=state).execute(
            WriteParams(file_path=str(path), content="wrong")
        )
    )
    assert result.is_error
    assert not path.exists()


def test_read_cache_does_not_hide_content_changes_with_restored_metadata(
    tmp_path: Path,
):
    path = tmp_path / "cached.py"
    path.write_text("before", encoding="utf-8")
    reader = ReadFile(file_cache=FileCache())
    context = ToolExecutionContext(working_directory=str(tmp_path))
    asyncio.run(reader.execute_authorized(ReadParams(file_path=str(path)), context))
    observed = path.stat()
    path.write_text("others", encoding="utf-8")
    os.utime(path, ns=(observed.st_atime_ns, observed.st_mtime_ns))
    result = asyncio.run(
        reader.execute_authorized(ReadParams(file_path=str(path)), context)
    )
    assert "others" in result.output
    assert "before" not in result.output


def test_read_records_the_version_of_returned_content(tmp_path: Path):
    path = tmp_path / "snapshot.py"
    path.write_text("before", encoding="utf-8")

    class ChangingCache(FileCache):
        def put(self, *args, **kwargs):
            super().put(*args, **kwargs)
            path.write_text("others", encoding="utf-8")

    state = FileStateCache()
    reader = ReadFile(file_cache=ChangingCache(), file_state_cache=state)
    result = asyncio.run(
        reader.execute_authorized(
            ReadParams(file_path=str(path)),
            ToolExecutionContext(working_directory=str(tmp_path)),
        )
    )
    assert "before" in result.output
    result = asyncio.run(
        EditFile(file_state_cache=state).execute(
            EditParams(file_path=str(path), old_string="others", new_string="wrong")
        )
    )
    assert result.is_error
    assert path.read_text(encoding="utf-8") == "others"


def test_shared_readers_and_lock_timeout_do_not_truncate(tmp_path: Path):
    path = tmp_path / "locked.py"
    path.write_text("before", encoding="utf-8")
    with locked_file(path) as first:
        with locked_file(path) as second:
            assert first.snapshot().data == second.snapshot().data == b"before"
        with pytest.raises(TimeoutError):
            with locked_file(path, exclusive=True, timeout=0.05):
                pytest.fail("writer acquired a reader's lock")
        assert first.snapshot().data == b"before"
        with pytest.raises(RuntimeError, match="exclusive"):
            first.write("wrong", expected=first.snapshot().version)
    with locked_file(path, exclusive=True) as writer:
        with pytest.raises(TimeoutError):
            with locked_file(path, timeout=0.05):
                pytest.fail("reader acquired a writer's lock")
        assert writer.snapshot().data == b"before"
    assert sorted(item.name for item in tmp_path.iterdir()) == ["locked.py"]


def test_different_file_can_be_edited_while_another_is_locked(tmp_path: Path):
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_text("before", encoding="utf-8")
    second.write_text("before", encoding="utf-8")
    state = FileStateCache()
    state.update(str(second))
    with locked_file(first, exclusive=True):
        result = _replace(second, state, "edit", "second")
        assert not result.is_error, result.output
    assert first.read_text(encoding="utf-8") == "before"
    assert second.read_text(encoding="utf-8") == "second"


def _holding_process(path_text, connection):
    with locked_file(Path(path_text), exclusive=True):
        connection.send("locked")
        connection.recv()


def test_process_exit_releases_target_lock(tmp_path: Path):
    path = tmp_path / "owner.py"
    path.write_text("before", encoding="utf-8")
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_holding_process, args=(str(path), child))
    process.start()
    try:
        assert parent.poll(10)
        assert parent.recv() == "locked"
        process.terminate()
        process.join(10)
        assert not process.is_alive()
        with locked_file(path, exclusive=True, timeout=0.2) as target:
            assert target.snapshot().data == b"before"
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)
        parent.close()
        child.close()


def test_exclusive_creation_never_overwrites_existing_target(tmp_path: Path):
    path = tmp_path / "exists.py"
    path.write_text("before", encoding="utf-8")
    with pytest.raises(FileExistsError):
        with locked_file(path, exclusive=True, create=True):
            pytest.fail("existing target was accepted for creation")
    assert path.read_text(encoding="utf-8") == "before"


@pytest.mark.skipif(
    os.name == "nt", reason="POSIX advisory locks permit an external writer"
)
def test_change_during_history_acquisition_is_rejected(tmp_path: Path):
    path = tmp_path / "external.py"
    path.write_text("before", encoding="utf-8")
    state = FileStateCache()
    state.update(str(path))

    class ChangingHistory:
        @contextmanager
        def edit(self, path_text, content):
            path.write_text("others", encoding="utf-8")
            yield

    result = _replace(path, state, "edit", "wrong", ChangingHistory())
    assert result.is_error
    assert path.read_text(encoding="utf-8") == "others"


@pytest.mark.skipif(
    os.name == "nt", reason="Windows sharing may deny replacement of an open file"
)
def test_path_replacement_while_locked_is_rejected(tmp_path: Path):
    path = tmp_path / "replace.py"
    path.write_text("before", encoding="utf-8")
    replacement = tmp_path / "new"
    replacement.write_text("external", encoding="utf-8")
    with locked_file(path, exclusive=True) as target:
        version = target.snapshot().version
        replacement.replace(path)
        with pytest.raises(FileConflictError, match="replaced"):
            target.write("wrong", expected=version)
    assert path.read_text(encoding="utf-8") == "external"


@pytest.mark.parametrize("kind", ["edit", "write"])
def test_real_history_uses_locked_preimage_and_restores_it(tmp_path: Path, kind: str):
    path = tmp_path / "history.py"
    original = "before\r\n中文\r\n".encode("utf-8")
    path.write_bytes(original)
    state = FileStateCache()
    state.update(str(path))
    history = FileHistory(str(tmp_path), "transaction")
    history.begin_request(0, "edit")
    # Reading the target through a second handle would fail under the Windows
    # byte-range lock. Assert this path is unnecessary on both platforms.
    real_read = Path.read_bytes

    def guarded_read(candidate):
        if candidate == path:
            raise AssertionError("history reopened the locked target")
        return real_read(candidate)

    with patch.object(Path, "read_bytes", guarded_read):
        result = _replace(path, state, kind, "after", history)
    assert not result.is_error, result.output
    history.make_snapshot(1, "edit")
    snapshots = history.get_snapshots()
    backup = snapshots[0].backups[str(path)]
    assert backup is not None
    assert Path(backup.backup_path).read_bytes() == original
    history.rewind(0)
    assert path.read_bytes() == original


def test_new_file_history_remembers_absence_not_an_empty_file(tmp_path: Path):
    path = tmp_path / "created.py"
    history = FileHistory(str(tmp_path), "creation")
    history.begin_request(0, "create")
    result = _replace(path, FileStateCache(), "write", "new", history)
    assert not result.is_error, result.output
    history.make_snapshot(1, "create")
    history.rewind(0)
    assert not path.exists()


def test_invalid_utf8_read_does_not_authorize_a_write(tmp_path: Path):
    path = tmp_path / "binary"
    path.write_bytes(b"\xff\x00")
    state = FileStateCache()
    result = asyncio.run(
        ReadFile(file_state_cache=state).execute(ReadParams(file_path=str(path)))
    )
    assert result.is_error
    result = _replace(path, state, "write", "wrong")
    assert result.is_error
    assert path.read_bytes() == b"\xff\x00"


def test_cloned_scope_retains_its_own_content_version(tmp_path: Path):
    path = tmp_path / "fork.py"
    path.write_text("before", encoding="utf-8")
    parent = FileStateCache()
    parent.update(str(path))
    child = parent.clone()
    assert not _replace(path, parent, "write", "parent").is_error
    result = _replace(path, child, "write", "child")
    assert result.is_error
    assert path.read_text(encoding="utf-8") == "parent"
    assert parent.check(str(path)) == (True, "")


def test_content_fingerprint_keeps_raw_newlines(tmp_path: Path):
    path = tmp_path / "newlines.py"
    original = "中文\r\nsecond\rthird\n".encode("utf-8")
    path.write_bytes(original)
    snapshot = read_snapshot(path)
    assert snapshot.data == original
    assert snapshot.text == "中文\nsecond\nthird\n"
