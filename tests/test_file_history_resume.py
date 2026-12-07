from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from birdcode.cache import FileCache
from birdcode.filehistory import FileHistory, rebind_session_file_runtime
from birdcode.tools import create_default_registry
from birdcode.tools.base import ToolExecutionContext
from birdcode.tools.edit_file import Params as EditParams
from birdcode.tools.file_state_cache import FileStateCache
from birdcode.tools.read_file import Params as ReadParams


def _state_path(workspace: Path, session_id: str) -> Path:
    return workspace / ".birdcode" / "file-history" / session_id / "state.json"


def _agent(registry: object) -> SimpleNamespace:
    return SimpleNamespace(
        registry=registry,
        session_id="old-session",
        execution_scope_id="old-scope",
        file_history=None,
        _execution_scope_created=True,
        _execution_scope_closed=True,
        _execution_scope_parent_id="parent",
        _execution_scope_history_parent_id="history-parent",
        _execution_scope_context=object(),
    )


@pytest.mark.asyncio
async def test_resume_reloads_history_but_rebuilds_memory_file_state(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "target.txt"
    target.write_text("before", encoding="utf-8")

    old_cache = FileCache()
    old_state = FileStateCache()
    registry = create_default_registry(file_cache=old_cache)
    for tool in registry.list_tools():
        if hasattr(tool, "_state_cache"):
            tool._state_cache = old_state
    agent = _agent(registry)

    first = rebind_session_file_runtime(
        agent=agent,
        registry=registry,
        workspace_root=workspace,
        session_id="resume-session",
    )
    first.scoped_history.track_edit(str(target))
    first.scoped_history.make_snapshot(1, "before restart")

    context = ToolExecutionContext(working_directory=str(workspace))
    read = registry.get("ReadFile")
    assert read is not None
    result = await read.execute_authorized(ReadParams(file_path=str(target)), context)
    assert not result.is_error
    old_runtime_cache = read._cache
    old_runtime_state = read._state_cache
    assert old_runtime_cache.get(
        str(target), boundary_key=context.execution_boundary_key
    ) == "before"

    resumed = rebind_session_file_runtime(
        agent=agent,
        registry=registry,
        workspace_root=workspace,
        session_id="resume-session",
    )

    resumed_read = registry.get("ReadFile")
    resumed_edit = registry.get("EditFile")
    assert resumed_read is not None and resumed_edit is not None
    assert resumed.file_cache is not old_runtime_cache
    assert resumed.file_state_cache is not old_runtime_state
    assert len(resumed.file_cache) == 0
    assert resumed.file_state_cache.check(str(target.resolve()))[0] is False
    assert [s.user_text for s in resumed.scoped_history.get_snapshots()] == [
        "before restart"
    ]

    rejected = await resumed_edit.execute_authorized(
        EditParams(file_path=str(target), old_string="before", new_string="after"),
        context,
    )
    assert rejected.is_error
    assert target.read_text(encoding="utf-8") == "before"

    reread = await resumed_read.execute_authorized(
        ReadParams(file_path=str(target)), context
    )
    assert not reread.is_error
    edited = await resumed_edit.execute_authorized(
        EditParams(file_path=str(target), old_string="before", new_string="after"),
        context,
    )
    assert not edited.is_error
    assert target.read_text(encoding="utf-8") == "after"


def test_history_v4_persists_backup_integrity_metadata(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "target.txt"
    target.write_text("payload", encoding="utf-8")

    history = FileHistory(str(workspace), "integrity-session")
    scope = history.for_scope("main-integrity-session")
    scope.track_edit(str(target))
    scope.make_snapshot(1, "integrity")

    state = json.loads(
        _state_path(workspace, "integrity-session").read_text(encoding="utf-8")
    )
    assert state["version"] == 4
    backup = next(
        iter(
            state["scopes"]["main-integrity-session"]["snapshots"][0][
                "backups"
            ].values()
        )
    )
    assert backup["sha256"]
    assert backup["size"] == len(b"payload")
    assert backup["existed"] is True


def test_reload_quarantines_only_corrupt_backup_and_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    bad_target = workspace / "bad.txt"
    good_target = workspace / "good.txt"
    bad_target.write_text("bad-original", encoding="utf-8")
    good_target.write_text("good-original", encoding="utf-8")

    history = FileHistory(str(workspace), "corrupt-session")
    bad_scope = history.for_scope("bad-scope")
    good_scope = history.for_scope("good-scope")
    bad_scope.track_edit(str(bad_target))
    bad_scope.make_snapshot(1, "bad snapshot")
    good_scope.track_edit(str(good_target))
    good_scope.make_snapshot(2, "good snapshot")
    bad_backup = next(iter(bad_scope.get_snapshots()[0].backups.values()))
    Path(bad_backup.backup_path).write_bytes(b"tampered")

    caplog.set_level("WARNING")
    restored = FileHistory(str(workspace), "corrupt-session")

    assert restored.for_scope("bad-scope").get_snapshots() == []
    assert [
        s.user_text for s in restored.for_scope("good-scope").get_snapshots()
    ] == ["good snapshot"]
    assert "checksum" in caplog.text.lower() or "corrupt" in caplog.text.lower()


def test_backup_and_state_are_fsynced_before_atomic_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "target.txt"
    target.write_text("before", encoding="utf-8")
    events: list[str] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def recording_fsync(fd: int) -> None:
        events.append("fsync")
        real_fsync(fd)

    def recording_replace(source: str | Path, destination: str | Path) -> None:
        events.append("replace")
        real_replace(source, destination)

    monkeypatch.setattr(os, "fsync", recording_fsync)
    monkeypatch.setattr(os, "replace", recording_replace)
    history = FileHistory(str(workspace), "durable-session")
    scope = history.for_scope("durable-scope")
    scope.track_edit(str(target))

    assert "replace" in events
    first_replace = events.index("replace")
    assert "fsync" in events[:first_replace]
    assert events.count("fsync") >= 3


def test_failed_state_replace_preserves_previous_committed_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "target.txt"
    target.write_text("before", encoding="utf-8")
    history = FileHistory(str(workspace), "atomic-session")
    scope = history.for_scope("atomic-scope")
    scope.track_edit(str(target))
    state_path = _state_path(workspace, "atomic-session")
    committed = state_path.read_bytes()

    def interrupted_replace(source: str | Path, destination: str | Path) -> None:
        raise OSError("simulated interruption before atomic replace")

    monkeypatch.setattr(os, "replace", interrupted_replace)
    target.write_text("changed", encoding="utf-8")
    with pytest.raises(OSError, match="simulated interruption"):
        scope.track_edit(str(target))

    assert state_path.read_bytes() == committed


def test_reloaded_fork_and_fresh_history_scopes_do_not_pollute_each_other(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    parent_file = workspace / "parent.txt"
    fork_file = workspace / "fork.txt"
    fresh_file = workspace / "fresh.txt"
    for path, content in (
        (parent_file, "parent"),
        (fork_file, "fork"),
        (fresh_file, "fresh"),
    ):
        path.write_text(content, encoding="utf-8")

    history = FileHistory(str(workspace), "scope-session")
    parent = history.for_scope("parent")
    fork = history.for_scope("fork", parent_scope_id="parent", task_id="fork-task")
    fresh = history.for_scope("fresh", task_id="fresh-task")
    parent.track_edit(str(parent_file))
    parent.make_snapshot(1, "parent")
    fork.track_edit(str(fork_file))
    fork.make_snapshot(2, "fork")
    fresh.track_edit(str(fresh_file))
    fresh.make_snapshot(3, "fresh")
    fork.close_scope("completed")
    fresh.close_scope("completed")

    restored = FileHistory(str(workspace), "scope-session")
    restored_parent = restored.for_scope("parent")
    restored_fork = restored.for_scope(
        "fork", parent_scope_id="parent", task_id="fork-task"
    )
    restored_fresh = restored.for_scope("fresh", task_id="fresh-task")

    assert [s.user_text for s in restored_parent.get_snapshots()] == [
        "parent",
        "fork",
    ]
    assert [s.user_text for s in restored_fork.get_snapshots()] == ["fork"]
    assert [s.user_text for s in restored_fresh.get_snapshots()] == ["fresh"]


def test_session_history_root_rejects_workspace_symlink_escape(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    (workspace / ".birdcode").symlink_to(outside, target_is_directory=True)
    registry = create_default_registry()

    with pytest.raises(ValueError, match="history storage"):
        rebind_session_file_runtime(
            agent=_agent(registry),
            registry=registry,
            workspace_root=workspace,
            session_id="symlink-session",
        )
