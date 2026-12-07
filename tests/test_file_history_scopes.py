from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading

import pytest

from birdcode.filehistory import FileHistory


SESSION_ID = "session"


def _history(tmp_path: Path) -> tuple[FileHistory, Path, Path]:
    workspace = tmp_path / "workspace"
    storage = tmp_path / "storage"
    workspace.mkdir()
    return (
        FileHistory(str(workspace), SESSION_ID, storage_root=str(storage)),
        workspace,
        storage,
    )


def _state_path(storage: Path) -> Path:
    return storage / "file-history" / SESSION_ID / "state.json"


def _snapshot_backup_paths(scope: object) -> list[str]:
    snapshots = scope.get_snapshots()  # type: ignore[attr-defined]
    return [
        backup.backup_path
        for snapshot in snapshots
        for backup in snapshot.backups.values()
    ]


def test_scope_views_keep_tracked_files_snapshots_and_message_indexes_isolated(
    tmp_path: Path,
) -> None:
    history, workspace, _ = _history(tmp_path)
    parent_file = workspace / "parent.txt"
    parent_later = workspace / "parent-later.txt"
    child_file = workspace / "child.txt"

    parent = history.for_scope("parent")
    parent_file.write_text("parent-before", encoding="utf-8")
    parent.track_edit(str(parent_file))
    parent.make_snapshot(1, "parent snapshot")

    child = history.for_scope(
        "child", parent_scope_id="parent", task_id="child-task"
    )
    child_file.write_text("child-before", encoding="utf-8")
    child.track_edit(str(child_file))
    child.make_snapshot(2, "child snapshot")

    parent_later.write_text("parent-later-before", encoding="utf-8")
    parent.track_edit(str(parent_later))
    parent.make_snapshot(3, "parent later snapshot")

    parent_snapshots = parent.get_snapshots()
    child_snapshots = child.get_snapshots()
    assert [snapshot.message_index for snapshot in parent_snapshots] == [1, 3]
    assert [snapshot.message_index for snapshot in child_snapshots] == [2]
    assert all(
        str(child_file.resolve()) not in snapshot.backups
        for snapshot in parent_snapshots
    )
    assert all(
        str(parent_later.resolve()) not in snapshot.backups
        for snapshot in child_snapshots
    )


def test_concurrent_scopes_use_unique_backups_and_monotonic_global_sequence(
    tmp_path: Path,
) -> None:
    history, workspace, storage = _history(tmp_path)
    target = workspace / "same.txt"
    target.write_text("before", encoding="utf-8")
    first = history.for_scope("first")
    second = history.for_scope("second")
    barrier = threading.Barrier(2)

    def record(scope: object, message_index: int) -> None:
        barrier.wait()
        scope.track_edit(str(target))  # type: ignore[attr-defined]
        scope.make_snapshot(message_index, f"scope-{message_index}")  # type: ignore[attr-defined]

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(record, first, 1),
            executor.submit(record, second, 2),
        ]
        for future in futures:
            future.result()

    backups = _snapshot_backup_paths(first) + _snapshot_backup_paths(second)
    assert len(backups) == 2
    assert len(set(backups)) == 2
    assert all(Path(path).is_file() for path in backups)

    first_sequences = [snapshot.sequence for snapshot in first.get_snapshots()]
    second_sequences = [snapshot.sequence for snapshot in second.get_snapshots()]
    sequences = first_sequences + second_sequences
    assert len(sequences) == 2
    assert len(set(sequences)) == 2
    assert sorted(sequences) == list(range(min(sequences), max(sequences) + 1))
    state = json.loads(_state_path(storage).read_text(encoding="utf-8"))
    assert state["version"] == 4
    assert state["sequence"] >= max(sequences)


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled"])
def test_close_scope_retains_real_backups_for_terminal_status(
    tmp_path: Path, status: str
) -> None:
    history, workspace, _ = _history(tmp_path)
    target = workspace / "terminal.txt"
    target.write_text("before", encoding="utf-8")
    scope = history.for_scope("child", task_id=f"task-{status}")
    scope.track_edit(str(target))
    scope.make_snapshot(1, f"{status} snapshot")
    target.write_text("after", encoding="utf-8")

    scope.close_scope(status)

    snapshots = scope.get_snapshots()
    assert len(snapshots) == 1
    backup_path = next(iter(snapshots[0].backups.values())).backup_path
    assert Path(backup_path).read_text(encoding="utf-8") == "before"
    assert target.read_text(encoding="utf-8") == "after"


def test_file_history_close_scope_accepts_status_keyword(tmp_path: Path) -> None:
    history, _, storage = _history(tmp_path)

    history.close_scope(status="completed")

    state = json.loads(_state_path(storage).read_text(encoding="utf-8"))
    assert state["scopes"]["legacy-main"]["status"] == "completed"


def test_parent_rewind_rejects_active_child_before_writing(tmp_path: Path) -> None:
    history, workspace, _ = _history(tmp_path)
    parent_file = workspace / "parent.txt"
    child_file = workspace / "child.txt"
    parent_file.write_text("parent-before", encoding="utf-8")
    child_file.write_text("child-before", encoding="utf-8")

    parent = history.for_scope("parent")
    parent.track_edit(str(parent_file))
    parent.make_snapshot(1, "parent checkpoint")
    child = history.for_scope("child", parent_scope_id="parent", task_id="task")
    child.track_edit(str(child_file))
    child.make_snapshot(2, "active child checkpoint")

    parent_file.write_text("parent-after", encoding="utf-8")
    child_file.write_text("child-after", encoding="utf-8")
    with pytest.raises(RuntimeError):
        parent.rewind(0)

    assert parent_file.read_text(encoding="utf-8") == "parent-after"
    assert child_file.read_text(encoding="utf-8") == "child-after"


@pytest.mark.parametrize("status", ["completed", "failed", "cancelled"])
def test_parent_snapshot_view_includes_terminal_descendant_only(
    tmp_path: Path, status: str
) -> None:
    history, workspace, _ = _history(tmp_path)
    parent_file = workspace / "parent.txt"
    child_file = workspace / "child.txt"
    unrelated_file = workspace / "unrelated.txt"
    parent_later_file = workspace / "parent-later.txt"

    parent = history.for_scope("parent")
    parent_file.write_text("parent-before", encoding="utf-8")
    parent.track_edit(str(parent_file))
    parent.make_snapshot(1, "parent snapshot")

    child = history.for_scope("child", parent_scope_id="parent", task_id="child-task")
    child_file.write_text("child-before", encoding="utf-8")
    child.track_edit(str(child_file))
    child.make_snapshot(2, "child snapshot")
    child.close_scope(status)

    unrelated = history.for_scope("unrelated")
    unrelated_file.write_text("unrelated-before", encoding="utf-8")
    unrelated.track_edit(str(unrelated_file))
    unrelated.make_snapshot(3, "unrelated snapshot")

    parent_later_file.write_text("parent-later-before", encoding="utf-8")
    parent.track_edit(str(parent_later_file))
    parent.make_snapshot(4, "parent later snapshot")

    visible = parent.get_snapshots()
    assert [snapshot.message_index for snapshot in visible] == [1, 2, 4]
    assert [snapshot.sequence for snapshot in visible] == sorted(
        snapshot.sequence for snapshot in visible
    )
    assert parent.has_snapshots()
    assert [snapshot.message_index for snapshot in child.get_snapshots()] == [2]
    assert all(
        str(unrelated_file.resolve()) not in snapshot.backups
        for snapshot in visible
    )


@pytest.mark.parametrize("reload_before_rewind", [False, True])
def test_parent_rewind_restores_interleaved_parent_child_paths_and_syncs_state(
    tmp_path: Path, reload_before_rewind: bool
) -> None:
    history, workspace, storage = _history(tmp_path)
    parent_file = workspace / "parent.txt"
    child_file = workspace / "child.txt"
    later_file = workspace / "later.txt"

    parent = history.for_scope("parent")
    child = history.for_scope("child", parent_scope_id="parent", task_id="child-task")

    parent_file.write_text("parent-0", encoding="utf-8")
    child_file.write_text("child-0", encoding="utf-8")
    later_file.write_text("later-0", encoding="utf-8")

    parent.track_edit(str(parent_file))
    parent.make_snapshot(10, "parent before child")
    parent_file.write_text("parent-1", encoding="utf-8")

    child.track_edit(str(child_file))
    child.make_snapshot(20, "child transaction")
    child_file.write_text("child-1", encoding="utf-8")

    parent.track_edit(str(later_file))
    parent.make_snapshot(30, "parent later path")
    later_file.write_text("later-1", encoding="utf-8")

    parent.track_edit(str(parent_file))
    parent.make_snapshot(40, "parent path again")
    parent_file.write_text("parent-2", encoding="utf-8")
    child.close_scope("failed")

    if reload_before_rewind:
        history = FileHistory(str(workspace), SESSION_ID, storage_root=str(storage))
        parent = history.for_scope("parent")
        child = history.for_scope("child", parent_scope_id="parent", task_id="child-task")

    visible = parent.get_snapshots()
    assert [snapshot.message_index for snapshot in visible] == [10, 20, 30, 40]

    parent.rewind(1)

    assert parent_file.read_text(encoding="utf-8") == "parent-1"
    assert child_file.read_text(encoding="utf-8") == "child-0"
    assert later_file.read_text(encoding="utf-8") == "later-0"
    assert [snapshot.message_index for snapshot in parent.get_snapshots()] == [10]
    assert [snapshot.message_index for snapshot in child.get_snapshots()] == []

    # A path first tracked after the rewind target must not leak back into a
    # later parent snapshot through stale tracked/latest-backup metadata.
    parent_file.write_text("parent-2-again", encoding="utf-8")
    parent.track_edit(str(parent_file))
    parent.make_snapshot(50, "post-rewind parent edit")
    latest = parent.get_snapshots()[-1]
    assert str(later_file.resolve()) not in latest.backups

    parent.rewind(0)
    assert parent_file.read_text(encoding="utf-8") == "parent-0"
    assert child_file.read_text(encoding="utf-8") == "child-0"
    assert later_file.read_text(encoding="utf-8") == "later-0"


def test_v1_state_is_readable_and_first_save_upgrades_to_v4(tmp_path: Path) -> None:
    history, workspace, storage = _history(tmp_path)
    target = workspace / "legacy.txt"
    target.write_text("after", encoding="utf-8")
    session_dir = storage / "file-history" / SESSION_ID
    backup = session_dir / "legacy-backup"
    backup.write_text("before", encoding="utf-8")
    _state_path(storage).write_text(
        json.dumps(
            {
                "tracked": {str(target.resolve()): 1},
                "snapshots": [
                    {
                        "message_index": 1,
                        "user_text": "legacy",
                        "timestamp": 1,
                        "backups": {
                            str(target.resolve()): {
                                "backup_path": str(backup),
                                "version": 1,
                                "timestamp": 1,
                            }
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    loaded = FileHistory(str(workspace), SESSION_ID, storage_root=str(storage))
    assert loaded.has_snapshots()
    assert str(target.resolve()) in loaded.rewind(0)
    assert target.read_text(encoding="utf-8") == "before"
    upgraded = json.loads(_state_path(storage).read_text(encoding="utf-8"))
    assert upgraded["version"] == 4


@pytest.mark.parametrize(
    "scope_id",
    ["", "../escape", "scope/child", r"scope\child", "a" * 129, "scope\x00"],
)
def test_invalid_scope_ids_fail_closed(tmp_path: Path, scope_id: str) -> None:
    history, _, _ = _history(tmp_path)
    with pytest.raises(ValueError):
        history.for_scope(scope_id)


def test_corrupt_v2_or_escape_backup_is_safe_and_cannot_touch_outside(
    tmp_path: Path,
) -> None:
    _, workspace, storage = _history(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("must remain unchanged", encoding="utf-8")
    session_dir = storage / "file-history" / SESSION_ID
    _state_path(storage).write_text(
        json.dumps(
            {
                "version": 2,
                "sequence": 4,
                "scopes": {"child": {"status": "active"}},
                "tracked": {str((workspace / "target.txt").resolve()): 1},
                "snapshots": [
                    {
                        "message_index": 1,
                        "user_text": "tampered",
                        "timestamp": 1,
                        "backups": {
                            str((workspace / "target.txt").resolve()): {
                                "backup_path": str(session_dir / ".." / ".." / "outside.txt"),
                                "version": 1,
                                "timestamp": 1,
                            }
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    try:
        history = FileHistory(str(workspace), SESSION_ID, storage_root=str(storage))
    except (OSError, ValueError, RuntimeError):
        return
    assert history.has_snapshots() is False
    assert history.rewind(0) == []
    assert outside.read_text(encoding="utf-8") == "must remain unchanged"
