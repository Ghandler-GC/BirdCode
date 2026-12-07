from pathlib import Path
import subprocess

import pytest

from birdcode.filehistory import FileHistory


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    git(root, "init", "-b", "main")
    git(root, "config", "user.name", "History Test")
    git(root, "config", "user.email", "history@example.invalid")
    (root / ".gitignore").write_text(".birdcode/\n")
    for name in ("A.py", "B.py"):
        (root / name).write_text("original\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "baseline")
    return root


def write(history, path, text):
    with history.edit(str(path), text):
        path.write_text(text, encoding="utf-8")


def finish(history, index=1):
    history.make_snapshot(index, "request")


def payloads(history):
    return [p for p in history._coordinator.session_dir.iterdir() if "@v" in p.name]


def test_repeated_edits_restore_first_preimage(workspace):
    history = FileHistory(str(workspace), "test")
    history.begin_request(0, "change A")
    write(history, workspace / "A.py", "intermediate\n")
    write(history, workspace / "A.py", "final\n")
    finish(history)
    assert len(payloads(history)) == 1
    history.rewind(0)
    assert (workspace / "A.py").read_text() == "original\n"


def test_new_file_is_removed_when_request_is_undone(workspace):
    history = FileHistory(str(workspace), "test")
    history.begin_request(0, "new file")
    path = workspace / "new.py"
    write(history, path, "first\n")
    write(history, path, "second\n")
    finish(history)
    history.rewind(0)
    assert not path.exists()


def test_parent_and_child_share_one_request(workspace):
    history = FileHistory(str(workspace), "test")
    parent = history.for_scope("parent")
    parent.begin_request(0, "parent request")
    write(parent, workspace / "A.py", "parent\n")
    child = parent.for_scope("child", parent_scope_id="parent")
    child.begin_request(50, "child request")
    write(child, workspace / "B.py", "child\n")
    finish(child, 51)
    child.close_scope("completed")
    finish(parent)
    snapshots = parent.get_snapshots()
    assert len(snapshots) == 1
    assert snapshots[0].message_index == 0
    assert len(snapshots[0].backups) == 2
    parent.rewind(0)
    assert (workspace / "A.py").read_text() == "original\n"
    assert (workspace / "B.py").read_text() == "original\n"


def test_partial_file_commit_only_retires_committed_file(workspace):
    history = FileHistory(str(workspace), "test")
    history.begin_request(0, "both")
    write(history, workspace / "A.py", "A changed\n")
    write(history, workspace / "B.py", "B changed\n")
    finish(history)
    git(workspace, "add", "A.py")
    git(workspace, "commit", "-qm", "A only")
    snapshots = history.get_snapshots()
    assert list(snapshots[0].backups) == [str(workspace / "B.py")]
    assert str(workspace / "A.py") in snapshots[0].committed_paths
    assert len(payloads(history)) == 1
    history.rewind(0)
    assert (workspace / "A.py").read_text() == "A changed\n"
    assert (workspace / "B.py").read_text() == "original\n"


def test_partially_staged_file_keeps_history(workspace):
    history = FileHistory(str(workspace), "test")
    history.begin_request(0, "A")
    write(history, workspace / "A.py", "partial\n")
    git(workspace, "add", "A.py")
    write(history, workspace / "A.py", "all changes\n")
    finish(history)
    git(workspace, "commit", "-qm", "partial")
    assert str(workspace / "A.py") in history.get_snapshots()[0].backups


def test_post_commit_edits_keep_new_preimage(workspace):
    history = FileHistory(str(workspace), "test")
    history.begin_request(0, "first")
    write(history, workspace / "A.py", "committed\n")
    finish(history)
    git(workspace, "add", "A.py")
    git(workspace, "commit", "-qm", "first")
    history.begin_request(2, "second")
    write(history, workspace / "A.py", "uncommitted\n")
    finish(history, 3)
    assert len(history.get_snapshots()) == 1
    history.rewind(0)
    assert (workspace / "A.py").read_text() == "committed\n"


def test_branch_switch_is_not_a_commit_boundary(workspace):
    history = FileHistory(str(workspace), "test")
    history.begin_request(0, "A")
    write(history, workspace / "A.py", "changed\n")
    finish(history)
    git(workspace, "switch", "-c", "other")
    git(workspace, "add", "A.py")
    git(workspace, "commit", "-qm", "other branch")
    assert len(history.get_snapshots()[0].backups) == 1


def test_retention_removes_payloads_and_survives_reload(workspace):
    history = FileHistory(str(workspace), "test", max_snapshots=2)
    for i in range(4):
        history.begin_request(i, str(i))
        write(history, workspace / "A.py", f"version {i}\n")
        finish(history, i)
    assert len(history.get_snapshots()) == 2
    assert len(payloads(history)) == 2
    reloaded = FileHistory(str(workspace), "test", max_snapshots=2)
    reloaded.rewind(0)
    assert (workspace / "A.py").read_text() == "version 1\n"


def test_external_edit_blocks_rewind_without_changing_any_file(workspace):
    history = FileHistory(str(workspace), "test")
    history.begin_request(0, "both")
    write(history, workspace / "A.py", "agent A\n")
    write(history, workspace / "B.py", "agent B\n")
    finish(history)
    (workspace / "B.py").write_text("user change\n")
    with pytest.raises(RuntimeError, match="modified|修改"):
        history.rewind(0)
    assert (workspace / "A.py").read_text() == "agent A\n"
    assert (workspace / "B.py").read_text() == "user change\n"


def test_rewind_partial_write_failure_rolls_back_and_can_retry(workspace, monkeypatch):
    history = FileHistory(str(workspace), "test")
    original_bytes = (workspace / "B.py").read_bytes()
    history.begin_request(0, "both")
    for name in ("A.py", "B.py"):
        write(history, workspace / name, "changed\n")
    finish(history)
    original = Path.write_bytes

    def fail_second(path, data):
        if path == workspace / "B.py" and data == original_bytes:
            original(path, b"partial")
            raise OSError("second write failed")
        return original(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", fail_second)
        with pytest.raises(OSError, match="second write failed"):
            history.rewind(0)

    assert (workspace / "A.py").read_text() == "changed\n"
    assert (workspace / "B.py").read_text() == "changed\n"
    reloaded = FileHistory(str(workspace), "test")
    assert len(reloaded.get_snapshots()) == 1
    assert len(reloaded.rewind(0)) == 2
    assert (workspace / "A.py").read_text() == "original\n"
    assert (workspace / "B.py").read_text() == "original\n"


def test_rewind_failure_recreates_a_deleted_new_file(workspace, monkeypatch):
    history = FileHistory(str(workspace), "test")
    original_bytes = (workspace / "B.py").read_bytes()
    history.begin_request(0, "new and existing")
    new = workspace / "new.py"
    write(history, new, "created\n")
    new.chmod(0o755)
    original_mode = new.stat().st_mode & 0o7777
    write(history, workspace / "B.py", "changed\n")
    finish(history)
    original = Path.write_bytes

    def fail_existing(path, data):
        if path == workspace / "B.py" and data == original_bytes:
            raise OSError("write failed after delete")
        return original(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", fail_existing)
        with pytest.raises(OSError, match="write failed after delete"):
            history.rewind(0)
    assert new.read_text() == "created\n"
    assert new.stat().st_mode & 0o7777 == original_mode
    assert (workspace / "B.py").read_text() == "changed\n"
    history.rewind(0)
    assert not new.exists()


def test_rewind_delete_failure_rolls_back_previous_writes(workspace, monkeypatch):
    history = FileHistory(str(workspace), "test")
    history.begin_request(0, "existing and new")
    write(history, workspace / "A.py", "changed\n")
    new = workspace / "new.py"
    write(history, new, "created\n")
    finish(history)
    original = Path.unlink

    def fail_delete(path, *args, **kwargs):
        if path == new:
            raise OSError("delete failed")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", fail_delete)
        with pytest.raises(OSError, match="delete failed"):
            history.rewind(0)
    assert (workspace / "A.py").read_text() == "changed\n"
    assert new.read_text() == "created\n"
    history.rewind(0)
    assert (workspace / "A.py").read_text() == "original\n"
    assert not new.exists()


def test_rewind_index_failure_rolls_back_files_and_history(workspace, monkeypatch):
    history = FileHistory(str(workspace), "test")
    history.begin_request(0, "both")
    for name in ("A.py", "B.py"):
        write(history, workspace / name, "changed\n")
    finish(history)
    coordinator = history._coordinator
    original = coordinator._save_locked

    def fail_retired_index():
        if not coordinator._all_snapshots():
            original()
            raise OSError("index save failed after publication")
        return original()

    with monkeypatch.context() as patch:
        patch.setattr(coordinator, "_save_locked", fail_retired_index)
        with pytest.raises(OSError, match="index save failed"):
            history.rewind(0)
    assert (workspace / "A.py").read_text() == "changed\n"
    assert (workspace / "B.py").read_text() == "changed\n"
    reloaded = FileHistory(str(workspace), "test")
    assert len(reloaded.get_snapshots()) == 1
    assert len(reloaded.rewind(0)) == 2


def test_rewind_rollback_failure_preserves_recovery_data_and_blocks_retry(workspace, monkeypatch):
    import base64
    import json

    history = FileHistory(str(workspace), "test")
    original_bytes = (workspace / "B.py").read_bytes()
    history.begin_request(0, "both")
    for name in ("A.py", "B.py"):
        write(history, workspace / name, "changed\n")
    finish(history)
    changed_bytes = (workspace / "A.py").read_bytes()
    original = Path.write_bytes

    def fail_write_and_rollback(path, data):
        if path == workspace / "B.py" and data == original_bytes:
            raise OSError("second write failed")
        if path == workspace / "A.py" and data == changed_bytes:
            raise OSError("rollback failed")
        return original(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", fail_write_and_rollback)
        with pytest.raises(RuntimeError, match="rollback incomplete"):
            history.rewind(0)

    record = history._coordinator.session_dir / "rewind-failure.json"
    recovery = json.loads(record.read_text())
    assert base64.b64decode(recovery["files"][str(workspace / "A.py")]["content"]) == changed_bytes
    assert str(workspace / "A.py") in recovery["failed_paths"]
    assert len(FileHistory(str(workspace), "test").get_snapshots()) == 1
    with pytest.raises(RuntimeError, match="pending rewind recovery"):
        FileHistory(str(workspace), "test").rewind(0)
    assert (workspace / "A.py").read_text() == "original\n"
    assert (workspace / "B.py").read_text() == "changed\n"


def test_rewind_interruption_rolls_back_and_can_retry(workspace, monkeypatch):
    history = FileHistory(str(workspace), "test")
    original_bytes = (workspace / "B.py").read_bytes()
    history.begin_request(0, "both")
    for name in ("A.py", "B.py"):
        write(history, workspace / name, "changed\n")
    finish(history)
    original = Path.write_bytes

    def interrupt_second(path, data):
        if path == workspace / "B.py" and data == original_bytes:
            raise KeyboardInterrupt()
        return original(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_bytes", interrupt_second)
        with pytest.raises(KeyboardInterrupt):
            history.rewind(0)
    assert (workspace / "A.py").read_text() == "changed\n"
    assert (workspace / "B.py").read_text() == "changed\n"
    assert len(history.rewind(0)) == 2


def test_rewind_index_rollback_failure_keeps_original_index_in_recovery_record(workspace, monkeypatch):
    import base64
    import json

    history = FileHistory(str(workspace), "test")
    history.begin_request(0, "A")
    write(history, workspace / "A.py", "changed\n")
    finish(history)
    coordinator = history._coordinator
    saved_state = coordinator.state_path.read_bytes()
    saved_backups = payloads(history)
    save = coordinator._save_locked
    replace = coordinator._durable_replace
    published = False

    def fail_after_save():
        nonlocal published
        save()
        if not coordinator._all_snapshots():
            published = True
            raise OSError("index publication failed")

    def fail_index_rollback(destination, data):
        if published and destination == coordinator.state_path:
            raise OSError("index rollback failed")
        return replace(destination, data)

    monkeypatch.setattr(coordinator, "_save_locked", fail_after_save)
    monkeypatch.setattr(coordinator, "_durable_replace", fail_index_rollback)
    with pytest.raises(RuntimeError, match="rollback incomplete"):
        history.rewind(0)
    recovery = json.loads(coordinator.rewind_failure_path.read_text())
    assert base64.b64decode(recovery["state"]) == saved_state
    assert str(coordinator.state_path) in recovery["failed_paths"]
    assert (workspace / "A.py").read_text() == "changed\n"
    reloaded = FileHistory(str(workspace), "test")
    reloaded.get_snapshots()
    assert all(path.exists() for path in saved_backups)
    with pytest.raises(RuntimeError, match="pending rewind recovery"):
        reloaded.rewind(0)


def test_rewind_reports_failure_to_save_recovery_record(workspace, monkeypatch):
    history = FileHistory(str(workspace), "test")
    original_bytes = (workspace / "B.py").read_bytes()
    history.begin_request(0, "both")
    for name in ("A.py", "B.py"):
        write(history, workspace / name, "changed\n")
    finish(history)
    changed_bytes = (workspace / "A.py").read_bytes()
    saved_backups = payloads(history)
    coordinator = history._coordinator
    write_bytes = Path.write_bytes
    replace = coordinator._durable_replace

    def fail_file(path, data):
        if (path == workspace / "B.py" and data == original_bytes
                or path == workspace / "A.py" and data == changed_bytes):
            raise OSError("file unavailable")
        return write_bytes(path, data)

    def fail_record(destination, data):
        if destination == coordinator.rewind_failure_path:
            raise OSError("storage unavailable")
        return replace(destination, data)

    monkeypatch.setattr(Path, "write_bytes", fail_file)
    monkeypatch.setattr(coordinator, "_durable_replace", fail_record)
    with pytest.raises(RuntimeError, match="recovery record could not be saved.*storage unavailable"):
        history.rewind(0)
    assert all(path.exists() for path in saved_backups)


def test_rewind_collection_failure_does_not_undo_committed_restore(workspace, monkeypatch):
    history = FileHistory(str(workspace), "test")
    history.begin_request(0, "both")
    for name in ("A.py", "B.py"):
        write(history, workspace / name, "changed\n")
    finish(history)

    def fail_collection():
        raise OSError("collection unavailable")

    monkeypatch.setattr(history._coordinator, "_collect_locked", fail_collection)
    assert len(history.rewind(0)) == 2
    assert (workspace / "A.py").read_text() == "original\n"
    assert (workspace / "B.py").read_text() == "original\n"
    assert FileHistory(str(workspace), "test").get_snapshots() == []


def test_failed_index_save_does_not_delete_backup(workspace, monkeypatch):
    history = FileHistory(str(workspace), "test")
    history.begin_request(0, "A")
    write(history, workspace / "A.py", "changed\n")
    finish(history)
    saved = payloads(history)
    git(workspace, "add", "A.py")
    git(workspace, "commit", "-qm", "A")
    coordinator = history._coordinator
    replace = coordinator._durable_replace
    def fail_index(destination, data):
        if destination == coordinator.state_path:
            raise OSError("index unavailable")
        return replace(destination, data)
    monkeypatch.setattr(coordinator, "_durable_replace", fail_index)
    with pytest.raises(OSError, match="index unavailable"):
        history.get_snapshots()
    assert all(p.exists() for p in saved)


def test_commit_between_two_edits_in_one_request_keeps_post_commit_backup(workspace):
    history = FileHistory(str(workspace), "test")
    history.begin_request(0, "A")
    write(history, workspace / "A.py", "committed\n")
    git(workspace, "add", "A.py")
    git(workspace, "commit", "-qm", "first write")
    write(history, workspace / "A.py", "later\n")
    finish(history)
    history.rewind(0)
    assert (workspace / "A.py").read_text() == "committed\n"


def test_unrelated_commit_does_not_retire_an_uncommitted_file(workspace):
    history = FileHistory(str(workspace), "test")
    history.begin_request(0, "A")
    write(history, workspace / "A.py", "changed\n")
    finish(history)
    (workspace / "B.py").write_text("unrelated\n")
    git(workspace, "add", "B.py")
    git(workspace, "commit", "-qm", "B only")
    assert str(workspace / "A.py") in history.get_snapshots()[0].backups


def test_new_request_after_reload_preserves_interrupted_checkpoint(workspace):
    history = FileHistory(str(workspace), "test")
    history.begin_request(0, "interrupted")
    write(history, workspace / "A.py", "first\n")
    reloaded = FileHistory(str(workspace), "test")
    reloaded.begin_request(2, "next request")
    write(reloaded, workspace / "B.py", "second\n")
    finish(reloaded)
    assert len(reloaded.get_snapshots()) == 2
    reloaded.rewind(0)
    assert (workspace / "A.py").read_text() == "original\n"


def test_two_coordinators_reload_before_mutating_or_collecting(workspace):
    first = FileHistory(str(workspace), "test")
    second = FileHistory(str(workspace), "test")
    first.begin_request(0, "first")
    write(first, workspace / "A.py", "first\n")
    finish(first)
    second.begin_request(2, "second")
    write(second, workspace / "B.py", "second\n")
    finish(second)
    assert len(first.get_snapshots()) == 2
    assert len(payloads(first)) == 2
    first.rewind(0)
    assert (workspace / "A.py").read_text() == "original\n"
    assert (workspace / "B.py").read_text() == "original\n"


def test_different_active_requests_cannot_write_same_file(workspace):
    history = FileHistory(str(workspace), "test")
    first = history.for_scope("first")
    second = history.for_scope("second")
    first.begin_request(0, "first")
    write(first, workspace / "A.py", "first\n")
    second.begin_request(0, "second")
    with pytest.raises(RuntimeError, match="another active request"):
        write(second, workspace / "A.py", "second\n")
    assert (workspace / "A.py").read_text() == "first\n"


def test_limit_protects_active_child_and_is_persisted(workspace):
    history = FileHistory(str(workspace), "test")
    parent = history.for_scope("parent")
    parent.begin_request(0, "with background child")
    child = parent.for_scope("child", parent_scope_id="parent")
    write(child, workspace / "A.py", "child\n")
    finish(parent)
    parent.set_limit(1)
    parent.begin_request(2, "next")
    write(parent, workspace / "B.py", "parent\n")
    finish(parent)
    assert len(payloads(history)) == 2
    finish(child)
    child.close_scope("completed")
    assert len(parent.get_snapshots()) == 1
    assert len(payloads(history)) == 1
    reloaded = FileHistory(str(workspace), "test")
    assert reloaded.info()["limit"] == 1


def test_other_sessions_and_unknown_files_are_never_collected(workspace):
    first = FileHistory(str(workspace), "first", max_snapshots=1)
    second = FileHistory(str(workspace), "second")
    write(second, workspace / "B.py", "second\n")
    finish(second)
    unknown = first._coordinator.session_dir / "user-data.txt"
    unknown.write_text("keep")
    for i in range(2):
        first.begin_request(i, "first")
        write(first, workspace / "A.py", str(i))
        finish(first)
    assert len(payloads(second)) == 1
    assert unknown.read_text() == "keep"


def test_unknown_write_outcome_survives_restart_and_blocks_rewind(workspace):
    history = FileHistory(str(workspace), "test")
    history.begin_request(0, "failed")
    with pytest.raises(OSError):
        with history.edit(str(workspace / "A.py"), "expected\n"):
            (workspace / "A.py").write_text("partial\n")
            raise OSError("partial write")
    finish(history)
    reloaded = FileHistory(str(workspace), "test")
    with pytest.raises(RuntimeError, match="outcome is unknown"):
        reloaded.rewind(0)
    assert (workspace / "A.py").read_text() == "partial\n"


def test_commit_cannot_silently_change_selected_checkpoint(workspace):
    history = FileHistory(str(workspace), "test")
    for index, name in enumerate(("A.py", "B.py")):
        history.begin_request(index, name)
        write(history, workspace / name, "changed\n")
        finish(history)
    selected = history.get_snapshots()[0].sequence
    git(workspace, "add", "A.py")
    git(workspace, "commit", "-qm", "A")
    with pytest.raises(RuntimeError, match="checkpoint list changed"):
        history.rewind(0, expected_sequence=selected)
    assert (workspace / "B.py").read_text() == "changed\n"


def test_rewind_checks_permissions_for_later_files_before_any_write(workspace):
    history = FileHistory(str(workspace), "test")
    for index, name in enumerate(("A.py", "B.py")):
        history.begin_request(index, name)
        write(history, workspace / name, "changed\n")
        finish(history)

    def validate(path):
        if path == str(workspace / "B.py"):
            raise ValueError("write denied")

    with pytest.raises(ValueError, match="write denied"):
        history.rewind(0, validate_path=validate)
    assert (workspace / "A.py").read_text() == "changed\n"
    assert (workspace / "B.py").read_text() == "changed\n"


def test_first_commit_retires_new_file_backup(tmp_path):
    git(tmp_path, "init", "-b", "main")
    git(tmp_path, "config", "user.name", "History Test")
    git(tmp_path, "config", "user.email", "history@example.invalid")
    history = FileHistory(str(tmp_path), "first")
    history.begin_request(0, "new")
    write(history, tmp_path / "new.py", "created\n")
    finish(history)
    git(tmp_path, "add", "new.py")
    git(tmp_path, "commit", "-qm", "first")
    assert history.get_snapshots() == []
    assert payloads(history) == []


@pytest.mark.parametrize("change", ["detach", "reset"])
def test_detached_head_or_reset_never_triggers_collection(workspace, change):
    history = FileHistory(str(workspace), "test")
    if change == "reset":
        git(workspace, "commit", "--allow-empty", "-qm", "second baseline")
    history.begin_request(0, "A")
    write(history, workspace / "A.py", "changed\n")
    finish(history)
    if change == "detach":
        git(workspace, "switch", "--detach")
        git(workspace, "add", "A.py")
        git(workspace, "commit", "-qm", "detached")
    else:
        git(workspace, "reset", "--soft", "HEAD~1")
    assert len(history.get_snapshots()) == 1
    assert len(payloads(history)) == 1


def test_history_without_git_still_restores_and_enforces_limit(tmp_path):
    history = FileHistory(str(tmp_path), "test", max_snapshots=1)
    for i in range(2):
        history.begin_request(i, "new")
        write(history, tmp_path / "new.py", str(i))
        finish(history)
    assert len(payloads(history)) == 1
    history.rewind(0)
    assert (tmp_path / "new.py").read_text() == "0"


def test_reused_child_joins_the_next_parent_request(workspace):
    history = FileHistory(str(workspace), "test")
    parent = history.for_scope("parent")
    child = parent.for_scope("child", parent_scope_id="parent")
    for i in range(2):
        parent.begin_request(i, f"parent {i}")
        child.begin_request(50, "child")
        write(child, workspace / "A.py", str(i))
        finish(child)
        finish(parent)
    child.close_scope("completed")
    snapshots = parent.get_snapshots()
    assert [snap.user_text for snap in snapshots] == ["parent 0", "parent 1"]


def test_corrupt_index_disables_collection_across_restart(workspace):
    history = FileHistory(str(workspace), "test")
    write(history, workspace / "A.py", "changed\n")
    finish(history)
    old_payloads = payloads(history)
    history._state_path.write_text("corrupt")
    reloaded = FileHistory(str(workspace), "test", max_snapshots=1)
    write(reloaded, workspace / "B.py", "first\n")
    finish(reloaded)
    reloaded = FileHistory(str(workspace), "test", max_snapshots=1)
    write(reloaded, workspace / "B.py", "second\n")
    finish(reloaded)
    assert all(path.exists() for path in old_payloads)


def test_rewind_cannot_touch_another_active_requests_file(workspace):
    history = FileHistory(str(workspace), "test")
    first = history.for_scope("first")
    second = history.for_scope("second")
    first.begin_request(0, "first")
    write(first, workspace / "A.py", "same content\n")
    finish(first)
    second.begin_request(0, "second")
    write(second, workspace / "A.py", "same content\n")
    with pytest.raises(RuntimeError, match="another active request"):
        first.rewind(0)
    assert (workspace / "A.py").read_text() == "same content\n"
