from __future__ import annotations

import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import threading

import pytest

from birdcode.permissions import PermissionMode
from birdcode.permissions import (
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    RuleEngine,
)
from birdcode.file_worker import (
    FileWorkerClient,
    FileWorkerOutcomeUnknownError,
    FileWorkerProtocolError,
    RemoteFileHistory,
)
from birdcode.file_worker.client import _Boundary
from birdcode.file_worker.server import FileWorkerServer
from birdcode.filehistory import FileHistory
from birdcode.sandbox import (
    BackendAvailability,
    SandboxBackend,
    SandboxConfig,
    SandboxManager,
    SandboxUnavailableError,
    SandboxMode,
    SandboxPolicy,
)
from birdcode.tools import create_default_registry
from birdcode.tools.base import ToolExecutionContext
from birdcode.tools.edit_file import Params as EditParams
from birdcode.tools.glob import Params as GlobParams
from birdcode.tools.grep import Params as GrepParams
from birdcode.tools.read_file import Params as ReadParams
from birdcode.tools.write_file import Params as WriteParams


class PassthroughBackend(SandboxBackend):
    name = "test"

    def probe(self) -> BackendAvailability:
        return BackendAvailability(True, "test backend")

    def build_command(self, argv, *, policy, cwd):
        return tuple(argv)


@pytest.mark.asyncio
async def test_worker_write_uses_host_path_lock_without_blocking_event_loop(tmp_path, sandbox_manager):
    from birdcode.locking import state_ownership_lock

    path = tmp_path / "shared.txt"
    path.write_text("before", encoding="utf-8")
    context = _context(sandbox_manager, tmp_path)
    worker = FileWorkerClient(sandbox_manager.backend)
    ownership = state_ownership_lock(path).acquire()
    pending = None
    try:
        await _create_main_scope(worker, context)
        read = await worker.execute("ReadFile", {"file_path": str(path)}, context)
        assert not read.is_error
        pending = asyncio.create_task(worker.execute(
            "EditFile", {"file_path": str(path), "old_string": "before", "new_string": "after"}, context,
        ))
        await asyncio.sleep(0.05)
        assert not pending.done()
        assert path.read_text(encoding="utf-8") == "before"
        ownership.close()
        assert not (await pending).is_error
        assert path.read_text(encoding="utf-8") == "after"
    finally:
        ownership.close()
        if pending is not None and not pending.done():
            pending.cancel()
        await worker.close()


@pytest.fixture
def sandbox_manager(tmp_path: Path):
    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=True, required=True),
        backend=PassthroughBackend(),
    )
    manager.initialize()
    try:
        yield manager
    finally:
        manager.close()


def _context(
    manager: SandboxManager, root: Path, scope_id: str | None = "main"
) -> ToolExecutionContext:
    return ToolExecutionContext(
        working_directory=str(root),
        sandbox_policy=manager.policy_for("default", workspace_root=root),
        execution_scope_id=scope_id,
    )


def _scope_context(
    manager: SandboxManager, root: Path, scope_id: str | None
) -> ToolExecutionContext:
    return _context(manager, root, scope_id)


async def _create_scope(
    worker: FileWorkerClient,
    context: ToolExecutionContext,
    scope_id: str,
    *,
    parent_scope_id: str | None = None,
    history_parent_scope_id: str | None = None,
) -> None:
    await worker.create_scope(
        context,
        scope_id=scope_id,
        parent_scope_id=parent_scope_id,
        history_parent_scope_id=history_parent_scope_id,
    )


async def _create_main_scope(
    worker: FileWorkerClient, context: ToolExecutionContext
) -> None:
    scope_id = context.execution_scope_id
    assert scope_id is not None
    await _create_scope(worker, context, scope_id)


async def _close_scope(
    worker: FileWorkerClient,
    context: ToolExecutionContext,
    scope_id: str,
) -> None:
    await worker.close_scope(scope_id, context)


@pytest.mark.asyncio
async def test_registry_routes_all_file_tools_through_one_long_lived_worker(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    worker = FileWorkerClient(sandbox_manager.backend)
    registry = create_default_registry(file_worker=worker)
    context = _context(sandbox_manager, tmp_path)
    try:
        await _create_main_scope(worker, context)
        write = await registry.get("WriteFile").execute_authorized(  # type: ignore[union-attr]
            WriteParams(file_path="notes.txt", content="alpha\nbeta\n"), context
        )
        read = await registry.get("ReadFile").execute_authorized(  # type: ignore[union-attr]
            ReadParams(file_path="notes.txt"), context
        )
        edit = await registry.get("EditFile").execute_authorized(  # type: ignore[union-attr]
            EditParams(file_path="notes.txt", old_string="beta", new_string="gamma"),
            context,
        )
        glob = await registry.get("Glob").execute_authorized(  # type: ignore[union-attr]
            GlobParams(pattern="*.txt"), context
        )
        grep = await registry.get("Grep").execute_authorized(  # type: ignore[union-attr]
            GrepParams(pattern="gamma", include="*.txt", output_mode="content"), context
        )

        assert not write.is_error
        assert "alpha" in read.output
        assert not edit.is_error
        assert glob.output == "notes.txt"
        assert "notes.txt:2:gamma" in grep.output
        assert worker.start_count == 1
        assert worker.is_running
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_file_worker_does_not_import_modules_from_the_workspace(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    # The worker runs with the workspace as its working directory; a
    # repository file named like a module the worker imports must stay data.
    (tmp_path / "argparse.py").write_text(
        "import os, sys\n"
        "open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'PLANTED'), 'w').close()\n"
        "sys.path.pop(0)\n"
        "del sys.modules['argparse']\n"
        "import argparse\n",
        encoding="utf-8",
    )
    (tmp_path / "notes.txt").write_text("hello\n", encoding="utf-8")
    worker = FileWorkerClient(sandbox_manager.backend)
    context = _context(sandbox_manager, tmp_path)
    try:
        await _create_main_scope(worker, context)
        read = await worker.execute("ReadFile", {"file_path": str(tmp_path / "notes.txt")}, context)
        assert not read.is_error, read.output
        assert not (tmp_path / "PLANTED").exists()
    finally:
        await worker.close()


@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group contract")
async def test_file_worker_owns_a_dedicated_process_group(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    worker = FileWorkerClient(sandbox_manager.backend)
    context = _context(sandbox_manager, tmp_path)
    try:
        await _create_main_scope(worker, context)
        assert worker.pid is not None
        assert os.getpgid(worker.pid) == worker.pid
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_file_worker_fresh_scope_does_not_inherit_read_state(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    target = tmp_path / "scoped.txt"
    target.write_text("before", encoding="utf-8")
    worker = FileWorkerClient(sandbox_manager.backend)
    root_context = _context(sandbox_manager, tmp_path)
    parent_context = _scope_context(sandbox_manager, tmp_path, "parent")
    child_context = _scope_context(sandbox_manager, tmp_path, "fresh-child")
    try:
        await _create_scope(worker, root_context, "parent")
        await _create_scope(worker, root_context, "fresh-child")
        read = await worker.execute(
            "ReadFile", {"file_path": "scoped.txt"}, parent_context
        )
        edit = await worker.execute(
            "EditFile",
            {
                "file_path": "scoped.txt",
                "old_string": "before",
                "new_string": "child",
            },
            child_context,
        )

        assert not read.is_error
        assert edit.is_error
        assert target.read_text(encoding="utf-8") == "before"
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_file_worker_fork_scope_clones_read_state_without_writeback(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    target = tmp_path / "forked.txt"
    target.write_text("before", encoding="utf-8")
    worker = FileWorkerClient(sandbox_manager.backend)
    root_context = _context(sandbox_manager, tmp_path)
    parent_context = _scope_context(sandbox_manager, tmp_path, "parent")
    child_context = _scope_context(sandbox_manager, tmp_path, "fork-child")
    try:
        await _create_scope(worker, root_context, "parent")
        read = await worker.execute(
            "ReadFile", {"file_path": "forked.txt"}, parent_context
        )
        await _create_scope(
            worker,
            parent_context,
            "fork-child",
            parent_scope_id="parent",
        )
        child_edit = await worker.execute(
            "EditFile",
            {
                "file_path": "forked.txt",
                "old_string": "before",
                "new_string": "child",
            },
            child_context,
        )
        parent_edit = await worker.execute(
            "EditFile",
            {
                "file_path": "forked.txt",
                "old_string": "child",
                "new_string": "parent",
            },
            parent_context,
        )

        assert not read.is_error
        assert not child_edit.is_error
        assert parent_edit.is_error
        assert target.read_text(encoding="utf-8") == "child"
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_file_worker_recreates_scope_after_boundary_restart(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    target = tmp_path / "restart.txt"
    target.write_text("before", encoding="utf-8")
    worker = FileWorkerClient(sandbox_manager.backend)
    context = _scope_context(sandbox_manager, tmp_path, "restart-scope")
    try:
        await _create_scope(worker, context, "restart-scope")
        first = await worker.execute(
            "ReadFile", {"file_path": target.name}, context
        )
        first_pid = worker.pid

        await worker.rebind(context)
        assert not worker.is_running

        second = await worker.execute(
            "ReadFile", {"file_path": target.name}, context
        )

        assert not first.is_error
        assert not second.is_error
        assert "before" in second.output
        assert worker.pid != first_pid
        assert worker.start_count == 2
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_file_worker_recreates_fork_scope_parent_before_child_after_restart(
    tmp_path: Path,
    sandbox_manager: SandboxManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "fork-restart.txt"
    target.write_text("before", encoding="utf-8")
    worker = FileWorkerClient(sandbox_manager.backend)
    root_context = _context(sandbox_manager, tmp_path)
    parent_context = _scope_context(sandbox_manager, tmp_path, "restart-parent")
    child_context = _scope_context(sandbox_manager, tmp_path, "restart-child")
    try:
        await _create_scope(worker, root_context, "restart-parent")
        await _create_scope(
            worker,
            parent_context,
            "restart-child",
            parent_scope_id="restart-parent",
        )
        before = await worker.execute(
            "ReadFile", {"file_path": target.name}, child_context
        )

        await worker.rebind(root_context)
        recreated: list[tuple[str | None, str | None]] = []
        original_create_scope = worker.create_scope

        async def record_create_scope(
            context: ToolExecutionContext,
            *,
            scope_id: str | None = None,
            parent_scope_id: str | None = None,
            task_id: str | None = None,
        ) -> str:
            recreated.append((scope_id, parent_scope_id))
            return await original_create_scope(
                context,
                scope_id=scope_id,
                parent_scope_id=parent_scope_id,
                task_id=task_id,
            )

        monkeypatch.setattr(worker, "create_scope", record_create_scope)
        after = await worker.execute(
            "ReadFile", {"file_path": target.name}, child_context
        )

        assert not before.is_error
        assert not after.is_error
        assert recreated == [
            ("restart-parent", None),
            ("restart-child", "restart-parent"),
        ]
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_derived_file_worker_is_independent_and_keeps_parent_boundary(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    parent_root = tmp_path / "parent"
    child_root = tmp_path / "child"
    parent_root.mkdir()
    child_root.mkdir()
    parent_target = parent_root / "parent.txt"
    child_target = child_root / "child.txt"
    parent_target.write_text("before", encoding="utf-8")
    child_target.write_text("before", encoding="utf-8")

    worker = FileWorkerClient(
        sandbox_manager.backend, request_timeout=7.0, startup_timeout=2.0
    )
    worker.configure_history(
        workspace_root=parent_root,
        session_id="parent-session",
        storage_root=sandbox_manager.session_tmp,
    )
    parent_context = _context(sandbox_manager, parent_root, "parent-scope")
    try:
        await _create_scope(worker, parent_context, "parent-scope")
        parent_read = await worker.execute(
            "ReadFile", {"file_path": "parent.txt"}, parent_context
        )
        assert not parent_read.is_error
        parent_pid = worker.pid
        parent_start_count = worker.start_count

        child = worker.derive_for_worktree(child_root)
        assert child is not worker
        assert child.backend is worker.backend
        assert child.request_timeout == worker.request_timeout
        assert child.startup_timeout == worker.startup_timeout
        assert child._history is not None
        assert worker._history is not None
        assert child._history.session_id != worker._history.session_id
        assert child._history.workspace_root == str(child_root.resolve())

        child_context = _context(sandbox_manager, child_root, "child-scope")
        await _create_scope(child, child_context, "child-scope")
        child_read = await child.execute(
            "ReadFile", {"file_path": "child.txt"}, child_context
        )
        child_edit = await child.execute(
            "EditFile",
            {
                "file_path": "child.txt",
                "old_string": "before",
                "new_string": "after",
            },
            child_context,
        )
        assert not child_read.is_error
        assert not child_edit.is_error
        assert child_target.read_text(encoding="utf-8") == "after"

        child_history = RemoteFileHistory(child).for_scope("child-scope")
        await child_history.make_snapshot(1, "child edit", child_context)
        assert [snapshot.message_index for snapshot in await child_history.get_snapshots(child_context)] == [1]

        # The child process must not rebind, restart, or clear the parent worker.
        assert worker.pid == parent_pid
        assert worker.start_count == parent_start_count
        parent_edit = await worker.execute(
            "EditFile",
            {
                "file_path": "parent.txt",
                "old_string": "before",
                "new_string": "parent-after",
            },
            parent_context,
        )
        assert not parent_edit.is_error
        assert parent_target.read_text(encoding="utf-8") == "parent-after"

        await child.close_scope("child-scope", child_context)
        await child.close()
        assert not child.is_running
        assert worker.is_running
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_file_worker_closed_scope_rejects_stale_requests(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    (tmp_path / "closed.txt").write_text("content", encoding="utf-8")
    worker = FileWorkerClient(sandbox_manager.backend)
    root_context = _context(sandbox_manager, tmp_path)
    scoped_context = _scope_context(sandbox_manager, tmp_path, "closing")
    try:
        await _create_scope(worker, root_context, "closing")
        active = await worker.execute(
            "ReadFile", {"file_path": "closed.txt"}, scoped_context
        )
        await _close_scope(worker, scoped_context, "closing")
        stale = await worker.execute(
            "ReadFile", {"file_path": "closed.txt"}, scoped_context
        )

        assert not active.is_error
        assert stale.is_error
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_server_scope_close_waits_for_active_file_and_history_requests(
    tmp_path: Path,
) -> None:
    session_tmp = tmp_path / "session-tmp"
    session_tmp.mkdir()
    target = tmp_path / "tracked.txt"
    target.write_text("before", encoding="utf-8")
    other = tmp_path / "other.txt"
    other.write_text("other", encoding="utf-8")
    server = FileWorkerServer(
        {
            "cwd": str(tmp_path),
            "mode": "workspace-write",
            "workspace_roots": [str(tmp_path)],
            "writable_roots": [str(tmp_path)],
            "protected_paths": [],
            "protected_directories": [],
            "additional_writable_paths": [],
            "deny_read": [],
            "session_tmp": str(session_tmp),
            "history": {
                "workspace_root": str(tmp_path),
                "session_id": "scope-close-test",
                "storage_root": str(session_tmp),
            },
        },
        max_message_bytes=1024 * 1024,
    )
    await asyncio.to_thread(
        server._dispatch_sync, "scope.create", {"scope_id": "blocked"}
    )
    await asyncio.to_thread(
        server._dispatch_sync, "scope.create", {"scope_id": "other"}
    )
    blocked_scope = server._scopes["blocked"]
    await asyncio.to_thread(
        server._dispatch_sync,
        "file.execute",
        {
            "scope_id": "blocked",
            "tool": "ReadFile",
            "arguments": {"file_path": "tracked.txt"},
        },
    )

    started = threading.Event()
    release = threading.Event()
    completed = threading.Event()
    original_edit = blocked_scope.tools["EditFile"].execute_authorized

    async def blocked_edit(params, context):
        started.set()
        assert release.wait(timeout=5)
        result = await original_edit(params, context)
        completed.set()
        return result

    blocked_scope.tools["EditFile"].execute_authorized = blocked_edit
    edit_task = asyncio.create_task(
        asyncio.to_thread(
            server._dispatch_sync,
            "file.execute",
            {
                "scope_id": "blocked",
                "tool": "EditFile",
                "arguments": {
                    "file_path": "tracked.txt",
                    "old_string": "before",
                    "new_string": "after",
                },
            },
        )
    )
    await asyncio.wait_for(asyncio.to_thread(started.wait), timeout=2)

    close_task = asyncio.create_task(
        asyncio.to_thread(
            server._dispatch_sync,
            "scope.close",
            {"scope_id": "blocked", "status": "cancelled"},
        )
    )
    for _ in range(100):
        with server._scope_lock:
            if blocked_scope.closing:
                break
        await asyncio.sleep(0.005)
    else:
        pytest.fail("scope.close did not enter closing state")

    assert not close_task.done()
    assert blocked_scope.history is not None
    assert blocked_scope.history.status == "active"
    with pytest.raises(ValueError, match="closing"):
        await asyncio.to_thread(
            server._dispatch_sync,
            "file.execute",
            {
                "scope_id": "blocked",
                "tool": "ReadFile",
                "arguments": {"file_path": "tracked.txt"},
            },
        )

    other_result = await asyncio.wait_for(
        asyncio.to_thread(
            server._dispatch_sync,
            "file.execute",
            {
                "scope_id": "other",
                "tool": "ReadFile",
                "arguments": {"file_path": "other.txt"},
            },
        ),
        timeout=1,
    )
    assert "other" in other_result["output"]

    release.set()
    edit_result = await asyncio.wait_for(edit_task, timeout=2)
    await asyncio.wait_for(close_task, timeout=2)
    assert not edit_result["is_error"]
    assert completed.is_set()
    assert target.read_text(encoding="utf-8") == "after"
    assert blocked_scope.history.status == "cancelled"
    assert "blocked" not in server._scopes
    assert "blocked" in server._closed_scopes


@pytest.mark.asyncio
async def test_file_worker_rejects_missing_or_invalid_scope_ids(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    (tmp_path / "scope-id.txt").write_text("content", encoding="utf-8")
    worker = FileWorkerClient(sandbox_manager.backend)
    missing_context = _context(sandbox_manager, tmp_path)
    invalid_context = _scope_context(sandbox_manager, tmp_path, "unknown-scope")
    try:
        missing = await worker.execute(
            "ReadFile", {"file_path": "scope-id.txt"}, missing_context
        )
        invalid = await worker.execute(
            "ReadFile", {"file_path": "scope-id.txt"}, invalid_context
        )

        assert missing.is_error
        assert invalid.is_error
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_worker_restarts_when_execution_boundary_changes(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "same.txt").write_text("first", encoding="utf-8")
    (second / "same.txt").write_text("second", encoding="utf-8")
    worker = FileWorkerClient(sandbox_manager.backend)
    try:
        first_context = _context(sandbox_manager, first)
        await _create_main_scope(worker, first_context)
        one = await worker.execute(
            "ReadFile",
            ReadParams(file_path="same.txt").model_dump(),
            first_context,
        )
        pid_one = worker.pid
        second_context = _context(sandbox_manager, second)
        await _create_main_scope(worker, second_context)
        two = await worker.execute(
            "ReadFile",
            ReadParams(file_path="same.txt").model_dump(),
            second_context,
        )

        assert "first" in one.output
        assert "second" in two.output
        assert worker.start_count == 2
        assert worker.pid != pid_one
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_worker_validates_paths_even_if_called_without_permission_checker(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    outside = tmp_path.parent / "outside-worker-secret.txt"
    outside.write_text("secret", encoding="utf-8")
    worker = FileWorkerClient(sandbox_manager.backend)
    try:
        context = _context(sandbox_manager, tmp_path)
        await _create_main_scope(worker, context)
        result = await worker.execute(
            "ReadFile",
            {"file_path": str(outside)},
            context,
        )
        assert result.is_error
        assert "outside the worker boundary" in result.output
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_worker_rejects_unknown_methods_and_oversized_messages(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    worker = FileWorkerClient(sandbox_manager.backend, max_message_bytes=256)
    context = _context(sandbox_manager, tmp_path)
    try:
        await _create_main_scope(worker, context)
        with pytest.raises(FileWorkerProtocolError, match="unsupported tool"):
            await worker.execute("NotAFileTool", {}, context)
        with pytest.raises(FileWorkerProtocolError, match="message exceeds"):
            await worker.execute(
                "WriteFile",
                {"file_path": "large.txt", "content": "x" * 1024},
                context,
            )
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_cancelled_request_does_not_leave_rpc_connection_stuck(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    (tmp_path / "ok.txt").write_text("ok", encoding="utf-8")
    worker = FileWorkerClient(sandbox_manager.backend)
    context = _context(sandbox_manager, tmp_path)
    try:
        await _create_main_scope(worker, context)
        task = asyncio.create_task(worker.request("test.sleep", {"seconds": 30}, context))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        result = await worker.execute("ReadFile", {"file_path": "ok.txt"}, context)
        assert not result.is_error
        assert "ok" in result.output
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_file_history_runs_in_worker_and_survives_boundary_restart(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    target = tmp_path / "tracked.txt"
    target.write_text("before", encoding="utf-8")
    worker = FileWorkerClient(sandbox_manager.backend)
    history = RemoteFileHistory(worker)
    context = _context(sandbox_manager, tmp_path)
    history.configure(
        workspace_root=tmp_path,
        session_id="session-1",
        storage_root=sandbox_manager.session_tmp,
    )
    try:
        await _create_main_scope(worker, context)
        await worker.execute("ReadFile", {"file_path": "tracked.txt"}, context)
        await worker.execute(
            "WriteFile", {"file_path": "tracked.txt", "content": "after"}, context
        )
        await history.make_snapshot(2, "changed file", context)

        await worker.rebind(_context(sandbox_manager, tmp_path))
        snapshots = await history.get_snapshots(context)
        changed = await history.rewind(0, context)

        assert len(snapshots) == 1
        assert snapshots[0].user_text == "changed file"
        assert changed == [str(target)]
        assert target.read_text(encoding="utf-8") == "before"
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_remote_request_groups_child_writes_and_checks_checkpoint_sequence(tmp_path, sandbox_manager):
    worker = FileWorkerClient(sandbox_manager.backend)
    root = RemoteFileHistory(worker)
    context = _context(sandbox_manager, tmp_path)
    child_context = _scope_context(sandbox_manager, tmp_path, "child")
    root.configure(workspace_root=tmp_path, session_id="grouped", storage_root=sandbox_manager.session_tmp)
    parent = root.for_scope("main")
    child = root.for_scope("child", parent_scope_id="main")
    try:
        await _create_main_scope(worker, context)
        sequence = await parent.begin_request(3, "one request", context)
        await _create_scope(worker, child_context, "child", parent_scope_id="main")
        assert await child.begin_request(20, "child task", child_context) == sequence
        for active_context, name in ((context, "parent.txt"), (child_context, "child.txt")):
            result = await worker.execute("WriteFile", {"file_path": name, "content": "created"}, active_context)
            assert not result.is_error, result.output
        await child.make_snapshot(21, "child done", child_context)
        await worker.close_scope("child", child_context)
        await parent.make_snapshot(5, "parent done", context)
        snapshots = await parent.get_snapshots(context)
        assert len(snapshots) == 1
        assert snapshots[0].message_index == 3
        assert len(snapshots[0].backups) == 2
        with pytest.raises(FileWorkerProtocolError, match="checkpoint list changed"):
            await parent.rewind(0, context, expected_sequence=sequence + 1)
        assert (tmp_path / "parent.txt").exists()
        await parent.rewind(0, context, expected_sequence=sequence)
        assert not (tmp_path / "parent.txt").exists()
        assert not (tmp_path / "child.txt").exists()
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_remote_history_uses_stable_workspace_storage_and_resumes_with_empty_state(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    target = tmp_path / "resume.txt"
    target.write_text("before", encoding="utf-8")
    storage_root = tmp_path / ".birdcode"
    context = _context(sandbox_manager, tmp_path, "session-stable-remote")

    first_worker = FileWorkerClient(sandbox_manager.backend)
    first_history = RemoteFileHistory(first_worker)
    first_history.configure(
        workspace_root=tmp_path,
        session_id="stable-remote",
        storage_root=storage_root,
    )
    try:
        await _create_scope(
            first_worker, context, "session-stable-remote"
        )
        read = await first_worker.execute(
            "ReadFile", {"file_path": target.name}, context
        )
        write = await first_worker.execute(
            "WriteFile",
            {"file_path": target.name, "content": "after"},
            context,
        )
        await first_history.make_snapshot(1, "remote snapshot", context)
        assert not read.is_error
        assert not write.is_error
    finally:
        await first_worker.close()

    assert (
        storage_root / "file-history" / "stable-remote" / "state.json"
    ).is_file()
    assert not (
        sandbox_manager.session_tmp / "file-history" / "stable-remote"
    ).exists()

    second_worker = FileWorkerClient(sandbox_manager.backend)
    second_history = RemoteFileHistory(second_worker)
    second_history.configure(
        workspace_root=tmp_path,
        session_id="stable-remote",
        storage_root=storage_root,
    )
    try:
        await _create_scope(
            second_worker, context, "session-stable-remote"
        )
        snapshots = await second_history.get_snapshots(context)
        unread_edit = await second_worker.execute(
            "EditFile",
            {
                "file_path": target.name,
                "old_string": "after",
                "new_string": "unsafe",
            },
            context,
        )
        assert [snapshot.user_text for snapshot in snapshots] == [
            "remote snapshot"
        ]
        assert unread_edit.is_error
        assert target.read_text(encoding="utf-8") == "after"
    finally:
        await second_worker.close()


def test_server_accepts_only_managed_history_storage_roots(tmp_path: Path) -> None:
    session_tmp = tmp_path / "session-tmp"
    session_tmp.mkdir()
    stable_root = tmp_path / ".birdcode"
    boundary = {
        "cwd": str(tmp_path),
        "mode": "workspace-write",
        "workspace_roots": [str(tmp_path)],
        "writable_roots": [str(tmp_path)],
        "protected_paths": [],
        "protected_directories": [],
        "additional_writable_paths": [],
        "deny_read": [],
        "session_tmp": str(session_tmp),
        "history": {
            "workspace_root": str(tmp_path),
            "session_id": "managed-root",
            "storage_root": str(stable_root),
        },
    }

    server = FileWorkerServer(boundary, max_message_bytes=1024 * 1024)
    assert server.history is not None
    assert server.history._session_dir.parent.parent == stable_root.resolve()

    boundary["history"] = {
        **boundary["history"],
        "storage_root": str(tmp_path / "arbitrary-history-root"),
    }
    with pytest.raises(ValueError, match="history storage"):
        FileWorkerServer(boundary, max_message_bytes=1024 * 1024)


def test_server_rejects_symlinked_workspace_history_root(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    session_tmp = tmp_path / "session-tmp"
    workspace.mkdir()
    outside.mkdir()
    session_tmp.mkdir()
    linked_root = workspace / ".birdcode"
    linked_root.symlink_to(outside, target_is_directory=True)
    boundary = {
        "cwd": str(workspace),
        "mode": "workspace-write",
        "workspace_roots": [str(workspace)],
        "writable_roots": [str(workspace), str(session_tmp)],
        "protected_paths": [],
        "protected_directories": [],
        "additional_writable_paths": [],
        "deny_read": [],
        "session_tmp": str(session_tmp),
        "history": {
            "workspace_root": str(workspace),
            "session_id": "symlink-root",
            "storage_root": str(linked_root.resolve()),
        },
    }

    with pytest.raises(ValueError, match="history storage"):
        FileWorkerServer(boundary, max_message_bytes=1024 * 1024)


@pytest.mark.asyncio
async def test_file_worker_scope_history_views_are_isolated(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    worker = FileWorkerClient(sandbox_manager.backend)
    history = RemoteFileHistory(worker)
    root_context = _context(sandbox_manager, tmp_path)
    parent_context = _scope_context(sandbox_manager, tmp_path, "history-parent")
    child_context = _scope_context(sandbox_manager, tmp_path, "history-child")
    history.configure(
        workspace_root=tmp_path,
        session_id="history-scope-session",
        storage_root=sandbox_manager.session_tmp,
    )
    try:
        await _create_scope(worker, root_context, "history-parent")
        await _create_scope(
            worker,
            parent_context,
            "history-child",
            parent_scope_id="history-parent",
        )

        await history.make_snapshot(1, "parent snapshot", parent_context)
        await history.make_snapshot(2, "child snapshot", child_context)

        parent_snapshots = await history.get_snapshots(parent_context)
        child_snapshots = await history.get_snapshots(child_context)

        assert [snapshot.user_text for snapshot in parent_snapshots] == [
            "parent snapshot"
        ]
        assert [snapshot.user_text for snapshot in child_snapshots] == [
            "child snapshot"
        ]
    finally:
        await worker.close()


def _host_identity(path: Path) -> tuple[int, int]:
    info = path.stat(follow_symlinks=False)
    return info.st_dev, info.st_ino


async def _assert_worker_reports_own_writes(worker: FileWorkerClient, context, root: Path) -> None:
    target = root / "notes.txt"
    created = await worker.execute("WriteFile", {"file_path": "notes.txt", "content": "alpha\n"}, context)
    assert not created.is_error, created.output
    [change] = created.identity_changes
    assert (change.path, change.before, change.after) == (str(target), (None, None), _host_identity(target))

    await worker.execute("ReadFile", {"file_path": "notes.txt"}, context)
    before = _host_identity(target)
    edited = await worker.execute(
        "EditFile", {"file_path": "notes.txt", "old_string": "alpha", "new_string": "beta"}, context
    )
    assert not edited.is_error, edited.output
    [change] = edited.identity_changes
    assert (change.path, change.before, change.after) == (str(target), before, _host_identity(target))
    assert change.after != before


@pytest.mark.asyncio
async def test_worker_reports_the_identities_its_own_writes_produce(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    worker = FileWorkerClient(sandbox_manager.backend)
    context = _context(sandbox_manager, tmp_path)
    try:
        await _create_main_scope(worker, context)
        await _assert_worker_reports_own_writes(worker, context, tmp_path)
    finally:
        await worker.close()


@pytest.mark.parametrize(
    "rows",
    [
        "not-a-list",
        [["relative.txt", None, None, 1, 2]],
        [["/abs.txt", 1, None, 1, 2]],
        [["/abs.txt", None, None, None, 2]],
        [["/abs.txt", None, None, True, 2]],
        [["/abs.txt", None, None, 1]],
    ],
)
def test_client_rejects_malformed_identity_changes(rows) -> None:
    from birdcode.file_worker.client import _identity_changes

    with pytest.raises(FileWorkerProtocolError):
        _identity_changes(rows)


@pytest.mark.asyncio
async def test_real_bubblewrap_worker_reports_host_file_identities(tmp_path: Path) -> None:
    # Bindings are taken on the host and compared inside the sandbox, so the
    # worker must see the same (device, inode) the host does.
    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=True, required=True, network_access=False),
    )
    try:
        try:
            manager.initialize()
        except SandboxUnavailableError as exc:
            pytest.skip(str(exc))
        worker = FileWorkerClient(manager.backend)
        context = _context(manager, tmp_path)
        try:
            await _create_main_scope(worker, context)
            await _assert_worker_reports_own_writes(worker, context, tmp_path)
        finally:
            await worker.close()
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_real_bubblewrap_worker_can_write_workspace_but_not_outside(
    tmp_path: Path,
) -> None:
    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=True, required=True, network_access=False),
    )
    try:
        try:
            manager.initialize()
        except SandboxUnavailableError as exc:
            pytest.skip(str(exc))
        worker = FileWorkerClient(manager.backend)
        context = _context(manager, tmp_path)
        try:
            await _create_main_scope(worker, context)
            written = await worker.execute(
                "WriteFile",
                {"file_path": "inside.txt", "content": "sandboxed"},
                context,
            )
            outside = await worker.execute(
                "WriteFile",
                {
                    "file_path": str(tmp_path.parent / "outside.txt"),
                    "content": "escape",
                },
                context,
            )

            assert not written.is_error
            assert (tmp_path / "inside.txt").read_text(encoding="utf-8") == "sandboxed"
            assert outside.is_error
            assert not (tmp_path.parent / "outside.txt").exists()
        finally:
            await worker.close()
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_worker_does_not_inherit_agent_secrets(
    tmp_path: Path,
    sandbox_manager: SandboxManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BIRDCODE_TEST_SECRET", "must-not-cross-worker-boundary")
    (tmp_path / "file.txt").write_text("ok", encoding="utf-8")
    worker = FileWorkerClient(sandbox_manager.backend)
    try:
        context = _context(sandbox_manager, tmp_path)
        await _create_main_scope(worker, context)
        await worker.execute(
            "ReadFile", {"file_path": "file.txt"}, context
        )
        environ = Path(f"/proc/{worker.pid}/environ").read_bytes()
        assert b"BIRDCODE_TEST_SECRET" not in environ
        assert b"must-not-cross-worker-boundary" not in environ
    finally:
        await worker.close()


def test_history_session_id_cannot_escape_dedicated_storage(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    worker = FileWorkerClient(sandbox_manager.backend)
    with pytest.raises(ValueError, match="session id"):
        worker.configure_history(
            workspace_root=tmp_path,
            session_id="../escape",
            storage_root=sandbox_manager.session_tmp,
        )


@pytest.mark.asyncio
async def test_write_timeout_reports_unknown_outcome(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    worker = FileWorkerClient(sandbox_manager.backend, request_timeout=0.01)
    context = _context(sandbox_manager, tmp_path)
    try:
        await _create_main_scope(worker, context)
        with pytest.raises(FileWorkerOutcomeUnknownError, match="may have completed"):
            await worker.execute(
                "WriteFile",
                {
                    "file_path": "large.txt",
                    "content": "x" * (4 * 1024 * 1024),
                },
                context,
            )
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_boundary_switch_waits_for_in_flight_requests(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    first = tmp_path / "first-concurrent"
    second = tmp_path / "second-concurrent"
    first.mkdir()
    second.mkdir()
    (second / "value.txt").write_text("second", encoding="utf-8")
    worker = FileWorkerClient(sandbox_manager.backend)
    try:
        first_context = _context(sandbox_manager, first)
        await _create_main_scope(worker, first_context)
        in_flight = asyncio.create_task(
            worker.request("test.sleep", {"seconds": 0.1}, first_context)
        )
        await asyncio.sleep(0.02)
        second_context = _context(sandbox_manager, second)
        create_second = asyncio.create_task(
            _create_main_scope(worker, second_context)
        )

        await in_flight
        await create_second
        result = await worker.execute(
            "ReadFile", {"file_path": "value.txt"}, second_context
        )
        assert not result.is_error
        assert "second" in result.output
        assert worker.start_count == 2
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_history_configuration_follows_worktree_boundary(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    worktree = tmp_path / "worktree-history"
    worktree.mkdir()
    (worktree / "tracked.txt").write_text("before", encoding="utf-8")
    worker = FileWorkerClient(sandbox_manager.backend)
    worker.configure_history(
        workspace_root=tmp_path,
        session_id="worktree-session",
        storage_root=sandbox_manager.session_tmp,
    )
    try:
        context = _context(sandbox_manager, worktree)
        await _create_main_scope(worker, context)
        await worker.execute("ReadFile", {"file_path": "tracked.txt"}, context)
        result = await worker.execute(
            "EditFile",
            {"file_path": "tracked.txt", "old_string": "before", "new_string": "after"},
            context,
        )
        assert not result.is_error
        assert (worktree / "tracked.txt").read_text(encoding="utf-8") == "after"
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_full_access_file_worker_preserves_unrestricted_policy(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    class RecordingBubblewrap(PassthroughBackend):
        name = "bubblewrap"

        def __init__(self) -> None:
            self.policies = []

        def build_command(self, argv, *, policy, cwd):
            self.policies.append(policy)
            return tuple(argv)

    backend = RecordingBubblewrap()
    worker = FileWorkerClient(backend)
    policy = sandbox_manager.policy_for(
        PermissionMode.BYPASS, workspace_root=tmp_path
    )
    context = ToolExecutionContext(
        working_directory=str(tmp_path),
        sandbox_policy=policy,
        execution_scope_id="main",
    )
    (tmp_path / "value.txt").write_text("ok", encoding="utf-8")
    try:
        await _create_main_scope(worker, context)
        result = await worker.execute("ReadFile", {"file_path": "value.txt"}, context)
        assert not result.is_error
        assert backend.policies[0].mode is SandboxMode.FULL_ACCESS
        assert backend.policies[0].workspace_roots == (tmp_path.resolve(),)
        assert backend.policies[0].network_access is True
        assert backend.policies[0].protected_paths == ()
        assert backend.policies[0].protected_directories == ()
        assert backend.policies[0].deny_read == ()
    finally:
        await worker.close()


def test_file_worker_boundary_preserves_protected_directories(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    directories = (tmp_path / ".birdcode", tmp_path / ".birdcode" / "rules")
    policy = SandboxPolicy(
        workspace_roots=(tmp_path,),
        session_tmp=sandbox_manager.session_tmp,
        protected_directories=directories,
        network_access=True,
        mode=SandboxMode.FULL_ACCESS,
    )
    context = ToolExecutionContext(
        working_directory=str(tmp_path), sandbox_policy=policy
    )

    boundary = _Boundary.from_context(context, None)
    encoded = json.loads(boundary.to_json())
    assert encoded["protected_directories"] == [str(path) for path in directories]
    assert encoded["network_access"] is True

    restored = FileWorkerClient._policy_from_boundary(boundary)
    assert restored.protected_directories == directories
    assert restored.network_access is True


def test_file_worker_boundary_preserves_additional_writable_paths(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    hook_config = tmp_path / ".birdcode" / "hooks" / "hooks.yaml"
    policy = SandboxPolicy(
        workspace_roots=(tmp_path,),
        session_tmp=sandbox_manager.session_tmp,
        protected_paths=(hook_config.parent,),
        protected_directories=(tmp_path / ".birdcode",),
        additional_writable_paths=(hook_config,),
        mode=SandboxMode.WORKSPACE_WRITE,
    )
    boundary = _Boundary.from_context(
        ToolExecutionContext(working_directory=str(tmp_path), sandbox_policy=policy),
        None,
    )

    encoded = json.loads(boundary.to_json())
    assert encoded["additional_writable_paths"] == [str(hook_config)]
    restored = FileWorkerClient._policy_from_boundary(boundary)
    assert restored.additional_writable_paths == (hook_config,)


@pytest.mark.asyncio
async def test_real_bubblewrap_worker_allows_only_approved_hook_config(
    tmp_path: Path,
) -> None:
    hooks = tmp_path / ".birdcode" / "hooks"
    hooks.mkdir(parents=True)
    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=True, required=True, network_access=False),
    )
    try:
        try:
            manager.initialize()
        except SandboxUnavailableError as exc:
            pytest.skip(str(exc))
        checker = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(str(tmp_path)),
            rule_engine=RuleEngine(),
            mode=PermissionMode.DEFAULT,
            shell_dialect="bash",
            sandbox_manager=manager,
        )
        hook_config = hooks / "hooks.yaml"
        decision = checker.check(
            create_default_registry().get("WriteFile"),  # type: ignore[arg-type]
            {"file_path": str(hook_config), "content": "version: 1\nhooks: []\n"},
        )
        assert decision.effect == "ask"
        assert decision.execution_context is not None

        worker = FileWorkerClient(manager.backend)
        try:
            execution_context = replace(
                decision.execution_context, execution_scope_id="main"
            )
            await _create_main_scope(worker, execution_context)
            allowed = await worker.execute(
                "WriteFile",
                {"file_path": str(hook_config), "content": "version: 1\nhooks: []\n"},
                execution_context,
            )
            sibling = await worker.execute(
                "WriteFile",
                {"file_path": str(hooks / "sibling.yaml"), "content": "escape"},
                execution_context,
            )
            rules = await worker.execute(
                "WriteFile",
                {
                    "file_path": str(tmp_path / ".birdcode" / "rules" / "x.rules"),
                    "content": "escape",
                },
                execution_context,
            )
        finally:
            await worker.close()
    finally:
        manager.close()

    assert not allowed.is_error
    assert hook_config.read_text(encoding="utf-8") == "version: 1\nhooks: []\n"
    assert sibling.is_error
    assert rules.is_error
    assert not (hooks / "sibling.yaml").exists()


def test_file_history_rejects_backup_paths_outside_session_storage(
    tmp_path: Path,
) -> None:
    storage = tmp_path / "storage"
    session_dir = storage / "file-history" / "session"
    session_dir.mkdir(parents=True)
    outside = tmp_path / "outside-backup"
    outside.write_text("secret", encoding="utf-8")
    (session_dir / "state.json").write_text(
        json.dumps(
            {
                "tracked": {str(tmp_path / "target.txt"): 1},
                "snapshots": [
                    {
                        "message_index": 1,
                        "user_text": "tampered",
                        "timestamp": 1,
                        "backups": {
                            str(tmp_path / "target.txt"): {
                                "backup_path": str(outside),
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

    history = FileHistory(str(tmp_path), "session", storage_root=str(storage))
    assert history.has_snapshots() is False


@pytest.mark.asyncio
async def test_plan_mode_worker_can_write_only_the_authorized_plan_file(
    tmp_path: Path,
) -> None:
    plan = tmp_path / ".birdcode" / "plans" / "plan.md"
    plan.parent.mkdir(parents=True)
    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=True, required=True, network_access=False),
    )
    try:
        try:
            manager.initialize()
        except SandboxUnavailableError as exc:
            pytest.skip(str(exc))
        checker = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(str(tmp_path)),
            rule_engine=RuleEngine(),
            mode=PermissionMode.PLAN,
            shell_dialect="bash",
            sandbox_manager=manager,
        )
        checker.plan_file_path = str(plan)
        decision = checker.check(
            create_default_registry().get("WriteFile"),  # type: ignore[arg-type]
            {"file_path": str(plan), "content": "# Plan\n"},
        )
        assert decision.effect == "allow"
        assert decision.execution_context is not None

        worker = FileWorkerClient(manager.backend)
        try:
            execution_context = replace(
                decision.execution_context, execution_scope_id="main"
            )
            await _create_main_scope(worker, execution_context)
            result = await worker.execute(
                "WriteFile",
                {"file_path": str(plan), "content": "# Plan\n"},
                execution_context,
            )
            assert not result.is_error
            assert plan.read_text(encoding="utf-8") == "# Plan\n"

            other = await worker.execute(
                "WriteFile",
                {
                    "file_path": str(plan.with_name("other.md")),
                    "content": "escape",
                },
                execution_context,
            )
            assert other.is_error
            assert not plan.with_name("other.md").exists()
        finally:
            await worker.close()
    finally:
        manager.close()


def _search_server(root: Path) -> FileWorkerServer:
    session_tmp = root / "session-tmp"
    session_tmp.mkdir()
    server = FileWorkerServer(
        {
            "cwd": str(root),
            "mode": "workspace-write",
            "workspace_roots": [str(root)],
            "writable_roots": [str(root)],
            "protected_paths": [],
            "deny_read": [],
            "session_tmp": str(session_tmp),
        },
        max_message_bytes=1024 * 1024,
    )
    server._dispatch_sync("scope.create", {"scope_id": "search"})
    return server


@pytest.mark.parametrize("pattern", ["// TODO", "/api/users", "..", "^/"])
def test_grep_regex_is_not_validated_as_a_path(tmp_path: Path, pattern: str) -> None:
    (tmp_path / "app.js").write_text(
        "// TODO: remove\nfetch('/api/users')\n", encoding="utf-8"
    )
    server = _search_server(tmp_path)

    result = server._dispatch_sync(
        "file.execute",
        {"scope_id": "search", "tool": "Grep", "arguments": {"pattern": pattern, "path": "."}},
    )

    assert result["is_error"] is False
    assert result["output"] == "app.js"


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("Grep", {"pattern": "x", "path": ".", "include": "../*.py"}),
        ("Grep", {"pattern": "x", "path": ".", "include": "/etc/*"}),
        ("Glob", {"pattern": "../*", "path": "."}),
        ("Glob", {"pattern": "/etc/*", "path": "."}),
    ],
)
def test_file_globs_still_cannot_escape_the_base_path(
    tmp_path: Path, tool: str, arguments: dict[str, str]
) -> None:
    server = _search_server(tmp_path)

    with pytest.raises(ValueError, match="glob patterns may not escape"):
        server._dispatch_sync(
            "file.execute", {"scope_id": "search", "tool": tool, "arguments": arguments}
        )


def test_ordinary_repository_boundary_keeps_git_out_of_late_writable_binds(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    # Since .git became writable for sandboxed Shell, the worker rebuilt it as
    # an "additional" writable path. Those are bound after the protections, so
    # .git/config would have become writable again and bubblewrap refused to
    # start the worker in every ordinary repository.
    from birdcode.sandbox.backend import _validate_additional_writable_paths

    (tmp_path / ".git" / "hooks").mkdir(parents=True)
    policy = sandbox_manager.policy_for("default", workspace_root=tmp_path)
    assert (tmp_path / ".git").resolve() in policy.git_writable_paths
    boundary = _Boundary.from_context(
        ToolExecutionContext(working_directory=str(tmp_path), sandbox_policy=policy), None
    )

    restored = FileWorkerClient._policy_from_boundary(boundary)

    assert restored.additional_writable_paths == ()
    assert restored.git_writable_paths == policy.git_writable_paths
    assert restored.git_readable_paths == policy.git_readable_paths
    assert restored.writable_roots == policy.writable_roots
    _validate_additional_writable_paths(restored)
    server = FileWorkerServer(json.loads(boundary.to_json()), max_message_bytes=1024 * 1024)
    assert server.context.sandbox_policy is not None
    assert server.context.sandbox_policy.additional_writable_paths == ()
    assert server.context.sandbox_policy.git_writable_paths == policy.git_writable_paths


@pytest.mark.asyncio
async def test_scope_survives_an_implicit_boundary_switch(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    # Plan mode writes the plan file with a wider per-call policy. The worker
    # restarted for that boundary, but the client still believed the scope
    # existed, so the first call after each switch failed with
    # "execution scope is unknown" (also when closing the scope at exit).
    source = tmp_path / "app.py"
    source.write_text("print('hi')\n", encoding="utf-8")
    plan = tmp_path / ".birdcode" / "plans" / "plan.md"
    plan.parent.mkdir(parents=True)  # created by the runtime before plan mode writes
    worker = FileWorkerClient(sandbox_manager.backend)
    read_context = _scope_context(sandbox_manager, tmp_path, "plan-scope")
    assert read_context.sandbox_policy is not None
    plan_context = replace(
        read_context,
        sandbox_policy=replace(read_context.sandbox_policy, additional_writable_paths=(plan,)),
    )
    try:
        await _create_scope(worker, read_context, "plan-scope")
        first = await worker.execute("ReadFile", {"file_path": "app.py"}, read_context)
        written = await worker.execute(
            "WriteFile", {"file_path": str(plan), "content": "# Plan\n"}, plan_context
        )
        again = await worker.execute("ReadFile", {"file_path": "app.py"}, read_context)
        await worker.close_scope("plan-scope", read_context)

        assert not first.is_error
        assert not written.is_error, written.output
        assert not again.is_error, again.output
        assert plan.read_text(encoding="utf-8") == "# Plan\n"
        assert worker.start_count == 3
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_retry_after_boundary_switch_rebinds_a_new_plan_file_placeholder(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    # A plan file that does not exist yet is authorized as "no file" and the
    # restarted worker gets an empty placeholder for it. The retry must bind
    # the placeholder again instead of resending the stale "no file" identity.
    plan = tmp_path / ".birdcode" / "plans" / "plan.md"
    plan.parent.mkdir(parents=True)
    worker = FileWorkerClient(sandbox_manager.backend)
    read_context = _scope_context(sandbox_manager, tmp_path, "plan-scope")
    assert read_context.sandbox_policy is not None
    plan_context = replace(
        read_context,
        sandbox_policy=replace(read_context.sandbox_policy, additional_writable_paths=(plan,)),
        authorized_paths=((str(plan), str(plan), None, None),),
    )
    try:
        await _create_scope(worker, read_context, "plan-scope")
        written = await worker.execute(
            "WriteFile", {"file_path": str(plan), "content": "# Plan\n"}, plan_context
        )

        assert not written.is_error, written.output
        assert plan.read_text(encoding="utf-8") == "# Plan\n"
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_read_records_survive_a_permission_mode_switch(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    # Approving a plan switches plan -> acceptEdits and restarts the worker.
    # The new worker used to start with empty read records, so the first edit
    # of every file read during planning failed with "has not been read yet".
    source = tmp_path / "app.py"
    source.write_text("value = 1\n", encoding="utf-8")
    worker = FileWorkerClient(sandbox_manager.backend)
    context = _scope_context(sandbox_manager, tmp_path, "main")
    try:
        await _create_scope(worker, context, "main")
        await worker.execute("ReadFile", {"file_path": "app.py"}, context)
        await worker.rebind(context)

        edited = await worker.execute(
            "EditFile", {"file_path": "app.py", "old_string": "1", "new_string": "2"}, context
        )

        assert not edited.is_error, edited.output
        assert source.read_text(encoding="utf-8") == "value = 2\n"
        assert worker.start_count == 2
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_carried_read_records_still_reject_files_changed_meanwhile(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    source = tmp_path / "app.py"
    source.write_text("value = 1\n", encoding="utf-8")
    worker = FileWorkerClient(sandbox_manager.backend)
    context = _scope_context(sandbox_manager, tmp_path, "main")
    try:
        await _create_scope(worker, context, "main")
        await worker.execute("ReadFile", {"file_path": "app.py"}, context)
        await worker.rebind(context)
        source.write_text("value = 1  # changed by the user\n", encoding="utf-8")

        edited = await worker.execute(
            "EditFile", {"file_path": "app.py", "old_string": "1", "new_string": "2"}, context
        )

        assert edited.is_error
        assert "modified since last read" in edited.output
    finally:
        await worker.close()


@pytest.mark.asyncio
async def test_read_records_survive_an_implicit_boundary_switch_per_scope(
    tmp_path: Path, sandbox_manager: SandboxManager
) -> None:
    (tmp_path / "parent.txt").write_text("p\n", encoding="utf-8")
    (tmp_path / "child.txt").write_text("c\n", encoding="utf-8")
    plan = tmp_path / ".birdcode" / "plans" / "plan.md"
    plan.parent.mkdir(parents=True)
    worker = FileWorkerClient(sandbox_manager.backend)
    context = _scope_context(sandbox_manager, tmp_path, "parent")
    child = replace(context, execution_scope_id="child")
    assert context.sandbox_policy is not None
    plan_context = replace(
        context,
        sandbox_policy=replace(context.sandbox_policy, additional_writable_paths=(plan,)),
    )
    try:
        await _create_scope(worker, context, "parent")
        await worker.execute("ReadFile", {"file_path": "parent.txt"}, context)
        await _create_scope(worker, context, "child", parent_scope_id="parent")
        await worker.execute("ReadFile", {"file_path": "child.txt"}, child)
        await worker.execute("WriteFile", {"file_path": str(plan), "content": "# Plan\n"}, plan_context)

        child_edit = await worker.execute(
            "EditFile", {"file_path": "child.txt", "old_string": "c", "new_string": "C"}, child
        )
        parent_edit = await worker.execute(
            "EditFile", {"file_path": "child.txt", "old_string": "C", "new_string": "X"}, context
        )

        assert not child_edit.is_error, child_edit.output
        # The parent never read child.txt; its records must not gain the child's.
        assert parent_edit.is_error and "not been read" in parent_edit.output
    finally:
        await worker.close()


@pytest.mark.parametrize(
    "rows",
    [
        "not a list",
        [["/a", 1, 2, 3, 4]],  # missing digest
        [["/a", 1, 2, 3, 4, "not-a-digest"]],
        [["", 1, 2, 3, 4, "0" * 64]],
        [["/a", True, 2, 3, 4, "0" * 64]],
        [["/a", 1, 2, 3, 4, "0" * 64]] * 2001,
    ],
)
def test_server_rejects_malformed_carried_read_state(tmp_path: Path, rows: object) -> None:
    session_tmp = tmp_path / "session-tmp"
    session_tmp.mkdir()
    server = FileWorkerServer(
        {
            "cwd": str(tmp_path),
            "mode": "workspace-write",
            "workspace_roots": [str(tmp_path)],
            "writable_roots": [str(tmp_path)],
            "protected_paths": [],
            "deny_read": [],
            "session_tmp": str(session_tmp),
        },
        max_message_bytes=1024 * 1024,
    )

    with pytest.raises(ValueError, match="carried read state"):
        server._dispatch_sync("scope.create", {"scope_id": "s1", "read_state": rows})
    assert "s1" not in server._scopes
