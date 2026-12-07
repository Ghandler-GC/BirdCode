from __future__ import annotations

import asyncio
import os
import signal
import sys
import subprocess
from pathlib import Path

import pytest

from birdcode.runtime.process_tasks import ProcessTaskManager, ProcessTaskStatus
from birdcode.sandbox import SandboxExecutor, SandboxMode, SandboxPolicy


async def eventually(predicate, timeout=5):
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.02)


def test_malformed_service_record_does_not_hide_healthy_records(tmp_path):
    from birdcode.runtime.services import ServiceStore

    store = ServiceStore(tmp_path / "services")
    healthy = store.allocate("healthy")
    damaged = store.allocate("damaged")
    store.write_status(healthy.id, {"id": healthy.id, "status": "completed"})
    (damaged.directory / "status.json").write_text("invalid json")
    records = {record["id"]: record for record in store.list()}
    assert records[healthy.id]["status"] == "completed"
    assert records[damaged.id]["status"] == "unknown"
    assert records[damaged.id]["cleanup_error"]


@pytest.mark.asyncio
async def test_failed_service_sandbox_build_retains_diagnostic_record(tmp_path, monkeypatch):
    from birdcode.runtime.services import ServiceStore

    executor = SandboxExecutor()

    def fail(*args, **kwargs):
        raise RuntimeError("sandbox unavailable")

    monkeypatch.setattr(executor.backend, "build_detached_command", fail)
    with pytest.raises(RuntimeError, match="sandbox unavailable"):
        await executor.start_detached(
            (sys.executable, "-c", "pass"), policy=SandboxPolicy.unrestricted(tmp_path),
            cwd=tmp_path, env=os.environ, services_root=tmp_path / "services",
        )
    records = ServiceStore(tmp_path / "services").list()
    assert len(records) == 1
    assert records[0]["status"] == "failed"
    assert records[0]["error"] == "sandbox unavailable"


def alive(pid):
    if os.name == "nt":
        from birdcode.runtime.services import process_identity
        return process_identity(pid) is not None
    if sys.platform == "linux":
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except FileNotFoundError:
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def orphan_command(directory, *, close_output=False):
    child = "import time; time.sleep(60)"
    streams = ", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL" if close_output else ""
    code = (
        "import subprocess,sys,pathlib; "
        f"p=subprocess.Popen([sys.executable,'-I','-c',{child!r}]{streams}); "
        f"pathlib.Path({str(directory / 'child.pid')!r}).write_text(str(p.pid))"
    )
    return (sys.executable, "-I", "-c", code)


@pytest.mark.asyncio
@pytest.mark.parametrize("close_output", [False, True])
async def test_parent_exit_keeps_managed_descendant_cancellable(tmp_path, close_output):
    manager = ProcessTaskManager(SandboxExecutor(), cancel_grace=0.05, cleanup_timeout=1)
    child_pid = None
    record = await manager.start_managed(
        orphan_command(tmp_path, close_output=close_output), command="orphan", name="orphan",
        policy=SandboxPolicy.unrestricted(tmp_path), cwd=tmp_path, env=os.environ,
    )
    try:
        await eventually(lambda: (tmp_path / "child.pid").exists())
        child_pid = int((tmp_path / "child.pid").read_text())
        await eventually(lambda: record.returncode is not None)
        await asyncio.sleep(0.05)
        assert record.status is ProcessTaskStatus.RUNNING
        assert record.returncode == 0
        assert alive(child_pid)
        assert await manager.cancel(record.id)
        await eventually(lambda: not alive(child_pid))
        assert record.status is ProcessTaskStatus.CANCELLED
        assert manager.active_tasks == []
    finally:
        await manager.shutdown()
        if os.name != "nt" and child_pid and alive(child_pid):
            os.kill(child_pid, signal.SIGKILL)


@pytest.mark.asyncio
async def test_foreground_owns_children_that_close_output(tmp_path):
    executor = SandboxExecutor()
    running = asyncio.create_task(executor.run(
        orphan_command(tmp_path, close_output=True), policy=SandboxPolicy.unrestricted(tmp_path),
        cwd=tmp_path, env=os.environ, timeout=None,
    ))
    child_pid = None
    try:
        await eventually(lambda: (tmp_path / "child.pid").exists())
        child_pid = int((tmp_path / "child.pid").read_text())
        await asyncio.sleep(0.1)
        assert not running.done()
        running.cancel()
        with pytest.raises(asyncio.CancelledError) as cancelled:
            await asyncio.wait_for(running, 3)
        assert cancelled.value.confirmed
        assert not alive(child_pid)
    finally:
        if not running.done():
            running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        if os.name != "nt" and child_pid and alive(child_pid):
            os.kill(child_pid, signal.SIGKILL)


@pytest.mark.asyncio
async def test_detached_service_survives_shutdown_and_can_be_stopped_after_restart(tmp_path):
    manager = ProcessTaskManager(SandboxExecutor(), services_root=tmp_path / "services")
    policy = SandboxPolicy.unrestricted(tmp_path, session_tmp=tmp_path / "session")
    policy.session_tmp.mkdir()
    record = await manager.start_detached(
        (sys.executable, "-I", "-u", "-c", "import time; print('SERVICE_READY'); time.sleep(60)"),
        command="test service", name="service", policy=policy, cwd=tmp_path, env=os.environ,
    )
    restarted = ProcessTaskManager(SandboxExecutor(), services_root=tmp_path / "services")
    try:
        await eventually(lambda: "SERVICE_READY" in restarted.service_output(record.id))
        assert await manager.shutdown() == []
        policy.session_tmp.rmdir()
        found = restarted.get_service(record.id)
        assert found["status"] == "running"
        assert Path(found["run_directory"]).is_dir()
        assert found["cwd"] == str(tmp_path)
        assert await restarted.stop_service(record.id)
        assert restarted.get_service(record.id)["status"] == "cancelled"
        assert "SERVICE_READY" in restarted.service_output(record.id)
    finally:
        await restarted.stop_service(record.id)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux subreaper ownership")
@pytest.mark.asyncio
async def test_double_fork_and_new_session_remain_owned(tmp_path):
    # Two generations leave the original group and both parents exit.
    grandchild = (
        "import os,pathlib,time; os.setsid(); "
        f"pathlib.Path({str(tmp_path / 'grandchild.pid')!r}).write_text(str(os.getpid())); "
        "time.sleep(60)"
    )
    child = f"import subprocess,sys; subprocess.Popen([sys.executable,'-I','-c',{grandchild!r}])"
    parent = f"import subprocess,sys; subprocess.Popen([sys.executable,'-I','-c',{child!r}],start_new_session=True)"
    manager = ProcessTaskManager(SandboxExecutor(), cancel_grace=0.1, cleanup_timeout=2)
    record = await manager.start_managed(
        (sys.executable, "-I", "-c", parent), command="fork test", name="fork",
        policy=SandboxPolicy.unrestricted(tmp_path), cwd=tmp_path, env=os.environ,
    )
    pid = None
    try:
        await eventually(lambda: (tmp_path / "grandchild.pid").exists())
        pid = int((tmp_path / "grandchild.pid").read_text())
        await eventually(lambda: record.returncode == 0)
        assert record.status is ProcessTaskStatus.RUNNING
        assert await manager.shutdown() == []
        assert not alive(pid)
    finally:
        await manager.shutdown()
        if pid and alive(pid):
            os.kill(pid, signal.SIGKILL)


@pytest.mark.asyncio
async def test_unconfirmed_cleanup_retains_task_and_owner(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    manager = ProcessTaskManager(SandboxExecutor(), cancel_grace=0.02, cleanup_timeout=2)
    record = await manager.start_managed(
        (sys.executable, "-I", "-c", "import time; time.sleep(60)"),
        command="sleep", name="sleep", policy=SandboxPolicy.unrestricted(tmp_path),
        cwd=tmp_path, env=os.environ,
    )
    try:
        handle = record._process_tree_handle
        with monkeypatch.context() as patch:
            patch.setattr(manager, "_request_graceful_stop", lambda _: None)
            patch.setattr("birdcode.runtime.process_tasks.terminate_process_tree", AsyncMock(return_value=False))
            assert not await manager.cancel(record.id)
            assert manager.active_tasks == [record]
            assert record._process_tree_handle == handle
            assert record.cleanup_error
            assert not record._watcher.done()
    finally:
        assert await manager.shutdown() == []


@pytest.mark.asyncio
async def test_service_registry_stale_identity_and_log_redirection_are_rejected(tmp_path):
    from birdcode.runtime.services import ServiceStore, process_identity

    store = ServiceStore(tmp_path / "services")
    service = store.allocate("stale")
    status = {
        "id": service.id, "status": "running", "supervisor_pid": os.getpid(),
        "supervisor_identity": "wrong-birth", "stdout_log": str(tmp_path / "private.txt"),
    }
    store.write_status(service.id, status)
    assert store.get(service.id)["status"] == "unknown"
    assert not await store.stop(service.id, timeout=0.1)
    assert process_identity(os.getpid()) is not None
    assert not (service.directory / "stop.json").exists()
    (tmp_path / "private.txt").write_text("DUMMY_PRIVATE")
    with pytest.raises(ValueError):
        store.output(service.id)


@pytest.mark.asyncio
async def test_process_tools_respect_workspace_and_plan_mode(tmp_path):
    from birdcode.permissions import DangerousCommandDetector, PathSandbox, PermissionChecker, PermissionMode, RuleEngine
    from birdcode.runtime.process_tasks import ManagedProcessTask
    from birdcode.tools.base import ToolExecutionContext
    from birdcode.tools.process import ListParams, OutputParams, ProcessList, ProcessOutput, ProcessStop

    manager = ProcessTaskManager(SandboxExecutor(), services_root=tmp_path / "services")
    own = tmp_path / "project"
    own.mkdir()
    record = ManagedProcessTask(id="other", name="other", command="test", cwd=str(tmp_path / "other"), stdout="DUMMY_PRIVATE")
    manager._tasks[record.id] = record
    context = ToolExecutionContext(working_directory=str(own), sandbox_policy=SandboxPolicy.unrestricted(own).with_mode(SandboxMode.READ_ONLY))
    assert (await ProcessList(manager).execute_authorized(ListParams(), context)).output == "[]"
    assert (await ProcessOutput(manager).execute_authorized(OutputParams(process_id="other"), context)).is_error
    checker = PermissionChecker(
        detector=DangerousCommandDetector(), sandbox=PathSandbox(str(own)),
        rule_engine=RuleEngine(), mode=PermissionMode.PLAN,
    )
    assert checker.check(ProcessStop(manager), {"process_id": "other"}).effect == "deny"


@pytest.mark.asyncio
async def test_independent_service_survives_actual_controller_exit(tmp_path):
    import json

    project = Path(__file__).resolve().parents[1]
    root = tmp_path / "services"
    source = (
        "import asyncio,os,sys; "
        f"sys.path.insert(0,{str(project)!r}); "
        "from birdcode.runtime.process_tasks import ProcessTaskManager; "
        "from birdcode.sandbox import SandboxExecutor,SandboxPolicy; "
        f"m=ProcessTaskManager(SandboxExecutor(),services_root={str(root)!r}); "
        "async def start():\n"
        " r=await m.start_detached((sys.executable,'-I','-u','-c',\"import time; print('ACTUAL_EXIT_READY'); time.sleep(60)\"),"
        f"policy=SandboxPolicy.unrestricted({str(tmp_path)!r}),cwd={str(tmp_path)!r},env=dict(os.environ,DUMMY_SERVICE_SECRET='DUMMY_NOT_PERSISTED'));\n"
        " await m.shutdown(); print(r.id)\n"
        "asyncio.run(start())"
    )
    # Compound statements cannot follow a semicolon: start the async definition
    # on its own physical line.
    source = source.replace("; async def", "\nasync def")
    kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    result = await asyncio.to_thread(subprocess.run, (sys.executable, "-I", "-c", source), capture_output=True, timeout=40, **kwargs)
    assert result.returncode == 0, result.stderr
    service_id = result.stdout.decode().strip()
    manager = ProcessTaskManager(SandboxExecutor(), services_root=root)
    try:
        await eventually(lambda: "ACTUAL_EXIT_READY" in manager.service_output(service_id))
        assert manager.get_service(service_id)["status"] == "running"
        for path in root.rglob("*.json"):
            assert "DUMMY_NOT_PERSISTED" not in path.read_text(encoding="utf-8")
        assert json.loads((root / service_id / "status.json").read_text(encoding="utf-8"))["id"] == service_id
    finally:
        assert await manager.stop_service(service_id), manager.get_service(service_id)


@pytest.mark.skipif(sys.platform != "linux", reason="real Bubblewrap boundary")
@pytest.mark.asyncio
async def test_service_sandbox_keeps_controls_hidden_and_runtime_after_session_cleanup(tmp_path, monkeypatch):
    import json
    from birdcode.permissions import PermissionMode
    from birdcode.sandbox import BubblewrapBackend, SandboxConfig, SandboxManager

    backend = BubblewrapBackend()
    if not backend.probe().available:
        pytest.skip("requires working Bubblewrap")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    sandbox = SandboxManager(home, SandboxConfig(required=True), backend=backend)
    sandbox.initialize()
    manager = ProcessTaskManager(sandbox.executor)
    code = (
        "import json,os,pathlib,time; "
        "runtime=pathlib.Path(os.environ['TMPDIR']); "
        "(runtime/'persistent.txt').write_text('RUNTIME_OK'); "
        f"control=pathlib.Path({str(home / '.birdcode' / 'services')!r}); "
        "print(json.dumps({'runtime':str(runtime),'control_children':list(str(p) for p in control.glob('*'))}),flush=True); "
        f"\nwhile not pathlib.Path({str(home / 'inspect-siblings')!r}).exists(): time.sleep(0.02)\n"
        "print('FOREIGN_RUNTIMES='+json.dumps([p.name for p in runtime.parent.glob('*') if p != runtime]),flush=True)\n"
        "time.sleep(60)"
    )
    service = await manager.start_detached(
        (sys.executable, "-I", "-c", code), command="sandbox service", name="sandbox",
        policy=sandbox.policy_for(PermissionMode.DEFAULT), cwd=home, env=os.environ,
    )
    second = None
    try:
        await eventually(lambda: bool(manager.service_output(service.id)))
        printed = json.loads(manager.service_output(service.id).strip())
        assert printed["control_children"] == []
        assert (Path(printed["runtime"]) / "persistent.txt").read_text() == "RUNTIME_OK"
        second = await manager.start_detached(
            (sys.executable, "-I", "-c", "import time; time.sleep(60)"),
            policy=sandbox.policy_for(PermissionMode.DEFAULT), cwd=home, env=os.environ,
        )
        (home / "inspect-siblings").touch()
        await eventually(lambda: "FOREIGN_RUNTIMES=" in manager.service_output(service.id))
        assert "FOREIGN_RUNTIMES=[]" in manager.service_output(service.id)
        # Reopening this one authorized runtime must preserve a narrower deny.
        from dataclasses import replace
        from birdcode.runtime.services import service_policy

        hidden_file = service.run_directory / "private.txt"
        hidden_file.write_text("DUMMY_PRIVATE_RUNTIME")
        policy = service_policy(sandbox.policy_for(PermissionMode.DEFAULT), manager.services, service)
        policy = replace(policy, deny_read=policy.deny_read + (hidden_file,))
        read_denied_file = (
            "import pathlib\ntry:\n"
            f" print(repr(pathlib.Path({str(hidden_file)!r}).read_text()))\n"
            "except PermissionError:\n print('READ_DENIED')\n"
        )
        denied_probe = await sandbox.executor.run(
            (sys.executable, "-I", "-c", read_denied_file),
            policy=policy, cwd=home, env=os.environ, timeout=5,
        )
        assert denied_probe.returncode == 0, denied_probe.stderr
        assert denied_probe.stdout.strip() in {b"''", b"READ_DENIED"}
        probe = (
            "import pathlib; "
            f"print(list(pathlib.Path({str(manager.services.root)!r}).glob('*'))); "
            f"print(list(pathlib.Path({str(manager.services.runtime_root)!r}).glob('*')))"
        )
        result = await sandbox.executor.run(
            (sys.executable, "-I", "-c", probe), policy=sandbox.policy_for(PermissionMode.DEFAULT),
            cwd=home, env=os.environ, timeout=5,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == [b"[]", b"[]"]
        await manager.shutdown()
        session_directory = sandbox.session_tmp
        sandbox.close()
        assert not session_directory.exists()
        assert service.run_directory.exists()
        assert manager.get_service(service.id)["status"] == "running"
        assert await manager.stop_service(service.id)
    finally:
        if second is not None:
            await manager.stop_service(second.id)
        await manager.stop_service(service.id)
        sandbox.close()


@pytest.mark.asyncio
async def test_cancel_during_managed_start_adopts_and_stops_late_process(tmp_path):
    release = asyncio.Event()
    started = asyncio.Event()
    executor = SandboxExecutor()
    original = executor.start

    async def delayed(*args, **kwargs):
        started.set()
        await release.wait()
        return await original(*args, **kwargs)

    executor.start = delayed
    manager = ProcessTaskManager(executor, cancel_grace=0.05, cleanup_timeout=2)
    launching = asyncio.create_task(manager.start_managed(
        (sys.executable, "-I", "-c", "import time; time.sleep(60)"),
        command="late", name="late", policy=SandboxPolicy.unrestricted(tmp_path),
        cwd=tmp_path, env=os.environ,
    ))
    await started.wait()
    launching.cancel()
    with pytest.raises(asyncio.CancelledError):
        await launching
    record = manager.active_tasks[0]
    release.set()
    try:
        await eventually(lambda: record.status is ProcessTaskStatus.CANCELLED)
        assert manager.active_tasks == []
        assert record._process.returncode is not None
    finally:
        release.set()
        await manager.shutdown()


@pytest.mark.asyncio
async def test_service_cancelled_during_start_never_becomes_untracked(tmp_path, monkeypatch):
    import threading
    from birdcode.runtime.services import ServiceStartCancelled

    original = subprocess.Popen
    entered = threading.Event()
    release = threading.Event()

    def delayed(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr("birdcode.runtime.services.subprocess.Popen", delayed)
    manager = ProcessTaskManager(SandboxExecutor(), services_root=tmp_path / "services")
    launch = asyncio.create_task(manager.start_detached(
        (sys.executable, "-I", "-c", "import time; time.sleep(60)"),
        policy=SandboxPolicy.unrestricted(tmp_path), cwd=tmp_path, env=os.environ,
    ))
    try:
        await eventually(entered.is_set)
        launch.cancel()
        with pytest.raises(ServiceStartCancelled) as cancelled:
            await launch
        service_id = cancelled.value.service_id
        assert manager.services.stop_requested(service_id)
        release.set()
        await eventually(lambda: manager.get_service(service_id)["status"] == "cancelled", timeout=15)
    finally:
        release.set()
        await asyncio.gather(launch, return_exceptions=True)


@pytest.mark.asyncio
async def test_cancelled_output_watcher_still_cleans_owned_process(tmp_path):
    manager = ProcessTaskManager(SandboxExecutor(), cleanup_timeout=2)
    record = await manager.start_managed(
        (sys.executable, "-I", "-c", "import time; time.sleep(60)"),
        command="watcher", name="watcher", policy=SandboxPolicy.unrestricted(tmp_path),
        cwd=tmp_path, env=os.environ,
    )
    await asyncio.sleep(0.05)
    record._watcher.cancel()
    await asyncio.gather(record._watcher, return_exceptions=True)
    assert record.status is ProcessTaskStatus.CANCELLED
    assert manager.active_tasks == []
    assert record._process.returncode is not None


@pytest.mark.asyncio
async def test_escape_only_cancels_foreground_and_exit_cleans_managed(tmp_path):
    from types import SimpleNamespace

    from birdcode.line_terminal import LineTerminalRunner

    executor = SandboxExecutor()
    manager = ProcessTaskManager(executor, cancel_grace=0.05, cleanup_timeout=2, services_root=tmp_path / "services")
    policy = SandboxPolicy.unrestricted(tmp_path)
    command = (sys.executable, "-I", "-u", "-c", "import time; print('RUNNING'); time.sleep(60)")
    background = await manager.start_managed(command, command="background", name="background", policy=policy, cwd=tmp_path, env=os.environ)
    service = await manager.start_detached(command, policy=policy, cwd=tmp_path, env=os.environ)
    foreground = asyncio.create_task(executor.run(command, policy=policy, cwd=tmp_path, env=os.environ, timeout=None))
    try:
        await eventually(lambda: bool(background.stdout))
        await eventually(lambda: bool(manager.service_output(service.id)))
        await asyncio.sleep(0.1)
        ui = SimpleNamespace(
            agent=None, _turn_task=foreground, _active_tool_name="Bash", _cancel_turn_requested=False,
            _stop_tool_status=lambda: None, _set_run_state=lambda _: None,
            _append_transcript=lambda *_: None,
        )
        LineTerminalRunner._cancel_active_turn(ui)
        with pytest.raises(asyncio.CancelledError) as cancelled:
            await asyncio.wait_for(foreground, 3)
        assert cancelled.value.confirmed
        assert background.status is ProcessTaskStatus.RUNNING
        assert manager.get_service(service.id)["status"] == "running"
        assert await manager.shutdown() == []
        assert background.status is ProcessTaskStatus.CANCELLED
        assert manager.get_service(service.id)["status"] == "running"
    finally:
        if not foreground.done():
            foreground.cancel()
        await asyncio.gather(foreground, return_exceptions=True)
        await manager.shutdown()
        assert await manager.stop_service(service.id)


@pytest.mark.asyncio
async def test_unconfirmed_managed_cleanup_retains_session_directory(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock
    from birdcode.permissions import PermissionMode
    from birdcode.sandbox import SandboxConfig, SandboxManager

    sandbox = SandboxManager(tmp_path, SandboxConfig(enabled=False))
    sandbox.initialize(PermissionMode.BYPASS)
    manager = ProcessTaskManager(sandbox.executor, cancel_grace=0.02, cleanup_timeout=2)
    record = await manager.start_managed(
        (sys.executable, "-I", "-c", "import time; time.sleep(60)"),
        command="retain", name="retain", policy=sandbox.policy_for(PermissionMode.BYPASS),
        cwd=tmp_path, env=os.environ,
    )
    root = sandbox.session_tmp
    try:
        with monkeypatch.context() as patch:
            patch.setattr(manager, "_request_graceful_stop", lambda _: None)
            patch.setattr("birdcode.runtime.process_tasks.terminate_process_tree", AsyncMock(return_value=False))
            assert not await manager.cancel(record.id)
            sandbox.close()
            assert root.exists()
        assert await manager.shutdown() == []
        sandbox.close()
        assert not root.exists()
    finally:
        await manager.shutdown()
        sandbox.close()


@pytest.mark.skipif(sys.platform != "linux", reason="POSIX symlink/control anchor")
def test_service_store_rejects_replaced_root_symlink(tmp_path):
    from birdcode.runtime.services import ServiceStore
    store = ServiceStore(tmp_path / "services")
    service = store.allocate("test")
    store.write_status(service.id, {"id": service.id, "status": "completed"})
    store.root.rename(tmp_path / "old-services")
    store.root.symlink_to(tmp_path / "old-services", target_is_directory=True)
    with pytest.raises(OSError):
        store.get(service.id)


@pytest.mark.asyncio
async def test_output_drain_timeout_is_not_a_runtime_timeout(tmp_path, monkeypatch, fake_process_ownership):
    from birdcode.sandbox.executor import ProcessOutputDrainError
    from birdcode.sandbox.output_logs import OutputLogStore

    class Process:
        returncode = 0
        stdin = None
        def __init__(self):
            self.stdout = asyncio.StreamReader()
            self.stdout.feed_data(b"PARTIAL")
            self.stderr = asyncio.StreamReader()
            self.stderr.feed_eof()
        async def wait(self):
            return 0

    async def spawn(*_args, **_kwargs):
        return Process()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr("birdcode.sandbox.executor.IO_DRAIN_TIMEOUT", 0.02)
    capture = OutputLogStore().capture(tmp_path)
    with pytest.raises(ProcessOutputDrainError) as failed:
        from birdcode.sandbox.executor import run_process
        await run_process(("test",), cwd=tmp_path, env={}, timeout=5, output_logs=capture)
    assert not isinstance(failed.value, TimeoutError)
    assert not capture.complete
    assert Path(capture.paths["stdout"]).read_bytes() == b"PARTIAL"


@pytest.mark.asyncio
async def test_unconfirmed_foreground_cleanup_keeps_owner_and_management_record(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock
    from birdcode.sandbox.executor import ProcessCancellationError

    executor = SandboxExecutor()
    manager = ProcessTaskManager(executor, cancel_grace=0.02, cleanup_timeout=2, services_root=tmp_path / "services")
    running = asyncio.create_task(executor.run(
        (sys.executable, "-I", "-u", "-c", "import time; print('STARTED'); time.sleep(60)"),
        policy=SandboxPolicy.unrestricted(tmp_path), cwd=tmp_path, env=os.environ, timeout=None,
    ))
    try:
        await asyncio.sleep(0.1)
        with monkeypatch.context() as patch:
            patch.setattr("birdcode.sandbox.executor.terminate_process_tree", AsyncMock(return_value=False))
            patch.setattr("birdcode.runtime.process_tasks.terminate_process_tree", AsyncMock(return_value=False))
            patch.setattr(manager, "_request_graceful_stop", lambda _: None)
            running.cancel()
            with pytest.raises(ProcessCancellationError) as cancelled:
                await running
            assert not cancelled.value.confirmed
            record = manager.get(cancelled.value.task_id)
            assert record in manager.active_tasks
            assert record._process is cancelled.value.owned_process.process
            assert record._process_tree_handle == cancelled.value.owned_process.process_tree_handle
            assert record.cleanup_error
            await asyncio.sleep(0.03)
        assert await manager.shutdown() == []
        assert record.status is ProcessTaskStatus.CANCELLED
    finally:
        if not running.done():
            running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        await manager.shutdown()
