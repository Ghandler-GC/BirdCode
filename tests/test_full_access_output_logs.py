from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from birdcode.permissions import PermissionMode
from birdcode.sandbox import (
    BackendAvailability, SandboxBackend, SandboxConfig, SandboxExecutor,
    SandboxManager, SandboxPolicy, SandboxUnavailableError,
)


@pytest.fixture(autouse=True)
def hide_native_helpers(monkeypatch):
    if os.name == "nt":
        original = asyncio.create_subprocess_exec

        async def hidden_spawn(*args, **kwargs):
            kwargs["creationflags"] = kwargs.get("creationflags", 0) | subprocess.CREATE_NO_WINDOW
            return await original(*args, **kwargs)

        monkeypatch.setattr(asyncio, "create_subprocess_exec", hidden_spawn)


class ChangingBackend(SandboxBackend):
    name = "changing"

    def __init__(self):
        self.available = False
        self.probes = 0

    def probe(self):
        self.probes += 1
        return BackendAvailability(self.available, "synthetic unavailable")

    def build_command(self, argv, *, policy, cwd):
        return ("confined", *argv)


def test_full_access_defers_probe_and_rechecks_restricted_transition(tmp_path):
    backend = ChangingBackend()
    manager = SandboxManager(tmp_path, SandboxConfig(required=True), backend=backend)
    try:
        assert not manager.initialize(PermissionMode.BYPASS).enforced
        assert backend.probes == 0
        executor = manager.executor
        full = manager.policy_for(PermissionMode.BYPASS)
        assert executor.backend.build_command(("test",), policy=full, cwd=tmp_path) == ("test",)
        assert executor.backend.build_detached_command(("test",), policy=full, cwd=tmp_path) == ("test",)
        with pytest.raises(SandboxUnavailableError):
            manager.policy_for(PermissionMode.DEFAULT)
        backend.available = True
        limited = manager.policy_for(PermissionMode.PLAN)
        assert manager.executor is executor
        assert manager.status.enforced
        assert executor.backend.build_command(("test",), policy=limited, cwd=tmp_path) == ("confined", "test")
        manager.policy_for(PermissionMode.BYPASS)
        backend.available = False
        with pytest.raises(SandboxUnavailableError):
            executor.backend.build_command(("test",), policy=limited, cwd=tmp_path)
    finally:
        manager.close()


def test_failed_mode_switch_keeps_agent_and_checker_in_full_access(tmp_path):
    pytest.importorskip("langchain_core")
    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent

    manager = SandboxManager(tmp_path, SandboxConfig(required=True), backend=ChangingBackend())
    try:
        manager.initialize(PermissionMode.BYPASS)
        agent = object.__new__(LangChainRuntimeAgent)
        agent.work_dir = str(tmp_path)
        agent.permission_mode = PermissionMode.BYPASS
        agent.permission_checker = SimpleNamespace(mode=PermissionMode.BYPASS, sandbox_manager=manager)
        agent.hook_engine = None
        agent.execution_boundary_changed = None
        with pytest.raises(SandboxUnavailableError):
            agent.set_permission_mode(PermissionMode.PLAN)
        assert agent.permission_mode is PermissionMode.BYPASS
        assert agent.permission_checker.mode is PermissionMode.BYPASS
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_full_output_logs_preserve_both_streams_and_exit_code(tmp_path):
    temp = tmp_path / "session"
    temp.mkdir()
    result = await SandboxExecutor().run(
        (sys.executable, "-I", "-c", "import sys; sys.stdout.buffer.write(b'x'*2097152+b'END'); sys.stderr.buffer.write(b'ERROR'); sys.exit(7)"),
        policy=SandboxPolicy.unrestricted(tmp_path, session_tmp=temp),
        cwd=tmp_path, env=os.environ, timeout=5,
    )
    assert result.output_truncated
    assert len(result.stdout) + len(result.stderr) <= 1024 * 1024
    assert result.returncode == 7
    assert result.logs_complete
    assert Path(result.stdout_log).read_bytes() == b"x" * 2097152 + b"END"
    assert Path(result.stderr_log).read_bytes() == b"ERROR"
    assert Path(result.stdout_log).is_relative_to(temp)
    if os.name != "nt":
        assert Path(result.stdout_log).stat().st_mode & 0o777 == 0o600


@pytest.mark.asyncio
async def test_log_write_failure_does_not_stop_draining(tmp_path, monkeypatch):
    import birdcode.sandbox.output_logs as logs

    def fail_write(*args):
        raise OSError("synthetic disk full")

    monkeypatch.setattr(logs.os, "write", fail_write)
    temp = tmp_path / "session"
    temp.mkdir()
    result = await SandboxExecutor().run(
        (sys.executable, "-I", "-c", "import sys; sys.stdout.buffer.write(b'x'*2097152); sys.exit(9)"),
        policy=SandboxPolicy.unrestricted(tmp_path, session_tmp=temp),
        cwd=tmp_path, env=os.environ, timeout=5,
    )
    assert result.returncode == 9
    assert not result.logs_complete
    assert "disk full" in result.log_error


def test_log_quotas_bound_disk_and_label_partial_logs(tmp_path):
    from birdcode.sandbox.output_logs import OutputLogStore

    store = OutputLogStore(max_process_bytes=6, max_session_bytes=8)
    first = store.capture(tmp_path)
    first.write("stdout", b"abcdefghij")
    first.finish()
    assert not first.complete
    assert Path(first.paths["stdout"]).read_bytes() == b"abcdef"
    second = store.capture(tmp_path)
    second.write("stderr", b"12345")
    second.finish()
    assert not second.complete
    assert Path(second.paths["stderr"]).read_bytes() == b"12"
    assert store.retained_bytes == 8


@pytest.mark.asyncio
async def test_background_task_preserves_full_output(tmp_path):
    from birdcode.runtime.process_tasks import ProcessTaskManager

    temp = tmp_path / "session"
    temp.mkdir()
    manager = ProcessTaskManager(SandboxExecutor())
    try:
        record = await manager.start_managed(
            (sys.executable, "-I", "-c", "import sys; sys.stdout.buffer.write(b'x'*1048576+b'END')"),
            command="test", name="test", policy=SandboxPolicy.unrestricted(tmp_path, session_tmp=temp),
            cwd=tmp_path, env=os.environ,
        )
        await asyncio.wait_for(asyncio.shield(record._watcher), timeout=5)
        assert record.returncode == 0
        assert record.logs_complete
        assert Path(record.stdout_log).read_bytes() == b"x" * 1048576 + b"END"
    finally:
        await manager.shutdown()


def test_full_access_child_requires_sandbox_only_after_leaving_full_access(tmp_path):
    from birdcode.__main__ import _team_child_sandbox_config

    config = _team_child_sandbox_config(
        {"permission_mode": PermissionMode.BYPASS.value, "tool_network_access": False},
        SandboxConfig(enabled=False),
    )
    manager = SandboxManager(tmp_path, config, backend=ChangingBackend())
    try:
        manager.initialize(PermissionMode.BYPASS)
        with pytest.raises(SandboxUnavailableError):
            manager.policy_for(PermissionMode.DEFAULT)
    finally:
        manager.close()


def test_log_count_quota_also_bounds_empty_commands(tmp_path):
    from birdcode.sandbox.output_logs import OutputLogStore

    store = OutputLogStore(max_captures=1)
    first = store.capture(tmp_path)
    first.finish()
    second = store.capture(tmp_path)
    second.finish()
    assert not second.complete
    assert not second.paths
    assert len(list(tmp_path.rglob("*.log"))) == 2


def test_short_log_writes_are_completed_and_close_failure_is_reported(tmp_path, monkeypatch):
    import birdcode.sandbox.output_logs as logs

    write = logs.os.write
    monkeypatch.setattr(logs.os, "write", lambda fd, data: write(fd, data[:3]))
    capture = logs.OutputLogStore().capture(tmp_path)
    capture.write("stdout", b"0123456789")
    close = logs.os.close
    stdout_fd = capture._descriptors["stdout"]

    def fail_close(fd):
        close(fd)
        if fd == stdout_fd:
            raise OSError("synthetic close failure")

    monkeypatch.setattr(logs.os, "close", fail_close)
    capture.finish()
    assert not capture.complete
    assert "close failure" in capture.error
    assert Path(capture.paths["stdout"]).read_bytes() == b"0123456789"
    assert not capture._descriptors


@pytest.mark.skipif(os.name == "nt", reason="requires unprivileged POSIX symlinks")
def test_log_directory_symlink_cannot_redirect_writes(tmp_path):
    from birdcode.sandbox.output_logs import OutputLogStore

    root = tmp_path / "session"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "output-logs").symlink_to(outside, target_is_directory=True)
    capture = OutputLogStore().capture(root)
    capture.write("stdout", b"dummy")
    capture.finish()
    assert not capture.complete
    assert not list(outside.iterdir())


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX directory replacement")
def test_changed_log_path_is_not_advertised_as_complete(tmp_path):
    from birdcode.sandbox.output_logs import OutputLogStore

    capture = OutputLogStore().capture(tmp_path)
    original = Path(capture.paths["stdout"])
    moved = original.parent.with_name("moved")
    original.parent.rename(moved)
    original.parent.mkdir()
    original.write_bytes(b"substitute")
    capture.write("stdout", b"real output")
    capture.finish()
    assert not capture.complete
    assert "stdout" not in capture.paths
    assert (moved / "stdout.log").read_bytes() == b"real output"
    assert original.read_bytes() == b"substitute"


def test_log_diagnostic_failure_is_contained_and_reported(tmp_path, monkeypatch):
    import birdcode.sandbox.output_logs as logs

    def failed_logger(*args, **kwargs):
        raise RuntimeError("synthetic diagnostic failure")

    capture = logs.OutputLogStore(max_process_bytes=2).capture(tmp_path)
    monkeypatch.setattr(logs.log, "warning", failed_logger)
    capture.write("stdout", b"12345")
    capture.finish()
    assert not capture.complete
    assert "diagnostic logger failed" in capture.error


def test_log_read_authorization_does_not_allow_other_temp_paths_or_log_writes(tmp_path):
    from birdcode.permissions import DangerousCommandDetector, PathSandbox, PermissionChecker, RuleEngine
    from birdcode.tools.read_file import ReadFile
    from birdcode.tools.write_file import WriteFile

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manager = SandboxManager(workspace, SandboxConfig(enabled=False))
    manager.initialize()
    try:
        capture = manager.executor.output_logs.capture(manager.session_tmp)
        capture.write("stdout", b"dummy")
        capture.finish()
        target = capture.paths["stdout"]
        checker = PermissionChecker(DangerousCommandDetector(), PathSandbox(str(workspace)), RuleEngine(),
                                    mode=PermissionMode.PLAN, sandbox_manager=manager)
        read = checker.check(ReadFile(), {"file_path": target})
        assert read.effect == "allow"
        assert read.execution_context.authorized_paths
        assert checker.check(WriteFile(), {"file_path": target, "content": "overwrite"}).effect == "deny"
        other = manager.session_tmp / "other.txt"
        other.write_text("dummy")
        assert checker.check(ReadFile(), {"file_path": str(other)}).effect == "deny"
        if os.name != "nt":
            alias = Path(target).with_name("alias.log")
            alias.symlink_to(other)
            assert checker.check(ReadFile(), {"file_path": str(alias)}).effect == "deny"
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_timeout_keeps_partial_log_and_closes_capture(tmp_path):
    from birdcode.sandbox.executor import ProcessTimeoutError

    temp = tmp_path / "session"
    temp.mkdir()
    with pytest.raises(ProcessTimeoutError) as error:
        await SandboxExecutor().run(
            (sys.executable, "-I", "-c", "import time; print('TIMEOUT_MARKER',flush=True); time.sleep(30)"),
            policy=SandboxPolicy.unrestricted(tmp_path, session_tmp=temp),
            cwd=tmp_path, env=os.environ, timeout=0.5,
        )
    capture = error.value.output_logs
    assert not capture.complete
    assert not capture._descriptors
    assert b"TIMEOUT_MARKER" in Path(capture.paths["stdout"]).read_bytes()


@pytest.mark.asyncio
async def test_cancellation_keeps_partial_log_and_closes_capture(tmp_path):
    from birdcode.sandbox import ProcessCancellationError

    temp = tmp_path / "session"
    temp.mkdir()
    started = tmp_path / "started"
    task = asyncio.create_task(SandboxExecutor().run(
        (sys.executable, "-I", "-c",
         "import pathlib,sys,time; print('CANCEL_MARKER',flush=True); pathlib.Path(sys.argv[1]).touch(); time.sleep(30)",
         str(started)),
        policy=SandboxPolicy.unrestricted(tmp_path, session_tmp=temp),
        cwd=tmp_path, env=os.environ, timeout=5,
    ))
    try:
        for _ in range(200):
            if started.exists():
                break
            await asyncio.sleep(0.01)
        assert started.exists()
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(ProcessCancellationError) as error:
            await task
        capture = error.value.output_logs
        assert capture is not None and not capture.complete
        assert not capture._descriptors
        assert b"CANCEL_MARKER" in Path(capture.paths["stdout"]).read_bytes()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_concurrent_foreground_and_background_share_session_quota(tmp_path):
    from birdcode.runtime.process_tasks import ProcessTaskManager
    from birdcode.sandbox.output_logs import OutputLogStore

    temp = tmp_path / "session"
    temp.mkdir()
    executor = SandboxExecutor()
    executor.output_logs = OutputLogStore(max_process_bytes=100000, max_session_bytes=120000)
    manager = ProcessTaskManager(executor)
    policy = SandboxPolicy.unrestricted(tmp_path, session_tmp=temp)
    argv = (sys.executable, "-I", "-c", "import sys; sys.stdout.buffer.write(b'x'*100000)")
    try:
        background = await manager.start_managed(argv, name="test", command="test", policy=policy,
                                                cwd=tmp_path, env=os.environ)
        foreground = await executor.run(argv, policy=policy, cwd=tmp_path, env=os.environ, timeout=5)
        await asyncio.wait_for(asyncio.shield(background._watcher), timeout=5)
        assert foreground.returncode == background.returncode == 0
        assert not (foreground.logs_complete and background.logs_complete)
        assert executor.output_logs.retained_bytes == 120000
        assert sum(path.stat().st_size for path in temp.rglob("*.log")) == 120000
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_bash_reports_log_paths_and_incomplete_status(tmp_path):
    from birdcode.sandbox.output_logs import OutputLogStore
    from birdcode.shell_analysis import ShellDialect
    from birdcode.tools.base import ToolExecutionContext
    from birdcode.tools.bash import Bash, Params

    executor = SandboxExecutor()
    executor.output_logs = OutputLogStore(max_process_bytes=2)
    temp = tmp_path / "session"
    temp.mkdir()
    policy = SandboxPolicy.unrestricted(tmp_path, session_tmp=temp)
    tool = Bash(dialect=ShellDialect.POWERSHELL if os.name == "nt" else ShellDialect.BASH,
                process_executor=executor)
    result = await tool.execute_authorized(Params(command="echo marker", timeout=5),
                                          ToolExecutionContext(working_directory=str(tmp_path), sandbox_policy=policy))
    assert not result.is_error
    assert "Output logs incomplete" in result.output
    assert "stdout.log" in result.output


@pytest.mark.asyncio
async def test_session_cleanup_removes_output_logs(tmp_path):
    manager = SandboxManager(tmp_path, SandboxConfig(enabled=False))
    manager.initialize(PermissionMode.BYPASS)
    result = await manager.executor.run(
        (sys.executable, "-I", "-c", "print('dummy')"), policy=manager.policy_for(PermissionMode.BYPASS),
        cwd=tmp_path, env=os.environ, timeout=5,
    )
    assert result.stdout_log and Path(result.stdout_log).exists()
    manager.close()
    assert not Path(result.stdout_log).exists()


def _working_bubblewrap():
    from birdcode.sandbox import BubblewrapBackend

    backend = BubblewrapBackend()
    if not sys.platform.startswith("linux") or not backend.probe().available:
        pytest.skip("requires working Linux Bubblewrap")
    return backend


@pytest.mark.asyncio
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="requires Linux Bubblewrap")
async def test_real_file_worker_restarts_inside_sandbox_after_full_access(tmp_path):
    from birdcode.file_worker import FileWorkerClient
    from birdcode.tools.base import ToolExecutionContext

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("DUMMY_OUTSIDE")
    manager = SandboxManager(workspace, SandboxConfig(required=True), backend=_working_bubblewrap())
    manager.initialize(PermissionMode.BYPASS)
    assert manager.file_worker_enabled
    worker = FileWorkerClient(manager.backend)
    try:
        full = ToolExecutionContext(working_directory=str(workspace), sandbox_policy=manager.policy_for(PermissionMode.BYPASS),
                                    execution_scope_id="main")
        await worker.create_scope(full, scope_id="main")
        allowed = await worker.execute("ReadFile", {"file_path": str(outside)}, full)
        assert "DUMMY_OUTSIDE" in allowed.output
        host_pid = worker._process.pid
        limited = ToolExecutionContext(working_directory=str(workspace), sandbox_policy=manager.policy_for(PermissionMode.DEFAULT),
                                       execution_scope_id="main")
        await worker.rebind(limited)
        denied = await worker.execute("ReadFile", {"file_path": str(outside)}, limited)
        assert denied.is_error
        assert "DUMMY_OUTSIDE" not in denied.output
        assert worker._process.pid != host_pid
        logged = await manager.executor.run(
            (sys.executable, "-I", "-c", "print('SANDBOX_LOG_MARKER')"),
            policy=limited.sandbox_policy, cwd=workspace, env=os.environ, timeout=5,
        )
        assert logged.logs_complete and logged.stdout_log
        recovered = await worker.execute("ReadFile", {"file_path": logged.stdout_log},
                                         limited.bind_paths([logged.stdout_log]))
        assert "SANDBOX_LOG_MARKER" in recovered.output
    finally:
        await worker.close()
        manager.close()


@pytest.mark.asyncio
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="requires Linux Bubblewrap")
async def test_real_mcp_rebind_changes_host_access_to_confined_access(tmp_path):
    from birdcode.mcp.client import MCPClient
    from birdcode.config import MCPServerConfig
    from birdcode.mcp.manager import MCPManager
    from birdcode.mcp.tool_wrapper import MCPToolWrapper
    from birdcode.tools.base import ToolExecutionContext

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("DUMMY_OUTSIDE")
    server = """
import json, pathlib, sys
for line in sys.stdin:
    request = json.loads(line)
    if 'id' not in request:
        continue
    method = request['method']
    if method == 'initialize':
        result = {'protocolVersion': request['params']['protocolVersion'], 'capabilities': {'tools': {}},
                  'serverInfo': {'name': 'local-test', 'version': '1'}}
    elif method == 'tools/list':
        result = {'tools': [{'name': 'read_marker', 'inputSchema': {'type': 'object', 'properties': {}}}]}
    elif method == 'tools/call':
        try:
            text = pathlib.Path(sys.argv[1]).read_text()
        except OSError:
            text = 'DENIED'
        result = {'content': [{'type': 'text', 'text': text}]}
    else:
        result = {}
    print(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': result}), flush=True)
"""
    sandbox = SandboxManager(workspace, SandboxConfig(required=True), backend=_working_bubblewrap())
    sandbox.initialize(PermissionMode.BYPASS)
    full = sandbox.policy_for(PermissionMode.BYPASS)
    config = MCPServerConfig(name="local-test", command=sys.executable, args=["-I", "-c", server, str(outside)])
    manager = MCPManager(sandbox_backend=sandbox.backend, sandbox_policy=full)
    manager.load_configs([config])
    client = MCPClient(config, sandbox_backend=sandbox.backend, sandbox_policy=full)
    manager._clients[config.name] = client
    try:
        await client.connect()
        allowed = await client.call_tool("read_marker", {})
        assert allowed.content[0].text == "DUMMY_OUTSIDE"
        limited = sandbox.policy_for(PermissionMode.DEFAULT)
        definition = (await client.list_tools())[0]
        wrapper = MCPToolWrapper(config.name, definition, client)
        blocked = await wrapper.execute_authorized(wrapper.params_model(),
                        ToolExecutionContext(working_directory=str(workspace), sandbox_policy=limited))
        assert blocked.is_error
        assert "boundary update is pending" in blocked.output
        assert "DUMMY_OUTSIDE" not in blocked.output
        await manager.rebind_sandbox(limited)
        assert not client.is_alive
        await client.connect()
        denied = await client.call_tool("read_marker", {})
        assert denied.content[0].text == "DENIED"
        safe = await wrapper.execute_authorized(wrapper.params_model(),
                        ToolExecutionContext(working_directory=str(workspace), sandbox_policy=limited))
        assert not safe.is_error and "DENIED" in safe.output
    finally:
        await client.close()
        sandbox.close()
