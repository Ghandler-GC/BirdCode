from __future__ import annotations

import json
import asyncio
import os
import platform
import sys
from pathlib import Path

import pytest
from birdcode.permissions import (
    DangerousCommandDetector, PathSandbox, PermissionChecker, PermissionMode, RuleEngine,
)
from birdcode.sandbox import BubblewrapBackend, SandboxConfig, SandboxExecutor, SandboxManager, SandboxPolicy
from birdcode.teams.child_launch import prepare_team_child_launch
from birdcode.teams.pane_launcher import PaneLaunchError, load_launch_spec
from birdcode.tools import ToolRegistry
from birdcode.tools.read_file import ReadFile


@pytest.fixture(autouse=True)
def _hide_native_console_helpers(monkeypatch):
    if os.name == "nt":
        import subprocess
        original = asyncio.create_subprocess_exec
        async def hidden_spawn(*args, **kwargs):
            kwargs["creationflags"] = kwargs.get("creationflags", 0) | subprocess.CREATE_NO_WINDOW
            return await original(*args, **kwargs)
        monkeypatch.setattr(asyncio, "create_subprocess_exec", hidden_spawn)


def _bubblewrap() -> BubblewrapBackend:
    backend = BubblewrapBackend()
    if platform.system() != "Linux" or not backend.probe().available:
        pytest.skip("requires working Bubblewrap")
    return backend


def _launch(manager, root: Path):
    for name in ("parent", "child", "team"):
        (root / name).mkdir(exist_ok=True)
    return prepare_team_child_launch(
        sandbox_manager=manager, parent_mode=PermissionMode.DEFAULT,
        requested_mode=PermissionMode.DEFAULT, worktree_path=root / "child",
        team_dir=root / "team", parent_project_root=root / "parent", team_name="test",
        teammate_name="worker", agent_id="test-id", agent_type="general",
        provider_name="test", provider_protocol="openai", model="test", prompt="test",
        api_key="DUMMY_REVIEW_KEY",
    )


@pytest.mark.asyncio
async def test_launch_control_is_hidden_even_when_home_is_inside_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    manager = SandboxManager(tmp_path, SandboxConfig(required=True), backend=_bubblewrap())
    manager.initialize()
    try:
        launch = _launch(manager, tmp_path)
        launch.ready_path.write_text("synthetic ready")
        code = "import pathlib,sys; [print(pathlib.Path(p).exists()) for p in sys.argv[1:]]"
        result = await manager.executor.run(
            (sys.executable, "-I", "-c", code, str(launch.spec_path), str(launch.ready_path)),
            policy=manager.policy_for(PermissionMode.DEFAULT), cwd=tmp_path,
            env={"PATH": "/usr/bin:/bin"}, timeout=5,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == [b"False", b"False"]
        assert launch.spec_path.parent != manager.session_tmp
    finally:
        manager.close()


@pytest.mark.skipif(os.name != "posix", reason="pane launch control requires POSIX ownership")
def test_launcher_rejects_arbitrary_host_command(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    manager = SandboxManager(tmp_path, SandboxConfig(enabled=False))
    manager.initialize()
    try:
        # Create the normal spec through an enforced test backend.
        class Enforced:
            name = "test"
            enforced = True
            def probe(self):
                from birdcode.sandbox import BackendAvailability
                return BackendAvailability(True)
            def build_command(self, argv, **kwargs):
                return tuple(argv)
        manager.config = SandboxConfig(enabled=True, required=True)
        manager._candidate_backend = Enforced()
        manager._restricted_ready = False
        launch = _launch(manager, tmp_path)
        payload = json.loads(launch.spec_path.read_text())
        payload["argv"] = [sys.executable, "-c", "pass"]
        launch.spec_path.write_text(json.dumps(payload))
        with pytest.raises(PaneLaunchError, match="entrypoint"):
            load_launch_spec(launch.spec_path)
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_approved_symlink_target_cannot_change(tmp_path):
    pytest.importorskip("langchain_core")
    from langchain_core.messages import AIMessage
    from birdcode.langgraph_runtime.tools import BirdCodeSecureToolNode
    allowed = tmp_path / ".env.allowed"
    other = tmp_path / ".env.other"
    allowed.write_text("DUMMY_ALLOWED")
    other.write_text("DUMMY_OTHER")
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(allowed)
    except OSError:
        pytest.skip("symlinks unavailable")
    checker = PermissionChecker(DangerousCommandDetector(), PathSandbox(str(tmp_path)), RuleEngine())
    registry = ToolRegistry()
    registry.register(ReadFile())
    async def approve(request):
        assert str(allowed) in request.description
        alias.unlink()
        alias.symlink_to(other)
        return "allow"
    node = BirdCodeSecureToolNode(registry, permission_checker=checker, approval_handler=approve)
    update = await node({"messages": [AIMessage(content="", tool_calls=[
        {"id": "r", "name": "ReadFile", "args": {"file_path": str(alias)}}
    ])]})
    assert update["messages"][0].status == "error"
    assert "DUMMY_OTHER" not in update["messages"][0].content


@pytest.mark.asyncio
async def test_opened_file_must_match_authorized_identity(tmp_path, monkeypatch):
    import birdcode.file_access as access
    from birdcode.tools.read_file import Params
    target = tmp_path / ".env.allowed"
    replacement = tmp_path / "replacement"
    target.write_text("DUMMY_ALLOWED")
    replacement.write_text("DUMMY_OTHER")
    tool = ReadFile()
    checker = PermissionChecker(DangerousCommandDetector(), PathSandbox(str(tmp_path)), RuleEngine())
    context = checker.check(tool, {"file_path": str(target)}).execution_context
    original = access._open_target
    def replace_on_open(path, **kwargs):
        os.replace(replacement, target)
        return original(path, **kwargs)
    monkeypatch.setattr(access, "_open_target", replace_on_open)
    result = await tool.execute_authorized(Params(file_path=str(target)), context)
    assert result.is_error
    assert "DUMMY_OTHER" not in result.output


def test_approval_binding_survives_checkpoint_roundtrip(tmp_path):
    pytest.importorskip("langchain_core")
    from birdcode.langgraph_runtime.tools import _serialize_execution_context, _deserialize_execution_context
    target = tmp_path / ".env.allowed"
    target.write_text("DUMMY_ALLOWED")
    tool = ReadFile()
    checker = PermissionChecker(DangerousCommandDetector(), PathSandbox(str(tmp_path)), RuleEngine())
    context = checker.check(tool, {"file_path": str(target)}).execution_context
    restored = _deserialize_execution_context(_serialize_execution_context(context))
    replacement = tmp_path / "replacement"
    replacement.write_text("DUMMY_OTHER")
    os.replace(replacement, target)
    assert checker.recheck(tool, {"file_path": str(target)}, restored).effect == "deny"


@pytest.mark.asyncio
async def test_worker_keeps_binding_after_execution_scope_initialization(tmp_path):
    backend = _bubblewrap()
    from langchain_core.messages import AIMessage
    from birdcode.langgraph_runtime.tools import BirdCodeSecureToolNode
    from birdcode.file_worker import FileWorkerClient
    target = tmp_path / ".env.allowed"
    other = tmp_path / ".env.other"
    target.write_text("DUMMY_ALLOWED")
    other.write_text("DUMMY_OTHER")
    alias = tmp_path / "alias"
    alias.symlink_to(target)
    manager = SandboxManager(tmp_path, SandboxConfig(required=True), backend=backend)
    manager.initialize()
    worker = FileWorkerClient(manager.backend)
    try:
        checker = PermissionChecker(DangerousCommandDetector(), PathSandbox(str(tmp_path)),
                                    RuleEngine(), sandbox_manager=manager)
        registry = ToolRegistry()
        registry.register(ReadFile(file_worker=worker))
        async def initialize(tool, context):
            await worker.create_scope("main", context)
            alias.unlink()
            alias.symlink_to(other)
        node = BirdCodeSecureToolNode(registry, permission_checker=checker,
                                    approval_handler=lambda request: "allow",
                                    execution_scope_id="main", execution_scope_initializer=initialize)
        update = await node({"messages": [AIMessage(content="", tool_calls=[
            {"id": "r", "name": "ReadFile", "args": {"file_path": str(alias)}}
        ])]})
        assert update["messages"][0].status == "error"
        assert "DUMMY_OTHER" not in update["messages"][0].content
    finally:
        await worker.close()
        manager.close()


def test_recheck_rejects_replaced_approved_file(tmp_path):
    target = tmp_path / ".env.allowed"
    target.write_text("DUMMY_ALLOWED")
    replacement = tmp_path / "replacement"
    replacement.write_text("DUMMY_OTHER")
    tool = ReadFile()
    checker = PermissionChecker(DangerousCommandDetector(), PathSandbox(str(tmp_path)), RuleEngine())
    context = checker.check(tool, {"file_path": str(target)}).execution_context
    os.replace(replacement, target)
    assert checker.recheck(tool, {"file_path": str(target)}, context).effect == "deny"


def test_retired_inherited_backend_fails_closed(tmp_path):
    from birdcode.sandbox import InheritedSandboxBackend
    backend = InheritedSandboxBackend()
    assert not backend.enforced
    assert not backend.probe().available
    with pytest.raises(RuntimeError, match="cannot isolate"):
        backend.build_command(("echo", "test"), policy=SandboxPolicy.unrestricted(tmp_path,
                              session_tmp=tmp_path / "temp"), cwd=tmp_path)


@pytest.mark.asyncio
async def test_frontground_output_is_capped_without_losing_exit_status(tmp_path):
    from birdcode.sandbox.executor import MAX_PROCESS_OUTPUT_BYTES
    result = await SandboxExecutor().run(
        (sys.executable, "-I", "-c", "import sys; sys.stdout.buffer.write(b'x'*2097152); sys.exit(3)"),
        policy=SandboxPolicy.unrestricted(tmp_path, session_tmp=tmp_path / "temp"),
        cwd=tmp_path, env=os.environ, timeout=5,
    )
    assert result.returncode == 3
    assert len(result.stdout) <= MAX_PROCESS_OUTPUT_BYTES
    assert result.output_truncated is True


@pytest.mark.asyncio
async def test_activity_failure_keeps_draining_output(tmp_path):
    calls = []
    def fail_activity(message):
        calls.append(message)
        raise RuntimeError("synthetic activity failure")
    result = await SandboxExecutor().run(
        (sys.executable, "-I", "-c", "import sys,time; print('ready',flush=True); time.sleep(0.05); sys.stdout.buffer.write(b'x'*1048576)"),
        policy=SandboxPolicy.unrestricted(tmp_path, session_tmp=tmp_path / "temp"),
        cwd=tmp_path, env=os.environ, timeout=3, activity_callback=fail_activity,
    )
    assert result.returncode == 0
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_managed_activity_failure_keeps_draining_output(tmp_path):
    from birdcode.runtime.process_tasks import ProcessTaskManager, ProcessTaskStatus
    manager = ProcessTaskManager(SandboxExecutor())
    calls = []
    def callback(message):
        calls.append(message)
        raise RuntimeError("synthetic activity failure")
    try:
        record = await manager.start_managed(
            (sys.executable, "-I", "-c", "import sys,time; print('ready',flush=True); time.sleep(0.05); sys.stdout.buffer.write(b'x'*1048576)"),
            command="synthetic output", name="test", cwd=tmp_path, env=os.environ,
            policy=SandboxPolicy.unrestricted(tmp_path, session_tmp=tmp_path / "temp"),
            activity_callback=callback,
        )
        await asyncio.wait_for(asyncio.shield(record._watcher), timeout=3)
        assert record.status is ProcessTaskStatus.COMPLETED
        assert len(record.stdout.encode()) <= manager.max_output_bytes
        assert len(calls) == 1
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_team_tool_cannot_observe_controller_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "DUMMY_REVIEW_KEY")
    manager = SandboxManager(tmp_path, SandboxConfig(required=True), backend=_bubblewrap())
    manager.initialize()
    try:
        launch = _launch(manager, tmp_path)
        payload = json.loads(launch.spec_path.read_text())
        assert "BIRDCODE_INHERITED_SANDBOX" not in payload["env"]
        assert payload["argv"][-1] == "--internal-team-child"
        code = (
            "import pathlib; needle=b'OPENAI_API_KEY=DUMMY_REVIEW_KEY'; "
            "print(any(needle in p.read_bytes() for p in pathlib.Path('/proc').glob('[0-9]*/environ')))"
        )
        import subprocess
        controller = (
            "import asyncio,sys; from pathlib import Path; "
            "from birdcode.__main__ import _team_child_sandbox_config; "
            "from birdcode.sandbox import SandboxConfig,SandboxManager; "
            "from birdcode.permissions import PermissionMode; "
            "c=_team_child_sandbox_config({'permission_mode':'default','tool_network_access':False},SandboxConfig(enabled=False)); "
            "m=SandboxManager(Path.cwd(),c); assert m.initialize().enforced; "
            "r=asyncio.run(m.executor.run((sys.executable,'-I','-c',sys.argv[1]),policy=m.policy_for(PermissionMode.DEFAULT),cwd=Path.cwd(),env={'PATH':'/usr/bin:/bin'},timeout=5)); "
            "print(r.stdout.decode().strip()); print(r.stderr.decode().strip(),file=sys.stderr); m.close(); sys.exit(r.returncode)"
        )
        result = subprocess.run((sys.executable, "-I", "-c", controller, code),
                                cwd=tmp_path, env=dict(os.environ), capture_output=True, timeout=10)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == b"False"
    finally:
        manager.close()
