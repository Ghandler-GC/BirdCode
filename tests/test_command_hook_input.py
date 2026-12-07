from __future__ import annotations

import asyncio
import json
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from birdcode.hooks import Action, Hook, HookConfigError, HookContext, HookEngine, load_hooks
from birdcode.hooks.executors import execute_command
from birdcode.hooks.loader import load_project_hooks
from birdcode.sandbox import (
    BubblewrapBackend,
    ProcessCancellationError,
    SandboxConfig,
    SandboxExecutor,
    SandboxManager,
    SandboxPolicy,
)
from birdcode.sandbox.executor import run_process


@pytest.fixture(autouse=True)
def hidden_windows_subprocesses(monkeypatch):
    if os.name == "nt":
        original = asyncio.create_subprocess_exec

        async def hidden_spawn(*args, **kwargs):
            kwargs["creationflags"] = (
                kwargs.get("creationflags", 0) | subprocess.CREATE_NO_WINDOW
            )
            return await original(*args, **kwargs)

        monkeypatch.setattr(asyncio, "create_subprocess_exec", hidden_spawn)


def python_command(script: Path) -> str:
    argv = [sys.executable, "-I", str(script)]
    if os.name == "nt":
        return "& " + " ".join("'" + arg.replace("'", "''") + "'" for arg in argv)
    return shlex.join(argv)


@pytest.mark.parametrize(
    "placeholder", ["$EVENT", "$TOOL_NAME", "$FILE_PATH", "$MESSAGE", "$ERROR", "$TOOL_ARGS.file_path"]
)
def test_legacy_command_templates_require_migration(placeholder):
    with pytest.raises(HookConfigError, match="stdin"):
        load_hooks([{
            "id": "legacy", "event": "pre_tool_use",
            "action": {"type": "command", "command": f'echo "{placeholder}"'},
        }])


def test_project_hook_document_rejects_legacy_template(tmp_path):
    config = tmp_path / ".birdcode" / "hooks" / "hooks.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(
        'version: 1\nhooks:\n  - id: legacy\n    event: pre_tool_use\n'
        '    action:\n      type: command\n      command: echo $FILE_PATH\n',
        encoding="utf-8",
    )
    with pytest.raises(HookConfigError, match="stdin"):
        load_project_hooks(tmp_path)


@pytest.mark.asyncio
async def test_authorized_legacy_hook_cannot_inject_commands(tmp_path):
    marker = tmp_path / "injected"
    hook = Hook("legacy", "pre_tool_use", Action("command", command='echo "$FILE_PATH"'))
    engine = HookEngine(
        [hook], process_executor=SandboxExecutor(),
        sandbox_policy=SandboxPolicy.unrestricted(tmp_path, session_tmp=tmp_path / "tmp"),
        working_directory=tmp_path, project_root=tmp_path,
    )
    engine.allow_for_session("legacy")
    ctx = HookContext(
        event_name="pre_tool_use", tool_name="ReadFile",
        file_path=f'ordinary"; echo INJECTED > "{marker}"; #',
    )
    rejection = await engine.run_pre_tool_hooks(ctx)
    assert rejection is not None
    assert "stdin" in rejection.reason
    assert not marker.exists()


@pytest.mark.asyncio
async def test_hook_context_is_data_on_stdin_in_real_process(tmp_path):
    script = tmp_path / "reader.py"
    script.write_text("import json,sys; print(json.dumps(json.load(sys.stdin)))", encoding="utf-8")
    marker = tmp_path / "injected"
    value = f'中文 path\n"; echo INJECTED > "{marker}"; # $(echo second) `echo third`'
    ctx = HookContext(
        event_name="pre_tool_use", tool_name="ReadFile", file_path=value,
        tool_args={"file_path": value, "nested": {"values": [False, None, 3]}},
        message=value, error=value,
    )
    result = await execute_command(
        Action("command", command=python_command(script)), ctx,
        process_executor=SandboxExecutor(),
        sandbox_policy=SandboxPolicy.unrestricted(tmp_path, session_tmp=tmp_path / "tmp"),
        working_directory=tmp_path,
    )
    assert result.success, result.output
    assert json.loads(result.output) == {
        "event_name": ctx.event_name, "tool_name": ctx.tool_name, "tool_args": ctx.tool_args,
        "file_path": value, "message": value, "error": value,
    }
    assert not marker.exists()


@pytest.mark.asyncio
async def test_hook_input_encoding_failure_does_not_execute(tmp_path):
    executor = AsyncMock()
    result = await execute_command(
        Action("command", command="echo safe"), HookContext(tool_args={"invalid": object()}),
        process_executor=executor,
        sandbox_policy=SandboxPolicy.unrestricted(tmp_path, session_tmp=tmp_path / "tmp"),
        working_directory=tmp_path,
    )
    assert not result.success
    executor.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_required_sandbox_keeps_hook_input_inert(tmp_path):
    backend = BubblewrapBackend()
    if platform.system() != "Linux" or not backend.probe().available:
        pytest.skip("requires working Bubblewrap")
    manager = SandboxManager(tmp_path, SandboxConfig(required=True), backend=backend)
    manager.initialize()
    try:
        script = tmp_path / "reader.py"
        script.write_text("import json,sys; print(json.dumps(json.load(sys.stdin)))", encoding="utf-8")
        value = f'"; echo INJECTED > {tmp_path / "injected"}; #'
        from birdcode.permissions import PermissionMode

        result = await execute_command(
            Action("command", command=python_command(script)), HookContext(file_path=value),
            process_executor=manager.executor,
            sandbox_policy=manager.policy_for(PermissionMode.DONT_ASK), working_directory=tmp_path,
        )
        assert result.success, result.output
        assert json.loads(result.output)["file_path"] == value
        assert not (tmp_path / "injected").exists()
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_process_drains_output_while_sending_large_input(tmp_path):
    data = b"x" * (2 * 1024 * 1024)
    code = (
        "import sys; sys.stdout.buffer.write(b'o'*262144); sys.stdout.buffer.flush(); "
        "data=sys.stdin.buffer.read(); print('INPUT_BYTES='+str(len(data)))"
    )
    result = await run_process(
        [sys.executable, "-I", "-c", code], cwd=tmp_path, env=dict(os.environ),
        timeout=10, stdin_data=data,
    )
    assert result.returncode == 0
    assert b"INPUT_BYTES=2097152" in result.stdout


@pytest.mark.asyncio
async def test_early_exit_preserves_output_with_unread_input(tmp_path):
    result = await run_process(
        [sys.executable, "-I", "-c", "print('finished')"], cwd=tmp_path, env=dict(os.environ),
        timeout=5, stdin_data=b"x" * (2 * 1024 * 1024),
    )
    assert result.returncode == 0
    assert result.stdout.strip() == b"finished"


@pytest.mark.asyncio
async def test_empty_input_closes_stdin(tmp_path):
    result = await run_process(
        [sys.executable, "-I", "-c", "import sys; print(len(sys.stdin.buffer.read()))"],
        cwd=tmp_path, env=dict(os.environ), timeout=5, stdin_data=b"",
    )
    assert result.returncode == 0
    assert result.stdout.strip() == b"0"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_blocked_stdin_is_covered_by_timeout_and_cancellation(tmp_path, monkeypatch, cancel):
    import birdcode.sandbox.executor as executor

    original = executor.spawn_process
    started = asyncio.Event()
    processes = []

    async def capture_spawn(*args, **kwargs):
        spawned = await original(*args, **kwargs)
        processes.append(spawned[0])
        started.set()
        return spawned

    monkeypatch.setattr(executor, "spawn_process", capture_spawn)
    task = asyncio.create_task(run_process(
        [sys.executable, "-I", "-c", "import time; time.sleep(30)"],
        cwd=tmp_path, env=dict(os.environ), timeout=None if cancel else 0.5,
        stdin_data=b"x" * (2 * 1024 * 1024),
    ))
    await asyncio.wait_for(started.wait(), timeout=5)
    if cancel:
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(ProcessCancellationError) as caught:
            await asyncio.wait_for(task, timeout=10)
        assert caught.value.confirmed
    else:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(task, timeout=10)
    assert processes[0].returncode is not None

