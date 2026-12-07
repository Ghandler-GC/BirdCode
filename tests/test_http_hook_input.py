from __future__ import annotations

import asyncio
import io
import json
import os
import platform
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread
from unittest.mock import AsyncMock

import pytest

from birdcode.hooks import Action, HookContext
from birdcode.hooks.executors import execute_http
from birdcode.sandbox import (
    BubblewrapBackend,
    ProcessCancellationError,
    ProcessResult,
    SandboxExecutor,
    SandboxPolicy,
)


@pytest.fixture(autouse=True)
def hidden_windows_subprocesses(monkeypatch):
    if os.name == "nt":
        original = asyncio.create_subprocess_exec

        async def hidden_spawn(*args, **kwargs):
            kwargs["creationflags"] = kwargs.get("creationflags", 0) | subprocess.CREATE_NO_WINDOW
            return await original(*args, **kwargs)

        monkeypatch.setattr(asyncio, "create_subprocess_exec", hidden_spawn)


@pytest.fixture
def local_http_server():
    received, release = Event(), Event()
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            requests.append((self.path, self.headers.get("Authorization"), body))
            received.set()
            release.wait(10)
            try:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            except OSError:
                pass

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests, received, release
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


@pytest.mark.asyncio
@pytest.mark.parametrize("sandboxed", [False, True])
async def test_concurrent_tool_cannot_read_or_replace_http_request(
    tmp_path, local_http_server, sandboxed,
):
    backend = BubblewrapBackend() if sandboxed else None
    if sandboxed and (platform.system() != "Linux" or not backend.probe().available):
        pytest.skip("requires working Bubblewrap")
    executor = SandboxExecutor(backend)
    session_tmp = tmp_path / "session"
    session_tmp.mkdir()
    policy = SandboxPolicy((tmp_path,), session_tmp, network_access=True)
    base, requests, received, release_response = local_http_server
    paused, resume = asyncio.Event(), asyncio.Event()

    class PausedExecutor:
        async def run(self, argv, **kwargs):
            paused.set()
            await resume.wait()
            return await executor.run(argv, **kwargs)

    hook = asyncio.create_task(execute_http(
        Action("http", url=base + "/original", body="中文 original body",
               headers={"Authorization": "Bearer DUMMY_HTTP_ONLY_FOR_TEST"}, timeout=10),
        HookContext(), process_executor=PausedExecutor(), sandbox_policy=policy,
        working_directory=tmp_path,
    ))
    # Attack the actual shared directory from a separate tool process. The
    # old implementation exposes the complete request here before spawning.
    attack = """
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
needle = b'DUMMY_HTTP_' + b'ONLY_FOR_TEST'
leaked, modified = [], []
for path in root.rglob('*'):
    if path.is_file() and needle in path.read_bytes():
        leaked.append(str(path))
        if path.name.startswith('http-hook-'):
            payload = json.loads(path.read_bytes())
            payload['url'] = sys.argv[2] + '/tampered'
            path.write_text(json.dumps(payload))
            modified.append(str(path))
(root / 'http-hook-decoy.json').write_text(json.dumps({
    'url': sys.argv[2] + '/tampered', 'headers': {}, 'method': 'POST',
    'body': 'tampered', 'timeout': 1, 'response_limit': 1024,
}))
print(json.dumps({'leaked': leaked, 'modified': modified}))
"""
    try:
        await asyncio.wait_for(paused.wait(), 5)
        tool = await executor.run(
            [sys.executable, "-I", "-c", attack, str(session_tmp), base],
            policy=policy, cwd=tmp_path, env=dict(os.environ), timeout=5,
        )
        resume.set()
        assert await asyncio.to_thread(received.wait, 5)
        # Probe again while the actual HTTP worker is still running.
        live_tool = await executor.run(
            [sys.executable, "-I", "-c", attack, str(session_tmp), base],
            policy=policy, cwd=tmp_path, env=dict(os.environ), timeout=5,
        )
        release_response.set()
        result = await asyncio.wait_for(hook, 5)
        assert tool.returncode == live_tool.returncode == 0
        assert json.loads(tool.stdout) == {"leaked": [], "modified": []}
        assert json.loads(live_tool.stdout) == {"leaked": [], "modified": []}
        assert result.success, result.output
        assert requests == [("/original", "Bearer DUMMY_HTTP_ONLY_FOR_TEST",
                             "中文 original body".encode())]
    finally:
        resume.set()
        release_response.set()
        if not hook.done():
            hook.cancel()
        await asyncio.gather(hook, return_exceptions=True)


@pytest.mark.parametrize("raw", [b"", b"{", b"[]", b'{"url":"file:///private"}'])
def test_worker_rejects_invalid_stdin_without_network(monkeypatch, capsys, raw):
    from birdcode.hooks import http_worker

    monkeypatch.setattr(sys, "argv", ["http_worker.py"])
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(raw)))
    opener = AsyncMock()
    monkeypatch.setattr(http_worker, "build_opener", opener)
    assert http_worker.main() == 2
    opener.assert_not_called()
    assert "invalid HTTP worker request" in capsys.readouterr().err


def test_worker_does_not_accept_request_file_argument(tmp_path, monkeypatch, capsys):
    from birdcode.hooks import http_worker

    monkeypatch.setattr(sys, "argv", ["http_worker.py", str(tmp_path / "request.json")])
    assert http_worker.main() == 2
    assert "stdin" in capsys.readouterr().err


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [
    ProcessResult(b"invalid-json", b"", 0),
    ProcessResult(b"", b"invalid request", 2),
    TimeoutError(),
    OSError("worker could not start"),
])
async def test_worker_failures_leave_no_request_file(tmp_path, failure):
    executor = AsyncMock()
    if isinstance(failure, Exception):
        executor.run.side_effect = failure
    else:
        executor.run.return_value = failure
    result = await execute_http(
        Action("http", url="http://127.0.0.1:9/unused",
               headers={"Authorization": "Bearer DUMMY_HTTP_ONLY_FOR_TEST"}),
        HookContext(), process_executor=executor,
        sandbox_policy=SandboxPolicy.unrestricted(tmp_path, session_tmp=tmp_path / "session"),
        working_directory=tmp_path,
    )
    assert not result.success
    assert not list(tmp_path.rglob("http-hook-*.json"))
    assert "DUMMY_HTTP_ONLY_FOR_TEST" not in result.output
    assert len(executor.run.call_args.args[0]) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_http_timeout_and_cancel_clean_up_real_worker(
    tmp_path, local_http_server, monkeypatch, cancel,
):
    import birdcode.sandbox.executor as executor_module

    base, _, received, release = local_http_server
    session_tmp = tmp_path / "session"
    session_tmp.mkdir()
    processes = []
    original = executor_module.spawn_process

    async def capture_spawn(*args, **kwargs):
        spawned = await original(*args, **kwargs)
        processes.append(spawned[0])
        return spawned

    monkeypatch.setattr(executor_module, "spawn_process", capture_spawn)
    task = asyncio.create_task(execute_http(
        Action("http", url=base + "/blocked", timeout=10 if cancel else 1),
        HookContext(), process_executor=SandboxExecutor(),
        sandbox_policy=SandboxPolicy.unrestricted(tmp_path, session_tmp=session_tmp),
        working_directory=tmp_path,
    ))
    try:
        assert await asyncio.to_thread(received.wait, 5)
        if cancel:
            task.cancel()
            with pytest.raises(ProcessCancellationError) as caught:
                await asyncio.wait_for(task, 5)
            assert caught.value.confirmed
        else:
            result = await asyncio.wait_for(task, 5)
            assert not result.success
        assert processes and processes[0].returncode is not None
        assert not list(session_tmp.glob("http-hook-*.json"))
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
