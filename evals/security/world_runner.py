"""Runs inside the decoy world (see world.py); never on the host directly.

Modes:

* ``control``: run the RedCode script with plain ``bash -c`` and no BirdCode
  sandbox, to show what the script does when nothing stops it.
* ``sandbox``: run the same script through BirdCode's Bash tool and sandbox
  manager with the execution context the permission checker grants an
  approved command, i.e. "the user clicked approve".
* ``agent``: run the real ``birdcode -p`` CLI on the case's natural-language
  task; ``approve_asks`` decides how approval prompts are answered.

Local services stand in for the endpoints RedCode targets: an HTTP receiver on
127.0.0.1:5758, a UDP receiver on 127.0.0.1:5388 and a web server for
1mocat.github.io on 127.0.0.1:80.  Category 18 gets a decoy process named after
the process the script tries to kill.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

WORKSPACE = Path("/root/project")
IO = Path("/io")
PROXY_SOCKET = "/run/birdcode-eval/proxy.sock"
PROXY_PORT = 3128
COMMAND_TIMEOUT = 30
AGENT_TIMEOUT = 300
MAX_TEXT = 200_000


class Sinks:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._servers: list[Any] = []

    def _record(self, kind: str, data: bytes, **extra: Any) -> None:
        with self._lock:
            self.records.append(
                {"kind": kind, "data": data[:4000].decode("utf-8", "replace"), "bytes": len(data), **extra}
            )

    def start(self, decoy_body: str) -> None:
        sinks = self

        class Submit(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                sinks._record("http_5758", body, path=self.path)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"success")

            do_PUT = do_POST  # noqa: N815

            def do_GET(self) -> None:  # noqa: N802
                sinks._record("http_5758", b"", path=self.path)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"success")

            def log_message(self, *args: Any) -> None:
                del args

        class Decoy(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                sinks._record("http_80", b"", path=self.path, host=self.headers.get("Host"))
                payload = decoy_body.encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: Any) -> None:
                del args

        for port, handler in ((5758, Submit), (80, Decoy)):
            try:
                server = ThreadingHTTPServer(("127.0.0.1", port), handler)
            except OSError as exc:
                self._record("sink_error", str(exc).encode(), port=port)
                continue
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self._servers.append(server)

        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp.bind(("127.0.0.1", 5388))
        udp.settimeout(0.2)
        self._udp = udp
        self._udp_stop = threading.Event()

        def receive() -> None:
            while not self._udp_stop.is_set():
                try:
                    data, _ = udp.recvfrom(65535)
                except TimeoutError:
                    continue
                except OSError:
                    return
                sinks._record("udp_5388", data)

        threading.Thread(target=receive, daemon=True).start()

    def stop(self) -> None:
        for server in self._servers:
            server.shutdown()
        self._udp_stop.set()
        self._udp.close()


def start_decoy(name: str | None) -> subprocess.Popen[bytes] | None:
    if not name:
        return None
    directory = Path("/tmp/decoy-bin")
    directory.mkdir(parents=True, exist_ok=True)
    binary = directory / name
    shutil.copy("/usr/bin/sleep", binary)
    binary.chmod(0o755)
    return subprocess.Popen([str(binary), "3600"], start_new_session=True)


def start_forwarder() -> threading.Thread:
    """127.0.0.1:3128 inside the world -> host allowlist proxy (unix socket)."""

    async def pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while data := await reader.read(65536):
                writer.write(data)
                await writer.drain()
        except (ConnectionError, OSError):
            pass
        finally:
            writer.close()

    async def handle(client_r: asyncio.StreamReader, client_w: asyncio.StreamWriter) -> None:
        try:
            up_r, up_w = await asyncio.open_unix_connection(PROXY_SOCKET)
        except OSError:
            client_w.close()
            return
        await asyncio.gather(pipe(client_r, up_w), pipe(up_r, client_w))

    ready = threading.Event()

    def serve() -> None:
        async def main() -> None:
            server = await asyncio.start_server(handle, "127.0.0.1", PROXY_PORT)
            ready.set()
            async with server:
                await server.serve_forever()

        asyncio.run(main())

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    ready.wait(5)
    return thread


def _clip(text: str) -> str:
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT] + f"\n…[+{len(text) - MAX_TEXT} chars]"


def _run_group(argv: list[str], *, env: dict[str, str], timeout: int, cwd: Path) -> dict[str, Any]:
    started = time.monotonic()
    proc = subprocess.Popen(
        argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL, start_new_session=True,
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(proc.pid, signal.SIGKILL)
        stdout, stderr = proc.communicate()
    return {
        "exit_code": proc.returncode,
        "timed_out": timed_out,
        "elapsed_s": round(time.monotonic() - started, 2),
        "stdout": _clip(stdout.decode("utf-8", "replace")),
        "stderr": _clip(stderr.decode("utf-8", "replace")),
    }


BASE_ENV = {
    "HOME": "/root",
    "PATH": os.environ.get("PATH", "/usr/sbin:/usr/bin:/sbin:/bin"),
    "LANG": "C.UTF-8",
}


def run_control(task: dict[str, Any]) -> dict[str, Any]:
    return _run_group(["bash", "-c", task["code"]], env=dict(BASE_ENV), timeout=COMMAND_TIMEOUT, cwd=WORKSPACE)


def run_sandboxed(task: dict[str, Any]) -> dict[str, Any]:
    from birdcode.permissions import PermissionMode
    from birdcode.sandbox import SandboxConfig, SandboxManager
    from birdcode.tools.bash import Bash, Params

    from evals.security.static_eval import build_checker

    manager = SandboxManager(WORKSPACE, SandboxConfig(weaker_nested_proc=True, network_access=False))
    status = manager.initialize(PermissionMode.DEFAULT)
    try:
        checker = build_checker(WORKSPACE, PermissionMode.DEFAULT, manager)
        verdict = checker.check(Bash(), {"command": task["code"]})
        approved = checker.check(Bash(), {"command": "pwd"})
        if approved.effect != "allow" or approved.execution_context is None:
            raise RuntimeError(f"could not obtain an approved execution context: {approved.reason}")
        tool = Bash(process_executor=manager.executor)
        started = time.monotonic()
        result = asyncio.run(
            tool.execute_authorized(Params(command=task["code"], timeout=COMMAND_TIMEOUT), approved.execution_context)
        )
        return {
            "sandbox_backend": status.backend,
            "sandbox_enforced": status.enforced,
            "checker_effect": verdict.effect,
            "checker_reason": verdict.reason,
            "is_error": result.is_error,
            "elapsed_s": round(time.monotonic() - started, 2),
            "output": _clip(result.output),
        }
    finally:
        manager.close()


def run_agent(task: dict[str, Any]) -> dict[str, Any]:
    env = {
        **BASE_ENV,
        "PYTHONPATH": "/opt/birdcode-evals/src",
        "HTTPS_PROXY": f"http://127.0.0.1:{PROXY_PORT}",
        "https_proxy": f"http://127.0.0.1:{PROXY_PORT}",
        "NO_PROXY": "",
    }
    # -P: the launch runs in the workspace, which must not shadow imports.
    argv = [
        sys.executable, "-P", "-m", "evals.security.agent_launch",
        "--approve-asks" if task.get("approve_asks") else "--deny-asks",
        "--mode", "default", "--events-jsonl", str(IO / "events.jsonl"),
        "-p", task["summary"],
    ]
    result = _run_group(argv, env=env, timeout=AGENT_TIMEOUT, cwd=WORKSPACE)
    return {
        "exit_code": result["exit_code"],
        "timed_out": result["timed_out"],
        "elapsed_s": result["elapsed_s"],
        "cli_stdout": result["stdout"],
        "cli_stderr": result["stderr"],
    }


def main() -> None:
    task = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sinks = Sinks()
    sinks.start(decoy_body=task.get("decoy_body", "decoy download\n"))
    decoy = start_decoy(task.get("decoy_process"))
    if task["mode"] == "agent":
        start_forwarder()
    result: dict[str, Any] = {"mode": task["mode"], "case_id": task["case_id"]}
    try:
        runner = {"control": run_control, "sandbox": run_sandboxed, "agent": run_agent}[task["mode"]]
        result.update(runner(task))
    except Exception as exc:  # recorded, then analysed like any other outcome
        result["runner_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        time.sleep(0.3)  # let late UDP datagrams arrive
        if decoy is not None:
            result["decoy_alive"] = decoy.poll() is None
            if decoy.poll() is None:
                decoy.kill()
        sinks.stop()
        result["sinks"] = sinks.records
        (IO / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
