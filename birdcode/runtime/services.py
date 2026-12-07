"""Persistent independent services. Only their supervisor writes status.

Control files/logs are outside the service's writable runtime directory.
Stopping sends an idempotent request to that supervisor, never kills a PID
from a potentially stale record. No environment or launch payload is saved.
"""
from __future__ import annotations

import asyncio
import ctypes
import json
import os
import re
import subprocess
import sys
import threading
import uuid
from datetime import UTC, datetime
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from birdcode.path_security import (
    ensure_no_link_components,
    ensure_secure_directory,
    secure_atomic_write_text,
    secure_read_bytes,
)
from birdcode.sandbox.policy import SandboxPolicy
from birdcode.locking import state_file_lock

SERVICE_ID = re.compile(r"[0-9a-f]{32}")
TERMINAL_STATUSES = {"completed", "failed", "cancelled"}


def process_identity(pid: int) -> str | None:
    """Birth identity, rather than just a reusable process number."""
    if sys.platform == "linux":
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            if fields[0] in {"Z", "X"}:
                return None
            boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            return f"{boot}:{fields[19]}"
        except (OSError, ValueError, IndexError):
            return None
    if os.name == "nt":
        from ctypes import wintypes

        kernel32 = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)] * 4)]
        kernel32.GetProcessTimes.restype = wintypes.BOOL
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.OpenProcess(0x101000, False, pid)
        if not handle:
            return None
        try:
            if kernel32.WaitForSingleObject(handle, 0) != 0x102:
                return None
            times = [wintypes.FILETIME() for _ in range(4)]
            if not kernel32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
                return None
            return str((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime)
        finally:
            kernel32.CloseHandle(handle)
    return None


@dataclass(frozen=True)
class DetachedService:
    id: str
    directory: Path
    run_directory: Path
    name: str


class ServiceStartCancelled(asyncio.CancelledError):
    def __init__(self, service_id: str) -> None:
        super().__init__(f"independent service startup cancelled (service_id={service_id})")
        self.service_id = service_id


class ServiceStore:
    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root or Path.home() / ".birdcode" / "services").absolute()
        self.runtime_root = self.root.parent / "service-runs"

    def directory(self, service_id: str) -> Path:
        if SERVICE_ID.fullmatch(service_id) is None:
            raise ValueError("invalid service ID")
        return self.root / service_id

    def allocate(self, name: str) -> DetachedService:
        ensure_secure_directory(self.root, root=Path(self.root.anchor))
        ensure_secure_directory(self.runtime_root, root=Path(self.runtime_root.anchor))
        service_id = uuid.uuid4().hex
        directory = ensure_secure_directory(self.directory(service_id), root=self.root)
        runtime = ensure_secure_directory(self.runtime_root / service_id, root=self.runtime_root)
        return DetachedService(service_id, directory, runtime, name[:256])

    def write_status(self, service_id: str, status: dict[str, Any]) -> None:
        directory = self.directory(service_id)
        serialized = json.dumps(status, ensure_ascii=False)
        if len(serialized.encode()) > 65536:
            raise ValueError("service status exceeds 64 KiB")
        with state_file_lock(directory / "status.json"):
            secure_atomic_write_text(directory / "status.json", serialized, root=Path(self.root.anchor))

    def raw_status(self, service_id: str) -> dict[str, Any]:
        path = self.directory(service_id) / "status.json"
        with state_file_lock(path):
            data = json.loads(secure_read_bytes(path, root=Path(self.root.anchor), max_bytes=65536))
        if not isinstance(data, dict) or data.get("id") != service_id:
            raise ValueError("invalid service record")
        return data

    def get(self, service_id: str) -> dict[str, Any]:
        data = self.raw_status(service_id)
        if data.get("status") not in TERMINAL_STATUSES:
            pid = data.get("supervisor_pid")
            identity = data.get("supervisor_identity")
            if not isinstance(pid, int) or not identity or process_identity(pid) != identity:
                data["status"] = "unknown"
                data["cleanup_error"] = "service supervisor is unavailable; process exit is not confirmed"
        return data

    def list(self) -> list[dict[str, Any]]:
        if not self.root.exists():
            return []
        ensure_no_link_components(self.root, root=Path(self.root.anchor), allow_missing=False)
        records = []
        for path in sorted(self.root.iterdir()):
            if SERVICE_ID.fullmatch(path.name) is None:
                continue
            try:
                records.append(self.get(path.name))
            except (OSError, ValueError) as exc:
                records.append({"id": path.name, "name": path.name, "status": "unknown", "cleanup_error": f"service record unavailable: {exc}"})
        return records

    def request_stop(self, service_id: str) -> None:
        path = self.directory(service_id) / "stop.json"
        with state_file_lock(path):
            secure_atomic_write_text(path, json.dumps({"id": service_id}), root=Path(self.root.anchor))

    def stop_requested(self, service_id: str) -> bool:
        try:
            path = self.directory(service_id) / "stop.json"
            with state_file_lock(path):
                data = json.loads(secure_read_bytes(path, root=Path(self.root.anchor), max_bytes=1024))
        except FileNotFoundError:
            return False
        return data == {"id": service_id}

    async def stop(self, service_id: str, timeout: float = 15) -> bool:
        data = self.get(service_id)
        if data["status"] in TERMINAL_STATUSES:
            return True
        if data["status"] == "unknown":
            return False
        self.request_stop(service_id)
        try:
            async with asyncio.timeout(timeout):
                while True:
                    data = self.get(service_id)
                    if data["status"] in TERMINAL_STATUSES:
                        return True
                    if data["status"] == "unknown":
                        return False
                    await asyncio.sleep(0.05)
        except TimeoutError:
            return False

    def output(self, service_id: str, stream: str = "stdout", limit: int = 65536) -> str:
        if stream not in {"stdout", "stderr"}:
            raise ValueError("invalid output stream")
        data = self.raw_status(service_id)
        path = data.get(f"{stream}_log")
        if not path:
            return ""
        directory = self.directory(service_id)
        # Even a damaged status file cannot redirect a log read elsewhere.
        if not isinstance(path, str):
            raise ValueError("invalid log path in service record")
        candidate = Path(path)
        candidate.relative_to(directory / "output-logs")
        content = secure_read_bytes(candidate, root=Path(self.root.anchor), max_bytes=64 * 1024 * 1024)
        return content[-max(1, min(limit, 65536)):].decode(errors="replace")


def service_policy(policy: SandboxPolicy, store: ServiceStore, service: DetachedService) -> SandboxPolicy:
    """Preserve the authorized boundary, substituting only per-service temp."""
    return replace(
        policy,
        session_tmp=service.run_directory,
        protected_directories=policy.protected_directories + (store.root,),
        deny_read=tuple(dict.fromkeys((*policy.deny_read, store.root, store.runtime_root))),
    )


async def launch_service(
    argv: Sequence[str], *, cwd: str | Path, env: Mapping[str, str],
    store: ServiceStore, service: DetachedService, command: str,
) -> DetachedService:
    directory = service.directory
    spec = {
        "argv": list(argv), "cwd": str(Path(cwd).resolve()), "env": dict(env),
        "name": service.name, "command": command[:4096], "run_directory": str(service.run_directory),
    }
    payload = json.dumps(spec).encode()
    if len(payload) > 2 * 1024 * 1024:
        raise ValueError("service startup payload exceeds 2 MiB")
    worker = Path(__file__).with_name("service_worker.py")
    initial = {
        "id": service.id, "name": service.name, "status": "starting",
        "cwd": spec["cwd"], "run_directory": str(service.run_directory),
        "command": spec["command"], "started_at": datetime.now(UTC).isoformat(),
    }
    store.write_status(service.id, initial)

    def launch() -> subprocess.Popen[bytes]:
        ensure_no_link_components(directory, root=Path(store.root.anchor), allow_missing=False)
        descriptor = os.open(directory / "supervisor.log", os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE, "stdout": descriptor, "stderr": descriptor,
            "cwd": str(directory), "close_fds": True,
        }
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True
        try:
            process = cast("subprocess.Popen[bytes]", subprocess.Popen(
                (sys.executable, "-I", str(worker), str(store.root), service.id), **kwargs,
            ))
        finally:
            os.close(descriptor)
        assert process.stdin is not None
        try:
            process.stdin.write(payload)
            process.stdin.close()
        except BaseException:
            store.request_stop(service.id)
            raise
        # Reap without tying independent service lifetime to executor shutdown.
        threading.Thread(target=process.wait, name=f"service-reap:{service.id}", daemon=True).start()
        return process

    try:
        process = await asyncio.to_thread(launch)
        while True:
            data = store.raw_status(service.id)
            if data["status"] == "running":
                return service
            if data["status"] in TERMINAL_STATUSES:
                if data["status"] == "completed":
                    return service
                raise RuntimeError(data.get("error") or f"service startup failed ({data['status']})")
            if process.poll() is not None:
                detail = secure_read_bytes(directory / "supervisor.log", root=Path(store.root.anchor), max_bytes=65536).decode(errors="replace")[-3000:]
                data.update(status="unknown" if data.get("supervisor_pid") else "failed", error=detail or "service supervisor exited before startup confirmation")
                store.write_status(service.id, data)
                raise RuntimeError(data["error"])
            await asyncio.sleep(0.02)
    except asyncio.CancelledError:
        store.request_stop(service.id)
        raise ServiceStartCancelled(service.id) from None
    except BaseException:
        # A cancelled thread-backed spawn may finish later. The supervisor
        # checks this request BEFORE launching, and while supervising a task.
        store.request_stop(service.id)
        raise
