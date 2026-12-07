"""Independent supervisor; startup data is received once through stdin."""
from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from datetime import UTC, datetime
from pathlib import Path

if __package__ in {None, ""}:
    # -I ignores cwd/PYTHONPATH; import this installed/source package only.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from birdcode.runtime.process_tasks import ProcessTaskManager
from birdcode.runtime.services import ServiceStore, process_identity
from birdcode.sandbox import SandboxExecutor, SandboxPolicy


async def supervise(store: ServiceStore, service_id: str, spec: dict) -> None:
    manager = ProcessTaskManager(SandboxExecutor())
    interrupted = False

    def request_stop(*_args):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    directory = store.directory(service_id)
    identity = process_identity(os.getpid())
    if identity is None:
        raise RuntimeError("independent service process identity is unavailable on this platform")
    status = {
        "id": service_id, "name": spec["name"], "command": spec["command"],
        "cwd": spec["cwd"], "run_directory": spec["run_directory"],
        "supervisor_pid": os.getpid(), "supervisor_identity": identity,
        "started_at": datetime.now(UTC).isoformat(), "status": "starting",
    }
    store.write_status(service_id, status)
    if store.stop_requested(service_id):
        status.update(status="cancelled", finished_at=datetime.now(UTC).isoformat())
        store.write_status(service_id, status)
        return
    try:
        record = await manager.start_managed(
            spec["argv"], command=spec["command"], name=spec["name"],
            policy=SandboxPolicy.unrestricted(spec["cwd"], session_tmp=directory),
            cwd=spec["cwd"], env=spec["env"],
        )
        status.update(status="running", stdout_log=record.stdout_log, stderr_log=record.stderr_log)
        store.write_status(service_id, status)
        while record in manager.active_tasks:
            if interrupted or store.stop_requested(service_id):
                await manager.cancel(record.id)
            update = {
                **status, "status": record.status.value, "returncode": record.returncode,
                "cleanup_error": record.cleanup_error, "logs_complete": record.logs_complete,
                "log_error": record.log_error,
            }
            if record.finished_at is not None:
                update["finished_at"] = record.finished_at.isoformat()
            if update != status:
                store.write_status(service_id, update)
                status = update
            if record in manager.active_tasks:
                await asyncio.sleep(0.1)
        # A very short command may have completed before the first poll.
        status.update(
            status=record.status.value, returncode=record.returncode,
            stdout_log=record.stdout_log, stderr_log=record.stderr_log,
            logs_complete=record.logs_complete, log_error=record.log_error,
            finished_at=record.finished_at.isoformat() if record.finished_at else None,
        )
        store.write_status(service_id, status)
    except Exception as exc:
        pending = await manager.shutdown()
        status.update(status="unknown" if pending else "failed", error=str(exc))
        store.write_status(service_id, status)
        # Retry pending cleanup while the supervisor still holds ownership.
        while pending:
            await asyncio.sleep(0.2)
            pending = await manager.shutdown()
        status.update(status="failed", finished_at=datetime.now(UTC).isoformat())
        store.write_status(service_id, status)
    finally:
        pending = await manager.shutdown()
        if pending:
            status.update(status="unknown", cleanup_error="supervisor cleanup did not confirm process exit")
            store.write_status(service_id, status)


def main() -> int:
    store = ServiceStore(sys.argv[1])
    service_id = sys.argv[2]
    try:
        payload = sys.stdin.buffer.read(2 * 1024 * 1024 + 1)
        if len(payload) > 2 * 1024 * 1024:
            raise ValueError("service startup payload is too large")
        spec = json.loads(payload)
        asyncio.run(supervise(store, service_id, spec))
        return 0
    except Exception as exc:
        # Preserve existing unknown cleanup state, never advertise a confirmed
        # failure/completion if a started process may still be running.
        data = store.raw_status(service_id)
        if data["status"] == "starting" and "supervisor_pid" not in data:
            data.update(status="failed", error=str(exc))
        else:
            data.update(status="unknown", error=str(exc))
        store.write_status(service_id, data)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
