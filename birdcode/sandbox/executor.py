from __future__ import annotations

import asyncio
import ctypes
import logging
import os
import signal
import subprocess
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from birdcode.runtime.services import DetachedService

from birdcode.sandbox.backend import SandboxBackend, UnsandboxedBackend
from birdcode.sandbox.policy import SandboxPolicy
from birdcode.sandbox.output_logs import OutputCapture, OutputLogStore

log = logging.getLogger(__name__)
MAX_PROCESS_OUTPUT_BYTES = 1024 * 1024
IO_DRAIN_TIMEOUT = 2.0


@dataclass(frozen=True)
class ProcessResult:
    stdout: bytes
    stderr: bytes
    returncode: int
    output_truncated: bool = False
    stdout_log: str | None = None
    stderr_log: str | None = None
    logs_complete: bool = True
    log_error: str = ""


@dataclass
class _OutputBudget:
    retained: int = 0
    truncated: bool = False

    def retain(self, chunk: bytes) -> bytes:
        remaining = max(0, MAX_PROCESS_OUTPUT_BYTES - self.retained)
        kept = chunk[:remaining]
        self.retained += len(kept)
        self.truncated = self.truncated or len(kept) != len(chunk)
        return kept


ActivityCallback = Callable[[str], Awaitable[None] | None]


async def notify_process_activity(callback: ActivityCallback, message: str) -> bool:
    """A failed observer must not prevent pipe draining or process cleanup."""
    try:
        reported = callback(message)
        if isinstance(reported, Awaitable):
            await reported
        return True
    except Exception:
        log.warning("Process activity notification failed; disabling notifications", exc_info=True)
        return False


class ProcessCancellationError(asyncio.CancelledError):
    """Cancellation carrying whether the owned process tree exited."""

    def __init__(self, *, confirmed: bool, output_logs: OutputCapture | None = None,
                 owned_process: SpawnedProcess | None = None) -> None:
        super().__init__()
        self.confirmed = confirmed
        self.output_logs = output_logs
        self.owned_process = owned_process


class ProcessTimeoutError(TimeoutError):
    def __init__(self, output_logs: OutputCapture | None, *, owned_process: SpawnedProcess | None = None) -> None:
        super().__init__("command timed out")
        self.output_logs = output_logs
        self.owned_process = owned_process


class ProcessOutputDrainError(RuntimeError):
    def __init__(self, output_logs: OutputCapture | None) -> None:
        super().__init__("owned processes exited, but output pipes did not close before the drain deadline")
        self.output_logs = output_logs


@dataclass(frozen=True)
class SpawnedProcess:
    process: asyncio.subprocess.Process
    process_tree_handle: int | None = None


class ProcessExecutor(Protocol):
    async def run(
        self,
        argv: Sequence[str],
        *,
        policy: SandboxPolicy,
        cwd: str | Path,
        env: Mapping[str, str],
        timeout: float | None,
        activity_callback: ActivityCallback | None = None,
        stdin_data: bytes | None = None,
    ) -> ProcessResult: ...

    async def start(
        self,
        argv: Sequence[str],
        *,
        policy: SandboxPolicy,
        cwd: str | Path,
        env: Mapping[str, str],
    ) -> SpawnedProcess: ...

    async def start_detached(
        self,
        argv: Sequence[str],
        *,
        policy: SandboxPolicy,
        cwd: str | Path,
        env: Mapping[str, str],
        services_root: str | Path | None = None,
        command: str = "",
        name: str = "service",
    ) -> DetachedService: ...


async def run_process(
    argv: Sequence[str],
    *,
    cwd: str | Path,
    env: Mapping[str, str],
    timeout: float | None,
    activity_callback: ActivityCallback | None = None,
    output_logs: OutputCapture | None = None,
    stdin_data: bytes | None = None,
) -> ProcessResult:
    """Run one host command with timeout, cancellation, and process-tree cleanup."""
    proc, process_tree_handle = await spawn_process(
        argv,
        stdin=subprocess.DEVNULL if stdin_data is None else asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=dict(env),
        cwd=str(Path(cwd).resolve(strict=False)),
    )
    budget = _OutputBudget()
    callback = activity_callback

    async def report_activity(message: str) -> None:
        nonlocal callback
        if callback is None:
            return
        if not await notify_process_activity(callback, message):
            callback = None

    stdout_task = asyncio.create_task(_read_process_stream(proc.stdout, report_activity, budget,
                                                        output_logs, "stdout"))
    stderr_task = asyncio.create_task(_read_process_stream(proc.stderr, report_activity, budget,
                                                        output_logs, "stderr"))
    reader_tasks = (stdout_task, stderr_task)
    input_task = (
        asyncio.create_task(_write_process_input(proc.stdin, stdin_data))
        if stdin_data is not None
        else None
    )
    io_tasks: list[asyncio.Task[Any]] = list(reader_tasks)
    if input_task is not None:
        io_tasks.append(input_task)

    async def wait_and_drain() -> tuple[bytes, bytes]:
        exit_task = asyncio.create_task(wait_process_tree_exit(proc, process_tree_handle=process_tree_handle))
        pending = set(io_tasks)
        try:
            while not exit_task.done():
                done, _ = await asyncio.wait({exit_task, *pending}, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    if task is not exit_task:
                        task.result()  # promptly propagate real pipe I/O failures
                        pending.discard(task)
            exit_task.result()
            try:
                await asyncio.wait_for(asyncio.gather(*io_tasks), timeout=IO_DRAIN_TIMEOUT)
            except TimeoutError as exc:
                if output_logs is not None:
                    output_logs.mark_incomplete("output drain deadline expired after owned processes exited")
                raise ProcessOutputDrainError(output_logs) from exc
            return stdout_task.result(), stderr_task.result()
        finally:
            if not exit_task.done():
                exit_task.cancel()
            await asyncio.gather(exit_task, return_exceptions=True)

    completion = asyncio.create_task(wait_and_drain())
    release_owner = True
    try:
        stdout, stderr = await asyncio.wait_for(asyncio.shield(completion), timeout=timeout)
    except TimeoutError as exc:
        if output_logs is not None:
            output_logs.mark_incomplete("command timed out; captured output may be partial")
        release_owner = await terminate_process_tree(proc, process_tree_handle=process_tree_handle)
        pending_owner = None if release_owner else SpawnedProcess(proc, process_tree_handle)
        raise ProcessTimeoutError(output_logs, owned_process=pending_owner) from exc
    except asyncio.CancelledError:
        confirmed = await terminate_process_tree(
            proc, process_tree_handle=process_tree_handle
        )
        release_owner = confirmed
        if output_logs is not None:
            output_logs.mark_incomplete("command cancelled; captured output may be partial")
        raise ProcessCancellationError(
            confirmed=confirmed, output_logs=output_logs,
            owned_process=None if confirmed else SpawnedProcess(proc, process_tree_handle),
        ) from None
    except Exception as exc:
        release_owner = await terminate_process_tree(proc, process_tree_handle=process_tree_handle)
        if not release_owner:
            setattr(exc, "owned_process", SpawnedProcess(proc, process_tree_handle))
        raise
    finally:
        if not completion.done():
            completion.cancel()
        for io_task in io_tasks:
            if not io_task.done():
                io_task.cancel()
        await asyncio.gather(completion, *io_tasks, return_exceptions=True)
        if release_owner:
            close_process_tree_handle(process_tree_handle)
            close_process_status(proc)
        if output_logs is not None:
            output_logs.finish()
    return ProcessResult(
        stdout=stdout,
        stderr=stderr,
        returncode=int(proc.returncode or 0),
        output_truncated=budget.truncated,
        stdout_log=output_logs.paths.get("stdout") if output_logs else None,
        stderr_log=output_logs.paths.get("stderr") if output_logs else None,
        logs_complete=output_logs.complete if output_logs else True,
        log_error=output_logs.error if output_logs else "",
    )


async def _write_process_input(writer: asyncio.StreamWriter | None, data: bytes) -> None:
    if writer is None:
        return
    try:
        for offset in range(0, len(data), 65536):
            writer.write(data[offset : offset + 65536])
            await writer.drain()
    except (BrokenPipeError, ConnectionResetError):
        # A hook can finish without consuming its input; preserve its result.
        pass
    finally:
        writer.close()


async def _read_process_stream(
    stream: asyncio.StreamReader | None,
    activity_callback: ActivityCallback,
    budget: _OutputBudget,
    output_logs: OutputCapture | None = None,
    stream_name: str = "stdout",
) -> bytes:
    if stream is None:
        return b""
    chunks: list[bytes] = []
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            return b"".join(chunks)
        if output_logs is not None:
            output_logs.write(stream_name, chunk)
        kept = budget.retain(chunk)
        if kept:
            chunks.append(kept)
        reported = activity_callback(chunk.decode(errors="replace").rstrip())
        if isinstance(reported, Awaitable):
            await reported


async def spawn_process(
    argv: Sequence[str],
    *,
    stdin: int,
    stdout: int,
    stderr: int,
    env: Mapping[str, str],
    cwd: str | Path,
) -> tuple[asyncio.subprocess.Process, int | None]:
    """Start a child in a dedicated process tree and return its owner handle."""
    status_read: int | None = None
    status_write: int | None = None
    if os.name == "nt":
        creation = asyncio.create_task(asyncio.create_subprocess_exec(
            *argv,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            env=dict(env),
            cwd=str(cwd),
            # Attach ownership before the first instruction can spawn children.
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | 0x00000004,
        ))
    else:
        kwargs: dict[str, Any] = {"start_new_session": True}
        if sys.platform.startswith("linux"):
            status_read, status_write = os.pipe()
            os.set_blocking(status_read, False)
            kwargs["pass_fds"] = (status_write,)
            argv = (
                sys.executable, "-I", str(Path(__file__).with_name("scope_worker.py")),
                str(status_write), str(os.getpid()), *argv,
            )

        creation = asyncio.create_task(asyncio.create_subprocess_exec(
            *argv,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            env=dict(env),
            cwd=str(cwd),
            **kwargs,
        ))
    try:
        proc = await asyncio.shield(creation)
    except BaseException:
        def clean_late_start(task: asyncio.Task[asyncio.subprocess.Process]) -> None:
            if task.cancelled() or task.exception() is not None:
                if status_read is not None:
                    os.close(status_read)
                return
            late = task.result()
            if status_read is not None:
                setattr(late, "_birdcode_root_fd", status_read)
                setattr(late, "_birdcode_linux_scope", True)
            handle = attach_process_tree(late)
            terminate_process_tree_nowait(late, process_tree_handle=handle)
            close_process_tree_handle(handle)
            close_process_status(late)

        creation.add_done_callback(clean_late_start)
        raise
    finally:
        if status_write is not None:
            creation.add_done_callback(lambda _: os.close(status_write))
    if status_read is not None:
        setattr(proc, "_birdcode_root_fd", status_read)
        setattr(proc, "_birdcode_linux_scope", True)
    handle = attach_process_tree(proc)
    if os.name == "nt":
        if handle is None or not _resume_windows_process(proc.pid):
            terminate_process_tree_nowait(proc, process_tree_handle=handle)
            close_process_tree_handle(handle)
            raise RuntimeError("could not establish Windows process ownership before execution")
    return proc, handle


def process_root_returncode(proc: asyncio.subprocess.Process) -> int | None:
    descriptor = getattr(proc, "_birdcode_root_fd", None)
    if descriptor is not None:
        try:
            data = os.read(descriptor, 32)
        except BlockingIOError:
            data = b""
        if data:
            try:
                setattr(proc, "_birdcode_root_returncode", int(data.strip()))
            finally:
                close_process_status(proc)
    return getattr(proc, "_birdcode_root_returncode", proc.returncode)


def close_process_status(proc: asyncio.subprocess.Process) -> None:
    descriptor = getattr(proc, "_birdcode_root_fd", None)
    if descriptor is not None:
        os.close(descriptor)
        setattr(proc, "_birdcode_root_fd", None)


def attach_process_tree(proc: asyncio.subprocess.Process) -> int | None:
    """Attach a spawned Windows process to a Job Object when available."""
    return _create_windows_job(proc.pid) if os.name == "nt" else None


def _resume_windows_process(pid: int) -> bool:
    from ctypes import wintypes

    kernel32 = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    handle = kernel32.OpenProcess(0x0800, False, pid)
    if not handle:
        return False
    try:
        ntdll = getattr(ctypes, "WinDLL")("ntdll")
        ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
        ntdll.NtResumeProcess.restype = ctypes.c_long
        return ntdll.NtResumeProcess(handle) == 0
    finally:
        _close_windows_handle(int(handle))


def close_process_tree_handle(handle: int | None) -> None:
    if handle is not None:
        _close_windows_handle(handle)


def terminate_process_tree_nowait(
    proc: asyncio.subprocess.Process,
    *,
    process_tree_handle: int | None = None,
) -> None:
    """Best-effort immediate process-tree termination without awaiting exit."""
    if os.name == "nt":
        terminated = process_tree_handle is not None and _terminate_windows_job(
            process_tree_handle
        )
        if not terminated and proc.returncode is None:
            proc.kill()
        return
    if getattr(proc, "_birdcode_linux_scope", False) and proc.returncode is None:
        from birdcode.sandbox.scope_worker import kill_descendants
        if kill_descendants(proc.pid, freeze_root=True) is None:
            os.kill(proc.pid, signal.SIGTERM)
            return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        if proc.returncode is None:
            proc.kill()


class SandboxExecutor:
    def __init__(self, backend: SandboxBackend | None = None) -> None:
        self.backend = backend or UnsandboxedBackend()
        self.output_logs = OutputLogStore()
        self._owned_task_dirs: dict[tuple[int, str], Path] = {}
        self._process_task_manager: Any = None

    async def run(
        self,
        argv: Sequence[str],
        *,
        policy: SandboxPolicy,
        cwd: str | Path,
        env: Mapping[str, str],
        timeout: float | None,
        activity_callback: ActivityCallback | None = None,
        stdin_data: bytes | None = None,
    ) -> ProcessResult:
        command = self.backend.build_command(argv, policy=policy, cwd=cwd)
        environment = policy.apply_environment(env)
        capture = self.output_logs.capture(policy.session_tmp)
        try:
            return await run_process(
                command, cwd=cwd, env=environment, timeout=timeout,
                activity_callback=activity_callback, output_logs=capture,
                stdin_data=stdin_data,
            )
        except BaseException as exc:
            capture.mark_incomplete("command did not finish normally; captured output may be partial")
            owned = getattr(exc, "owned_process", None)
            if owned is not None:
                from birdcode.runtime.process_tasks import ProcessTaskManager
                manager = self._process_task_manager or ProcessTaskManager(self)
                record = manager.retain_for_cleanup(
                    owned, policy=policy, cwd=cwd, command=" ".join(argv), capture=capture,
                )
                setattr(exc, "task_id", record.id)
            raise
        finally:
            capture.finish()

    async def start(
        self,
        argv: Sequence[str],
        *,
        policy: SandboxPolicy,
        cwd: str | Path,
        env: Mapping[str, str],
    ) -> SpawnedProcess:
        command = self.backend.build_command(argv, policy=policy, cwd=cwd)
        environment = policy.apply_environment(env)
        process, handle = await spawn_process(
            command,
            stdin=subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=environment,
            # Same working directory a foreground run_process() uses.
            cwd=str(Path(cwd).resolve(strict=False)),
        )
        return SpawnedProcess(process, handle)

    async def start_detached(
        self,
        argv: Sequence[str],
        *,
        policy: SandboxPolicy,
        cwd: str | Path,
        env: Mapping[str, str],
        services_root: str | Path | None = None,
        command: str = "",
        name: str = "service",
    ) -> DetachedService:
        from birdcode.runtime.services import ServiceStore, service_policy

        if Path(cwd).resolve().is_relative_to(policy.session_tmp.resolve()):
            raise ValueError("independent services cannot use a session temporary working directory")
        store = ServiceStore(services_root)
        service = store.allocate(name)
        try:
            policy = service_policy(policy, store, service)
            wrapped_command = self.backend.build_detached_command(argv, policy=policy, cwd=cwd)
        except Exception as exc:
            store.write_status(service.id, {
                "id": service.id, "name": service.name, "cwd": str(Path(cwd).resolve()),
                "status": "failed", "error": str(exc), "run_directory": str(service.run_directory),
            })
            raise
        environment = policy.apply_environment(env)
        for key in ("TMPDIR", "TMP", "TEMP"):
            environment[key] = str(service.run_directory)
        return await launch_detached_process(
            wrapped_command, cwd=cwd, env=environment, store=store, service=service,
            display_command=command or " ".join(argv),
        )


async def launch_detached_process(
    argv: Sequence[str],
    *,
    cwd: str | Path,
    env: Mapping[str, str],
    store: Any = None,
    service: Any = None,
    display_command: str = "",
) -> DetachedService:
    """Launch a persistent supervisor; it retains ownership after app exit."""
    from birdcode.runtime.services import ServiceStore, launch_service

    store = store or ServiceStore()
    service = service or store.allocate("service")
    return await launch_service(argv, cwd=cwd, env=env, store=store, service=service, command=display_command)


async def terminate_process_tree(
    proc: asyncio.subprocess.Process,
    *,
    process_tree_handle: int | None = None,
    wait_timeout: float = 5.0,
) -> bool:
    linux_members: dict[int, str] = {}
    member_handles = _windows_job_member_handles(process_tree_handle) if os.name == "nt" and process_tree_handle else []
    if os.name == "nt":
        terminated = process_tree_handle is not None and _terminate_windows_job(
            process_tree_handle
        )
        if not terminated:
            try:
                result = await asyncio.to_thread(
                    subprocess.run,
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            except (OSError, subprocess.SubprocessError):
                result = None
            if (result is None or result.returncode != 0) and proc.returncode is None:
                proc.kill()
    else:
        if getattr(proc, "_birdcode_linux_scope", False) and proc.returncode is None:
            from birdcode.sandbox.scope_worker import kill_descendants
            members = kill_descendants(proc.pid, freeze_root=True)
            if members is None:
                return False
            linux_members = members
            setattr(proc, "_birdcode_pending_members", members)
        elif getattr(proc, "_birdcode_pending_members", None):
            from birdcode.sandbox.scope_worker import member_alive, signal_member
            for pid, birth in getattr(proc, "_birdcode_pending_members").items():
                if member_alive(pid, birth):
                    try:
                        signal_member(pid, birth, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            if proc.returncode is None:
                proc.kill()
    try:
        async with asyncio.timeout(max(0.0, wait_timeout)):
            await wait_process_tree_exit(proc, process_tree_handle=process_tree_handle)
            if member_handles is None:
                return False
            # Windows removes terminating members from a Job before their
            # process handles become signaled. Wait for actual termination.
            while any(not _windows_process_exited(handle) for handle in member_handles):
                await asyncio.sleep(0.02)
            if linux_members:
                from birdcode.sandbox.scope_worker import member_alive
                while any(member_alive(pid, birth) for pid, birth in linux_members.items()):
                    await asyncio.sleep(0.02)
    except TimeoutError:
        return False
    finally:
        for handle in member_handles or []:
            _close_windows_handle(handle)
    return True


def _windows_process_exited(handle: int) -> bool:
    from ctypes import wintypes

    kernel32 = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    return kernel32.WaitForSingleObject(handle, 0) == 0


def _windows_job_member_handles(job: int) -> list[int] | None:
    from ctypes import wintypes

    kernel32 = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
    kernel32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, wintypes.LPVOID]
    kernel32.QueryInformationJobObject.restype = wintypes.BOOL
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    capacity = 64
    pointer_size = ctypes.sizeof(ctypes.c_size_t)
    while capacity <= 65536:
        buffer = ctypes.create_string_buffer(8 + pointer_size * capacity)
        if kernel32.QueryInformationJobObject(job, 3, buffer, len(buffer), None):
            break
        if getattr(ctypes, "get_last_error")() != 234:  # ERROR_MORE_DATA
            return None
        capacity *= 2
    else:
        return None
    count = int.from_bytes(buffer.raw[4:8], "little")
    handles = []
    for offset in range(8, 8 + count * pointer_size, pointer_size):
        pid = int.from_bytes(buffer.raw[offset:offset + pointer_size], "little")
        handle = kernel32.OpenProcess(0x101000, False, pid)
        if handle:
            handles.append(int(handle))
        elif getattr(ctypes, "get_last_error")() != 87:  # already exited/not found
            for opened in handles:
                _close_windows_handle(opened)
            return None
    return handles


def process_tree_running(
    proc: asyncio.subprocess.Process, *, process_tree_handle: int | None = None,
) -> bool | None:
    """None means ownership could not be inspected, never confirmed empty.

    Linux's subreaper remains alive until its adopted descendant range is
    empty; other POSIX backends own a process group. Windows owns a Job.
    Pipe EOF and the group leader's exit are not ownership boundaries.
    """
    if os.name == "nt":
        if process_tree_handle is None:
            return True if proc.returncode is None else None
        return _windows_job_running(process_tree_handle)
    pending = getattr(proc, "_birdcode_pending_members", None)
    if pending:
        from birdcode.sandbox.scope_worker import member_alive
        try:
            if any(member_alive(pid, birth) for pid, birth in pending.items()):
                return True
        except OSError:
            return None
    try:
        os.killpg(proc.pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return None
    if sys.platform != "linux":
        return True
    # Orphan zombies can remain under init in containers/WSL. They cannot
    # execute or hold pipes and must not make a successfully killed group hang.
    try:
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            except (FileNotFoundError, ProcessLookupError):
                continue
            if int(fields[2]) == proc.pid and fields[0] not in {"Z", "X"}:
                return True
    except (OSError, ValueError, IndexError):
        return None
    return False


async def wait_process_tree_exit(
    proc: asyncio.subprocess.Process, *, process_tree_handle: int | None = None,
) -> None:
    # asyncio.Process.wait() may itself wait for inherited pipes to close.
    while proc.returncode is None or process_tree_running(
        proc, process_tree_handle=process_tree_handle
    ) is not False:
        await asyncio.sleep(0.02)


def _windows_job_running(job: int) -> bool | None:
    from ctypes import wintypes

    class Accounting(ctypes.Structure):
        _fields_ = [
            ("TotalUserTime", ctypes.c_int64), ("TotalKernelTime", ctypes.c_int64),
            ("ThisPeriodTotalUserTime", ctypes.c_int64), ("ThisPeriodTotalKernelTime", ctypes.c_int64),
            ("TotalPageFaultCount", wintypes.DWORD), ("TotalProcesses", wintypes.DWORD),
            ("ActiveProcesses", wintypes.DWORD), ("TotalTerminatedProcesses", wintypes.DWORD),
        ]

    kernel32 = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
    kernel32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, wintypes.LPVOID,
    ]
    kernel32.QueryInformationJobObject.restype = wintypes.BOOL
    info = Accounting()
    if not kernel32.QueryInformationJobObject(job, 1, ctypes.byref(info), ctypes.sizeof(info), None):
        return None
    return bool(info.ActiveProcesses)


def _create_windows_job(pid: int) -> int | None:
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    kernel32 = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return None
    limits = EXTENDED_LIMIT_INFORMATION()
    limits.BasicLimitInformation.LimitFlags = 0x00002000
    if not kernel32.SetInformationJobObject(
        job,
        9,
        ctypes.byref(limits),
        ctypes.sizeof(limits),
    ):
        _close_windows_handle(int(job))
        return None
    process = kernel32.OpenProcess(0x0101, False, pid)
    if not process:
        _close_windows_handle(int(job))
        return None
    try:
        if not kernel32.AssignProcessToJobObject(job, process):
            _close_windows_handle(int(job))
            return None
    finally:
        _close_windows_handle(int(process))
    return int(job)


def _terminate_windows_job(job: int) -> bool:
    import ctypes
    from ctypes import wintypes

    kernel32 = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
    kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateJobObject.restype = wintypes.BOOL
    return bool(kernel32.TerminateJobObject(job, 1))


def _close_windows_handle(handle: int) -> None:
    import ctypes
    from ctypes import wintypes

    kernel32 = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.CloseHandle(handle)
