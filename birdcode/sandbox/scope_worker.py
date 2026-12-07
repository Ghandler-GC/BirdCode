"""Linux lifecycle owner: a subreaper adopts orphaned descendants.

This stdlib-only helper owns processes, not filesystem access. The target
argv already contains the selected OS sandbox command.
"""
from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def process_info(pid: int) -> tuple[str, int, str] | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[0], int(fields[1]), fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def member_alive(pid: int, birth: str) -> bool:
    info = process_info(pid)
    return info is not None and info[2] == birth and info[0] not in {"Z", "X"}


def signal_member(pid: int, birth: str, sig: int) -> None:
    """Pin a Linux process before signaling so PID reuse cannot redirect it."""
    pidfd_open = getattr(os, "pidfd_open", None)
    send_signal = getattr(signal, "pidfd_send_signal", None)
    if pidfd_open is not None and send_signal is not None:
        try:
            descriptor = pidfd_open(pid)
        except ProcessLookupError:
            return
        try:
            if member_alive(pid, birth):
                send_signal(descriptor, sig)
        except ProcessLookupError:
            pass
        finally:
            os.close(descriptor)
    elif member_alive(pid, birth):
        os.kill(pid, sig)


def descendants(root_pid: int) -> dict[int, str]:
    children: dict[int, list[tuple[int, str]]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        info = process_info(pid)
        if info is not None and info[0] not in {"Z", "X"}:
            children.setdefault(info[1], []).append((pid, info[2]))
    owned: dict[int, str] = {}
    pending = [root_pid]
    while pending:
        for pid, birth in children.get(pending.pop(), []):
            if pid not in owned:
                owned[pid] = birth
                pending.append(pid)
    return owned


def kill_descendants(root_pid: int, *, freeze_root: bool = False) -> dict[int, str] | None:
    """Stop fork producers before killing; check each PID's birth identity."""
    frozen: dict[int, str] = {}
    try:
        if freeze_root:
            os.kill(root_pid, signal.SIGSTOP)
        for _ in range(32):
            owned = descendants(root_pid)
            new = {pid: birth for pid, birth in owned.items() if frozen.get(pid) != birth}
            for pid, birth in new.items():
                if member_alive(pid, birth):
                    try:
                        signal_member(pid, birth, signal.SIGSTOP)
                    except ProcessLookupError:
                        pass
            frozen.update(new)
            if not new:
                break
        else:
            return None
        for pid, birth in frozen.items():
            if member_alive(pid, birth):
                try:
                    signal_member(pid, birth, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        return frozen
    except (OSError, ValueError, IndexError):
        return None
    finally:
        for pid, birth in frozen.items():
            try:
                if member_alive(pid, birth):
                    signal_member(pid, birth, signal.SIGCONT)
            except OSError:
                pass
        if freeze_root:
            try:
                os.kill(root_pid, signal.SIGCONT)
            except ProcessLookupError:
                pass


def main() -> int:
    status_fd, expected_parent = int(sys.argv[1]), int(sys.argv[2])
    stopping = False

    def stop(*_args):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError("could not establish Linux descendant ownership")
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        raise OSError("could not establish Linux parent-death cleanup")
    if stopping or os.getppid() != expected_parent:
        return 125
    target = subprocess.Popen(sys.argv[3:], close_fds=True)
    root_returncode = None
    try:
        while True:
            if stopping:
                kill_descendants(os.getpid())
            try:
                while True:
                    pid, status = os.waitpid(-1, os.WNOHANG)
                    if pid == 0:
                        break
                    if pid == target.pid:
                        root_returncode = os.waitstatus_to_exitcode(status)
                        target.returncode = root_returncode
                        try:
                            os.write(status_fd, f"{root_returncode}\n".encode())
                        except BrokenPipeError:
                            # The controller may already be cancelling a late
                            # launch; keep adopting/cleaning the entire scope.
                            stopping = True
                        os.close(status_fd)
                        status_fd = -1
            except ChildProcessError:
                return root_returncode if root_returncode is not None else 125
            time.sleep(0.02)
    finally:
        if status_fd >= 0:
            os.close(status_fd)


if __name__ == "__main__":
    code = main()
    if code < 0:
        signal.signal(-code, signal.SIG_DFL)
        os.kill(os.getpid(), -code)
    raise SystemExit(code)
