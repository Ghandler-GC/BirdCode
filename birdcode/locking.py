"""Bounded cross-platform lock acquisition helpers."""

from __future__ import annotations

import errno
import hashlib
import os
import stat
import time
import asyncio
from contextlib import contextmanager, asynccontextmanager
from pathlib import Path
from typing import Iterator

from birdcode.path_security import (
    absolute_path,
    ensure_no_link_components,
    ensure_secure_directory,
    is_link_like,
)

DEFAULT_LOCK_TIMEOUT = 3.0
_POLL_INTERVAL = 0.05


def acquire_file_lock(
    fd: int,
    *,
    exclusive: bool = True,
    timeout: float = DEFAULT_LOCK_TIMEOUT,
) -> None:
    deadline = time.monotonic() + max(0.0, timeout)
    if os.name == "nt":  # pragma: no cover - exercised on native Windows.
        import msvcrt

        mode = msvcrt.LK_NBLCK
        while True:
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                msvcrt.locking(fd, mode, 1)
                return
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("timed out acquiring file lock")
                time.sleep(_POLL_INTERVAL)

    import fcntl

    mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    while True:
        try:
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
            return
        except OSError as exc:
            if exc.errno not in {errno.EACCES, errno.EAGAIN}:
                raise
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out acquiring file lock") from exc
            time.sleep(_POLL_INTERVAL)


def release_file_lock(fd: int) -> None:
    if os.name == "nt":  # pragma: no cover - exercised on native Windows.
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        return

    import fcntl

    fcntl.flock(fd, fcntl.LOCK_UN)


def state_lock_path(data_path: str | Path) -> Path:
    """Map one managed state file to a stable user-private sidecar lock."""

    canonical = os.path.normcase(os.fspath(absolute_path(data_path)))
    digest = hashlib.sha256(os.fsencode(canonical)).hexdigest()
    return absolute_path(Path.home()) / ".birdcode" / "locks" / f"{digest}.lock"


class SidecarLock:
    """A private OS lock, held until close (also usable as a transaction lock)."""

    def __init__(
        self, path: str | Path, *, root: str | Path,
        exclusive: bool = True, timeout: float = DEFAULT_LOCK_TIMEOUT,
    ) -> None:
        self.path = absolute_path(path)
        self.root = absolute_path(root)
        self.exclusive = exclusive
        self.timeout = timeout
        self._fd: int | None = None
        self._pid = os.getpid()

    def acquire(self) -> SidecarLock:
        if self._fd is not None:
            raise RuntimeError("lock is already acquired")
        ensure_secure_directory(self.path.parent, root=self.root, mode=0o700)
        if is_link_like(self.path):
            raise OSError(f"state lock cannot be a link: {self.path}")
        fd = os.open(
            self.path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0), 0o600,
        )
        acquired = False
        try:
            self._validate(fd)
            if os.name != "nt":
                os.fchmod(fd, 0o600)
            acquire_file_lock(fd, exclusive=self.exclusive, timeout=self.timeout)
            acquired = True
            self._validate(fd)
            self._fd = fd
            self._pid = os.getpid()
            return self
        except BaseException:
            try:
                if acquired:
                    release_file_lock(fd)
            finally:
                os.close(fd)
            raise

    def _validate(self, fd: int) -> None:
        ensure_no_link_components(self.path, root=self.root, allow_missing=False)
        opened = os.fstat(fd)
        current = self.path.lstat()
        if (not stat.S_ISREG(opened.st_mode)
                or (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino)):
            raise OSError(f"state lock changed while acquiring: {self.path}")

    def assert_owned(self) -> None:
        if self._fd is None or self._pid != os.getpid():
            raise RuntimeError("ownership lock is closed or belongs to another process")
        self._validate(self._fd)

    def close(self) -> None:
        fd, self._fd = self._fd, None
        if fd is not None:
            try:
                if self._pid == os.getpid():
                    release_file_lock(fd)
            finally:
                os.close(fd)

    def __enter__(self) -> SidecarLock:
        return self.acquire()

    def __exit__(self, *_args) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except OSError:
            pass


def state_ownership_lock(
    data_path: str | Path, *, timeout: float = DEFAULT_LOCK_TIMEOUT,
) -> SidecarLock:
    return SidecarLock(state_lock_path(data_path), root=Path.home(), timeout=timeout)


@contextmanager
def state_file_lock(
    data_path: str | Path, *, timeout: float = DEFAULT_LOCK_TIMEOUT
) -> Iterator[None]:
    """Serialize the complete read-modify-write transaction for one state file."""
    with state_ownership_lock(data_path, timeout=timeout):
        yield


@asynccontextmanager
async def async_state_file_lock(data_path: str | Path):
    """Acquire off the event loop and reclaim even a cancelled acquisition."""
    ownership = state_ownership_lock(data_path)
    acquisition = asyncio.create_task(asyncio.to_thread(ownership.acquire))
    try:
        await asyncio.shield(acquisition)
    except BaseException:
        # A second cancellation must not orphan a still-running lock attempt.
        acquisition.add_done_callback(lambda _task: ownership.close())
        try:
            await asyncio.shield(acquisition)
        except BaseException:
            pass
        finally:
            ownership.close()
        raise
    try:
        yield
    finally:
        ownership.close()
