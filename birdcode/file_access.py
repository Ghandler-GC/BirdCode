"""File transactions with private path locks and locks on the target itself.

This protocol coordinates cooperating file tools. POSIX advisory locks cannot
stop an editor or shell command that ignores them, or an external path rename.
"""

from __future__ import annotations

import bisect
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
import hashlib
import io
import os
from pathlib import Path
import re
import stat
import tempfile
import time
from typing import BinaryIO, Iterator

from birdcode.locking import DEFAULT_LOCK_TIMEOUT, acquire_file_lock, release_file_lock, state_file_lock


class FileConflictError(RuntimeError):
    pass


def _open_target(path: Path, *, exclusive: bool, create: bool = False, mode: int = 0o666) -> int:
    if os.name == "nt":
        from birdcode.windows_file import open_shared_file
        return open_shared_file(path, exclusive=exclusive, create=create)
    flags = os.O_RDWR if exclusive else os.O_RDONLY
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    if create:
        flags |= os.O_CREAT | os.O_EXCL
    return os.open(path, flags, mode)


@contextmanager
def _staged_file(path: Path, *, mode: int = 0o600) -> Iterator[tuple[Path, BinaryIO]]:
    # Same filesystem as the destination, and a private directory protecting
    # both the temporary name and unpublished content from other users.
    directory = Path(tempfile.mkdtemp(prefix=".birdcode-write-", dir=path.parent))
    temporary = directory / "content"
    try:
        fd = _open_target(temporary, exclusive=True, create=True, mode=mode)
        with os.fdopen(fd, "r+b", buffering=0) as handle:
            yield temporary, handle
    finally:
        # A cleanup failure after publication must not report the committed
        # write as a rejected operation. Never recursively delete this path.
        with suppress(OSError):
            temporary.unlink()
        with suppress(OSError):
            directory.rmdir()


def _copy_metadata(source: Path, source_fd: int, temporary: Path, target_fd: int) -> None:
    if os.name == "nt":
        from birdcode.windows_file import copy_dacl
        copy_dacl(source, temporary)
        return
    observed = os.fstat(source_fd)
    staged = os.fstat(target_fd)
    if (staged.st_uid, staged.st_gid) != (observed.st_uid, observed.st_gid):
        os.fchown(target_fd, observed.st_uid, observed.st_gid)
    os.fchmod(target_fd, stat.S_IMODE(observed.st_mode))
    attributes = set(os.listxattr(source_fd))
    for name in set(os.listxattr(target_fd)) - attributes:
        os.removexattr(target_fd, name)
    for name in attributes:
        os.setxattr(target_fd, name, os.getxattr(source_fd, name))


def _publish_replacement(source: Path, destination: Path) -> None:
    if os.name == "nt":
        from birdcode.windows_file import replace_file
        replace_file(source, destination)
    else:
        os.replace(source, destination)


def _sync_directory(path: Path) -> None:
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _write_bytes(handle: BinaryIO, data: bytes) -> None:
    handle.seek(0)
    remaining = memoryview(data)
    while remaining:
        written = handle.write(remaining)
        if written is None or written <= 0:
            raise OSError("target file write made no progress")
        remaining = remaining[written:]
    handle.truncate(len(data))
    handle.flush()
    os.fsync(handle.fileno())


@dataclass(frozen=True)
class FileVersion:
    device: int
    inode: int
    mtime_ns: int
    size: int
    digest: str

    @property
    def identity(self) -> tuple[int, int]:
        return self.device, self.inode

    @classmethod
    def from_bytes(cls, data: bytes, observed: os.stat_result) -> FileVersion:
        return cls(
            observed.st_dev,
            observed.st_ino,
            observed.st_mtime_ns,
            len(data),
            hashlib.sha256(data).hexdigest(),
        )


@dataclass(frozen=True)
class FileSnapshot:
    data: bytes
    version: FileVersion

    @property
    def text(self) -> str:
        # Match Path.read_text's universal-newline behavior, retaining raw
        # bytes separately for fingerprints and exact history backups.
        return io.StringIO(self.data.decode("utf-8"), newline=None).read()


_PLATFORM_NEWLINE = "\r\n" if os.name == "nt" else "\n"
_CRLF = re.compile("\r\n")


def detect_newline(data: bytes | str) -> str | None:
    """Return the dominant line ending in ``data``; None if it has no breaks."""
    crlf, cr, lf = ("\r\n", "\r", "\n") if isinstance(data, str) else (b"\r\n", b"\r", b"\n")
    pairs = data.count(crlf)  # type: ignore[arg-type]
    counts = {
        "\r\n": pairs,
        "\n": data.count(lf) - pairs,  # type: ignore[arg-type]
        "\r": data.count(cr) - pairs,  # type: ignore[arg-type]
    }
    dominant = max(counts, key=lambda newline: counts[newline])
    return dominant if counts[dominant] else None


def encode_text(content: str, newline: str | None = None) -> bytes:
    """Encode model text (``\\n`` line breaks) with ``newline`` line endings.

    ``None`` selects the platform default, used for files without an
    existing style such as newly created ones.
    """
    target = newline or _PLATFORM_NEWLINE
    if target != "\n":
        content = content.replace("\r\n", "\n").replace("\n", target)
    return content.encode("utf-8")


def replace_preserving_newlines(
    snapshot: FileSnapshot, start: int, end: int, replacement: str
) -> bytes:
    """Replace ``snapshot.text[start:end]`` without rewriting other line endings.

    ``snapshot.text`` uses universal newlines, which is what the model reads.
    Only ``\\r\\n`` changes length under that normalization, so offsets are
    mapped back to the raw text through the positions of those pairs. Line
    breaks in ``replacement`` follow the replaced region's style, then the
    file's dominant style, then the platform default.
    """
    raw = snapshot.data.decode("utf-8")
    # Normalized index of the "\n" produced by each "\r\n" pair.
    pair_indices = [match.start() - rank for rank, match in enumerate(_CRLF.finditer(raw))]
    raw_start = start + bisect.bisect_left(pair_indices, start)
    raw_end = end + bisect.bisect_left(pair_indices, end)
    region = raw[raw_start:raw_end]
    newline = detect_newline(region) or detect_newline(raw)
    replaced = encode_text(replacement, newline).decode("utf-8")
    return (raw[:raw_start] + replaced + raw[raw_end:]).encode("utf-8")


def _windows_file_lock(
    fd: int,
    *,
    exclusive: bool,
    unlock: bool = False,
    timeout: float = DEFAULT_LOCK_TIMEOUT,
) -> None:
    import ctypes
    from ctypes import wintypes
    import msvcrt

    class Overlapped(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_size_t),
            ("InternalHigh", ctypes.c_size_t),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    # These ctypes/CRT APIs exist only on Windows, whereas the module is also
    # imported and type-checked on Linux.
    kernel = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
    last_error = getattr(ctypes, "get_last_error")
    win_error = getattr(ctypes, "WinError")
    handle = wintypes.HANDLE(getattr(msvcrt, "get_osfhandle")(fd))
    overlapped = Overlapped()
    if unlock:
        function = kernel.UnlockFileEx
        function.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.POINTER(Overlapped),
        ]
        function.restype = wintypes.BOOL
        if not function(handle, 0, 0xFFFFFFFF, 0xFFFFFFFF, ctypes.byref(overlapped)):
            raise win_error(last_error())
        return

    function = kernel.LockFileEx
    function.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(Overlapped),
    ]
    function.restype = wintypes.BOOL
    # Cover growth beyond EOF as well as empty files; never write a lock byte.
    flags = 1 | (2 if exclusive else 0)  # FAIL_IMMEDIATELY / EXCLUSIVE_LOCK
    deadline = time.monotonic() + max(0.0, timeout)
    while not function(
        handle, flags, 0, 0xFFFFFFFF, 0xFFFFFFFF, ctypes.byref(overlapped)
    ):
        error = last_error()
        if error != 33:  # ERROR_LOCK_VIOLATION
            raise win_error(error)
        if time.monotonic() >= deadline:
            raise TimeoutError("timed out acquiring target file lock")
        time.sleep(0.05)


def _acquire_target_lock(fd: int, *, exclusive: bool, timeout: float) -> None:
    if os.name == "nt":
        _windows_file_lock(fd, exclusive=exclusive, timeout=timeout)
    else:
        acquire_file_lock(fd, exclusive=exclusive, timeout=timeout)


def _release_target_lock(fd: int) -> None:
    if os.name == "nt":
        _windows_file_lock(fd, exclusive=True, unlock=True)
    else:
        release_file_lock(fd)


@dataclass
class LockedFile:
    path: Path
    handle: BinaryIO
    exclusive: bool
    create: bool = False
    preserve_identity: bool = False
    published: bool = False
    staged_path: Path | None = None

    def _validate_identity(self) -> os.stat_result:
        opened = os.fstat(self.handle.fileno())
        if self.create and not self.published:
            if self.path.exists() or self.path.is_symlink():
                raise FileExistsError(self.path)
            return opened
        try:
            current = self.path.stat(follow_symlinks=False)
        except FileNotFoundError as exc:
            raise FileConflictError(
                "file disappeared while accessing it; read it again"
            ) from exc
        if not stat.S_ISREG(current.st_mode) or (opened.st_dev, opened.st_ino) != (
            current.st_dev,
            current.st_ino,
        ):
            raise FileConflictError(
                "file was replaced while accessing it; read it again"
            )
        return opened

    def snapshot(self) -> FileSnapshot:
        before = self._validate_identity()
        self.handle.seek(0)
        data = self.handle.read()
        after = self._validate_identity()
        if (before.st_mtime_ns, before.st_ctime_ns, before.st_size) != (
            after.st_mtime_ns,
            after.st_ctime_ns,
            after.st_size,
        ) or len(data) != after.st_size:
            raise FileConflictError("file changed while reading it; read it again")
        return FileSnapshot(data, FileVersion.from_bytes(data, after))

    def write(self, content: str | bytes, *, expected: FileVersion) -> FileVersion:
        """Write ``content``; ``bytes`` are written exactly, ``str`` uses the platform newline."""
        if not self.exclusive:
            raise RuntimeError("writing requires an exclusive target file lock")
        # History acquisition can take time. Reject changes observed just
        # before commit too, without pretending this is a filesystem CAS.
        if self.snapshot().version != expected:
            raise FileConflictError("file changed before writing; read it again")
        data = content if isinstance(content, bytes) else encode_text(content)
        if self.create:
            _write_bytes(self.handle, data)
            # The private staged file is published exclusively, never replacing
            # a destination created by an editor or another process.
            source = self.staged_path
            if source is None:
                raise RuntimeError("missing staged file path")
            os.link(source, self.path)
            self.published = True
            source.unlink()
            _sync_directory(self.path.parent)
        elif self.preserve_identity:
            # Explicit per-file sandbox mounts cannot be replaced. This is a
            # fixed policy choice, never a fallback from failed replacement.
            if os.fstat(self.handle.fileno()).st_nlink != 1:
                raise FileConflictError("cannot write a hard-linked file through a single-file authorization")
            _write_bytes(self.handle, data)
        else:
            before = self._validate_identity()
            with _staged_file(self.path) as (temporary, handle):
                if os.name == "nt":
                    _copy_metadata(self.path, self.handle.fileno(), temporary, handle.fileno())
                _write_bytes(handle, data)
                if os.name != "nt":
                    _copy_metadata(self.path, self.handle.fileno(), temporary, handle.fileno())
                    os.fsync(handle.fileno())
                if self.snapshot().version != expected or self._validate_identity().st_ctime_ns != before.st_ctime_ns:
                    raise FileConflictError("file changed before replacement; read it again")
                staged = os.fstat(handle.fileno())
                current = temporary.stat(follow_symlinks=False)
                if staged.st_nlink != 1 or (staged.st_dev, staged.st_ino) != (current.st_dev, current.st_ino):
                    raise FileConflictError("staged file changed before replacement")
                # Windows rename requires closed handles. The stable path lock
                # still spans version validation and publication; Linux also
                # retains the original inode lock until transaction exit.
                handle.close()
                if os.name == "nt":
                    _release_target_lock(self.handle.fileno())
                    self.handle.close()
                _publish_replacement(temporary, self.path)
                _sync_directory(self.path.parent)
                observed = self.path.stat(follow_symlinks=False)
                if (observed.st_dev, observed.st_ino) != (staged.st_dev, staged.st_ino):
                    raise FileConflictError("file changed after replacement; read it again")
                return FileVersion.from_bytes(data, observed)
        observed = self._validate_identity()
        if observed.st_size != len(data):
            raise FileConflictError("file changed during writing; read it again")
        return FileVersion.from_bytes(data, observed)


@contextmanager
def locked_file(
    path: Path,
    *,
    exclusive: bool = False,
    create: bool = False,
    preserve_identity: bool = False,
    timeout: float = DEFAULT_LOCK_TIMEOUT,
    authorized_identity: tuple[int | None, int | None] | None = None,
) -> Iterator[LockedFile]:
    if create and not exclusive:
        raise ValueError("creating requires an exclusive lock")
    if authorized_identity == (None, None) and not create:
        raise PermissionError("Previously absent authorized file now exists")
    # A replacement changes the inode, but must not split cooperating writers
    # into two independent locks for the same path. Retain the target lock too
    # so hard-link aliases and readers keep the existing coordination protocol.
    path_guard = state_file_lock(path.resolve(strict=False), timeout=timeout) if exclusive else nullcontext()
    with path_guard:
        if create and not preserve_identity:
            if path.exists() or path.is_symlink():
                raise FileExistsError(path)
            with _staged_file(path, mode=0o666) as (temporary, handle):
                # BinaryIO.name from fdopen is an integer, so retain the trusted
                # publication source explicitly in the transaction.
                target = LockedFile(path, handle, exclusive, create=True, staged_path=temporary)
                yield target
        else:
            with _locked_target(path, exclusive=exclusive, create=create, timeout=timeout,
                                authorized_identity=authorized_identity) as target:
                target.preserve_identity = preserve_identity
                yield target


@contextmanager
def _locked_target(
    path: Path, *, exclusive: bool, create: bool, timeout: float,
    authorized_identity: tuple[int | None, int | None] | None = None,
) -> Iterator[LockedFile]:
    if create and not exclusive:
        raise ValueError("creating requires an exclusive lock")
    # Never truncate on open: wait for the lock and validate the version first.
    fd = _open_target(path, exclusive=exclusive, create=create)
    handle: BinaryIO | None = None
    acquired = False
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("target is not a regular file")
        if authorized_identity is not None and authorized_identity != (None, None):
            opened = os.fstat(fd)
            if (opened.st_dev, opened.st_ino) != authorized_identity:
                raise PermissionError("Authorized file identity changed while opening it")
        _acquire_target_lock(fd, exclusive=exclusive, timeout=timeout)
        acquired = True
        handle = os.fdopen(fd, "r+b" if exclusive else "rb", buffering=0)
        target = LockedFile(path, handle, exclusive)
        target._validate_identity()
        yield target
    finally:
        if handle is None:
            try:
                if acquired:
                    _release_target_lock(fd)
            finally:
                os.close(fd)
        elif not handle.closed:
            try:
                _release_target_lock(handle.fileno())
            finally:
                handle.close()


def read_snapshot(path: Path, *, authorized_identity: tuple[int | None, int | None] | None = None) -> FileSnapshot:
    with locked_file(path, authorized_identity=authorized_identity) as target:
        return target.snapshot()
