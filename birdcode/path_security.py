"""Safe filesystem access for automatically loaded files and managed state."""

from __future__ import annotations

import errno
import os
import secrets
import stat
from pathlib import Path
from typing import TextIO


class UnsafePathError(OSError):
    """Raised when a managed path contains a link or reparse point."""


def absolute_path(path: str | Path) -> Path:
    """Return a lexical absolute path without following filesystem links."""

    return Path(os.path.abspath(os.path.expanduser(os.fspath(path))))


def is_link_like(path: str | Path) -> bool:
    """Return whether *path* is a symlink, junction, or other reparse point."""

    candidate = Path(path)
    try:
        info = candidate.lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    if stat.S_ISLNK(info.st_mode):
        return True
    is_junction = getattr(candidate, "is_junction", None)
    if callable(is_junction):
        try:
            if is_junction():
                return True
        except OSError:
            return True
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    attributes = getattr(info, "st_file_attributes", 0)
    return bool(attributes & reparse_flag)


def _relative_path(path: str | Path, root: str | Path) -> tuple[Path, Path]:
    candidate = absolute_path(path)
    anchor = absolute_path(root)
    try:
        relative = candidate.relative_to(anchor)
    except ValueError as exc:
        raise UnsafePathError(f"path escapes managed root: {candidate}") from exc
    return anchor, relative


def _raise_link(path: Path) -> None:
    raise UnsafePathError(f"managed path cannot contain a link or reparse point: {path}")


def ensure_no_link_components(
    path: str | Path,
    *,
    root: str | Path,
    allow_missing: bool = True,
) -> Path:
    """Validate every component below *root* without following links."""

    anchor, relative = _relative_path(path, root)
    current = anchor
    for part in relative.parts:
        current /= part
        try:
            current.lstat()
        except FileNotFoundError:
            if allow_missing:
                continue
            raise
        except OSError as exc:
            raise UnsafePathError(f"cannot inspect managed path: {current}") from exc
        if is_link_like(current):
            _raise_link(current)
    return anchor / relative


def _open_directory_fd(path: Path, root: Path) -> int:
    """Open *path* beneath *root*, rejecting links in every component."""

    anchor, relative = _relative_path(path, root)
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    root_fd = os.open(anchor, flags)
    current_fd = root_fd
    try:
        for part in relative.parts:
            next_fd = os.open(
                part,
                flags | getattr(os, "O_NOFOLLOW", 0),
                dir_fd=current_fd,
            )
            info = os.fstat(next_fd)
            if not stat.S_ISDIR(info.st_mode):
                os.close(next_fd)
                raise NotADirectoryError(path)
            if current_fd != root_fd:
                os.close(current_fd)
            current_fd = next_fd
        if current_fd == root_fd:
            return root_fd
        os.close(root_fd)
        return current_fd
    except BaseException:
        if current_fd != root_fd:
            os.close(current_fd)
        os.close(root_fd)
        raise


def ensure_secure_directory(
    path: str | Path,
    *,
    root: str | Path,
    mode: int = 0o700,
) -> Path:
    """Create a managed directory while rejecting link-like components."""

    anchor, relative = _relative_path(path, root)
    if is_link_like(anchor):
        _raise_link(anchor)
    anchor.mkdir(parents=True, exist_ok=True)

    if os.name == "nt":
        current = anchor
        for part in relative.parts:
            current /= part
            if is_link_like(current):
                _raise_link(current)
            current.mkdir(exist_ok=True, mode=mode)
            if is_link_like(current) or not current.is_dir():
                _raise_link(current)
        return anchor / relative

    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    current_fd = os.open(anchor, flags)
    try:
        for index, part in enumerate(relative.parts):
            try:
                os.mkdir(part, mode=mode, dir_fd=current_fd)
            except FileExistsError:
                pass
            try:
                next_fd = os.open(
                    part,
                    flags | getattr(os, "O_NOFOLLOW", 0),
                    dir_fd=current_fd,
                )
            except OSError as exc:
                if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                    _raise_link(anchor / relative)
                raise
            info = os.fstat(next_fd)
            if not stat.S_ISDIR(info.st_mode):
                os.close(next_fd)
                raise NotADirectoryError(anchor / relative)
            if index == len(relative.parts) - 1:
                os.fchmod(next_fd, mode)
            os.close(current_fd)
            current_fd = next_fd
    finally:
        os.close(current_fd)
    return anchor / relative


def secure_read_bytes(
    path: str | Path,
    *,
    root: str | Path,
    max_bytes: int | None = None,
) -> bytes:
    """Read a regular file beneath *root* without following links."""

    anchor, relative = _relative_path(path, root)
    if not relative.parts:
        raise IsADirectoryError(anchor)
    candidate = anchor / relative
    ensure_no_link_components(candidate, root=anchor, allow_missing=False)

    if os.name == "nt":
        descriptor = os.open(candidate, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    else:
        parent_fd = _open_directory_fd(candidate.parent, anchor)
        try:
            descriptor = os.open(
                candidate.name,
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
                dir_fd=parent_fd,
            )
        finally:
            os.close(parent_fd)
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode):
            raise UnsafePathError(f"managed file must be a regular file: {candidate}")
        if max_bytes is not None and opened.st_size > max_bytes:
            raise OSError(f"managed file exceeds {max_bytes} bytes: {candidate}")
        chunks: list[bytes] = []
        bytes_read = 0
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            bytes_read += len(chunk)
            if max_bytes is not None and bytes_read > max_bytes:
                raise OSError(f"managed file exceeds {max_bytes} bytes: {candidate}")
            chunks.append(chunk)
        if os.name == "nt":
            ensure_no_link_components(candidate, root=anchor, allow_missing=False)
            current = candidate.lstat()
            if (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino):
                raise UnsafePathError(f"managed file changed while opening: {candidate}")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def secure_read_text(
    path: str | Path,
    *,
    root: str | Path,
    encoding: str = "utf-8",
    errors: str = "strict",
    max_bytes: int | None = None,
) -> str:
    return secure_read_bytes(path, root=root, max_bytes=max_bytes).decode(
        encoding, errors=errors
    )


def secure_atomic_write_text(
    path: str | Path,
    content: str,
    *,
    root: str | Path,
    mode: int = 0o600,
    overwrite: bool = True,
) -> None:
    """Publish a complete managed file, optionally refusing existing names."""

    anchor, relative = _relative_path(path, root)
    if not relative.parts:
        raise IsADirectoryError(anchor)
    candidate = anchor / relative
    ensure_secure_directory(candidate.parent, root=anchor)
    if is_link_like(candidate):
        _raise_link(candidate)

    if os.name == "nt":
        temporary = candidate.parent / f".{candidate.name}.{secrets.token_hex(8)}.tmp"
        descriptor = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
            mode,
        )
        try:
            opened = os.fstat(descriptor)
            ensure_no_link_components(
                candidate.parent, root=anchor, allow_missing=False
            )
            current = temporary.lstat()
            if (
                not stat.S_ISREG(opened.st_mode)
                or is_link_like(temporary)
                or (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino)
            ):
                raise UnsafePathError(
                    f"managed temporary file changed while opening: {temporary}"
                )
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
                descriptor = -1
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            ensure_no_link_components(candidate.parent, root=anchor, allow_missing=False)
            if overwrite:
                os.replace(temporary, candidate)
            else:
                # Windows rename refuses an existing destination.
                os.rename(temporary, candidate)
        finally:
            if descriptor >= 0:
                os.close(descriptor)
            temporary.unlink(missing_ok=True)
        return

    parent_fd = _open_directory_fd(candidate.parent, anchor)
    temporary_name = f".{candidate.name}.{secrets.token_hex(8)}.tmp"
    try:
        descriptor = os.open(
            temporary_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            mode,
            dir_fd=parent_fd,
        )
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if not overwrite:
            # Link the fully written inode without replacing an existing name.
            os.link(temporary_name, candidate.name, src_dir_fd=parent_fd,
                    dst_dir_fd=parent_fd, follow_symlinks=False)
            return
        try:
            os.replace(
                temporary_name,
                candidate.name,
                src_dir_fd=parent_fd,
                dst_dir_fd=parent_fd,
            )
        except TypeError:
            # Test doubles and uncommon POSIX runtimes may omit dir_fd support.
            # The parent was opened and validated above; revalidate before the
            # compatibility call that uses full paths.
            ensure_no_link_components(
                candidate.parent, root=anchor, allow_missing=False
            )
            os.replace(candidate.parent / temporary_name, candidate)
    finally:
        try:
            os.unlink(temporary_name, dir_fd=parent_fd)
        except FileNotFoundError:
            pass
        os.close(parent_fd)


def secure_append_text(
    path: str | Path,
    content: str,
    *,
    root: str | Path,
    mode: int = 0o600,
    locked: bool = True,
) -> None:
    """Append to a regular managed file without following links."""
    if locked:
        # Local import avoids a cycle: locking uses this module's path checks.
        from birdcode.locking import state_file_lock

        with state_file_lock(path):
            _secure_append_text(path, content, root=root, mode=mode)
    else:
        _secure_append_text(path, content, root=root, mode=mode)


def _secure_append_text(
    path: str | Path, content: str, *, root: str | Path, mode: int,
) -> None:

    anchor, relative = _relative_path(path, root)
    if not relative.parts:
        raise IsADirectoryError(anchor)
    candidate = anchor / relative
    ensure_secure_directory(candidate.parent, root=anchor)
    if is_link_like(candidate):
        _raise_link(candidate)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    if os.name == "nt":
        descriptor = os.open(candidate, flags, mode)
    else:
        parent_fd = _open_directory_fd(candidate.parent, anchor)
        try:
            descriptor = os.open(candidate.name, flags, mode, dir_fd=parent_fd)
        finally:
            os.close(parent_fd)
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode):
            raise UnsafePathError(f"managed file must be a regular file: {candidate}")
        if os.name == "nt":
            ensure_no_link_components(candidate, root=anchor, allow_missing=False)
            current = candidate.lstat()
            if (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino):
                raise UnsafePathError(
                    f"managed file changed while opening: {candidate}"
                )
        if os.name != "nt":
            os.fchmod(descriptor, mode)
        remaining = memoryview(content.encode("utf-8"))
        while remaining:
            written = os.write(descriptor, remaining)
            if written <= 0:
                raise OSError("append made no progress")
            remaining = remaining[written:]
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def secure_open_append_text(
    path: str | Path,
    *,
    root: str | Path,
    mode: int = 0o600,
) -> TextIO:
    """Open a managed regular file for persistent text appends."""

    anchor, relative = _relative_path(path, root)
    if not relative.parts:
        raise IsADirectoryError(anchor)
    candidate = anchor / relative
    ensure_secure_directory(candidate.parent, root=anchor)
    if is_link_like(candidate):
        _raise_link(candidate)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    if os.name == "nt":
        descriptor = os.open(candidate, flags, mode)
    else:
        parent_fd = _open_directory_fd(candidate.parent, anchor)
        try:
            descriptor = os.open(candidate.name, flags, mode, dir_fd=parent_fd)
        finally:
            os.close(parent_fd)
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode):
            raise UnsafePathError(f"managed file must be a regular file: {candidate}")
        ensure_no_link_components(candidate, root=anchor, allow_missing=False)
        current = candidate.lstat()
        if (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino):
            raise UnsafePathError(f"managed file changed while opening: {candidate}")
        if os.name != "nt":
            os.fchmod(descriptor, mode)
        stream = os.fdopen(descriptor, "a", encoding="utf-8")
        descriptor = -1
        return stream
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def secure_move(
    source: str | Path, destination: str | Path, *, root: str | Path,
    exclusive: bool = False,
) -> None:
    """Move within a managed root; exclusive publication never replaces a name.

    Normal moves are used only into a consumer's unique processing directory.
    Exclusive moves return claimed messages to an inbox without clobbering it.
    """
    anchor, source_relative = _relative_path(source, root)
    _, destination_relative = _relative_path(destination, root)
    origin = anchor / source_relative
    target = anchor / destination_relative
    ensure_no_link_components(origin, root=anchor, allow_missing=False)
    ensure_no_link_components(target, root=anchor)
    if os.name == "nt":
        os.rename(origin, target)
        return
    source_fd = _open_directory_fd(origin.parent, anchor)
    try:
        target_fd = _open_directory_fd(target.parent, anchor)
        try:
            if exclusive:
                os.link(origin.name, target.name, src_dir_fd=source_fd,
                        dst_dir_fd=target_fd, follow_symlinks=False)
                os.unlink(origin.name, dir_fd=source_fd)
            else:
                os.rename(origin.name, target.name, src_dir_fd=source_fd, dst_dir_fd=target_fd)
        finally:
            os.close(target_fd)
    finally:
        os.close(source_fd)


def secure_unlink(path: str | Path, *, root: str | Path) -> bool:
    """Unlink one managed entry using its verified parent directory."""

    anchor, relative = _relative_path(path, root)
    if not relative.parts:
        raise UnsafePathError(f"refusing to unlink managed root: {anchor}")
    candidate = anchor / relative
    ensure_no_link_components(candidate.parent, root=anchor, allow_missing=False)
    if os.name == "nt":
        try:
            candidate.unlink()
        except FileNotFoundError:
            return False
        return True
    parent_fd = _open_directory_fd(candidate.parent, anchor)
    try:
        try:
            os.unlink(candidate.name, dir_fd=parent_fd)
        except FileNotFoundError:
            return False
        return True
    finally:
        os.close(parent_fd)


def secure_remove_tree(path: str | Path, *, root: str | Path) -> bool:
    """Remove a managed directory and everything in it without following links.

    Return False when it does not exist. A link anywhere on the way is refused.
    """

    anchor, relative = _relative_path(path, root)
    if not relative.parts:
        raise UnsafePathError(f"refusing to remove managed root: {anchor}")
    candidate = anchor / relative
    try:
        ensure_no_link_components(candidate, root=anchor, allow_missing=False)
    except FileNotFoundError:
        return False
    for child in candidate.iterdir():
        if child.is_dir() and not is_link_like(child):
            secure_remove_tree(child, root=anchor)
        else:
            secure_unlink(child, root=anchor)
    os.rmdir(candidate)
    return True


__all__ = [
    "UnsafePathError",
    "absolute_path",
    "ensure_no_link_components",
    "ensure_secure_directory",
    "is_link_like",
    "secure_append_text",
    "secure_atomic_write_text",
    "secure_open_append_text",
    "secure_read_bytes",
    "secure_read_text",
    "secure_remove_tree",
    "secure_unlink",
]
