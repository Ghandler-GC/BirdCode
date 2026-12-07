"""Bounded, best-effort process logs owned by one executor/session."""
from __future__ import annotations

import logging
import os
import re
import uuid
from pathlib import Path

from birdcode.path_security import ensure_no_link_components, ensure_secure_directory

log = logging.getLogger(__name__)
MAX_PROCESS_LOG_BYTES = 64 * 1024 * 1024
MAX_SESSION_LOG_BYTES = 256 * 1024 * 1024
MAX_SESSION_LOG_CAPTURES = 1024


def is_session_output_log(path: str | Path, session_tmp: str | Path) -> bool:
    """Recognize only non-linked stdout/stderr artifacts in this session."""
    root = Path(session_tmp).absolute()
    candidate = Path(path).expanduser().absolute()
    try:
        parts = candidate.relative_to(root / "output-logs").parts
        if len(parts) != 2 or re.fullmatch(r"run-[0-9a-f]{32}", parts[0]) is None:
            return False
        if parts[1] not in {"stdout.log", "stderr.log"}:
            return False
        ensure_no_link_components(candidate, root=root, allow_missing=False)
        return candidate.is_file()
    except (OSError, ValueError):
        return False


class OutputLogStore:
    def __init__(self, *, max_process_bytes: int = MAX_PROCESS_LOG_BYTES,
                 max_session_bytes: int = MAX_SESSION_LOG_BYTES,
                 max_captures: int = MAX_SESSION_LOG_CAPTURES) -> None:
        self.max_process_bytes = max(0, max_process_bytes)
        self.max_session_bytes = max(0, max_session_bytes)
        self.retained_bytes = 0
        self.max_captures = max(0, max_captures)
        self.capture_count = 0

    def capture(self, session_tmp: str | Path) -> OutputCapture:
        return OutputCapture(self, Path(session_tmp))


class OutputCapture:
    """A partial log stays readable, but is never advertised as complete."""

    def __init__(self, store: OutputLogStore, root: Path) -> None:
        self.store = store
        self.paths: dict[str, str] = {}
        self.complete = True
        self.error = ""
        self._descriptors: dict[str, int] = {}
        self._retained = 0
        self._disabled = False
        self._closed = False
        self._root = root.absolute()
        if store.capture_count >= store.max_captures or store.retained_bytes >= store.max_session_bytes:
            self._fail("session output log capacity exceeded")
            return
        store.capture_count += 1
        directory_fd: int | None = None
        logs_fd: int | None = None
        try:
            ensure_no_link_components(self._root, root=self._root.parent)
            self._root.mkdir(mode=0o700, exist_ok=True)
            directory = ensure_secure_directory(self._root / "output-logs", root=self._root)
            run_name = "run-" + uuid.uuid4().hex
            run_dir = directory / run_name
            if os.name != "nt":
                flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                logs_fd = os.open(directory, flags)
                os.mkdir(run_name, mode=0o700, dir_fd=logs_fd)
                directory_fd = os.open(run_name, flags, dir_fd=logs_fd)
            else:
                ensure_secure_directory(run_dir, root=self._root)
            for stream in ("stdout", "stderr"):
                path = run_dir / f"{stream}.log"
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
                if directory_fd is None:
                    ensure_no_link_components(path, root=self._root)
                    descriptor = os.open(path, flags, 0o600)
                else:
                    descriptor = os.open(path.name, flags, 0o600, dir_fd=directory_fd)
                self._descriptors[stream] = descriptor
                self.paths[stream] = str(path)
        except OSError as exc:
            self._fail(f"could not create output logs: {exc}")
        finally:
            for descriptor in (directory_fd, logs_fd):
                if descriptor is not None:
                    try:
                        os.close(descriptor)
                    except OSError as exc:
                        self._fail(f"output log directory close failed: {exc}")

    def mark_incomplete(self, reason: str) -> None:
        self.complete = False
        if not self.error:
            self.error = reason

    def _fail(self, reason: str) -> None:
        self.mark_incomplete(reason)
        self._disabled = True
        try:
            log.warning("Process output log incomplete: %s", reason)
        except Exception as exc:
            # The result still carries the failure if a diagnostic handler fails.
            self.error += f"; diagnostic logger failed: {exc}"

    def write(self, stream: str, chunk: bytes) -> None:
        if self._disabled or self._closed or not chunk:
            return
        allowed = min(len(chunk), self.store.max_process_bytes - self._retained,
                      self.store.max_session_bytes - self.store.retained_bytes)
        try:
            view = memoryview(chunk)[:max(0, allowed)]
            while view:
                written = os.write(self._descriptors[stream], view)
                if written <= 0:
                    raise OSError("output log write made no progress")
                self._retained += written
                self.store.retained_bytes += written
                view = view[written:]
        except OSError as exc:
            self._fail(f"output log write failed: {exc}")
        if allowed < len(chunk) and not self._disabled:
            self._fail("process or session output log capacity exceeded")

    def finish(self) -> None:
        if self._closed:
            return
        self._closed = True
        for stream, descriptor in self._descriptors.items():
            try:
                # A moved or substituted directory cannot supply a recovery path.
                path = ensure_no_link_components(self.paths[stream], root=self._root,
                                                 allow_missing=False)
                opened = os.fstat(descriptor)
                current = path.stat(follow_symlinks=False)
                if (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino):
                    raise OSError("output log path changed during capture")
            except OSError as exc:
                self.paths.pop(stream, None)
                self._fail(f"output log path unavailable: {exc}")
            try:
                os.close(descriptor)
            except OSError as exc:
                self._fail(f"output log close failed: {exc}")
        self._descriptors.clear()

    def notice(self) -> str:
        label = "Output logs" if self.complete else "Output logs incomplete"
        locations = "; ".join(f"{stream}: {path}" for stream, path in self.paths.items())
        detail = f"; {self.error}" if self.error else ""
        return f"[{label}: {locations or 'unavailable'}{detail}; retained until session cleanup]"
