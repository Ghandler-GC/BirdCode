"""Serialize a session's index and collection across threads and processes."""
from __future__ import annotations

import threading
from typing import Any

from birdcode.locking import (
    DEFAULT_LOCK_TIMEOUT,
    SidecarLock,
)


class HistoryLock:
    def __init__(self, owner: Any) -> None:
        self.owner = owner
        self.thread_lock = threading.RLock()
        self.depth = 0
        self.handle: SidecarLock | None = None
        self.stamp = object()

    def _stamp(self):
        try:
            stat = self.owner.state_path.stat()
            return stat.st_ino, stat.st_mtime_ns, stat.st_size
        except FileNotFoundError:
            return None

    def __enter__(self):
        if not self.thread_lock.acquire(timeout=DEFAULT_LOCK_TIMEOUT):
            raise TimeoutError("timed out acquiring history thread lock")
        try:
            if self.depth == 0:
                path = self.owner.session_dir / ".history.lock"
                self.handle = SidecarLock(path, root=self.owner.session_dir).acquire()
                if self._stamp() != self.stamp:
                    if self._stamp() is None and any(scope.snapshots for scope in self.owner._scopes.values()):
                        self.owner._gc_safe = False
                    self.owner._empty_state()
                    self.owner._load_state()
                    from .history import _LEGACY_SCOPE_ID, _ScopeState
                    self.owner._scopes.setdefault(_LEGACY_SCOPE_ID, _ScopeState(_LEGACY_SCOPE_ID))
            self.depth += 1
            return self
        except BaseException:
            if self.handle is not None and self.depth == 0:
                self.handle.close()
                self.handle = None
            self.thread_lock.release()
            raise

    def __exit__(self, exc_type, exc, tb):
        try:
            self.depth -= 1
            if self.depth == 0:
                self.stamp = self._stamp() if exc_type is None else object()
                handle = self.handle
                if handle is None:
                    raise RuntimeError("history file lock is not open")
                try:
                    handle.close()
                finally:
                    self.handle = None
        finally:
            self.thread_lock.release()
