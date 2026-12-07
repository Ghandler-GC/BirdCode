from __future__ import annotations

from pathlib import Path
import threading

from birdcode.file_access import FileVersion, read_snapshot


_CACHED_VERSION = object()


class FileStateCache:
    """Tracks which files have been read, enforcing read-before-edit.

    Stores a content fingerprint and file identity for each observed version.
    The mtime map remains available to legacy embedders; it is not sufficient
    on its own to authorize a write.
    EditFile and WriteFile check the cache before proceeding:
      - Gate 1: file must have been read (present in cache).
      - Gate 2: identity, timestamp, size and content must match the read version.
    """

    def __init__(self) -> None:
        self._cache: dict[str, int] = {}
        self._versions: dict[str, FileVersion] = {}
        self._lock = threading.RLock()

    def clone(self) -> "FileStateCache":
        """Return an independent snapshot of the current cache."""
        cloned = FileStateCache()
        with self._lock:
            cloned._cache = dict(self._cache)
            cloned._versions = dict(self._versions)
        return cloned

    def export_versions(self, limit: int) -> list[tuple[str, FileVersion]]:
        """The most recently recorded exact versions, oldest first."""
        with self._lock:
            return list(self._versions.items())[-limit:] if limit > 0 else []

    def record(self, path: str, mtime_ns: int | FileVersion) -> None:
        """Record the exact version read/written, accepting legacy mtimes safely."""
        version = mtime_ns if isinstance(mtime_ns, FileVersion) else None
        if version is None:
            try:
                observed = read_snapshot(Path(path)).version
                if observed.mtime_ns == mtime_ns:
                    version = observed
            except (OSError, RuntimeError):
                pass
        with self._lock:
            self._cache[path] = mtime_ns if isinstance(mtime_ns, int) else mtime_ns.mtime_ns
            if version is not None:
                # Re-insert so export_versions keeps the most recent reads.
                self._versions.pop(path, None)
                self._versions[path] = version
            else:
                self._versions.pop(path, None)

    def observed(self, path: str) -> FileVersion | None:
        with self._lock:
            return self._versions.get(path)

    def has_record(self, path: str) -> bool:
        with self._lock:
            return path in self._cache

    def check(self, path: str, current: FileVersion | None = None, *,
              expected: FileVersion | None | object = _CACHED_VERSION) -> tuple[bool, str]:
        """Check whether the file is safe to edit/write.

        Returns (ok, error_message). If ok is True, error_message is empty.
        """
        if expected is _CACHED_VERSION:
            expected = self.observed(path)
        if expected is None:
            return False, "Error: file has not been read yet. Read it first before editing."

        try:
            if current is None:
                current = read_snapshot(Path(path)).version
        except (OSError, RuntimeError):
            return False, "Error: file has been modified since last read or cannot be verified. Read it again before editing."

        if current != expected:
            return False, "Error: file has been modified since last read. Read it again before editing."

        return True, ""

    def update(self, path: str, version: FileVersion | None = None) -> None:
        """Use the committed version without readback; legacy calls read a snapshot."""
        try:
            self.record(path, version if version is not None else read_snapshot(Path(path)).version)
        except (OSError, RuntimeError):
            # If we can't stat it, just remove the stale entry.
            with self._lock:
                self._cache.pop(path, None)
                self._versions.pop(path, None)
