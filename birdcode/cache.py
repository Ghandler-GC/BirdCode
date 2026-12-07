from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

from birdcode.file_access import FileVersion


@dataclass(frozen=True)
class _CacheEntry:
    content: str
    mtime_ns: int | None
    size: int | None
    version: FileVersion | None = None


class FileCache:
    """Thread-safe file-content cache partitioned by execution boundary.

    The optional boundary key is deliberately supplied by the host-side
    execution context.  The legacy no-key API remains available for callers
    that only need an in-memory cache, while file tools use a derived key and
    therefore never share entries across execution boundaries.
    """

    _LEGACY_BOUNDARY = "__legacy__"

    def __init__(self) -> None:
        self._store: dict[tuple[str, str], _CacheEntry] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _resolved_path(path: str) -> str:
        return str(Path(path).expanduser().resolve(strict=False))

    @classmethod
    def _key(cls, path: str, boundary_key: str | None) -> tuple[str, str]:
        return (boundary_key or cls._LEGACY_BOUNDARY, cls._resolved_path(path))

    @staticmethod
    def _stat(path: str) -> tuple[int, int] | None:
        try:
            stat = Path(path).stat()
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size

    def get(self, path: str, *, boundary_key: str | None = None,
            version: FileVersion | None = None) -> str | None:
        """Return a fresh entry, removing it when the file changed or vanished."""
        key = self._key(path, boundary_key)
        with self._lock:
            entry = self._store.get(key)

        if entry is None:
            return None

        if version is not None:
            return entry.content if entry.version == version else None

        # Old no-key callers historically cached paths that did not exist yet.
        # Keep that narrow compatibility behavior isolated to the legacy
        # namespace; boundary-aware entries always require a successful stat.
        current = self._stat(key[1])
        if current is None:
            if boundary_key is None and entry.mtime_ns is None:
                return entry.content
            with self._lock:
                self._store.pop(key, None)
            return None

        if entry.mtime_ns != current[0] or entry.size != current[1]:
            with self._lock:
                self._store.pop(key, None)
            return None
        return entry.content

    def put(
        self,
        path: str,
        content: str,
        *,
        boundary_key: str | None = None,
        mtime_ns: int | None = None,
        size: int | None = None,
        version: FileVersion | None = None,
    ) -> None:
        """Store content together with the file identity observed at write time."""
        resolved = self._resolved_path(path)
        if version is not None:
            mtime_ns, size = version.mtime_ns, version.size
        observed = self._stat(resolved) if mtime_ns is None or size is None else None
        if mtime_ns is None or size is None:
            if observed is None:
                # Only the legacy API may cache a not-yet-created path.  A
                # boundary-aware cache must fail closed rather than creating a
                # hit that cannot be validated against the filesystem.
                if boundary_key is not None:
                    return
                mtime_ns = None
                size = None
            else:
                mtime_ns, size = observed

        key = (boundary_key or self._LEGACY_BOUNDARY, resolved)
        with self._lock:
            self._store[key] = _CacheEntry(content, mtime_ns, size, version)

    def invalidate(self, path: str) -> None:
        """Invalidate every boundary namespace for the resolved path."""
        resolved = self._resolved_path(path)
        with self._lock:
            for key in tuple(self._store):
                if key[1] == resolved:
                    del self._store[key]

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)
