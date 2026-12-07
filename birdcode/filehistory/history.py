from __future__ import annotations

import base64
import copy
import hashlib
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeGuard

from birdcode.path_security import (
    ensure_secure_directory,
    is_link_like,
    secure_read_bytes,
    secure_read_text,
)

from .locking import HistoryLock
from .requests import RequestHistoryMixin

log = logging.getLogger(__name__)

MAX_SNAPSHOTS = 20
_LEGACY_SCOPE_ID = "legacy-main"
_SCOPE_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,128}\Z")
_SCOPE_STATUSES = frozenset({"active", "completed", "failed", "cancelled"})
_TERMINAL_SCOPE_STATUSES = frozenset({"completed", "failed", "cancelled"})


@dataclass
class Backup:
    backup_path: str
    version: int
    timestamp: float
    sha256: str | None = None
    size: int | None = None
    existed: bool = True


class _BackupIntegrityError(ValueError):
    pass


@dataclass(init=False)
class Snapshot:
    message_index: int
    user_text: str
    backups: dict[str, Backup] = field(default_factory=dict)
    timestamp: float = 0.0
    modern: bool = False
    owner_done: bool = True
    after: dict[str, str] = field(default_factory=dict)
    git_before: dict[str, dict[str, str] | None] = field(default_factory=dict)
    committed_paths: dict[str, str] = field(default_factory=dict)
    pending_paths: set[str] = field(default_factory=set)

    def __init__(
        self,
        message_index: int,
        user_text: str,
        backups: dict[str, Backup] | None = None,
        timestamp: float = 0.0,
        sequence: int = 0,
        modern: bool = False,
        owner_done: bool = True,
        after: dict[str, str] | None = None,
        git_before: dict | None = None,
        committed_paths: dict[str, str] | None = None,
        pending_paths: set[str] | None = None,
    ) -> None:
        self.message_index = message_index
        self.user_text = user_text
        self.backups = {} if backups is None else backups
        self.timestamp = timestamp
        # Keep sequence as a compatibility property rather than a dataclass
        # field: the worker's legacy ``asdict(Snapshot)`` wire shape is stable.
        self._sequence = sequence
        self.modern = modern
        self.owner_done = owner_done
        self.after = after or {}
        self.git_before = git_before or {}
        self.committed_paths = committed_paths or {}
        self.pending_paths = pending_paths or set()

    @property
    def sequence(self) -> int:
        """Global snapshot sequence; legacy snapshots default to zero."""
        return getattr(self, "_sequence", 0)


@dataclass
class _ScopeState:
    scope_id: str
    parent_scope_id: str | None = None
    task_id: str | None = None
    status: str = "active"
    request_sequence: int | None = None
    tracked: dict[str, int] = field(default_factory=dict)
    snapshots: list[Snapshot] = field(default_factory=list)
    latest_backups: dict[str, Backup | None] = field(default_factory=dict)


class _HistoryCoordinator(RequestHistoryMixin):
    """Own one session's state and serialize all scope mutations."""

    def __init__(
        self,
        base_dir: str,
        session_id: str,
        *,
        storage_root: str | None = None,
        max_snapshots: int | None = None,
    ) -> None:
        self._configured_max_snapshots = max_snapshots
        max_snapshots = MAX_SNAPSHOTS if max_snapshots is None else max_snapshots
        if isinstance(max_snapshots, bool) or not isinstance(max_snapshots, int) or not 1 <= max_snapshots <= 1000:
            raise ValueError("max_snapshots must be between 1 and 1000")
        self.max_snapshots = max_snapshots
        self._gc_safe = True
        self.workspace_root = Path(base_dir).expanduser().resolve(strict=False)
        self._validate_scope_id(session_id, field_name="session id")
        root_candidate = (
            Path(storage_root).expanduser()
            if storage_root is not None
            else self.workspace_root / ".birdcode"
        )
        if is_link_like(root_candidate):
            raise ValueError("history storage root cannot be a symbolic link")
        root = root_candidate.resolve(strict=False)
        history_root = root / "file-history"
        session_candidate = history_root / session_id
        if is_link_like(history_root) or is_link_like(session_candidate):
            raise ValueError("history storage path cannot be a symbolic link")
        self.session_dir = session_candidate.resolve(strict=False)
        if self.session_dir == root or not self.session_dir.is_relative_to(root):
            raise ValueError("history storage escaped its managed root")
        ensure_secure_directory(self.session_dir, root=root)
        self.state_path = self.session_dir / "state.json"
        self.rewind_failure_path = self.session_dir / "rewind-failure.json"
        self._lock = threading.RLock()
        self._scopes: dict[str, _ScopeState] = {}
        self._sequence = 0
        self._backup_sequence = 0
        self._load_state()
        self._scopes.setdefault(_LEGACY_SCOPE_ID, _ScopeState(_LEGACY_SCOPE_ID))
        self._lock = HistoryLock(self)

    @staticmethod
    def _validate_scope_id(value: Any, *, field_name: str = "scope id") -> str:
        if not isinstance(value, str) or _SCOPE_ID_RE.fullmatch(value) is None:
            raise ValueError(f"invalid {field_name}")
        if value in {".", ".."}:
            raise ValueError(f"invalid {field_name}")
        return value

    @classmethod
    def _optional_scope_id(cls, value: Any, *, field_name: str) -> str | None:
        if value is None:
            return None
        return cls._validate_scope_id(value, field_name=field_name)

    @staticmethod
    def _is_number(value: Any) -> TypeGuard[int | float]:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    @staticmethod
    def _inside(path: Path, root: Path) -> bool:
        return path == root or path.is_relative_to(root)

    def _safe_target_path(self, raw_path: Any) -> str:
        if not isinstance(raw_path, str) or not raw_path or "\x00" in raw_path:
            raise ValueError("invalid history file path")
        candidate = Path(raw_path).expanduser()
        if not candidate.is_absolute():
            raise ValueError("history file path must be absolute")
        resolved = candidate.resolve(strict=False)
        if not self._inside(resolved, self.workspace_root):
            raise ValueError("history file path escaped workspace")
        return str(resolved)

    def _safe_backup_path(self, raw_path: Any) -> str:
        if not isinstance(raw_path, str) or not raw_path or "\x00" in raw_path:
            raise ValueError("invalid history backup path")
        candidate = Path(raw_path).expanduser()
        if not candidate.is_absolute():
            raise ValueError("history backup path must be absolute")
        resolved = candidate.resolve(strict=False)
        session = self.session_dir.resolve(strict=False)
        if resolved == session or not resolved.is_relative_to(session):
            raise ValueError("history backup path escaped session storage")
        # Backups are files directly owned by this session.  Reject nested
        # paths even though they are technically inside the session directory.
        if resolved.parent != session:
            raise ValueError("history backup path escaped session storage")
        return str(resolved)

    def _empty_state(self) -> None:
        self._scopes = {}
        self._sequence = 0
        self._backup_sequence = 0

    def _load_state(self) -> None:
        if self.rewind_failure_path.exists() or is_link_like(self.rewind_failure_path):
            self._gc_safe = False
        try:
            raw = json.loads(
                secure_read_text(self.state_path, root=self.session_dir)
            )
        except FileNotFoundError:
            return
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            self._gc_safe = False
            log.warning("FileHistory state is corrupt and was ignored: %s", exc)
            return

        try:
            if not isinstance(raw, dict):
                raise ValueError("history state must be an object")
            if not isinstance(raw.get("gc_safe", True), bool):
                raise ValueError("invalid history collection status")
            self._gc_safe = self._gc_safe and raw.get("gc_safe", True)
            limit = raw.get("max_snapshots", MAX_SNAPSHOTS)
            if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
                raise ValueError("invalid history retention limit")
            if self._configured_max_snapshots is None:
                self.max_snapshots = limit
            if "version" not in raw:
                self._load_v1(raw)
            elif raw["version"] == 1:
                self._load_v1(raw)
            elif raw["version"] == 2:
                self._load_v2(raw)
            elif raw["version"] in (3, 4):
                self._load_v2(raw, require_integrity=True)
            else:
                raise ValueError("unsupported history state version")
        except (OSError, TypeError, ValueError, KeyError, OverflowError) as exc:
            # A corrupt state must never cause a path outside the session to be
            # read.  Start with a safe empty in-memory history and leave the
            # corrupt file untouched until a later valid mutation is saved.
            self._gc_safe = False
            log.warning("FileHistory state is corrupt and was ignored: %s", exc)
            self._empty_state()

    def _load_v1(self, raw: dict[str, Any]) -> None:
        tracked_raw = raw.get("tracked", {})
        snapshots_raw = raw.get("snapshots", [])
        if not isinstance(tracked_raw, dict) or not isinstance(snapshots_raw, list):
            raise ValueError("invalid legacy history state")

        tracked: dict[str, int] = {}
        for raw_path, raw_version in tracked_raw.items():
            path = self._safe_target_path(raw_path)
            if path in tracked:
                raise ValueError("duplicate legacy tracked path")
            if not isinstance(raw_version, int) or isinstance(raw_version, bool) or raw_version < 0:
                raise ValueError("invalid legacy tracked version")
            tracked[path] = raw_version

        snapshots: list[Snapshot] = []
        sequence = 0
        for item in snapshots_raw:
            snapshot = self._parse_snapshot(item, require_sequence=False)
            sequence += 1
            snapshot._sequence = sequence
            snapshots.append(snapshot)

        scope = _ScopeState(
            scope_id=_LEGACY_SCOPE_ID,
            tracked=tracked,
            snapshots=snapshots,
        )
        self._rebuild_latest_backups(scope)
        self._scopes = {_LEGACY_SCOPE_ID: scope}
        self._sequence = sequence
        self._backup_sequence = self._derive_backup_sequence(snapshots)

    def _load_v2(
        self, raw: dict[str, Any], *, require_integrity: bool = False
    ) -> None:
        sequence = raw.get("sequence")
        backup_sequence = raw.get("backup_sequence", 0)
        scopes_raw = raw.get("scopes")
        if (
            not isinstance(sequence, int)
            or isinstance(sequence, bool)
            or sequence < 0
            or not isinstance(backup_sequence, int)
            or isinstance(backup_sequence, bool)
            or backup_sequence < 0
            or not isinstance(scopes_raw, dict)
        ):
            raise ValueError("invalid v2 history state header")

        scopes: dict[str, _ScopeState] = {}
        snapshot_sequences: set[int] = set()
        for raw_scope_id, raw_scope in scopes_raw.items():
            scope_id = self._validate_scope_id(raw_scope_id)
            if not isinstance(raw_scope, dict):
                raise ValueError("invalid v2 scope")
            if raw_scope.get("scope_id") != scope_id:
                raise ValueError("scope id mismatch")
            parent_scope_id = self._optional_scope_id(
                raw_scope.get("parent_scope_id"), field_name="parent scope id"
            )
            if parent_scope_id == scope_id:
                raise ValueError("scope cannot parent itself")
            task_id = raw_scope.get("task_id")
            if task_id is not None and (
                not isinstance(task_id, str) or not task_id or "\x00" in task_id
            ):
                raise ValueError("invalid task id")
            status = raw_scope.get("status")
            if status not in _SCOPE_STATUSES:
                raise ValueError("invalid scope status")

            tracked_raw = raw_scope.get("tracked")
            snapshots_raw = raw_scope.get("snapshots")
            if not isinstance(tracked_raw, dict) or not isinstance(snapshots_raw, list):
                raise ValueError("invalid v2 scope state")
            tracked: dict[str, int] = {}
            for raw_path, raw_version in tracked_raw.items():
                path = self._safe_target_path(raw_path)
                if path in tracked:
                    raise ValueError("duplicate tracked path")
                if (
                    not isinstance(raw_version, int)
                    or isinstance(raw_version, bool)
                    or raw_version < 0
                ):
                    raise ValueError("invalid tracked version")
                tracked[path] = raw_version

            snapshots: list[Snapshot] = []
            previous_sequence = 0
            for item in snapshots_raw:
                try:
                    snapshot = self._parse_snapshot(
                        item,
                        require_sequence=True,
                        require_integrity=require_integrity,
                    )
                except _BackupIntegrityError as exc:
                    self._gc_safe = False
                    log.warning(
                        "FileHistory quarantined corrupt backup in scope %s: %s",
                        scope_id,
                        exc,
                    )
                    continue
                if snapshot.sequence in snapshot_sequences:
                    raise ValueError("duplicate snapshot sequence")
                if snapshot.sequence <= previous_sequence:
                    raise ValueError("snapshot sequence is not monotonic")
                snapshot_sequences.add(snapshot.sequence)
                previous_sequence = snapshot.sequence
                snapshots.append(snapshot)

            scope = _ScopeState(
                scope_id=scope_id,
                parent_scope_id=parent_scope_id,
                task_id=task_id,
                status=status,
                request_sequence=raw_scope.get("request_sequence"),
                tracked=tracked,
                snapshots=snapshots,
            )
            self._rebuild_latest_backups(scope)
            if scope.request_sequence is not None and (isinstance(scope.request_sequence, bool) or not isinstance(scope.request_sequence, int) or scope.request_sequence <= 0):
                raise ValueError("invalid request sequence")
            scopes[scope_id] = scope

        for scope in scopes.values():
            if (
                scope.parent_scope_id is not None
                and scope.parent_scope_id not in scopes
            ):
                raise ValueError("scope parent does not exist")
        if snapshot_sequences and max(snapshot_sequences) > sequence:
            raise ValueError("snapshot sequence exceeds state sequence")

        for scope in scopes.values():
            seen = {scope.scope_id}
            current = scope
            while current.parent_scope_id is not None:
                parent_scope_id = current.parent_scope_id
                if parent_scope_id in seen:
                    raise ValueError("cyclic history scope graph")
                seen.add(parent_scope_id)
                current = scopes[parent_scope_id]
            if scope.request_sequence is not None:
                owner = next((candidate.scope_id for candidate in scopes.values()
                              if any(snap.sequence == scope.request_sequence for snap in candidate.snapshots)), None)
                if owner not in seen or scope.status != "active":
                    raise ValueError("invalid request owner")

        self._scopes = scopes
        self._sequence = sequence
        self._backup_sequence = max(
            backup_sequence,
            self._derive_backup_sequence(
                [snapshot for scope in scopes.values() for snapshot in scope.snapshots]
            ),
        )

    def _parse_snapshot(
        self,
        item: Any,
        *,
        require_sequence: bool,
        require_integrity: bool = False,
    ) -> Snapshot:
        if not isinstance(item, dict):
            raise ValueError("invalid history snapshot")
        message_index = item.get("message_index")
        user_text = item.get("user_text")
        timestamp = item.get("timestamp")
        sequence = item.get("sequence", 0)
        backups_raw = item.get("backups")
        if (
            not isinstance(message_index, int)
            or isinstance(message_index, bool)
            or not isinstance(user_text, str)
            or not self._is_number(timestamp)
            or not isinstance(sequence, int)
            or isinstance(sequence, bool)
            or sequence < 0
            or (require_sequence and sequence == 0)
            or not isinstance(backups_raw, dict)
        ):
            raise ValueError("invalid history snapshot fields")

        backups: dict[str, Backup] = {}
        for raw_path, raw_backup in backups_raw.items():
            path = self._safe_target_path(raw_path)
            if path in backups:
                raise ValueError("duplicate backup path")
            if not isinstance(raw_backup, dict):
                raise ValueError("invalid history backup")
            backup_path = self._safe_backup_path(raw_backup.get("backup_path"))
            version = raw_backup.get("version")
            backup_timestamp = raw_backup.get("timestamp")
            sha256 = raw_backup.get("sha256")
            size = raw_backup.get("size")
            existed = raw_backup.get("existed", True)
            if (
                not isinstance(version, int)
                or isinstance(version, bool)
                or version < 0
                or not self._is_number(backup_timestamp)
            ):
                raise ValueError("invalid history backup fields")
            if require_integrity and (
                not isinstance(sha256, str)
                or re.fullmatch(r"[0-9a-f]{64}", sha256) is None
                or not isinstance(size, int)
                or isinstance(size, bool)
                or size < 0
                or not isinstance(existed, bool)
            ):
                raise ValueError("invalid history backup integrity fields")
            backup = Backup(
                backup_path=backup_path,
                version=version,
                timestamp=float(backup_timestamp),
                sha256=sha256 if isinstance(sha256, str) else None,
                size=size if isinstance(size, int) and not isinstance(size, bool) else None,
                existed=existed if isinstance(existed, bool) else True,
            )
            if require_integrity:
                self._verify_backup_integrity(backup)
            elif backup.sha256 is None:
                payload = Path(backup_path)
                backup.existed = payload.is_file() and not payload.is_symlink()
            backups[path] = backup
        after = item.get("after", {})
        git_before = item.get("git_before", {})
        committed = item.get("committed_paths", {})
        pending = item.get("pending_paths", [])
        if not all(isinstance(value, dict) for value in (after, git_before, committed)):
            raise ValueError("invalid request metadata")
        if not isinstance(pending, list) or any(path not in backups for path in pending):
            raise ValueError("invalid pending writes")
        for path, digest in after.items():
            if path not in backups or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("invalid post-write digest")
        for path, identity in git_before.items():
            if path not in backups or (identity is not None and (
                not isinstance(identity, dict) or set(identity) != {"repo", "branch", "head"}
                or not all(isinstance(value, str) for value in identity.values())
                or re.fullmatch(r"[0-9a-f]{40,64}", identity["head"]) is None
            )):
                raise ValueError("invalid Git baseline")
        for path, commit in committed.items():
            self._safe_target_path(path)
            if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40,64}", commit):
                raise ValueError("invalid committed path")
        if not isinstance(item.get("modern", False), bool) or not isinstance(item.get("owner_done", True), bool):
            raise ValueError("invalid request status")
        return Snapshot(
            message_index=message_index,
            user_text=user_text,
            backups=backups,
            timestamp=float(timestamp),
            sequence=sequence,
            modern=item.get("modern", False), owner_done=item.get("owner_done", True),
            after=after, git_before=git_before, committed_paths=committed, pending_paths=set(pending),
        )

    def _verify_backup_integrity(self, backup: Backup) -> bytes:
        payload = Path(self._safe_backup_path(backup.backup_path))
        if is_link_like(payload) or not payload.is_file():
            raise _BackupIntegrityError("backup payload is missing or not a regular file")
        try:
            data = secure_read_bytes(payload, root=self.session_dir)
        except OSError as exc:
            raise _BackupIntegrityError("backup payload cannot be read") from exc
        if backup.size != len(data):
            raise _BackupIntegrityError("backup size mismatch")
        digest = hashlib.sha256(data).hexdigest()
        if backup.sha256 != digest:
            raise _BackupIntegrityError("backup checksum mismatch")
        if not backup.existed and data:
            raise _BackupIntegrityError("missing-file marker contains payload data")
        return data

    @staticmethod
    def _rebuild_latest_backups(scope: _ScopeState) -> None:
        latest: dict[str, Backup | None] = {}
        for snapshot in scope.snapshots:
            for path, backup in snapshot.backups.items():
                if path in scope.tracked and backup.version == scope.tracked[path]:
                    latest[path] = backup
        for path in scope.tracked:
            latest.setdefault(path, None)
        scope.latest_backups = latest

    @staticmethod
    def _derive_backup_sequence(snapshots: list[Snapshot]) -> int:
        # V2 persists backup_sequence explicitly.  This fallback also avoids a
        # collision if an older v2 state omitted that optional counter.
        highest = 0
        token_re = re.compile(r"@s(\d+)@")
        for snapshot in snapshots:
            for backup in snapshot.backups.values():
                match = token_re.search(Path(backup.backup_path).name)
                if match:
                    highest = max(highest, int(match.group(1)))
        return highest

    def _scope(self, scope_id: str) -> _ScopeState:
        try:
            return self._scopes[scope_id]
        except KeyError as exc:
            raise ValueError("unknown history scope") from exc

    def _active_scope(self, scope_id: str) -> _ScopeState:
        scope = self._scope(scope_id)
        if scope.status != "active":
            raise RuntimeError("history scope is closed")
        return scope

    def _is_descendant_scope(self, scope_id: str, ancestor_scope_id: str) -> bool:
        scope = self._scope(scope_id)
        seen = {scope_id}
        while scope.parent_scope_id is not None:
            parent_scope_id = scope.parent_scope_id
            if parent_scope_id == ancestor_scope_id:
                return True
            if parent_scope_id in seen:
                raise RuntimeError("corrupt history scope graph")
            seen.add(parent_scope_id)
            scope = self._scope(parent_scope_id)
        return False

    def _visible_scope_ids(self, scope_id: str) -> set[str]:
        self._scope(scope_id)
        visible = {scope_id}
        for candidate_id, candidate in self._scopes.items():
            if candidate_id == scope_id or candidate.status not in _TERMINAL_SCOPE_STATUSES:
                continue
            if self._is_descendant_scope(candidate_id, scope_id):
                visible.add(candidate_id)
        return visible

    def _active_descendant_exists(self, scope_id: str) -> bool:
        self._scope(scope_id)
        return any(
            candidate.status == "active"
            and self._is_descendant_scope(candidate_id, scope_id)
            for candidate_id, candidate in self._scopes.items()
            if candidate_id != scope_id
        )

    def _visible_snapshots(self, scope_id: str) -> tuple[set[str], list[Snapshot]]:
        visible_scope_ids, entries = self._visible_snapshot_entries(scope_id)
        return visible_scope_ids, [snapshot for _, snapshot in entries]

    def _visible_snapshot_entries(
        self, scope_id: str
    ) -> tuple[set[str], list[tuple[str, Snapshot]]]:
        visible_scope_ids = self._visible_scope_ids(scope_id)
        entries = [
            (candidate_id, snapshot)
            for candidate_id in visible_scope_ids
            for snapshot in self._scope(candidate_id).snapshots
        ]
        entries.sort(key=lambda entry: entry[1].sequence)
        return visible_scope_ids, entries

    def for_scope(
        self,
        scope_id: str,
        *,
        parent_scope_id: str | None = None,
        task_id: str | None = None,
    ) -> ScopedFileHistory:
        scope_id = self._validate_scope_id(scope_id)
        parent_scope_id = self._optional_scope_id(
            parent_scope_id, field_name="parent scope id"
        )
        if task_id is not None and (
            not isinstance(task_id, str) or not task_id or "\x00" in task_id
        ):
            raise ValueError("invalid task id")
        with self._lock:
            created = False
            if parent_scope_id is not None:
                self._scope(parent_scope_id)
            existing = self._scopes.get(scope_id)
            if existing is None:
                self._scopes[scope_id] = _ScopeState(
                    scope_id=scope_id,
                    parent_scope_id=parent_scope_id,
                    task_id=task_id,
                    request_sequence=(self._scope(parent_scope_id).request_sequence if parent_scope_id else None),
                )
                created = True
            elif (
                existing.parent_scope_id != parent_scope_id
                or existing.task_id != task_id
            ):
                raise ValueError("history scope metadata mismatch")
            if created:
                self._save_locked()
        return ScopedFileHistory(self, scope_id)

    def close_scope(self, scope_id: str, status: str) -> None:
        scope_id = self._validate_scope_id(scope_id)
        if status not in _TERMINAL_SCOPE_STATUSES:
            raise ValueError("invalid history scope close status")
        with self._lock:
            scope = self._scope(scope_id)
            if scope.status == status:
                return
            if scope.status != "active":
                raise RuntimeError("history scope is already closed")
            if self._request(scope.request_sequence):
                self._finish_request(scope_id, 0, "interrupted request")
            scope.status = status
            self._save_locked()

    def track_edit(self, scope_id: str, path: str) -> None:
        with self._lock:
            self._track_request_edit(scope_id, path)

    def make_snapshot(self, scope_id: str, message_index: int, user_text: str) -> None:
        with self._lock:
            self._finish_request(scope_id, message_index, user_text)

    def _new_empty_backup_locked(
        self, path: str, *, scope_id: str, version: int
    ) -> Backup:
        self._backup_sequence += 1
        backup_path = self.session_dir / self._backup_name(
            path,
            version,
            scope_id=scope_id,
            sequence=self._backup_sequence,
        )
        data = b""
        self._durable_replace(backup_path, data)
        return Backup(
            str(backup_path),
            version,
            time.time(),
            sha256=hashlib.sha256(data).hexdigest(),
            size=0,
            existed=False,
        )

    def _write_backup_locked(
        self, path: str, data: bytes, *, scope_id: str, version: int
    ) -> Backup:
        self._backup_sequence += 1
        backup_path = self.session_dir / self._backup_name(
            path,
            version,
            scope_id=scope_id,
            sequence=self._backup_sequence,
        )
        self._durable_replace(backup_path, data)
        return Backup(
            str(backup_path),
            version,
            time.time(),
            sha256=hashlib.sha256(data).hexdigest(),
            size=len(data),
            existed=True,
        )

    @staticmethod
    def _fsync_directory(directory: Path) -> None:
        try:
            descriptor = os.open(directory, os.O_RDONLY)
        except OSError:
            if os.name == "nt":
                return
            raise
        try:
            os.fsync(descriptor)
        except OSError:
            if os.name != "nt":
                raise
        finally:
            os.close(descriptor)

    def _durable_replace(self, destination: Path, data: bytes) -> None:
        temporary = destination.with_name(
            f".{destination.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        try:
            with open(temporary, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
            self._fsync_directory(destination.parent)
        finally:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass

    @staticmethod
    def _backup_name(
        file_path: str,
        version: int,
        *,
        scope_id: str = _LEGACY_SCOPE_ID,
        sequence: int = 0,
    ) -> str:
        digest = hashlib.sha256(file_path.encode()).hexdigest()[:16]
        if sequence:
            return f"{digest}@s{sequence}@{scope_id}@v{version}"
        return f"{digest}@v{version}"

    def get_snapshots(self, scope_id: str) -> list[Snapshot]:
        with self._lock:
            self._refresh_commits_locked()
            _, snapshots = self._visible_snapshots(scope_id)
            return [snap for snap in snapshots if not self._request_active(snap) and (snap.backups or (not snap.modern and not snap.committed_paths))]

    def has_snapshots(self, scope_id: str) -> bool:
        with self._lock:
            return bool(self.get_snapshots(scope_id))

    def rewind(self, scope_id: str, snapshot_index: int, *, expected_sequence=None, validate_path=None) -> list[str]:
        with self._lock:
            if self.rewind_failure_path.exists() or is_link_like(self.rewind_failure_path):
                raise RuntimeError(f"pending rewind recovery; inspect {self.rewind_failure_path} before restoring")
            if self._active_descendant_exists(scope_id):
                raise RuntimeError("cannot rewind while a descendant scope is active")

            self._refresh_commits_locked()
            visible_scope_ids, entries = self._visible_snapshot_entries(scope_id)
            if any(self._request_active(snap) for _, snap in entries):
                raise RuntimeError("cannot rewind while a request is active")
            entries = [(scope, snap) for scope, snap in entries if snap.backups or (not snap.modern and not snap.committed_paths)]
            if expected_sequence is not None and (
                snapshot_index < 0 or snapshot_index >= len(entries)
                or entries[snapshot_index][1].sequence != expected_sequence
            ):
                raise RuntimeError("checkpoint list changed; list checkpoints again before restoring")
            if snapshot_index < 0 or snapshot_index >= len(entries):
                return []

            target = entries[snapshot_index][1]
            cutoff = target.sequence
            to_apply = [
                entry for entry in reversed(entries) if entry[1].sequence >= cutoff
            ]
            affected = {path for _, snap in to_apply for path in snap.backups}
            if validate_path is not None:
                for path in affected:
                    validate_path(path)
            self._check_request_conflicts(entries, affected)
            self._validate_rewind_snapshots([snapshot for _, snapshot in entries])
            effective_backups = self._effective_snapshot_backups(entries)
            operations, changed, initial_data = self._plan_rewind_operations(
                to_apply, effective_backups
            )
            modes = {path: Path(path).stat().st_mode & 0o7777 for path, data in initial_data.items() if data is not None}
            original_scopes = copy.deepcopy(self._scopes)
            try:
                original_state = secure_read_bytes(self.state_path, root=self.session_dir)
            except FileNotFoundError:
                original_state = None
            attempted: list[str] = []
            state_changed = False
            try:
                for operation, file_path, data in operations:
                    # The failing operation may already have changed or truncated a file.
                    attempted.append(file_path)
                    self._restore_rewind_file(file_path, None if operation == "delete" else data)
                state_changed = True
                for candidate_id in visible_scope_ids:
                    self._rewind_scope_state(self._scope(candidate_id), cutoff)
                self._save_locked()
            except BaseException as exc:
                failed: list[str] = []
                for file_path in reversed(dict.fromkeys(attempted)):
                    try:
                        self._restore_rewind_file(file_path, initial_data[file_path], modes.get(file_path))
                    except (OSError, RuntimeError, ValueError):
                        failed.append(file_path)
                self._scopes = original_scopes
                if state_changed:
                    try:
                        if original_state is None:
                            self.state_path.unlink(missing_ok=True)
                        else:
                            self._durable_replace(self.state_path, original_state)
                    except OSError:
                        failed.append(str(self.state_path))
                if failed:
                    self._gc_safe = False
                    recovery = {
                        "version": 1,
                        "failed_paths": failed,
                        "error": str(exc),
                        "files": {
                            path: {"content": None if data is None else base64.b64encode(data).decode("ascii"),
                                   "mode": modes.get(path)}
                            for path, data in initial_data.items()
                        },
                        "state": None if original_state is None else base64.b64encode(original_state).decode("ascii"),
                    }
                    try:
                        self._durable_replace(self.rewind_failure_path, json.dumps(recovery).encode("utf-8"))
                    except OSError as recovery_error:
                        raise RuntimeError(
                            f"rewind rollback incomplete for {failed}; recovery record could not be saved: {recovery_error}"
                        ) from exc
                    raise RuntimeError(
                        f"rewind rollback incomplete for {failed}; recovery data saved to {self.rewind_failure_path}"
                    ) from exc
                raise
            # Collection happens after commit; its failure must not undo a published rewind.
            try:
                self._collect_locked()
            except OSError as exc:
                log.warning("Could not collect backups after committed rewind: %s", exc)
        return changed

    def _restore_rewind_file(self, file_path: str, data: bytes | None, mode: int | None = None) -> None:
        file = Path(self._safe_target_path(file_path))
        if str(file) != file_path:
            raise RuntimeError("history target path changed during rewind")
        try:
            current = file.read_bytes()
        except FileNotFoundError:
            current = None
        if current != data:
            if data is None:
                file.unlink(missing_ok=True)
            else:
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(data)
        if data is not None and mode is not None:
            file.chmod(mode)

    @staticmethod
    def _effective_snapshot_backups(
        entries: list[tuple[str, Snapshot]],
    ) -> set[tuple[str, int, str]]:
        previous_versions: dict[tuple[str, str], int] = {}
        effective: set[tuple[str, int, str]] = set()
        for scope_id, snapshot in entries:
            for path, backup in snapshot.backups.items():
                key = (scope_id, path)
                if previous_versions.get(key) != backup.version:
                    effective.add((scope_id, snapshot.sequence, path))
                previous_versions[key] = backup.version
        return effective

    def _validate_rewind_snapshots(self, snapshots: list[Snapshot]) -> None:
        for snapshot in snapshots:
            if not isinstance(snapshot.backups, dict):
                raise RuntimeError("corrupt history snapshot")
            for raw_path, backup in snapshot.backups.items():
                if not isinstance(backup, Backup):
                    raise RuntimeError("corrupt history backup")
                try:
                    self._safe_target_path(raw_path)
                    self._safe_backup_path(backup.backup_path)
                except (TypeError, ValueError) as exc:
                    raise RuntimeError("corrupt history snapshot path") from exc

    def _plan_rewind_operations(
        self,
        entries: list[tuple[str, Snapshot]],
        effective_backups: set[tuple[str, int, str]],
    ) -> tuple[list[tuple[str, str, bytes | None]], list[str], dict[str, bytes | None]]:
        initial_data: dict[str, bytes | None] = {}
        backup_data: list[tuple[str, bytes | None]] = []

        for scope_id, snapshot in entries:
            for raw_path, backup in snapshot.backups.items():
                if (scope_id, snapshot.sequence, raw_path) not in effective_backups:
                    continue
                try:
                    file_path = self._safe_target_path(raw_path)
                    backup_path = self._safe_backup_path(backup.backup_path)
                except (TypeError, ValueError) as exc:
                    raise RuntimeError("corrupt history snapshot path") from exc

                try:
                    if backup.sha256 is not None:
                        data = self._verify_backup_integrity(backup)
                        if not backup.existed:
                            data = None
                    else:
                        data = Path(backup_path).read_bytes()
                except FileNotFoundError:
                    data = None
                except OSError as exc:
                    raise RuntimeError("cannot read history backup") from exc
                backup_data.append((file_path, data))

                if file_path not in initial_data:
                    target = Path(file_path)
                    try:
                        if target.exists():
                            if not target.is_file():
                                raise RuntimeError("history target is not a file")
                            initial_data[file_path] = target.read_bytes()
                        else:
                            initial_data[file_path] = None
                    except OSError as exc:
                        raise RuntimeError("cannot read history target") from exc

        simulated = dict(initial_data)
        operations: list[tuple[str, str, bytes | None]] = []
        changed: list[str] = []
        changed_paths: set[str] = set()
        for file_path, desired in backup_data:
            current = simulated[file_path]
            if desired is None:
                if current is not None:
                    operations.append(("delete", file_path, None))
                    simulated[file_path] = None
                    if file_path not in changed_paths:
                        changed_paths.add(file_path)
                        changed.append(file_path)
            elif (current if current is not None else b"") != desired:
                operations.append(("write", file_path, desired))
                simulated[file_path] = desired
                if file_path not in changed_paths:
                    changed_paths.add(file_path)
                    changed.append(file_path)
        return operations, changed, initial_data

    @staticmethod
    def _rewind_scope_state(scope: _ScopeState, cutoff: int) -> None:
        retained = [
            snapshot for snapshot in scope.snapshots if snapshot.sequence < cutoff
        ]
        latest: dict[str, Backup | None] = {}
        for snapshot in retained:
            latest.update(snapshot.backups)
        scope.snapshots = retained
        scope.tracked = {
            path: backup.version
            for path, backup in latest.items()
            if backup is not None
        }
        scope.latest_backups = latest

    def _save_locked(self) -> None:
        self._upgrade_backup_metadata_locked()
        state = {
            "version": 4,
            "gc_safe": self._gc_safe,
            "max_snapshots": self.max_snapshots,
            "sequence": self._sequence,
            "backup_sequence": self._backup_sequence,
            "scopes": {
                scope_id: {
                    "scope_id": scope.scope_id,
                    "parent_scope_id": scope.parent_scope_id,
                    "task_id": scope.task_id,
                    "status": scope.status,
                    "request_sequence": scope.request_sequence,
                    "tracked": scope.tracked,
                    "snapshots": [
                        {
                            "message_index": snapshot.message_index,
                            "user_text": snapshot.user_text,
                            "timestamp": snapshot.timestamp,
                            "sequence": snapshot.sequence,
                            "modern": snapshot.modern, "owner_done": snapshot.owner_done,
                            "after": snapshot.after, "git_before": snapshot.git_before,
                            "committed_paths": snapshot.committed_paths,
                            "pending_paths": sorted(snapshot.pending_paths),
                            "backups": {
                                path: {
                                    "backup_path": backup.backup_path,
                                    "version": backup.version,
                                    "timestamp": backup.timestamp,
                                    "sha256": backup.sha256,
                                    "size": backup.size,
                                    "existed": backup.existed,
                                }
                                for path, backup in snapshot.backups.items()
                            },
                        }
                        for snapshot in scope.snapshots
                    ],
                }
                for scope_id, scope in self._scopes.items()
            },
        }
        self._durable_replace(
            self.state_path,
            json.dumps(
                state, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8"),
        )

    def _upgrade_backup_metadata_locked(self) -> None:
        for scope in self._scopes.values():
            for snapshot in scope.snapshots:
                for backup in snapshot.backups.values():
                    if (
                        backup.sha256 is not None
                        and backup.size is not None
                    ):
                        continue
                    payload = Path(self._safe_backup_path(backup.backup_path))
                    if payload.is_symlink():
                        raise RuntimeError("history backup is a symbolic link")
                    try:
                        data = payload.read_bytes()
                    except FileNotFoundError:
                        data = b""
                        backup.existed = False
                        self._durable_replace(payload, data)
                    backup.sha256 = hashlib.sha256(data).hexdigest()
                    backup.size = len(data)


class ScopedFileHistory:
    """A scope-local public view over one session coordinator."""

    def __init__(self, coordinator: _HistoryCoordinator, scope_id: str) -> None:
        self._coordinator = coordinator
        self.scope_id = scope_id

    @property
    def parent_scope_id(self) -> str | None:
        with self._coordinator._lock:
            return self._coordinator._scope(self.scope_id).parent_scope_id

    @property
    def task_id(self) -> str | None:
        with self._coordinator._lock:
            return self._coordinator._scope(self.scope_id).task_id

    @property
    def status(self) -> str:
        with self._coordinator._lock:
            return self._coordinator._scope(self.scope_id).status

    def for_scope(
        self,
        scope_id: str,
        *,
        parent_scope_id: str | None = None,
        task_id: str | None = None,
    ) -> ScopedFileHistory:
        return self._coordinator.for_scope(
            scope_id,
            parent_scope_id=parent_scope_id,
            task_id=task_id,
        )

    def set_limit(self, limit: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        with self._coordinator._lock:
            self._coordinator.max_snapshots = limit
            self._coordinator._prune_requests_locked()
            self._coordinator._save_locked()
            self._coordinator._collect_locked()

    def info(self) -> dict:
        with self._coordinator._lock:
            snapshots = self.get_snapshots()
            return {"limit": self._coordinator.max_snapshots, "checkpoints": len(snapshots),
                    "bytes": sum(path.stat().st_size for path in self._coordinator.session_dir.iterdir()
                                 if path.is_file() and not path.is_symlink() and "@v" in path.name)}

    def begin_request(self, message_index: int, user_text: str) -> int:
        return self._coordinator.begin_request(self.scope_id, message_index, user_text)

    def edit(self, path: str, content: str):
        return self._coordinator.edit(self.scope_id, path, content)

    def edit_snapshot(self, path: str, content: str, preimage: bytes | None):
        """Back up bytes already read under the target lock (None = new file).

        Reopening the locked target would fail on Windows. It could also
        observe a different preimage after an external replacement on POSIX.
        """
        return self._coordinator.edit(self.scope_id, path, content, preimage=preimage)

    def track_edit(self, path: str) -> None:
        self._coordinator.track_edit(self.scope_id, path)

    def make_snapshot(self, msg_index: int, user_text: str) -> None:
        self._coordinator.make_snapshot(self.scope_id, msg_index, user_text)

    def get_snapshots(self) -> list[Snapshot]:
        return self._coordinator.get_snapshots(self.scope_id)

    def has_snapshots(self) -> bool:
        return self._coordinator.has_snapshots(self.scope_id)

    def rewind(self, snapshot_index: int, *, expected_sequence=None, validate_path=None) -> list[str]:
        return self._coordinator.rewind(
            self.scope_id, snapshot_index,
            expected_sequence=expected_sequence, validate_path=validate_path,
        )

    def close_scope(self, status: str) -> None:
        self._coordinator.close_scope(self.scope_id, status)


class FileHistory(ScopedFileHistory):
    """Session history whose legacy methods operate on ``legacy-main``."""

    def __init__(
        self,
        base_dir: str,
        session_id: str,
        *,
        storage_root: str | None = None,
        max_snapshots: int | None = None,
    ) -> None:
        coordinator = _HistoryCoordinator(
            base_dir,
            session_id,
            storage_root=storage_root,
            max_snapshots=max_snapshots,
        )
        super().__init__(coordinator, _LEGACY_SCOPE_ID)
        # Preserve the old inspection points used by embedders without making
        # them the source of truth for scoped state.
        self._session_dir = coordinator.session_dir
        self._state_path = coordinator.state_path

    def close_scope(self, status: str, legacy_status: str | None = None) -> None:
        if legacy_status is None:
            self._coordinator.close_scope(self.scope_id, status)
        else:
            self._coordinator.close_scope(status, legacy_status)


__all__ = ["Backup", "FileHistory", "ScopedFileHistory", "Snapshot"]
