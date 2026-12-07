"""Request checkpoints and reference-based collection for FileHistory."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import logging
import os
from pathlib import Path
import re
import subprocess
import time
from typing import TYPE_CHECKING, Any

from . import git_state

if TYPE_CHECKING:
    from .history import Backup, _ScopeState

log = logging.getLogger(__name__)
_READ_CURRENT = object()
# Another agent (a teammate, a sub-agent or the lead) changed this file in a
# turn that has not ended; /rewind could not tell whose version to restore.
_BUSY_FILE_MESSAGE = (
    "file is being modified by another active request: another agent changed it "
    "in a turn that has not finished yet. Work on other files first, or finish "
    "this turn and report it; the file is free again once that agent's turn ends."
)


class RequestHistoryMixin:
    _scopes: dict[str, _ScopeState]
    _lock: Any
    _backup_sequence: int
    _gc_safe: bool
    max_snapshots: int
    session_dir: Path
    workspace_root: Path

    if TYPE_CHECKING:
        def _active_scope(self, scope_id: str) -> _ScopeState: ...
        def _scope(self, scope_id: str) -> _ScopeState: ...
        def _safe_target_path(self, raw_path: Any) -> str: ...
        def _save_locked(self) -> None: ...
        def _new_empty_backup_locked(
            self, path: str, *, scope_id: str, version: int
        ) -> Backup: ...
        def _write_backup_locked(
            self, path: str, data: bytes, *, scope_id: str, version: int
        ) -> Backup: ...
        @staticmethod
        def _rebuild_latest_backups(scope: _ScopeState) -> None: ...

    def _all_snapshots(self):
        return [(scope, snap) for scope in self._scopes.values() for snap in scope.snapshots]

    def _request(self, sequence):
        return next(((scope, snap) for scope, snap in self._all_snapshots()
                     if snap.sequence == sequence), None)

    def _request_active(self, snap):
        return not snap.owner_done or any(
            scope.status == "active" and scope.request_sequence == snap.sequence
            for scope in self._scopes.values()
        )

    def begin_request(self, scope_id, message_index, user_text):
        from .history import Snapshot
        if isinstance(message_index, bool) or not isinstance(message_index, int) or message_index < 0:
            raise ValueError("invalid request message index")
        if not isinstance(user_text, str):
            raise ValueError("invalid request text")
        with self._lock:
            scope = self._active_scope(scope_id)
            existing = self._request(scope.request_sequence)
            if existing:
                if existing[0] is not scope:
                    return existing[1].sequence
                # A new top-level invocation seals an interrupted request first.
                existing[1].owner_done = True
                scope.request_sequence = None
            if scope.parent_scope_id is not None:
                parent = self._scope(scope.parent_scope_id)
                shared = self._request(parent.request_sequence)
                if shared is not None and parent.status == "active":
                    scope.request_sequence = shared[1].sequence
                    self._save_locked()
                    return shared[1].sequence
            self._refresh_commits_locked()
            self._sequence += 1
            snap = Snapshot(message_index, user_text, timestamp=time.time(),
                            sequence=self._sequence, modern=True, owner_done=False)
            scope.snapshots.append(snap)
            scope.request_sequence = snap.sequence
            self._save_locked()
            return snap.sequence

    def _track_request_edit(self, scope_id, path, preimage=_READ_CURRENT):
        scope = self._active_scope(scope_id)
        self._refresh_commits_locked()
        if self._request(scope.request_sequence) is None:
            self.begin_request(scope_id, 0, "")
        found = self._request(scope.request_sequence)
        if found is None:
            raise RuntimeError("request checkpoint was not created")
        owner, snap = found
        resolved = self._safe_target_path(str(Path(path).resolve()))
        for _, other in self._all_snapshots():
            if other is not snap and resolved in other.backups and self._request_active(other) and (other.after or other.pending_paths):
                raise RuntimeError(_BUSY_FILE_MESSAGE)
        if resolved not in snap.backups:
            version = self._backup_sequence + 1
            if preimage is _READ_CURRENT:
                try:
                    data = Path(resolved).read_bytes()
                except FileNotFoundError:
                    data = None
            elif preimage is None or isinstance(preimage, bytes):
                data = preimage
            else:
                raise TypeError("history preimage must be bytes or None")
            if data is None:
                backup = self._new_empty_backup_locked(resolved, scope_id=owner.scope_id, version=version)
            else:
                backup = self._write_backup_locked(resolved, data, scope_id=owner.scope_id, version=version)
            snap.backups[resolved] = backup
            owner.tracked[resolved] = version
            owner.latest_backups[resolved] = backup
        # No Git proof is inferred for old records or unknown write outcomes.
        if resolved not in snap.git_before:
            snap.git_before[resolved] = git_state.identity(self.workspace_root)
        self._save_locked()
        return snap, resolved

    @contextmanager
    def edit(self, scope_id, path, content, *, preimage=_READ_CURRENT):
        """Hold the history lock from durable preimage to confirmed write outcome."""
        with self._lock:
            snap, resolved = self._track_request_edit(scope_id, path, preimage)
            snap.after.pop(resolved, None)
            snap.pending_paths.add(resolved)
            self._save_locked()
            try:
                yield
            except BaseException:
                # A partial write is an unknown outcome, not permission to overwrite later.
                raise
            else:
                if isinstance(content, bytes):
                    # File tools pass the exact bytes they write, including
                    # the line endings preserved from the original file.
                    data = content
                else:
                    data = content.encode("utf-8")
                    # Path.write_text uses native newline translation on Windows.
                    if os.name == "nt":
                        data = content.replace("\n", "\r\n").encode("utf-8")
                snap.after[resolved] = hashlib.sha256(data).hexdigest()
                snap.pending_paths.discard(resolved)
                self._save_locked()

    def _finish_request(self, scope_id, message_index, user_text):
        scope = self._active_scope(scope_id)
        found = self._request(scope.request_sequence)
        if found is None:
            self.begin_request(scope_id, message_index, user_text)
            found = self._request(scope.request_sequence)
            if found is None:
                raise RuntimeError("request checkpoint was not created")
            found[1].modern = False  # Compatibility: explicit legacy empty checkpoints.
        owner, snap = found
        if owner is scope:
            # Explicit begin_request records the conversation boundary before this request.
            if not snap.user_text:
                snap.message_index = message_index
                snap.user_text = user_text
            snap.owner_done = True
        scope.request_sequence = None
        self._refresh_commits_locked()
        if snap.modern and not snap.backups and not self._request_active(snap):
            owner.snapshots.remove(snap)
        self._prune_requests_locked()
        self._save_locked()
        self._collect_locked()

    def _prune_requests_locked(self):
        for scope, snap in self._all_snapshots():
            if not snap.backups and (snap.modern or snap.committed_paths) and not self._request_active(snap):
                scope.snapshots.remove(snap)
        completed = sorted(
            [(scope, snap) for scope, snap in self._all_snapshots() if not self._request_active(snap)],
            key=lambda item: item[1].sequence,
        )
        for scope, snap in completed[:-self.max_snapshots]:
            scope.snapshots.remove(snap)
        for scope in self._scopes.values():
            self._rebuild_latest_backups(scope)

    def _refresh_commits_locked(self):
        snapshots = self._all_snapshots()
        if not any(snap.after for _, snap in snapshots):
            return
        current = git_state.identity(self.workspace_root)
        if current is None:
            return
        # Reuse proofs within one scan, never across observations of HEAD.
        advances, blobs, files = {}, {}, {}

        def advanced(before):
            key = (before.get("repo"), before.get("branch"), before.get("head"))
            if key not in advances:
                advances[key] = git_state.advanced(self.workspace_root, before, current)
            return advances[key]

        def blob(state, path):
            key = (state["head"], path)
            if key not in blobs:
                blobs[key] = git_state.blob(self.workspace_root, state, path)
            return blobs[key]

        candidates = {}
        for _, snap in snapshots:
            for path, digest in snap.after.items():
                before = snap.git_before.get(path)
                if path in snap.pending_paths or not isinstance(before, dict):
                    continue
                try:
                    if not advanced(before):
                        continue
                    if blob(current, path) != digest:
                        continue
                    if blob(before, path) == digest:
                        continue  # An unrelated commit is not confirmation of this file.
                    # Do not retire intermediate versions of a partly committed dirty file.
                    if path not in files:
                        files[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
                    if files[path] != digest:
                        continue
                except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired):
                    continue
                candidates[path] = max(candidates.get(path, 0), snap.sequence)
        if not candidates or git_state.identity(self.workspace_root) != current:
            return
        for scope, snap in snapshots:
            for path, cutoff in candidates.items():
                baseline = snap.git_before.get(path)
                if (snap.sequence <= cutoff and path in snap.backups and path not in snap.pending_paths
                        and isinstance(baseline, dict)
                        and advanced(baseline)):
                    snap.backups.pop(path)
                    snap.after.pop(path, None)
                    snap.git_before.pop(path, None)
                    snap.committed_paths[path] = current["head"]
        for scope in self._scopes.values():
            remaining: dict[str, Backup | None] = {
                path: backup
                for snap in scope.snapshots
                for path, backup in snap.backups.items()
            }
            scope.tracked = {
                path: backup.version
                for path, backup in remaining.items()
                if backup is not None
            }
            scope.latest_backups = remaining
        # Persist retirement before collecting any payloads.
        self._save_locked()
        self._collect_locked()

    def _collect_locked(self):
        if not self._gc_safe:
            return
        references = {backup.backup_path for _, snap in self._all_snapshots()
                      for backup in snap.backups.values()}
        references.update(backup.backup_path for scope in self._scopes.values()
                          for backup in scope.latest_backups.values() if backup)
        pattern = re.compile(r"[0-9a-f]{16}(?:@s[0-9]+@[A-Za-z0-9._-]+)?@v[0-9]+\Z")
        for path in self.session_dir.iterdir():
            if (pattern.fullmatch(path.name) and str(path) not in references
                    and not path.is_symlink() and path.is_file()):
                try:
                    path.unlink()
                except OSError as exc:
                    log.warning("Could not remove unused history backup %s: %s", path.name, exc)

    def _check_request_conflicts(self, entries, affected):
        if any(self._request_active(snap) and affected.intersection(snap.backups)
               for _, snap in self._all_snapshots()):
            raise RuntimeError(_BUSY_FILE_MESSAGE)
        expected = {}
        for _, snap in entries:
            if snap.pending_paths.intersection(affected):
                raise RuntimeError("file write outcome is unknown; inspect files before restoring")
            for path in snap.backups:
                if path in snap.after and path in affected:
                    expected[path] = snap.after[path]
        for path, digest in expected.items():
            try:
                actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            except FileNotFoundError:
                actual = None
            if actual != digest:
                raise RuntimeError(f"file modified after recorded write: {path}")
