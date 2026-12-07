from __future__ import annotations

import shutil
import tempfile
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from birdcode.permissions.modes import PermissionMode
from birdcode.path_security import ensure_secure_directory
from birdcode.permissions.protected import protected_control_paths
from birdcode.sandbox.backend import (
    BackendAvailability,
    SandboxBackend,
    UnsandboxedBackend,
    select_backend,
)
from birdcode.sandbox.executor import SandboxExecutor
from birdcode.sandbox.policy import SandboxConfig, SandboxMode, SandboxPolicy
from birdcode.worktree.metadata import (
    MANAGED_METADATA_FILE,
    WorktreeMetadataError,
    read_managed_metadata,
    validate_git_worktree_metadata,
)


class SandboxUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class SandboxStatus:
    backend: str
    enforced: bool
    warning: str = ""


class _ModeBackend(SandboxBackend):
    """Keep existing executor, worker and MCP references valid across mode changes."""

    def __init__(self, manager: SandboxManager) -> None:
        self.manager = manager
        self.name = "unsandboxed"
        self.enforced = False

    def probe(self) -> BackendAvailability:
        assert self.manager._candidate_backend is not None
        return self.manager._candidate_backend.probe()

    def build_command(self, argv: Sequence[str], *, policy: SandboxPolicy,
                      cwd: str | Path) -> tuple[str, ...]:
        if policy.mode is SandboxMode.FULL_ACCESS:
            self.manager._activate_mode(PermissionMode.BYPASS)
            return tuple(argv)
        backend = self.manager._restricted_execution_backend()
        return backend.build_command(argv, policy=policy, cwd=cwd)

    def build_detached_command(self, argv: Sequence[str], *, policy: SandboxPolicy,
                               cwd: str | Path) -> tuple[str, ...]:
        if policy.mode is SandboxMode.FULL_ACCESS:
            self.manager._activate_mode(PermissionMode.BYPASS)
            return tuple(argv)
        backend = self.manager._restricted_execution_backend()
        return backend.build_detached_command(argv, policy=policy, cwd=cwd)


def _managed_worktree_git_boundary(workspace: Path):
    for root in (workspace, *workspace.parents):
        git_file = root / ".git"
        if not git_file.exists() and not git_file.is_symlink():
            continue
        try:
            metadata = validate_git_worktree_metadata(root)
            read_managed_metadata(metadata.git_dir, expected_id=root.name)
            objects = metadata.common_dir / "objects"
            if objects.is_symlink() or not objects.is_dir():
                return None
            return metadata
        except WorktreeMetadataError:
            return None
    return None


class SandboxManager:
    def __init__(
        self,
        workspace_root: str | Path,
        config: SandboxConfig | None = None,
        *,
        backend: SandboxBackend | None = None,
    ) -> None:
        self.config = config or SandboxConfig()
        self._workspace_root = Path(workspace_root).expanduser().resolve(strict=False)
        self._candidate_backend = backend
        self._backend: SandboxBackend | None = None
        self._executor: SandboxExecutor | None = None
        self._session_tmp: Path | None = None
        self._control_tmp: Path | None = None
        self._policy: SandboxPolicy | None = None
        self._status: SandboxStatus | None = None
        self._restricted_backend: SandboxBackend | None = None
        self._restricted_ready = False
        self._unsandboxed_consent = False

    def allow_unsandboxed(self) -> None:
        """Record a user decision for this process, never a config-file grant."""
        self._unsandboxed_consent = True
        self._restricted_ready = False

    def initialize(self, mode: PermissionMode | str = PermissionMode.DEFAULT) -> SandboxStatus:
        if self._status is not None:
            self._activate_mode(PermissionMode(mode))
            return self._status
        self._candidate_backend = self._candidate_backend or select_backend(
            weaker_nested_proc=self.config.weaker_nested_proc
        )
        self._backend = _ModeBackend(self)
        self._activate_mode(PermissionMode(mode))
        self._session_tmp = Path(tempfile.mkdtemp(prefix="birdcode-session-"))
        self._executor = SandboxExecutor(self._backend)
        self._policy = self._build_policy()
        assert self._status is not None
        return self._status

    def _activate_mode(self, mode: PermissionMode) -> None:
        if mode is PermissionMode.BYPASS:
            self._restricted_ready = False
            self._status = SandboxStatus("unsandboxed", False)
        elif not self._restricted_ready:
            backend, warning = self._select_restricted_backend()
            self._restricted_backend = backend
            self._restricted_ready = True
            self._status = SandboxStatus(backend.name, backend.enforced, warning)
        if self._backend is not None and self._status is not None:
            self._backend.name = self._status.backend
            self._backend.enforced = self._status.enforced

    def _restricted_execution_backend(self) -> SandboxBackend:
        self._activate_mode(PermissionMode.DEFAULT)
        assert self._restricted_backend is not None
        return self._restricted_backend

    @property
    def file_worker_enabled(self) -> bool:
        """Create the lazy worker even when startup deliberately skips the probe."""
        return bool(self.config.enabled and self._candidate_backend
                    and self._candidate_backend.enforced)

    def _select_restricted_backend(self) -> tuple[SandboxBackend, str]:
        assert self._candidate_backend is not None
        candidate = self._candidate_backend
        warning = ""
        if not self.config.enabled:
            backend: SandboxBackend = UnsandboxedBackend("sandbox disabled by config")
            warning = "OS sandbox is disabled by configuration"
        else:
            availability = candidate.probe()
            if availability.available:
                backend = candidate
                warning = availability.warning
            elif not self._unsandboxed_consent:
                raise SandboxUnavailableError(
                    f"Required sandbox backend '{candidate.name}' is unavailable: "
                    f"{availability.reason}"
                )
            else:
                warning = (
                    f"OS sandbox unavailable ({candidate.name}: {availability.reason}); "
                    "running without OS enforcement after explicit user consent"
                )
                backend = UnsandboxedBackend(warning)

        return backend, warning

    @property
    def executor(self) -> SandboxExecutor:
        if self._executor is None:
            raise RuntimeError("SandboxManager.initialize() must be called first")
        return self._executor

    @property
    def backend(self) -> SandboxBackend:
        if self._backend is None:
            raise RuntimeError("SandboxManager.initialize() must be called first")
        return self._backend

    @property
    def session_tmp(self) -> Path:
        if self._session_tmp is None:
            raise RuntimeError("SandboxManager.initialize() must be called first")
        return self._session_tmp

    @property
    def control_tmp(self) -> Path:
        """Host-only launch state, never exposed as the tools' scratch area."""
        if self._session_tmp is None:
            raise RuntimeError("SandboxManager.initialize() must be called first")
        if self._control_tmp is None:
            home = Path.home().resolve(strict=False)
            root = ensure_secure_directory(home / ".birdcode" / "launches", root=home)
            self._control_tmp = Path(tempfile.mkdtemp(prefix="session-", dir=root))
        return self._control_tmp

    @property
    def status(self) -> SandboxStatus:
        if self._status is None:
            raise RuntimeError("SandboxManager.initialize() must be called first")
        return self._status

    def policy_for(
        self,
        mode: PermissionMode | str,
        *,
        workspace_root: str | Path | None = None,
    ) -> SandboxPolicy:
        if self._policy is None:
            raise RuntimeError("SandboxManager.initialize() must be called first")
        permission_mode = PermissionMode(mode)
        self._activate_mode(permission_mode)
        if permission_mode is PermissionMode.BYPASS:
            root = workspace_root if workspace_root is not None else self._workspace_root
            return SandboxPolicy.unrestricted(root, session_tmp=self._session_tmp)
        if permission_mode is PermissionMode.PLAN:
            sandbox_mode = SandboxMode.READ_ONLY
        else:
            sandbox_mode = SandboxMode.WORKSPACE_WRITE
        policy = (
            self._build_policy(workspace_root)
            if workspace_root is not None
            else self._policy
        )
        return policy.with_mode(sandbox_mode)

    def rebind_workspace(self, workspace_root: str | Path) -> None:
        self._workspace_root = Path(workspace_root).expanduser().resolve(strict=False)
        if self._session_tmp is not None:
            self._policy = self._build_policy()

    def close(self) -> None:
        if self._executor is not None and self._session_tmp in self._executor._owned_task_dirs.values():
            logging.getLogger(__name__).warning(
                "Retaining session directories because managed process exit is unconfirmed: %s",
                self._session_tmp,
            )
            return
        if self._control_tmp is not None:
            path = self._control_tmp
            root = Path.home().resolve(strict=False) / ".birdcode" / "launches"
            if path.parent != root or not path.name.startswith("session-"):
                raise RuntimeError(f"Refusing to remove unexpected launch control path: {path}")
            shutil.rmtree(path)
            self._control_tmp = None
        path = self._session_tmp
        if path is None or not path.exists():
            return
        if not path.name.startswith("birdcode-session-"):
            raise RuntimeError(f"Refusing to remove unexpected sandbox temp path: {path}")
        shutil.rmtree(path)

    def _build_policy(
        self, workspace_root: str | Path | None = None
    ) -> SandboxPolicy:
        assert self._session_tmp is not None
        workspace = (
            Path(workspace_root).expanduser().resolve(strict=False)
            if workspace_root is not None
            else self._workspace_root
        )
        birdcode_dir = workspace / ".birdcode"
        home = Path.home().resolve(strict=False)
        user_birdcode_dir = home / ".birdcode"
        control_paths = protected_control_paths(workspace)
        git_boundary = _managed_worktree_git_boundary(workspace)
        git_protected_paths: tuple[Path, ...] = ()
        git_protected_directories: tuple[Path, ...] = ()
        git_readable_paths: tuple[Path, ...] = ()
        git_writable_paths: tuple[Path, ...] = ()
        git_maintenance_disabled = False
        if git_boundary is not None:
            git_protected_paths = (
                git_boundary.git_file,
                git_boundary.git_dir / "gitdir",
                git_boundary.git_dir / "commondir",
                git_boundary.git_dir / MANAGED_METADATA_FILE,
                git_boundary.common_dir / "config",
                git_boundary.common_dir / "index",
            )
            git_protected_directories = (git_boundary.common_dir / "refs",)
            git_readable_paths = (git_boundary.common_dir,)
            git_writable_paths = (
                git_boundary.git_dir,
                git_boundary.common_dir / "objects",
            )
            git_maintenance_disabled = True
        elif (workspace / ".git").is_dir() and not (workspace / ".git").is_symlink():
            # Shell may run in the sandbox without a prompt.  A hook or config
            # written there would later run on the host with the user's own
            # ``git``, outside the sandbox, so keep both read-only.  Binding
            # ``.git`` onto itself makes it a mount point, so it cannot be
            # renamed away and replaced by a forged ``.git``.
            git_protected_paths = (workspace / ".git" / "config",)
            git_protected_directories = (workspace / ".git" / "hooks",)
            git_writable_paths = (workspace / ".git",)
        elif (workspace / ".git").is_file() and not (workspace / ".git").is_symlink():
            # A gitdir pointer must not be swapped for a forged ``.git`` dir.
            git_protected_paths = (workspace / ".git",)
        protected = (
            birdcode_dir / "rules",
            birdcode_dir / "hooks",
            *control_paths,
            *git_protected_paths,
        )
        deny_read = (
            user_birdcode_dir / "launches",
            user_birdcode_dir / "services",
            user_birdcode_dir / "service-runs",
            home / ".ssh",
            home / ".aws",
            home / ".kube",
            home / ".gnupg",
            home / ".config" / "gcloud",
            home / ".docker" / "config.json",
            home / ".npmrc",
            home / ".pypirc",
        )
        # Project skills in the shared ``.agents/skills`` location are loaded by
        # later sessions like ``.birdcode/skills``. Only an existing directory is
        # protected: Bubblewrap would otherwise create an empty mount point in
        # every project. ``.agents`` itself stays writable (it also holds notes)
        # but is bound onto itself like ``.git``: a mount point cannot be
        # renamed, so the protected tree cannot be moved aside and recreated.
        shared_agents = workspace / ".agents"
        shared_skills = shared_agents / "skills"
        shared_skill_directories: tuple[Path, ...] = ()
        if (
            shared_skills.is_dir()
            and not shared_skills.is_symlink()
            and not shared_agents.is_symlink()
        ):
            shared_skill_directories = (shared_skills,)
            git_writable_paths = (*git_writable_paths, shared_agents)
        return SandboxPolicy(
            workspace_roots=(workspace,),
            session_tmp=self._session_tmp.resolve(strict=False),
            protected_paths=tuple(path.resolve(strict=False) for path in protected),
            protected_directories=(
                birdcode_dir.resolve(strict=False),
                user_birdcode_dir.resolve(strict=False),
                *(path.resolve(strict=False) for path in shared_skill_directories),
                *(path.resolve(strict=False) for path in git_protected_directories),
            ),
            deny_read=tuple(path.resolve(strict=False) for path in deny_read),
            git_readable_paths=tuple(
                path.resolve(strict=False) for path in git_readable_paths
            ),
            git_writable_paths=tuple(
                path.resolve(strict=False) for path in git_writable_paths
            ),
            git_maintenance_disabled=git_maintenance_disabled,
            network_access=self.config.network_access,
        )
