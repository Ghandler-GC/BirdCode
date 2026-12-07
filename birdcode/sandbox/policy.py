from __future__ import annotations

import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path

_GIT_MAINTENANCE_ENVIRONMENT = {
    "GIT_CONFIG_COUNT": "2",
    "GIT_CONFIG_KEY_0": "gc.auto",
    "GIT_CONFIG_VALUE_0": "0",
    "GIT_CONFIG_KEY_1": "maintenance.auto",
    "GIT_CONFIG_VALUE_1": "false",
}


class SandboxMode(str, Enum):
    READ_ONLY = "read-only"
    WORKSPACE_WRITE = "workspace-write"
    FULL_ACCESS = "full-access"


@dataclass(frozen=True)
class SandboxConfig:
    enabled: bool = True
    required: bool = True
    network_access: bool = False
    # 仅用户配置可开启：容器内无法挂载新 /proc 时，改为只读复用现有 /proc。
    weaker_nested_proc: bool = False


@dataclass(frozen=True)
class SandboxPolicy:
    workspace_roots: tuple[Path, ...]
    session_tmp: Path
    protected_paths: tuple[Path, ...] = ()
    protected_directories: tuple[Path, ...] = ()
    deny_read: tuple[Path, ...] = ()
    git_readable_paths: tuple[Path, ...] = ()
    git_writable_paths: tuple[Path, ...] = ()
    git_maintenance_disabled: bool = False
    additional_writable_paths: tuple[Path, ...] = ()
    network_access: bool = False
    mode: SandboxMode = SandboxMode.WORKSPACE_WRITE

    def with_mode(self, mode: SandboxMode) -> SandboxPolicy:
        return replace(self, mode=mode)

    def apply_environment(self, environment: Mapping[str, str]) -> dict[str, str]:
        result = dict(environment)
        if self.git_maintenance_disabled:
            result.update(_GIT_MAINTENANCE_ENVIRONMENT)
        return result

    @property
    def writable_roots(self) -> tuple[Path, ...]:
        if self.mode is SandboxMode.FULL_ACCESS:
            return ()
        if self.mode is SandboxMode.READ_ONLY:
            return (self.session_tmp, *self.additional_writable_paths)
        return (
            *self.workspace_roots,
            self.session_tmp,
            *self.git_writable_paths,
            *self.additional_writable_paths,
        )

    @classmethod
    def unrestricted(
        cls,
        cwd: str | Path,
        *,
        session_tmp: str | Path | None = None,
    ) -> SandboxPolicy:
        root = Path(cwd).expanduser().resolve(strict=False)
        temp_root = (
            Path(session_tmp).expanduser().resolve(strict=False)
            if session_tmp is not None
            else Path(tempfile.mkdtemp(prefix="birdcode-full-access-"))
        )
        if temp_root == root:
            raise ValueError("full-access session_tmp must be dedicated to the session")
        return cls(
            workspace_roots=(root,),
            session_tmp=temp_root,
            protected_paths=(),
            protected_directories=(),
            deny_read=(),
            git_readable_paths=(),
            git_writable_paths=(),
            git_maintenance_disabled=False,
            network_access=True,
            mode=SandboxMode.FULL_ACCESS,
        )
