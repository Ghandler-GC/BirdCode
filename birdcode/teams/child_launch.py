"""Build a narrowly scoped, one-shot launch for a pane teammate."""

from __future__ import annotations

import json
import os
import shlex
import sys
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from birdcode.permissions import PermissionMode
from birdcode.permissions.child_policy import derive_child_permission_settings

SPEC_VERSION = 1
SPEC_TTL_SECONDS = 60.0

_INHERITED_ENVIRONMENT = (
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "TERM",
    "TMPDIR",
    "TMP",
    "TEMP",
    "SystemRoot",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
)
_PROVIDER_KEY_ENVIRONMENT = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openai-compat": "OPENAI_API_KEY",
}


class TeamChildLaunchError(RuntimeError):
    """Raised when a pane child cannot be launched safely."""


@dataclass(frozen=True)
class TeamChildLaunch:
    command: str
    spec_path: Path
    ready_path: Path
    permission_mode: PermissionMode
    sandboxed: bool


def _absolute_path(value: str | os.PathLike[str], label: str) -> Path:
    path = Path(value).expanduser()
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise TeamChildLaunchError(f"{label} is not available: {path}") from exc
    if not resolved.is_dir():
        raise TeamChildLaunchError(f"{label} must be a directory: {resolved}")
    return resolved


def _absolute_python() -> str:
    executable = Path(sys.executable)
    if not executable.is_absolute():
        executable = Path.cwd() / executable
    # Preserve the venv entrypoint: resolving its symlink selects system Python.
    return str(executable.absolute())


def _child_environment(
    base_environment: Mapping[str, str] | None,
    *,
    provider_protocol: str,
    api_key: str,
    permission_mode: PermissionMode,
) -> dict[str, str]:
    source = os.environ if base_environment is None else base_environment
    environment: dict[str, str] = {}
    for name in _INHERITED_ENVIRONMENT:
        value = source.get(name)
        if value is not None:
            if not isinstance(value, str) or "\x00" in value:
                raise TeamChildLaunchError(f"invalid inherited environment value: {name}")
            environment[name] = value

    if api_key:
        if not isinstance(api_key, str) or "\x00" in api_key:
            raise TeamChildLaunchError("invalid provider API key")
        key_name = _PROVIDER_KEY_ENVIRONMENT.get(provider_protocol)
        if key_name is None:
            raise TeamChildLaunchError(
                f"cannot safely select an API-key environment for provider '{provider_protocol}'"
            )
        environment[key_name] = api_key

    environment["BIRDCODE_PERMISSION_MODE"] = permission_mode.value
    return environment


def _write_spec(path: Path, payload: dict[str, object]) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        fd = os.open(str(path), flags, 0o600)
    except OSError as exc:
        raise TeamChildLaunchError(f"could not create launch spec: {path}") from exc

    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            if hasattr(os, "fchmod"):
                os.fchmod(handle.fileno(), 0o600)
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise TeamChildLaunchError(f"could not write launch spec: {path}") from exc


def _child_argv(prompt: str) -> tuple[str, ...]:
    if not isinstance(prompt, str) or "\x00" in prompt:
        raise TeamChildLaunchError("prompt must be a string without NUL bytes")
    return (
        _absolute_python(),
        "-I",
        "-m",
        "birdcode",
        "--internal-team-child",
    )


def prepare_team_child_launch(
    *,
    sandbox_manager,
    parent_mode: PermissionMode | str,
    requested_mode: PermissionMode | str,
    worktree_path: str | os.PathLike[str],
    team_dir: str | os.PathLike[str],
    parent_project_root: str | os.PathLike[str],
    team_name: str,
    teammate_name: str,
    agent_id: str,
    agent_type: str,
    provider_name: str,
    provider_protocol: str,
    model: str,
    prompt: str,
    api_key: str,
    base_environment: Mapping[str, str] | None = None,
    parent_checker=None,
) -> TeamChildLaunch:
    """Prepare an isolated child process without permitting a permission upgrade."""
    try:
        parent_permission_mode = PermissionMode(parent_mode)
        requested_permission_mode = PermissionMode(requested_mode)
    except ValueError as exc:
        raise TeamChildLaunchError("invalid permission mode") from exc

    child_settings = derive_child_permission_settings(
        parent_permission_mode,
        parent_checker,
        requested_permission_mode,
    )
    permission_mode = child_settings.mode

    worktree = _absolute_path(worktree_path, "worktree")
    writable_team_dir = _absolute_path(team_dir, "team directory")
    parent_root = _absolute_path(parent_project_root, "parent project root")
    child_argv = _child_argv(prompt)
    child_environment = _child_environment(
        base_environment,
        provider_protocol=provider_protocol,
        api_key=api_key,
        permission_mode=permission_mode,
    )
    child_environment["TMPDIR"] = str(Path(sandbox_manager.session_tmp).resolve())
    ready_path = Path(sandbox_manager.control_tmp).resolve() / f"team-ready-{uuid.uuid4().hex}"
    child_environment.update(
        {
            "BIRDCODE_INTERNAL_TEAM_CHILD": "1",
            "BIRDCODE_TEAM_NAME": team_name,
            "BIRDCODE_TEAMMATE_NAME": teammate_name,
            "BIRDCODE_TEAM_AGENT_ID": agent_id,
            "BIRDCODE_TEAM_AGENT_TYPE": agent_type,
            "BIRDCODE_TEAM_WORKTREE": str(worktree),
            "BIRDCODE_TEAM_DIR": str(writable_team_dir),
            "BIRDCODE_PARENT_PROJECT_ROOT": str(parent_root),
            "BIRDCODE_PROVIDER_NAME": provider_name,
            "BIRDCODE_MODEL": model,
            "BIRDCODE_TEAM_PROMPT": prompt,
            "BIRDCODE_TEAM_READY_FILE": str(ready_path),
        }
    )

    sandboxed = permission_mode is not PermissionMode.BYPASS
    if sandboxed:
        try:
            policy = sandbox_manager.policy_for(
                permission_mode,
                workspace_root=worktree,
            )
            backend = getattr(sandbox_manager, "backend", None)
            if backend is None or not bool(getattr(backend, "enforced", False)):
                raise TeamChildLaunchError(
                    "cannot launch a non-bypass pane teammate without an enforced sandbox"
                )
            # The credential-bearing controller stays outside tool namespaces.
            # The child CLI creates a real, required backend for every tool.
            child_environment["BIRDCODE_TEAM_TOOL_NETWORK_ACCESS"] = (
                "1" if policy.network_access else "0"
            )
        except TeamChildLaunchError:
            raise
        except Exception as exc:
            raise TeamChildLaunchError("failed to build the child sandbox command") from exc

    spec_path = Path(sandbox_manager.control_tmp).resolve() / f"pane-launch-{uuid.uuid4().hex}.json"
    payload: dict[str, object] = {
        "version": SPEC_VERSION,
        "expires_at": time.time() + SPEC_TTL_SECONDS,
        "argv": list(child_argv),
        "env": child_environment,
        "cwd": str(worktree),
        "parent_project_root": str(parent_root),
        "team_name": team_name,
        "teammate_name": teammate_name,
        "agent_id": agent_id,
        "agent_type": agent_type,
        "provider_name": provider_name,
        "provider_protocol": provider_protocol,
        "model": model,
    }
    _write_spec(spec_path, payload)

    launcher_path = Path(__file__).with_name("pane_launcher.py").resolve(strict=True)
    launcher_command = shlex.join(
        (
            _absolute_python(),
            "-I",
            str(launcher_path),
            str(spec_path.resolve(strict=False)),
        )
    )
    return TeamChildLaunch(
        command=launcher_command,
        spec_path=spec_path.resolve(strict=False),
        ready_path=ready_path,
        permission_mode=permission_mode,
        sandboxed=sandboxed,
    )
