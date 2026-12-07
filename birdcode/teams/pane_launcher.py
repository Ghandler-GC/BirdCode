"""Consume one trusted pane launch spec and replace the launcher process."""

from __future__ import annotations

import json
import math
import os
import stat
import sys
import time
from pathlib import Path
from typing import Any


SPEC_VERSION = 1
MAX_SPEC_BYTES = 1024 * 1024


class PaneLaunchError(RuntimeError):
    """Raised when a pane launch spec fails closed validation."""


def _validate_owner(mode: os.stat_result, path: Path) -> None:
    getuid = getattr(os, "getuid", None)
    if getuid is None or mode.st_uid != getuid():
        raise PaneLaunchError(f"launch spec is not owned by the current user: {path}")


def _validate_stat(mode: os.stat_result, path: Path) -> None:
    if not stat.S_ISREG(mode.st_mode):
        raise PaneLaunchError(f"launch spec is not a regular file: {path}")
    _validate_owner(mode, path)
    if stat.S_IMODE(mode.st_mode) != 0o600:
        raise PaneLaunchError(f"launch spec must have mode 0600: {path}")


def _validate_spec_path(path: Path) -> os.stat_result:
    if not path.is_absolute():
        raise PaneLaunchError("launch spec path must be absolute")
    root = Path.home().resolve(strict=False) / ".birdcode" / "launches"
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise PaneLaunchError("launch spec is outside the host control directory") from exc
    if len(relative.parts) != 2 or not relative.parts[0].startswith("session-"):
        raise PaneLaunchError("invalid launch control directory")
    for parent in (root.parent, root, path.parent):
        info = os.lstat(parent)
        if not stat.S_ISDIR(info.st_mode):
            raise PaneLaunchError("launch control directory must not be a link")
        _validate_owner(info, parent)
        if parent != root.parent and stat.S_IMODE(info.st_mode) != 0o700:
            raise PaneLaunchError("launch control directory must have mode 0700")
    try:
        mode = os.lstat(path)
    except OSError as exc:
        raise PaneLaunchError(f"launch spec cannot be opened: {path}") from exc
    if stat.S_ISLNK(mode.st_mode):
        raise PaneLaunchError(f"launch spec must not be a symbolic link: {path}")
    _validate_stat(mode, path)
    return mode


def _read_spec(path: Path) -> tuple[dict[str, Any], os.stat_result]:
    expected = _validate_spec_path(path)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise PaneLaunchError(f"launch spec cannot be opened: {path}") from exc

    try:
        opened = os.fstat(fd)
        _validate_stat(opened, path)
        if (opened.st_dev, opened.st_ino) != (expected.st_dev, expected.st_ino):
            raise PaneLaunchError("launch spec changed while it was being opened")
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            content = handle.read(MAX_SPEC_BYTES + 1)
    except PaneLaunchError:
        raise
    except (OSError, UnicodeError) as exc:
        raise PaneLaunchError(f"launch spec cannot be read: {path}") from exc
    if len(content.encode("utf-8")) > MAX_SPEC_BYTES:
        raise PaneLaunchError("launch spec is too large")
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise PaneLaunchError("launch spec is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise PaneLaunchError("launch spec must contain a JSON object")
    return payload, expected


def _validate_payload(payload: dict[str, Any]) -> tuple[list[str], dict[str, str], str | None]:
    version = payload.get("version")
    if isinstance(version, bool) or version != SPEC_VERSION:
        raise PaneLaunchError("unsupported launch spec version")

    expires_at = payload.get("expires_at")
    if (
        isinstance(expires_at, bool)
        or not isinstance(expires_at, (int, float))
        or not math.isfinite(float(expires_at))
        or float(expires_at) <= time.time()
    ):
        raise PaneLaunchError("launch spec is expired")

    raw_argv = payload.get("argv")
    if (
        not isinstance(raw_argv, list)
        or not raw_argv
        or not all(isinstance(part, str) and part and "\x00" not in part for part in raw_argv)
    ):
        raise PaneLaunchError("launch spec argv is invalid")
    expected_argv = [str(Path(sys.executable).absolute()), "-I", "-m", "birdcode", "--internal-team-child"]
    if raw_argv != expected_argv:
        raise PaneLaunchError("launch spec must use the fixed team controller entrypoint")

    raw_env = payload.get("env")
    if not isinstance(raw_env, dict):
        raise PaneLaunchError("launch spec environment is invalid")
    environment: dict[str, str] = {}
    for key, value in raw_env.items():
        if (
            not isinstance(key, str)
            or not key
            or "=" in key
            or "\x00" in key
            or not isinstance(value, str)
            or "\x00" in value
        ):
            raise PaneLaunchError("launch spec environment is invalid")
        environment[key] = value

    cwd = payload.get("cwd")
    if cwd is not None:
        if not isinstance(cwd, str) or not os.path.isabs(cwd) or "\x00" in cwd:
            raise PaneLaunchError("launch spec cwd must be an absolute path")
        if not os.path.isdir(cwd):
            raise PaneLaunchError("launch spec cwd is not a directory")

    return list(raw_argv), environment, cwd


def load_launch_spec(spec_path: str | os.PathLike[str]) -> tuple[list[str], dict[str, str], str | None]:
    """Validate and consume a launch spec, returning the exec inputs."""
    path = Path(spec_path)
    payload, expected = _read_spec(path)
    argv, environment, cwd = _validate_payload(payload)

    try:
        current = _validate_spec_path(path)
    except PaneLaunchError:
        raise
    if (current.st_dev, current.st_ino) != (expected.st_dev, expected.st_ino):
        raise PaneLaunchError("launch spec changed before it could be consumed")
    try:
        path.unlink()
    except OSError as exc:
        raise PaneLaunchError("launch spec could not be consumed") from exc
    return argv, environment, cwd


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 1:
        raise PaneLaunchError("usage: pane_launcher.py /absolute/path/to/spec.json")
    child_argv, environment, cwd = load_launch_spec(args[0])
    if cwd is not None:
        try:
            os.chdir(cwd)
        except OSError as exc:
            raise PaneLaunchError("could not enter the child workspace") from exc
    os.execvpe(child_argv[0], child_argv, environment)


if __name__ == "__main__":
    try:
        main()
    except PaneLaunchError as exc:
        print(f"pane launcher: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
