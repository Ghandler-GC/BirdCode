from __future__ import annotations

import json
import ntpath
import os
import posixpath
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

_SHA_PATTERN = re.compile(r"^[0-9a-fA-F]{40,64}$")
MANAGED_METADATA_FILE = "birdcode-worktree.json"


class WorktreeMetadataError(ValueError):
    pass


@dataclass(frozen=True)
class GitWorktreeMetadata:
    worktree_root: Path
    git_file: Path
    git_dir: Path
    common_dir: Path


def _path_module():
    return ntpath if os.name == "nt" else posixpath


def _path_key(path: Path) -> str:
    path_module = _path_module()
    normalized = path_module.normcase(path_module.normpath(str(path)))
    return normalized.casefold() if path_module is ntpath else normalized


def _same_path(left: Path, right: Path) -> bool:
    return _path_key(left) == _path_key(right)


def _is_link_like(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        is_junction = getattr(path, "is_junction", None)
        return bool(is_junction and is_junction())
    except OSError:
        return True


def _ordinary_file(path: Path) -> bool:
    return not _is_link_like(path) and path.is_file()


def _read_single_line(path: Path, *, prefix: str = "") -> str:
    if not _ordinary_file(path):
        raise WorktreeMetadataError(f"metadata file is not an ordinary file: {path}")
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise WorktreeMetadataError(f"cannot read metadata file: {path}") from error
    lines = raw.splitlines()
    if len(lines) != 1 or not lines[0].strip():
        raise WorktreeMetadataError(f"metadata file must contain one line: {path}")
    value = lines[0].strip()
    if prefix:
        if not value.startswith(prefix):
            raise WorktreeMetadataError(f"metadata prefix is invalid: {path}")
        value = value.removeprefix(prefix).strip()
    if not value:
        raise WorktreeMetadataError(f"metadata path is empty: {path}")
    return value


def _resolve_pointer(value: str, relative_to: Path) -> Path:
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = relative_to / candidate
    try:
        return candidate.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise WorktreeMetadataError(f"metadata path cannot be resolved: {candidate}") from error


def validate_git_worktree_metadata(
    worktree_root: str | Path,
    *,
    expected_common_dir: str | Path | None = None,
    registered_worktrees: Iterable[str | Path] | None = None,
) -> GitWorktreeMetadata:
    root = Path(worktree_root).expanduser()
    if _is_link_like(root) or not root.is_dir():
        raise WorktreeMetadataError(f"worktree root is not an ordinary directory: {root}")
    root = root.resolve(strict=True)
    git_file = root / ".git"
    git_dir = _resolve_pointer(_read_single_line(git_file, prefix="gitdir:"), root)
    if _is_link_like(git_dir) or not git_dir.is_dir():
        raise WorktreeMetadataError(f"gitdir is not an ordinary directory: {git_dir}")
    common_dir = _resolve_pointer(_read_single_line(git_dir / "commondir"), git_dir)
    if _is_link_like(common_dir) or not common_dir.is_dir():
        raise WorktreeMetadataError(f"common dir is not an ordinary directory: {common_dir}")
    registered_dir = common_dir / "worktrees"
    if _is_link_like(registered_dir) or not registered_dir.is_dir():
        raise WorktreeMetadataError("Git worktree registry is invalid")
    if not _same_path(git_dir.parent, registered_dir.resolve(strict=True)):
        raise WorktreeMetadataError("gitdir is outside the direct worktree registry")
    if expected_common_dir is not None:
        expected = Path(expected_common_dir).expanduser().resolve(strict=True)
        if not _same_path(common_dir, expected):
            raise WorktreeMetadataError("commondir does not match the source repository")
    backlink = _resolve_pointer(_read_single_line(git_dir / "gitdir"), git_dir)
    if not _same_path(backlink, git_file.resolve(strict=True)):
        raise WorktreeMetadataError("gitdir backlink does not point to the worktree .git file")
    if registered_worktrees is not None:
        registered = {
            _path_key(Path(path).expanduser().resolve(strict=True))
            for path in registered_worktrees
        }
        if _path_key(root) not in registered:
            raise WorktreeMetadataError("worktree is not registered in the source repository")
    return GitWorktreeMetadata(root, git_file.resolve(strict=True), git_dir, common_dir)


def write_managed_metadata(
    git_dir: Path,
    *,
    physical_id: str,
    logical_name: str,
    based_on: str,
    head_commit: str,
) -> None:
    payload = {
        "version": 1,
        "id": physical_id,
        "logical_name": logical_name,
        "based_on": based_on,
        "head_commit": head_commit,
    }
    path = git_dir / MANAGED_METADATA_FILE
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")


def read_managed_metadata(git_dir: Path, *, expected_id: str) -> dict[str, str]:
    path = git_dir / MANAGED_METADATA_FILE
    if not _ordinary_file(path):
        raise WorktreeMetadataError(f"managed metadata is missing or unsafe: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise WorktreeMetadataError("managed metadata is invalid") from error
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise WorktreeMetadataError("managed metadata version is invalid")
    raw_values = {
        key: payload.get(key)
        for key in ("id", "logical_name", "based_on", "head_commit")
    }
    if not all(isinstance(value, str) and value for value in raw_values.values()):
        raise WorktreeMetadataError("managed metadata fields are invalid")
    values = cast(dict[str, str], raw_values)
    if values["id"] != expected_id or not _SHA_PATTERN.fullmatch(values["head_commit"]):
        raise WorktreeMetadataError("managed metadata identity is invalid")
    return values
