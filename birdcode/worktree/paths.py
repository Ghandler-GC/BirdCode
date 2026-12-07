from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path


def discover_repository_root(path: str | Path) -> Path:
    candidate = Path(path).expanduser().resolve()
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=candidate,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or "not a Git repository"
        raise ValueError(detail)
    return Path(result.stdout.strip()).resolve()


def repository_id(repo_root: str | Path) -> str:
    root = discover_repository_root(repo_root)
    result = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    common_dir = Path(result.stdout.strip())
    if not common_dir.is_absolute():
        common_dir = root / common_dir
    identity = os.path.normcase(str(common_dir.resolve())).encode("utf-8")
    return hashlib.sha256(identity).hexdigest()[:12]


def managed_worktree_root(
    repo_root: str | Path,
    *,
    home: str | Path | None = None,
) -> Path:
    user_home = Path(home).expanduser().resolve() if home is not None else Path.home()
    try:
        identity = repository_id(repo_root)
    except ValueError:
        canonical = str(Path(repo_root).expanduser().resolve()).encode("utf-8")
        identity = f"non-git-{hashlib.sha256(canonical).hexdigest()[:12]}"
    return user_home / ".birdcode" / "worktrees" / identity
