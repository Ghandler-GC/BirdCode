from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from pathlib import Path

from birdcode.worktree.manager import WorktreeManager
from birdcode.worktree.paths import (
    discover_repository_root,
    managed_worktree_root,
    repository_id,
)


@dataclass
class LaunchContext:
    repository_root: Path
    workspace_root: Path
    repository_id: str
    managed_worktree_id: str | None = None
    worktree_root: Path | None = None
    source_cwd: Path | None = None
    _manager: WorktreeManager | None = field(default=None, repr=False, compare=False)
    _claimed: bool = field(default=False, repr=False, compare=False)

    def claim(self) -> None:
        self._claimed = True

    async def discard_if_unclaimed(self) -> None:
        if (
            self._claimed
            or self._manager is None
            or self.managed_worktree_id is None
        ):
            return
        await self._manager.remove(self.managed_worktree_id, force=True)
        self._manager = None


async def prepare_launch_context(
    start_dir: str | Path,
    *,
    use_worktree: bool,
    base_ref: str = "HEAD",
    home: str | Path | None = None,
) -> LaunchContext:
    selected = Path(start_dir).expanduser().resolve()
    if not use_worktree:
        try:
            repo_root = discover_repository_root(selected)
            repo_id = repository_id(repo_root)
        except ValueError:
            repo_root = selected
            repo_id = ""
        return LaunchContext(
            repository_root=repo_root,
            workspace_root=selected,
            repository_id=repo_id,
            source_cwd=selected,
        )

    repo_root = discover_repository_root(selected)
    relative_cwd = selected.relative_to(repo_root)
    repo_id = repository_id(repo_root)
    worktree_id = f"session-{secrets.token_hex(16)}"
    manager = WorktreeManager(
        str(repo_root),
        worktree_dir=str(managed_worktree_root(repo_root, home=home)),
    )
    worktree = await manager.create(worktree_id, base_ref)
    worktree_id = worktree.id
    worktree_root = Path(worktree.path).resolve()
    workspace_root = (worktree_root / relative_cwd).resolve()
    if not workspace_root.is_relative_to(worktree_root) or not workspace_root.is_dir():
        await manager.remove(worktree_id, force=True)
        raise ValueError(
            f"selected repository directory is unavailable in worktree: {relative_cwd}"
        )
    return LaunchContext(
        repository_root=repo_root,
        workspace_root=workspace_root,
        repository_id=repo_id,
        managed_worktree_id=worktree_id,
        worktree_root=worktree_root,
        source_cwd=selected,
        _manager=manager,
    )


async def resume_launch_context(
    start_dir: str | Path,
    worktree_id: str,
    *,
    home: str | Path | None = None,
) -> LaunchContext:
    selected = Path(start_dir).expanduser().resolve()
    repo_root = discover_repository_root(selected)
    relative_cwd = selected.relative_to(repo_root)
    repo_id = repository_id(repo_root)
    manager = WorktreeManager(
        str(repo_root),
        worktree_dir=str(managed_worktree_root(repo_root, home=home)),
    )
    worktree = manager.resume(worktree_id)
    worktree_root = Path(worktree.path).resolve()
    workspace_root = (worktree_root / relative_cwd).resolve()
    if not workspace_root.is_relative_to(worktree_root) or not workspace_root.is_dir():
        raise ValueError(
            f"selected repository directory is unavailable in worktree: {relative_cwd}"
        )
    return LaunchContext(
        repository_root=repo_root,
        workspace_root=workspace_root,
        repository_id=repo_id,
        managed_worktree_id=worktree.id,
        worktree_root=worktree_root,
        source_cwd=selected,
        _claimed=True,
    )
