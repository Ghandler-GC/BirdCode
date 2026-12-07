from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

import pytest

from birdcode.__main__ import _configure_project_logging
from birdcode.teams.manager import TeamManager
from birdcode.worktree.manager import WorktreeManager


async def _create_managed_worktree(
    tmp_path: Path,
) -> tuple[Path, WorktreeManager, Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=repo,
        check=True,
    )
    (repo / "tracked.txt").write_text("base", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "commit", "-m", "base"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    manager = WorktreeManager(
        repo_root=str(repo),
        worktree_dir=str(tmp_path / "managed-worktrees"),
    )
    worktree = await manager.create("member")
    return repo, manager, Path(worktree.path)


def test_logging_refuses_debug_log_symlink_without_nofollow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    project = tmp_path / "project"
    log_dir = project / ".birdcode"
    log_dir.mkdir(parents=True)
    target = tmp_path / "important.txt"
    target.write_text("keep me", encoding="utf-8")
    (log_dir / "debug.log").symlink_to(target)

    with pytest.raises(OSError):
        _configure_project_logging(project)

    assert target.read_text(encoding="utf-8") == "keep me"


def test_logging_refuses_birdcode_directory_symlink(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (project / ".birdcode").symlink_to(outside, target_is_directory=True)

    with pytest.raises(OSError):
        _configure_project_logging(project)

    assert not (outside / "debug.log").exists()


@pytest.mark.asyncio
async def test_team_cleanup_preserves_dirty_worktree(tmp_path: Path) -> None:
    _repo, worktree_manager, worktree_path = await _create_managed_worktree(tmp_path)
    result_path = worktree_path / "result.py"
    result_path.write_text("result = 1", encoding="utf-8")

    removed = await TeamManager(
        worktree_manager=worktree_manager,
    )._cleanup_worktree(str(worktree_path))

    assert removed is False
    assert result_path.read_text(encoding="utf-8") == "result = 1"


@pytest.mark.asyncio
async def test_team_cleanup_delegates_removal_to_worktree_manager(tmp_path: Path) -> None:
    worktree_path = tmp_path / "wt-managed"
    worktree_path.mkdir()
    removed: list[tuple[str, bool]] = []

    class WorktreeManagerStub:
        @staticmethod
        def resume(physical_id: str) -> SimpleNamespace:
            return SimpleNamespace(
                id=physical_id,
                path=str(worktree_path),
                head_commit="base",
            )

        @staticmethod
        async def remove(physical_id: str, *, force: bool = False) -> None:
            removed.append((physical_id, force))

    manager = TeamManager(worktree_manager=WorktreeManagerStub())
    assert await manager._cleanup_worktree(str(worktree_path)) is True
    assert removed == [(worktree_path.name, False)]


@pytest.mark.asyncio
async def test_team_cleanup_preserves_worktree_with_new_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, worktree_manager, worktree_path = await _create_managed_worktree(tmp_path)
    (worktree_path / "result.py").write_text("result = 1", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=worktree_path, check=True)
    subprocess.run(
        ["git", "commit", "-m", "team result"],
        cwd=worktree_path,
        check=True,
        capture_output=True,
    )
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=worktree_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert status.stdout == ""
    monkeypatch.chdir(repo)

    removed = await TeamManager(
        worktree_manager=worktree_manager,
    )._cleanup_worktree(str(worktree_path))

    assert removed is False
    assert (worktree_path / "result.py").read_text(encoding="utf-8") == "result = 1"


@pytest.mark.asyncio
async def test_team_cleanup_removes_unchanged_managed_worktree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo, worktree_manager, worktree_path = await _create_managed_worktree(tmp_path)
    monkeypatch.chdir(repo)

    removed = await TeamManager(
        worktree_manager=worktree_manager,
    )._cleanup_worktree(str(worktree_path))

    assert removed is True
    assert not worktree_path.exists()


@pytest.mark.asyncio
async def test_team_cleanup_preserves_worktree_when_inspection_fails(
    tmp_path: Path,
) -> None:
    worktree_path = tmp_path / "member"
    worktree_path.mkdir()

    class BrokenWorktreeManager:
        @staticmethod
        async def remove(_physical_id: str, *, force: bool = False) -> None:
            raise RuntimeError("metadata unavailable")

    removed = await TeamManager(
        worktree_manager=BrokenWorktreeManager(),
    )._cleanup_worktree(str(worktree_path))

    assert removed is False
    assert worktree_path.exists()


@pytest.mark.asyncio
async def test_team_cleanup_preserves_worktree_without_manager(
    tmp_path: Path,
) -> None:
    worktree_path = tmp_path / "member"
    worktree_path.mkdir()

    removed = await TeamManager()._cleanup_worktree(str(worktree_path))

    assert removed is False
    assert worktree_path.exists()


@pytest.mark.asyncio
async def test_team_cleanup_preserves_worktree_when_managed_path_mismatches(
    tmp_path: Path,
) -> None:
    worktree_path = tmp_path / "member"
    worktree_path.mkdir()
    other_path = tmp_path / "other"

    class MismatchedWorktreeManager:
        @staticmethod
        async def remove(_physical_id: str, *, force: bool = False) -> None:
            raise RuntimeError(f"managed path does not match: {other_path}")

    removed = await TeamManager(
        worktree_manager=MismatchedWorktreeManager(),
    )._cleanup_worktree(str(worktree_path))

    assert removed is False
    assert worktree_path.exists()


@pytest.mark.asyncio
async def test_team_cleanup_preserves_worktree_when_status_is_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worktree_path = tmp_path / "member"
    worktree_path.mkdir()

    class WorktreeManagerStub:
        @staticmethod
        async def remove(_physical_id: str, *, force: bool = False) -> None:
            raise RuntimeError("worktree status is unknown: git status failed")

    removed = await TeamManager(
        worktree_manager=WorktreeManagerStub(),
    )._cleanup_worktree(str(worktree_path))

    assert removed is False
    assert worktree_path.exists()


@pytest.fixture(autouse=True)
def reset_logging() -> None:
    yield
    root = logging.getLogger()
    for handler in list(root.handlers):
        handler.close()
        root.removeHandler(handler)
