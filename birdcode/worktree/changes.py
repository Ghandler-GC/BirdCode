from __future__ import annotations

import logging
from pathlib import Path
import subprocess
from dataclasses import dataclass
from typing import Literal

from birdcode.git_filters import (
    FILTER_CONFIG_QUERY,
    GITLINK_QUERY,
    IGNORE_DIRTY_SUBMODULES,
    NO_SUBMODULE_SUMMARY,
    checked_out_submodules,
    disabled_filter_args,
)
log = logging.getLogger(__name__)

GIT_ENV = {"GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": ""}


def _run_git(args: list[str], cwd: str) -> subprocess.CompletedProcess[str]:
    import os

    env = {**os.environ, **GIT_ENV}
    execution_args = args
    if args[:1] == ["status"]:
        filters = subprocess.run(
            ["git", *FILTER_CONFIG_QUERY], cwd=cwd, capture_output=True,
            text=True, encoding="utf-8", timeout=30, env=env, check=False,
        )
        if filters.returncode not in {0, 1}:
            return filters
        execution_args = [
            "-c", "core.fsmonitor=false", *disabled_filter_args(filters.stdout),
            *NO_SUBMODULE_SUMMARY, "status", IGNORE_DIRTY_SUBMODULES, *args[1:],
        ]
    return subprocess.run(
        ["git"] + execution_args,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
        check=False,
    )


@dataclass
class Changes:
    uncommitted: int = 0
    new_commits: int = 0
    inspection_error: str | None = None

    @property
    def status(self) -> Literal["clean", "dirty", "unknown"]:
        if self.inspection_error is not None:
            return "unknown"
        if self.uncommitted > 0 or self.new_commits > 0:
            return "dirty"
        return "clean"


def _git_failure(operation: str, result: subprocess.CompletedProcess[str]) -> str:
    detail = result.stderr.strip() or result.stdout.strip()
    if not detail:
        detail = f"exit code {result.returncode}"
    return f"{operation} failed: {detail}"


def is_commit_ancestor(
    wt_path: str,
    ancestor: str,
    descendant: str = "HEAD",
) -> bool:
    if not ancestor or not descendant:
        return False
    try:
        result = _run_git(
            ["merge-base", "--is-ancestor", ancestor, descendant],
            cwd=wt_path,
        )
        return result.returncode == 0
    except (subprocess.SubprocessError, OSError):
        return False


def submodules_not_inspected(paths: list[str]) -> str:
    # Status does not look inside submodules (see IGNORE_DIRTY_SUBMODULES),
    # and the worktree is removed with --force: keep it.
    return "checked-out submodules are not inspected: " + ", ".join(paths)


def count_worktree_changes(wt_path: str, head_commit: str) -> Changes:
    changes = Changes()
    try:
        listing = _run_git(["-c", "core.fsmonitor=false", *GITLINK_QUERY], cwd=wt_path)
    except (subprocess.SubprocessError, OSError, UnicodeError) as error:
        changes.inspection_error = f"submodule inspection failed: {error}"
        return changes
    if listing.returncode != 0:
        changes.inspection_error = _git_failure("submodule inspection", listing)
        return changes
    submodules = checked_out_submodules(Path(wt_path), listing.stdout)
    if submodules:
        changes.inspection_error = submodules_not_inspected(submodules)
        return changes
    try:
        # --untracked-files=all overrides status.showUntrackedFiles=no; otherwise
        # new files look clean and a forced worktree removal deletes them.
        status = _run_git(["status", "--porcelain", "--untracked-files=all"], cwd=wt_path)
    except (subprocess.SubprocessError, OSError, UnicodeError) as error:
        changes.inspection_error = f"git status failed: {error}"
        return changes
    if status.returncode != 0:
        changes.inspection_error = _git_failure("git status", status)
        return changes
    changes.uncommitted = len(
        [line for line in status.stdout.splitlines() if line.strip()]
    )

    if not head_commit:
        changes.inspection_error = (
            "commit inspection failed: baseline commit is missing"
        )
        return changes

    try:
        ancestor = _run_git(
            ["merge-base", "--is-ancestor", head_commit, "HEAD"],
            cwd=wt_path,
        )
    except (subprocess.SubprocessError, OSError) as error:
        changes.inspection_error = f"commit ancestry inspection failed: {error}"
        return changes
    if ancestor.returncode == 1:
        changes.new_commits = 1
        return changes
    if ancestor.returncode != 0:
        changes.inspection_error = _git_failure("commit ancestry inspection", ancestor)
        return changes

    try:
        rev_list = _run_git(
            ["rev-list", "--count", f"{head_commit}..HEAD"], cwd=wt_path
        )
    except (subprocess.SubprocessError, OSError) as error:
        changes.inspection_error = f"commit count inspection failed: {error}"
        return changes
    if rev_list.returncode != 0:
        changes.inspection_error = _git_failure("commit count inspection", rev_list)
        return changes
    try:
        changes.new_commits = int(rev_list.stdout.strip())
    except ValueError:
        changes.inspection_error = (
            "commit count inspection failed: Git returned a non-integer count"
        )

    return changes


def has_worktree_changes(wt_path: str, head_commit: str) -> bool:
    c = count_worktree_changes(wt_path, head_commit)
    return c.status != "clean"


@dataclass
class CleanupResult:
    kept: bool
    path: str = ""
    branch: str = ""


def has_unpushed_commits(wt_path: str) -> bool:
    try:
        result = _run_git(
            ["rev-list", "--max-count=1", "HEAD", "--not", "--remotes"],
            cwd=wt_path,
        )
        return bool(result.stdout.strip()) if result.returncode == 0 else True
    except (subprocess.SubprocessError, OSError):
        return True
