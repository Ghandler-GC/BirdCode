from __future__ import annotations

import asyncio
import logging
import os
import secrets
import subprocess
from pathlib import Path

from birdcode.git_filters import (
    FILTER_CONFIG_QUERY,
    GITLINK_QUERY,
    IGNORE_DIRTY_SUBMODULES,
    NO_SUBMODULE_SUMMARY,
    checked_out_submodules,
    disabled_filter_args,
)
from birdcode.sandbox.executor import run_process
from birdcode.worktree.changes import Changes, CleanupResult, submodules_not_inspected
from birdcode.worktree.metadata import (
    WorktreeMetadataError,
    read_managed_metadata,
    validate_git_worktree_metadata,
    write_managed_metadata,
)
from birdcode.worktree.models import Worktree
from birdcode.worktree.paths import managed_worktree_root
from birdcode.worktree.slug import validate_slug

log = logging.getLogger(__name__)

GIT_ENV = {"GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": ""}
GIT_SELECTOR_ENV = {
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_CEILING_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_CONFIG",
    "GIT_CONFIG_COUNT",
    "GIT_CONFIG_PARAMETERS",
    "GIT_DIR",
    "GIT_GRAFT_FILE",
    "GIT_IMPLICIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_NO_REPLACE_OBJECTS",
    "GIT_OBJECT_DIRECTORY",
    "GIT_PREFIX",
    "GIT_REPLACE_REF_BASE",
    "GIT_SHALLOW_FILE",
    "GIT_WORK_TREE",
}


class WorktreeError(Exception):
    pass


class WorktreeManager:
    def __init__(
        self,
        repo_root: str,
        worktree_dir: str | None = None,
    ) -> None:
        self.repo_root = repo_root
        self.worktree_dir = worktree_dir or str(managed_worktree_root(repo_root))
        self._lock = asyncio.Lock()
        self.active: dict[str, Worktree] = {}

    def _git_environment(self) -> dict[str, str]:
        env = {**os.environ, **GIT_ENV}
        for name in GIT_SELECTOR_ENV:
            env.pop(name, None)
        env["GIT_LFS_SKIP_SMUDGE"] = "1"
        return env

    @staticmethod
    def _git_command(args: list[str]) -> list[str]:
        disabled_hooks = "NUL" if os.name == "nt" else "/dev/null"
        base_args = [
            "git",
            "-c",
            "safe.bareRepository=explicit",
            "-c",
            f"core.hooksPath={disabled_hooks}",
            "-c",
            "core.fsmonitor=",
            "-c",
            "attr.tree=",
            "-c",
            "core.attributesFile=",
        ]
        return base_args + args

    def _run_git(
        self, args: list[str], cwd: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        execution_args = args
        if args[:1] == ["status"]:
            filters = self._run_git(list(FILTER_CONFIG_QUERY), cwd=cwd)
            if filters.returncode not in {0, 1}:
                raise WorktreeError(f"cannot inspect Git status filters: {filters.stderr.strip()}")
            execution_args = [
                *disabled_filter_args(filters.stdout), *NO_SUBMODULE_SUMMARY,
                "status", IGNORE_DIRTY_SUBMODULES, *args[1:],
            ]
        return subprocess.run(
            self._git_command(execution_args),
            cwd=cwd or self.repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8" if tuple(args) == FILTER_CONFIG_QUERY else None,
            timeout=60,
            stdin=subprocess.DEVNULL,
            env=self._git_environment(),
            check=False,
        )

    async def _run_git_async(
        self, args: list[str], cwd: str | None = None
    ) -> subprocess.CompletedProcess[str]:
        execution_args = args
        if args[:1] == ["status"]:
            filters = await self._run_git_async(list(FILTER_CONFIG_QUERY), cwd=cwd)
            if filters.returncode not in {0, 1}:
                raise WorktreeError(f"cannot inspect Git status filters: {filters.stderr.strip()}")
            execution_args = [
                *disabled_filter_args(filters.stdout), *NO_SUBMODULE_SUMMARY,
                "status", IGNORE_DIRTY_SUBMODULES, *args[1:],
            ]
        result = await run_process(
            self._git_command(execution_args),
            cwd=cwd or self.repo_root,
            env=self._git_environment(),
            timeout=60,
        )
        return subprocess.CompletedProcess(
            args=self._git_command(execution_args),
            returncode=result.returncode,
            stdout=result.stdout.decode(errors="strict" if tuple(args) == FILTER_CONFIG_QUERY else "replace"),
            stderr=result.stderr.decode(errors="replace"),
        )

    # ------------------------------------------------------------------
    # 快速恢复：直接从文件系统读取 HEAD SHA，无需启动 git 子进程
    # ------------------------------------------------------------------

    @staticmethod
    def read_worktree_head_sha(wt_path: str) -> str | None:
        wt = Path(wt_path)
        git_file = wt / ".git"
        if not git_file.exists():
            return None

        try:
            content = git_file.read_text(encoding="utf-8").strip()
            if not content.startswith("gitdir:"):
                return None
            gitdir = Path(content.split(":", 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = (wt / gitdir).resolve()

            commondir_file = gitdir / "commondir"
            if commondir_file.exists():
                commondir_rel = commondir_file.read_text(encoding="utf-8").strip()
                commondir = (gitdir / commondir_rel).resolve()
            else:
                commondir = gitdir

            head_file = gitdir / "HEAD"
            if not head_file.exists():
                return None
            head_content = head_file.read_text(encoding="utf-8").strip()

            if head_content.startswith("ref:"):
                ref_path = head_content.split(":", 1)[1].strip()
                ref_file = gitdir / ref_path
                if not ref_file.exists():
                    ref_file = commondir / ref_path
                if ref_file.exists():
                    return ref_file.read_text(encoding="utf-8").strip()
                packed_refs = commondir / "packed-refs"
                if packed_refs.exists():
                    for line in packed_refs.read_text(encoding="utf-8").splitlines():
                        if line.strip() and not line.startswith("#"):
                            parts = line.split()
                            if len(parts) == 2 and parts[1] == ref_path:
                                return parts[0]
                return None
            return head_content
        except OSError:
            return None

    # ------------------------------------------------------------------
    # 创建 worktree
    # ------------------------------------------------------------------

    def _resolve_commit(self, base_ref: str) -> str:
        result = self._run_git(
            ["rev-parse", "--verify", "--end-of-options", f"{base_ref}^{{commit}}"]
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip() or "unknown ref"
            raise WorktreeError(
                f"cannot resolve base ref {base_ref!r} as a commit: {detail}"
            )
        return result.stdout.strip()

    async def _resolve_commit_async(self, base_ref: str) -> str:
        result = await self._run_git_async(
            ["rev-parse", "--verify", "--end-of-options", f"{base_ref}^{{commit}}"]
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip() or "unknown ref"
            raise WorktreeError(
                f"cannot resolve base ref {base_ref!r} as a commit: {detail}"
            )
        return result.stdout.strip()

    def _checkout_config_args(self) -> list[str]:
        result = self._run_git(list(FILTER_CONFIG_QUERY))
        if result.returncode not in {0, 1}:
            raise WorktreeError(
                f"cannot inspect Git checkout filters: {result.stderr.strip()}"
            )
        return disabled_filter_args(result.stdout)

    async def _checkout_config_args_async(self) -> list[str]:
        result = await self._run_git_async(list(FILTER_CONFIG_QUERY))
        if result.returncode not in {0, 1}:
            raise WorktreeError(
                f"cannot inspect Git checkout filters: {result.stderr.strip()}"
            )
        return disabled_filter_args(result.stdout)

    def _registered_worktrees(self) -> tuple[Path, ...]:
        listed = self._run_git(["worktree", "list", "--porcelain"])
        if listed.returncode != 0:
            raise WorktreeError(
                f"cannot inspect registered worktrees: {listed.stderr.strip()}"
            )
        return tuple(
            Path(line.removeprefix("worktree ")).resolve()
            for line in listed.stdout.splitlines()
            if line.startswith("worktree ")
        )

    def _source_common_dir(self) -> Path:
        source_common = self._run_git(
            ["rev-parse", "--path-format=absolute", "--git-common-dir"]
        )
        if source_common.returncode != 0:
            raise WorktreeError(
                f"cannot resolve source Git common dir: {source_common.stderr.strip()}"
            )
        return Path(source_common.stdout.strip()).resolve(strict=True)

    async def _registered_worktrees_async(self) -> tuple[Path, ...]:
        listed = await self._run_git_async(["worktree", "list", "--porcelain"])
        if listed.returncode != 0:
            raise WorktreeError(
                f"cannot inspect registered worktrees: {listed.stderr.strip()}"
            )
        return tuple(
            Path(line.removeprefix("worktree ")).resolve()
            for line in listed.stdout.splitlines()
            if line.startswith("worktree ")
        )

    async def _source_common_dir_async(self) -> Path:
        source_common = await self._run_git_async(
            ["rev-parse", "--path-format=absolute", "--git-common-dir"]
        )
        if source_common.returncode != 0:
            raise WorktreeError(
                f"cannot resolve source Git common dir: {source_common.stderr.strip()}"
            )
        return Path(source_common.stdout.strip()).resolve(strict=True)

    def _load_managed_worktree(self, physical_id: str) -> Worktree:
        err = validate_slug(physical_id)
        if err or "/" in physical_id or "\\" in physical_id:
            raise WorktreeError(f"invalid worktree id: {physical_id}")
        path = Path(self.worktree_dir) / physical_id
        if not path.exists() and not path.is_symlink():
            raise WorktreeError(f"worktree not found: {physical_id}")
        try:
            git_metadata = validate_git_worktree_metadata(
                path,
                expected_common_dir=self._source_common_dir(),
                registered_worktrees=self._registered_worktrees(),
            )
            managed = read_managed_metadata(
                git_metadata.git_dir, expected_id=physical_id
            )
        except WorktreeMetadataError as error:
            raise WorktreeError(f"invalid worktree metadata: {error}") from error
        return Worktree(
            name=managed["logical_name"],
            physical_id=physical_id,
            path=str(git_metadata.worktree_root),
            branch="",
            based_on=managed["based_on"],
            head_commit=managed["head_commit"],
        )

    async def _load_managed_worktree_async(self, physical_id: str) -> Worktree:
        err = validate_slug(physical_id)
        if err or "/" in physical_id or "\\" in physical_id:
            raise WorktreeError(f"invalid worktree id: {physical_id}")
        path = Path(self.worktree_dir) / physical_id
        if not path.exists() and not path.is_symlink():
            raise WorktreeError(f"worktree not found: {physical_id}")
        try:
            git_metadata = validate_git_worktree_metadata(
                path,
                expected_common_dir=await self._source_common_dir_async(),
                registered_worktrees=await self._registered_worktrees_async(),
            )
            managed = read_managed_metadata(
                git_metadata.git_dir, expected_id=physical_id
            )
        except WorktreeMetadataError as error:
            raise WorktreeError(f"invalid worktree metadata: {error}") from error
        return Worktree(
            name=managed["logical_name"],
            physical_id=physical_id,
            path=str(git_metadata.worktree_root),
            branch="",
            based_on=managed["based_on"],
            head_commit=managed["head_commit"],
        )

    async def _count_changes_async(self, wt: Worktree) -> Changes:
        try:
            listing = await self._run_git_async(list(GITLINK_QUERY), cwd=wt.path)
        except (OSError, subprocess.SubprocessError, TimeoutError, UnicodeError) as error:
            return Changes(inspection_error=f"submodule inspection failed: {error}")
        if listing.returncode != 0:
            detail = listing.stderr.strip() or f"exit code {listing.returncode}"
            return Changes(inspection_error=f"submodule inspection failed: {detail}")
        submodules = checked_out_submodules(Path(wt.path), listing.stdout)
        if submodules:
            return Changes(inspection_error=submodules_not_inspected(submodules))
        try:
            # --untracked-files=all overrides status.showUntrackedFiles=no; otherwise
            # new files look clean and a forced worktree removal deletes them.
            status = await self._run_git_async(["status", "--porcelain", "--untracked-files=all"], cwd=wt.path)
        except (OSError, subprocess.SubprocessError, TimeoutError, WorktreeError, UnicodeError) as error:
            return Changes(inspection_error=f"git status failed: {error}")
        if status.returncode != 0:
            detail = (
                status.stderr.strip()
                or status.stdout.strip()
                or f"exit code {status.returncode}"
            )
            return Changes(inspection_error=f"git status failed: {detail}")
        changes = Changes(
            uncommitted=sum(1 for line in status.stdout.splitlines() if line.strip())
        )
        if not wt.head_commit:
            changes.inspection_error = (
                "commit inspection failed: baseline commit is missing"
            )
            return changes
        try:
            ancestor = await self._run_git_async(
                ["merge-base", "--is-ancestor", wt.head_commit, "HEAD"],
                cwd=wt.path,
            )
        except (OSError, subprocess.SubprocessError, TimeoutError) as error:
            changes.inspection_error = f"commit ancestry inspection failed: {error}"
            return changes
        if ancestor.returncode == 1:
            changes.new_commits = 1
            return changes
        if ancestor.returncode != 0:
            detail = (
                ancestor.stderr.strip()
                or ancestor.stdout.strip()
                or f"exit code {ancestor.returncode}"
            )
            changes.inspection_error = f"commit ancestry inspection failed: {detail}"
            return changes
        try:
            rev_list = await self._run_git_async(
                ["rev-list", "--count", f"{wt.head_commit}..HEAD"],
                cwd=wt.path,
            )
        except (OSError, subprocess.SubprocessError, TimeoutError) as error:
            changes.inspection_error = f"commit count inspection failed: {error}"
            return changes
        if rev_list.returncode != 0:
            detail = (
                rev_list.stderr.strip()
                or rev_list.stdout.strip()
                or f"exit code {rev_list.returncode}"
            )
            changes.inspection_error = f"commit count inspection failed: {detail}"
            return changes
        try:
            changes.new_commits = int(rev_list.stdout.strip())
        except ValueError:
            changes.inspection_error = (
                "commit count inspection failed: Git returned a non-integer count"
            )
        return changes

    async def inspect_changes(
        self, physical_id: str, *, expected_path: str | Path | None = None
    ) -> tuple[Worktree, Changes]:
        loaded = await self._load_managed_worktree_async(physical_id)
        wt = self.active.get(physical_id, loaded)
        if (
            expected_path is not None
            and Path(wt.path).resolve() != Path(expected_path).resolve()
        ):
            raise WorktreeError("managed worktree path does not match")
        self.active[physical_id] = wt
        return wt, await self._count_changes_async(wt)

    async def create(self, name: str, base_branch: str = "HEAD") -> Worktree:
        async with self._lock:
            err = validate_slug(name)
            if err:
                raise WorktreeError(err)

            commit_sha = await self._resolve_commit_async(base_branch)

            worktree_dir = Path(self.worktree_dir)
            worktree_dir.mkdir(parents=True, exist_ok=True)
            if worktree_dir.is_symlink():
                raise WorktreeError(
                    f"refusing symlinked worktree directory: {worktree_dir}"
                )
            physical_id = f"wt-{secrets.token_hex(16)}"
            wt_path_obj = worktree_dir / physical_id
            if wt_path_obj.is_symlink():
                raise WorktreeError(f"refusing symlinked worktree path: {wt_path_obj}")
            wt_path = str(wt_path_obj)
            if wt_path_obj.exists():
                raise WorktreeError(f"worktree path already exists: {wt_path}")

            checkout_config = await self._checkout_config_args_async()
            try:
                result = await self._run_git_async(
                    checkout_config
                    + [
                        "worktree",
                        "add",
                        "--detach",
                        "--no-checkout",
                        wt_path,
                        commit_sha,
                    ]
                )
            except asyncio.CancelledError:
                await self._rollback_cancelled_create(checkout_config, wt_path)
                raise
            if result.returncode != 0:
                raise WorktreeError(f"git worktree add failed: {result.stderr.strip()}")

            try:
                result = await self._run_git_async(
                    checkout_config
                    + ["reset", "--hard", "--no-recurse-submodules", commit_sha],
                    cwd=wt_path,
                )
            except asyncio.CancelledError:
                await self._rollback_cancelled_create(checkout_config, wt_path)
                raise
            if result.returncode != 0:
                rollback = await self._run_git_async(
                    checkout_config + ["worktree", "remove", "--force", wt_path]
                )
                detail = result.stderr.strip() or f"exit code {result.returncode}"
                if rollback.returncode != 0:
                    detail += f"; rollback failed: {rollback.stderr.strip()}"
                raise WorktreeError(f"git checkout failed: {detail}")

            try:
                git_metadata = validate_git_worktree_metadata(
                    wt_path_obj,
                    expected_common_dir=await self._source_common_dir_async(),
                    registered_worktrees=await self._registered_worktrees_async(),
                )
                write_managed_metadata(
                    git_metadata.git_dir,
                    physical_id=physical_id,
                    logical_name=name,
                    based_on=commit_sha,
                    head_commit=commit_sha,
                )
            except asyncio.CancelledError:
                await self._rollback_cancelled_create(checkout_config, wt_path)
                raise
            except (OSError, WorktreeMetadataError, WorktreeError) as error:
                rollback = await self._run_git_async(
                    checkout_config + ["worktree", "remove", "--force", wt_path]
                )
                detail = str(error)
                if rollback.returncode != 0:
                    detail += f"; rollback failed: {rollback.stderr.strip()}"
                raise WorktreeError(
                    f"cannot initialize worktree metadata: {detail}"
                ) from error

            wt = Worktree(
                name=name,
                physical_id=physical_id,
                path=wt_path,
                branch="",
                based_on=commit_sha,
                head_commit=commit_sha,
            )
            self.active[physical_id] = wt
            return wt

    async def _rollback_cancelled_create(
        self, checkout_config: list[str], wt_path: str
    ) -> None:
        rollback = asyncio.create_task(
            self._run_git_async(
                checkout_config + ["worktree", "remove", "--force", wt_path]
            )
        )
        try:
            result = await asyncio.shield(rollback)
        except Exception as error:  # noqa: BLE001 - preserve original cancellation
            log.warning("Cancelled worktree rollback failed for %s: %s", wt_path, error)
            return
        if result.returncode != 0:
            log.warning(
                "Cancelled worktree rollback failed for %s: %s",
                wt_path,
                result.stderr.strip() or f"exit code {result.returncode}",
            )

    def resume(self, physical_id: str) -> Worktree:
        wt = self._load_managed_worktree(physical_id)
        self.active[physical_id] = wt
        return wt

    async def remove(self, name: str, *, force: bool = False) -> None:
        loaded = await self._load_managed_worktree_async(name)
        wt = self.active.get(name, loaded)
        self.active[name] = wt
        if not force:
            changes = await self._count_changes_async(wt)
            if changes.status == "unknown":
                raise WorktreeError(
                    "worktree status is unknown; preserving it without removal: "
                    f"{changes.inspection_error}"
                )
            if changes.status == "dirty":
                raise WorktreeError(
                    f"worktree has changes ({changes.uncommitted} uncommitted, "
                    f"{changes.new_commits} new commits). "
                    "Set force=True to remove it anyway."
                )
        await self._remove_worktree(name, wt)

    # ------------------------------------------------------------------
    # 删除 worktree（内部方法）
    # ------------------------------------------------------------------

    async def _remove_worktree(self, name: str, wt: Worktree) -> None:
        result = await self._run_git_async(["worktree", "remove", "--force", wt.path])
        if result.returncode != 0:
            detail = result.stderr.strip() or f"exit code {result.returncode}"
            raise WorktreeError(f"git worktree remove failed: {detail}")

        await asyncio.sleep(0.1)

        self.active.pop(name, None)

    # ------------------------------------------------------------------
    # 自动清理
    # ------------------------------------------------------------------

    async def auto_cleanup(self, name: str, head_commit: str) -> CleanupResult:
        try:
            wt, changes = await self.inspect_changes(name)
        except WorktreeError as error:
            log.warning("Preserving worktree with invalid metadata: %s", error)
            active = self.active.get(name)
            return CleanupResult(
                kept=True,
                path=active.path if active is not None else "",
                branch=active.branch if active is not None else "",
            )
        if head_commit != wt.head_commit:
            changes.inspection_error = (
                "cleanup baseline does not match managed metadata"
            )
        if changes.status == "unknown":
            log.warning(
                "Preserving worktree because its status is unknown: %s",
                changes.inspection_error,
            )
            return CleanupResult(kept=True, path=wt.path, branch=wt.branch)
        if changes.status == "dirty":
            return CleanupResult(kept=True, path=wt.path, branch=wt.branch)

        try:
            await self._remove_worktree(name, wt)
        except WorktreeError as e:
            log.warning("Preserving worktree after cleanup failure: %s", e)
            return CleanupResult(kept=True, path=wt.path, branch=wt.branch)
        return CleanupResult(kept=False)

    # ------------------------------------------------------------------
    # 列出 / 查询
    # ------------------------------------------------------------------

    def list_worktrees(self) -> list[Worktree]:
        root = Path(self.worktree_dir)
        if not root.exists():
            return []
        worktrees: list[Worktree] = []
        for entry in root.iterdir():
            if not entry.is_dir() or entry.is_symlink():
                continue
            worktrees.append(self._load_managed_worktree(entry.name))
        return worktrees
