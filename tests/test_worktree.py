"""Git Worktree 管理系统的测试（第 13 章）。"""
from __future__ import annotations

import asyncio
import ntpath
import os
import subprocess
from pathlib import Path

import pytest
import pytest_asyncio

from birdcode.cache import FileCache
from birdcode.config import ConfigError, WorktreeConfig, load_config
from birdcode.worktree import changes as worktree_changes
from birdcode.worktree import cleanup as worktree_cleanup
from birdcode.worktree import metadata as worktree_metadata
from birdcode.worktree.changes import count_worktree_changes, has_worktree_changes
from birdcode.worktree.cleanup import cleanup_stale_worktrees
from birdcode.worktree.integration import build_worktree_notice, generate_worktree_name
from birdcode.worktree.manager import WorktreeError, WorktreeManager
from birdcode.worktree.slug import flatten_slug, validate_slug

# =========================================================================
# A. Slug 校验
# =========================================================================

class TestValidateSlug:
    def test_valid_simple(self):
        assert validate_slug("my-feature") is None

    def test_valid_with_dots(self):
        assert validate_slug("v1.0") is None

    def test_valid_nested(self):
        assert validate_slug("team/alice") is None

    def test_valid_single_char(self):
        assert validate_slug("a") is None

    def test_valid_underscores(self):
        assert validate_slug("my_feature_2") is None

    def test_empty(self):
        assert validate_slug("") is not None

    def test_too_long(self):
        assert validate_slug("a" * 65) is not None
        assert validate_slug("a" * 64) is None

    def test_path_traversal(self):
        assert validate_slug("../../etc/passwd") is not None

    def test_dot_segment(self):
        assert validate_slug("foo/./bar") is not None
        assert validate_slug("foo/../bar") is not None

    def test_dot_only(self):
        assert validate_slug(".") is not None
        assert validate_slug("..") is not None

    def test_spaces(self):
        assert validate_slug("my feature") is not None

    def test_special_chars(self):
        assert validate_slug("my@feature") is not None
        assert validate_slug("my feature") is not None
        assert validate_slug("my;feature") is not None

    def test_empty_segment(self):
        assert validate_slug("foo//bar") is not None

class TestFlattenSlug:
    def test_no_slash(self):
        assert flatten_slug("my-feature") == "my-feature"

    def test_with_slash(self):
        assert flatten_slug("team/alice") == "team+alice"

    def test_multiple_slashes(self):
        assert flatten_slug("a/b/c") == "a+b+c"

# =========================================================================
# B. FileCache
# =========================================================================

class TestFileCache:
    def test_put_and_get(self):
        cache = FileCache()
        cache.put("/tmp/test.py", "content")
        assert cache.get("/tmp/test.py") == "content"

    def test_miss(self):
        cache = FileCache()
        assert cache.get("/nonexistent") is None

    def test_invalidate(self):
        cache = FileCache()
        cache.put("/tmp/test.py", "content")
        cache.invalidate("/tmp/test.py")
        assert cache.get("/tmp/test.py") is None

    def test_clear(self):
        cache = FileCache()
        cache.put("/a", "1")
        cache.put("/b", "2")
        assert len(cache) == 2
        cache.clear()
        assert len(cache) == 0
        assert cache.get("/a") is None

    def test_invalidate_nonexistent(self):
        cache = FileCache()
        cache.invalidate("/nonexistent")  # 不应抛出异常

# =========================================================================
# C. 配置扩展
# =========================================================================

class TestWorktreeConfig:
    def test_defaults(self):
        cfg = WorktreeConfig()
        assert not hasattr(cfg, "symlink_directories")
        assert cfg.stale_cleanup_interval == 3600
        assert cfg.stale_cutoff_hours == 24

    def test_load_config_without_worktree_section(self, tmp_path, *, split_config):
        config_file = tmp_path / "config.yaml"
        split_config(
            config_file,
            "providers:\n"
            "  - name: test\n"
            "    protocol: openai\n"
            "    base_url: http://localhost\n"
            "    model: gpt-4\n",
        )
        cfg = load_config(config_file)
        assert cfg.worktree.stale_cleanup_interval == 3600

    def test_load_config_with_worktree_section(self, tmp_path, *, split_config):
        config_file = tmp_path / "config.yaml"
        split_config(
            config_file,
            "providers:\n"
            "  - name: test\n"
            "    protocol: openai\n"
            "    base_url: http://localhost\n"
            "    model: gpt-4\n"
            "worktree:\n"
            "  stale_cleanup_interval: 1800\n"
            "  stale_cutoff_hours: 12\n",
        )
        cfg = load_config(config_file)
        assert cfg.worktree.stale_cleanup_interval == 1800
        assert cfg.worktree.stale_cutoff_hours == 12

    def test_removed_symlink_directories_is_rejected(self, tmp_path, *, split_config):
        config_file = tmp_path / "config.yaml"
        split_config(
            config_file,
            "providers:\n"
            "  - name: test\n"
            "    protocol: openai\n"
            "    base_url: http://localhost\n"
            "    model: gpt-4\n"
            "worktree:\n"
            "  symlink_directories:\n"
            "    - .venv\n",
        )

        with pytest.raises(ConfigError, match="has been removed"):
            load_config(config_file)

# =========================================================================
# 集成辅助函数
# =========================================================================

class TestIntegrationHelpers:
    def test_generate_worktree_name(self):
        name = generate_worktree_name()
        assert name.startswith("agent-")
        assert len(name) == 14  # "agent-" + 8 个十六进制字符

    def test_build_worktree_notice(self):
        notice = build_worktree_notice("/parent/dir", "/wt/dir")
        assert "/parent/dir" in notice
        assert "/wt/dir" in notice
        assert "WORKTREE CONTEXT" in notice

# =========================================================================
# D. WorktreeManager（需要真实的 git 仓库）
# =========================================================================

def _init_git_repo(path: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(path), capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@test.com"], cwd=str(path), capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(path), capture_output=True)
    (path / "README.md").write_text("# Test")
    subprocess.run(["git", "add", "."], cwd=str(path), capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(path), capture_output=True)


def _commit_file(repo: str, filename: str, content: str, message: str) -> None:
    (Path(repo) / filename).write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", filename], cwd=repo, check=True)
    subprocess.run(
        ["git", "commit", "-m", message],
        cwd=repo,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def git_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    return repo

@pytest.fixture
def manager(git_repo):
    return WorktreeManager(
        repo_root=str(git_repo),
        worktree_dir=str(git_repo.parent / "managed-worktrees"),
    )

@pytest.mark.asyncio
class TestWorktreeManager:
    async def test_create(self, manager, git_repo):
        wt = await manager.create("test-feature")
        assert wt.name == "test-feature"
        assert wt.branch == ""
        assert Path(wt.path).exists()
        assert (Path(wt.path) / "README.md").exists()

    async def test_create_preserves_user_hooks_path(self, manager, git_repo):
        custom_hooks = git_repo / "custom-hooks"
        custom_hooks.mkdir()
        subprocess.run(
            ["git", "config", "core.hooksPath", "custom-hooks"],
            cwd=git_repo,
            check=True,
        )

        wt = await manager.create("preserve-hooks")

        for working_directory in (git_repo, Path(wt.path)):
            configured = subprocess.run(
                ["git", "config", "--get", "core.hooksPath"],
                cwd=working_directory,
                check=True,
                capture_output=True,
                text=True,
            )
            assert configured.stdout.strip() == "custom-hooks"

    async def test_create_invalid_slug(self, manager):
        with pytest.raises(WorktreeError, match="must not contain"):
            await manager.create("../escape")

    async def test_same_logical_name_creates_unique_physical_worktrees(
        self, manager, git_repo
    ):
        first = await manager.create("dup")
        first_head = first.head_commit
        _commit_file(str(git_repo), "later.txt", "later", "later base")

        second = await manager.create("dup")

        assert first.logical_name == second.logical_name == "dup"
        assert first.id != second.id
        assert first.path != second.path
        assert first.head_commit == first_head
        assert second.head_commit != first_head
        assert Path(first.path).exists()
        assert Path(second.path).exists()

    async def test_create_nested_slug(self, manager):
        wt = await manager.create("team/alice")
        assert wt.logical_name == "team/alice"
        assert Path(wt.path).name == wt.id
        assert Path(wt.path).exists()

    async def test_create_uses_requested_base(self, manager, git_repo):
        initial_head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=git_repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        subprocess.run(["git", "branch", "release-base"], cwd=git_repo, check=True)
        _commit_file(str(git_repo), "main.txt", "main", "main result")

        wt = await manager.create("new-from-base", base_branch="release-base")

        worktree_head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=wt.path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        assert worktree_head == initial_head
        assert not (Path(wt.path) / "main.txt").exists()

    async def test_create_resolves_base_as_a_commit_before_allocating(
        self, manager
    ):
        with pytest.raises(WorktreeError, match="cannot resolve base ref"):
            await manager.create("bad-base", base_branch="--help")

        assert not (Path(manager.worktree_dir) / "bad-base").exists()

    async def test_create_does_not_run_checkout_helpers(self, manager, git_repo):
        filter_marker = git_repo.parent / "filter-ran"
        fsmonitor_marker = git_repo.parent / "fsmonitor-ran"
        hook_marker = git_repo.parent / "hook-ran"
        hooks = git_repo.parent / "hooks"
        hooks.mkdir()
        post_checkout = hooks / "post-checkout"
        post_checkout.write_text(
            f"#!/bin/sh\ntouch '{hook_marker}'\n", encoding="utf-8"
        )
        post_checkout.chmod(0o755)
        fsmonitor = git_repo.parent / "fsmonitor"
        fsmonitor.write_text(
            f"#!/bin/sh\ntouch '{fsmonitor_marker}'\nprintf '0\\n'\n",
            encoding="utf-8",
        )
        fsmonitor.chmod(0o755)
        (git_repo / ".gitattributes").write_text(
            "README.md filter=unsafe\n", encoding="utf-8"
        )
        subprocess.run(["git", "add", ".gitattributes"], cwd=git_repo, check=True)
        subprocess.run(
            ["git", "commit", "-m", "add filter attribute"],
            cwd=git_repo,
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                "git",
                "config",
                "filter.unsafe.smudge",
                f"sh -c 'touch {filter_marker}'",
            ],
            cwd=git_repo,
            check=True,
        )
        subprocess.run(
            ["git", "config", "filter.unsafe.required", "true"],
            cwd=git_repo,
            check=True,
        )
        subprocess.run(
            ["git", "config", "core.hooksPath", str(hooks)],
            cwd=git_repo,
            check=True,
        )
        subprocess.run(
            ["git", "config", "core.fsmonitor", str(fsmonitor)],
            cwd=git_repo,
            check=True,
        )

        await manager.create("safe-filter")

        assert not filter_marker.exists()
        assert not fsmonitor_marker.exists()
        assert not hook_marker.exists()

    async def test_create_ignores_inherited_git_repository_selectors(
        self, manager, git_repo, tmp_path, monkeypatch
    ):
        other = tmp_path / "other"
        other.mkdir()
        _init_git_repo(other)
        (other / "other-only.txt").write_text("other", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=other, check=True)
        subprocess.run(
            ["git", "commit", "-m", "other"],
            cwd=other,
            check=True,
            capture_output=True,
        )
        monkeypatch.setenv("GIT_DIR", str(other / ".git"))

        wt = await manager.create("ignore-git-dir")

        assert (Path(wt.path) / "README.md").exists()
        assert not (Path(wt.path) / "other-only.txt").exists()

    async def test_explicit_resume_restores_managed_metadata(self, manager):
        wt = await manager.create("recover")
        restarted = WorktreeManager(
            manager.repo_root,
            worktree_dir=manager.worktree_dir,
        )

        recovered = restarted.resume(wt.id)

        assert recovered.id == wt.id
        assert recovered.logical_name == "recover"
        assert recovered.path == wt.path
        assert recovered.head_commit == wt.head_commit

    @pytest.mark.parametrize("tamper", ["git-file", "commondir", "backlink"])
    async def test_metadata_tampering_rejects_resume_and_remove(
        self, manager, tamper
    ):
        wt = await manager.create(f"tamper-{tamper}")
        git_file = Path(wt.path) / ".git"
        git_dir = Path(git_file.read_text(encoding="utf-8").split(":", 1)[1].strip())
        if tamper == "git-file":
            git_file.write_text(git_file.read_text(encoding="utf-8") + "\nextra\n")
        elif tamper == "commondir":
            (git_dir / "commondir").write_text(".\n", encoding="utf-8")
        else:
            (git_dir / "gitdir").write_text(
                str(Path(wt.path).parent / "other" / ".git"), encoding="utf-8"
            )
        restarted = WorktreeManager(
            manager.repo_root,
            worktree_dir=manager.worktree_dir,
        )

        with pytest.raises(WorktreeError, match="metadata"):
            restarted.resume(wt.id)
        with pytest.raises(WorktreeError, match="metadata"):
            await manager.remove(wt.id, force=True)
        assert Path(wt.path).exists()

    async def test_git_file_symlink_rejects_resume(self, manager, tmp_path):
        wt = await manager.create("symlink-git-file")
        git_file = Path(wt.path) / ".git"
        original = tmp_path / "git-pointer"
        original.write_text(git_file.read_text(encoding="utf-8"), encoding="utf-8")
        git_file.unlink()
        try:
            git_file.symlink_to(original)
        except OSError:
            pytest.skip("symlink creation is unavailable")

        restarted = WorktreeManager(
            manager.repo_root,
            worktree_dir=manager.worktree_dir,
        )
        with pytest.raises(WorktreeError, match="metadata"):
            restarted.resume(wt.id)

    async def test_remove_clean(self, manager):
        wt = await manager.create("exit-rm")
        await manager.remove(wt.id)
        assert wt.id not in manager.active

    async def test_cancelled_create_rolls_back_registered_worktree(
        self, manager, monkeypatch
    ):
        original_run_git = manager._run_git_async

        async def cancel_checkout(args, cwd=None):
            if "reset" in args:
                raise asyncio.CancelledError
            return await original_run_git(args, cwd)

        monkeypatch.setattr(manager, "_run_git_async", cancel_checkout)

        with pytest.raises(asyncio.CancelledError):
            await manager.create("cancelled-create")

        registered = await original_run_git(["worktree", "list", "--porcelain"])
        assert str(manager.worktree_dir) not in registered.stdout
        assert manager.active == {}

    async def test_remove_uses_cancellable_async_git_runner(self, manager, monkeypatch):
        wt = await manager.create("async-remove")
        calls: list[tuple[list[str], str | None]] = []

        async def run_git_async(args, cwd=None):
            calls.append((args, cwd))
            return subprocess.CompletedProcess(
                args=["git", *args], returncode=0, stdout="", stderr=""
            )

        monkeypatch.setattr(manager, "_run_git_async", run_git_async)
        monkeypatch.setattr(
            manager,
            "_run_git",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("worktree removal must not use blocking subprocess.run")
            ),
        )

        await manager._remove_worktree(wt.id, wt)

        assert calls == [(["worktree", "remove", "--force", wt.path], None)]

    async def test_remove_failure_preserves_active_state(self, manager, monkeypatch):
        wt = await manager.create("exit-remove-failure")
        original_run_git = manager._run_git_async

        async def fail_worktree_remove(args, cwd=None):
            if args[:2] == ["worktree", "remove"]:
                return subprocess.CompletedProcess(
                    args=["git", *args],
                    returncode=1,
                    stdout="",
                    stderr="simulated removal failure",
                )
            return await original_run_git(args, cwd)

        monkeypatch.setattr(manager, "_run_git_async", fail_worktree_remove)

        with pytest.raises(WorktreeError, match="simulated removal failure"):
            await manager.remove(wt.id, force=True)

        assert Path(wt.path).exists()
        assert manager.active[wt.id] is wt

    async def test_remove_with_changes_blocked(self, manager, git_repo):
        wt = await manager.create("exit-protect")
        (Path(wt.path) / "new_file.txt").write_text("changes")
        with pytest.raises(WorktreeError, match="has changes"):
            await manager.remove(wt.id)

    async def test_remove_status_failure_preserves_worktree(
        self, manager, monkeypatch
    ):
        wt = await manager.create("exit-status-unknown")
        original_run_git = manager._run_git_async

        async def fail_status(args, cwd=None):
            if args[:2] == ["status", "--porcelain"]:
                return subprocess.CompletedProcess(
                    args=["git", *args],
                    returncode=128,
                    stdout="",
                    stderr="simulated status failure",
                )
            return await original_run_git(args, cwd)

        monkeypatch.setattr(manager, "_run_git_async", fail_status)

        with pytest.raises(WorktreeError, match="status is unknown"):
            await manager.remove(wt.id)

        assert Path(wt.path).exists()
        assert manager.active[wt.id] is wt

    async def test_list_worktrees(self, manager):
        first = await manager.create("list-a")
        second = await manager.create("list-b")
        restarted = WorktreeManager(
            manager.repo_root,
            worktree_dir=manager.worktree_dir,
        )

        wts = restarted.list_worktrees()

        assert {wt.id for wt in wts} == {first.id, second.id}
        assert {wt.logical_name for wt in wts} == {"list-a", "list-b"}

    async def test_list_fails_closed_for_tampered_metadata(self, manager):
        wt = await manager.create("invalid-list")
        git_file = Path(wt.path) / ".git"
        git_file.write_text(git_file.read_text(encoding="utf-8") + "\nextra\n")

        with pytest.raises(WorktreeError, match="metadata"):
            manager.list_worktrees()

    async def test_remove_nonexistent(self, manager):
        with pytest.raises(WorktreeError, match="not found"):
            await manager.remove("nope")

# =========================================================================
# F. 变更检测与自动清理
# =========================================================================

@pytest.mark.asyncio
class TestChangeDetection:
    async def test_commit_ancestor_requires_complete_revisions(self):
        assert not worktree_changes.is_commit_ancestor("unused", "")
        assert not worktree_changes.is_commit_ancestor("unused", "HEAD", "")

    async def test_commit_ancestor_check_failure_is_false(
        self, monkeypatch
    ):
        def fail_git(args, cwd):
            raise OSError("simulated Git failure")

        monkeypatch.setattr(worktree_changes, "_run_git", fail_git)

        assert not worktree_changes.is_commit_ancestor("unused", "HEAD")

    @pytest.mark.parametrize("head_commit", ["", "not-a-commit"])
    async def test_unknown_or_invalid_baseline_has_unknown_status(
        self, manager, head_commit
    ):
        wt = await manager.create("unknown-baseline")

        changes = count_worktree_changes(wt.path, head_commit)

        assert changes.status == "unknown"
        assert changes.inspection_error

    @pytest.mark.parametrize(
        "failed_prefix",
        [
            ("status", "--porcelain"),
            ("merge-base", "--is-ancestor"),
            ("rev-list", "--count"),
        ],
    )
    async def test_git_inspection_failure_has_unknown_status(
        self, manager, monkeypatch, failed_prefix
    ):
        wt = await manager.create("inspection-failure")
        original_run_git = worktree_changes._run_git

        def fail_inspection(args, cwd):
            if tuple(args[: len(failed_prefix)]) == failed_prefix:
                return subprocess.CompletedProcess(
                    args=["git", *args],
                    returncode=128,
                    stdout="",
                    stderr="simulated inspection failure",
                )
            return original_run_git(args, cwd)

        monkeypatch.setattr(worktree_changes, "_run_git", fail_inspection)

        changes = count_worktree_changes(wt.path, wt.head_commit)

        assert changes.status == "unknown"
        assert "simulated inspection failure" in changes.inspection_error
        assert has_worktree_changes(wt.path, wt.head_commit)

    @pytest.mark.parametrize(
        "error",
        [
            subprocess.TimeoutExpired(cmd=["git", "status"], timeout=30),
            OSError("simulated permission failure"),
        ],
    )
    async def test_status_execution_exception_has_unknown_status(
        self, manager, monkeypatch, error
    ):
        wt = await manager.create("status-exception")

        def fail_status(args, cwd):
            raise error

        monkeypatch.setattr(worktree_changes, "_run_git", fail_status)

        changes = count_worktree_changes(wt.path, wt.head_commit)

        assert changes.status == "unknown"
        assert changes.inspection_error
        assert has_worktree_changes(wt.path, wt.head_commit)

    @pytest.mark.parametrize(
        "failed_prefix",
        [
            ("merge-base", "--is-ancestor"),
            ("rev-list", "--count"),
        ],
    )
    async def test_commit_inspection_exception_has_unknown_status(
        self, manager, monkeypatch, failed_prefix
    ):
        wt = await manager.create("commit-inspection-exception")
        original_run_git = worktree_changes._run_git

        def fail_inspection(args, cwd):
            if tuple(args[: len(failed_prefix)]) == failed_prefix:
                raise subprocess.TimeoutExpired(cmd=["git", *args], timeout=30)
            return original_run_git(args, cwd)

        monkeypatch.setattr(worktree_changes, "_run_git", fail_inspection)

        changes = count_worktree_changes(wt.path, wt.head_commit)

        assert changes.status == "unknown"
        assert changes.inspection_error

    async def test_non_integer_commit_count_has_unknown_status(
        self, manager, monkeypatch
    ):
        wt = await manager.create("invalid-commit-count")
        original_run_git = worktree_changes._run_git

        def invalid_commit_count(args, cwd):
            if args[:2] == ["rev-list", "--count"]:
                return subprocess.CompletedProcess(
                    args=["git", *args],
                    returncode=0,
                    stdout="not-a-number\n",
                    stderr="",
                )
            return original_run_git(args, cwd)

        monkeypatch.setattr(worktree_changes, "_run_git", invalid_commit_count)

        changes = count_worktree_changes(wt.path, wt.head_commit)

        assert changes.status == "unknown"
        assert "non-integer" in changes.inspection_error

    @pytest.mark.parametrize(
        ("result", "expected"),
        [
            (
                subprocess.CompletedProcess(
                    args=["git", "rev-list"],
                    returncode=0,
                    stdout="abc123\n",
                    stderr="",
                ),
                True,
            ),
            (
                subprocess.CompletedProcess(
                    args=["git", "rev-list"],
                    returncode=0,
                    stdout="",
                    stderr="",
                ),
                False,
            ),
            (
                subprocess.CompletedProcess(
                    args=["git", "rev-list"],
                    returncode=128,
                    stdout="",
                    stderr="simulated failure",
                ),
                True,
            ),
        ],
    )
    async def test_unpushed_commit_check_is_fail_closed(
        self, monkeypatch, result, expected
    ):
        monkeypatch.setattr(worktree_changes, "_run_git", lambda args, cwd: result)

        assert worktree_changes.has_unpushed_commits("unused") is expected

    async def test_unpushed_commit_check_exception_is_fail_closed(
        self, monkeypatch
    ):
        def fail_git(args, cwd):
            raise OSError("simulated Git failure")

        monkeypatch.setattr(worktree_changes, "_run_git", fail_git)

        assert worktree_changes.has_unpushed_commits("unused") is True

    async def test_non_ancestor_baseline_is_treated_as_changed(
        self, manager, git_repo
    ):
        wt = await manager.create("non-ancestor-baseline")
        (git_repo / "later.txt").write_text("later", encoding="utf-8")
        subprocess.run(["git", "add", "later.txt"], cwd=git_repo, check=True)
        subprocess.run(
            ["git", "commit", "-m", "later main commit"],
            cwd=git_repo,
            check=True,
            capture_output=True,
        )
        descendant = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=git_repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

        changes = count_worktree_changes(wt.path, descendant)

        assert changes.new_commits > 0

    async def test_clean_worktree(self, manager):
        wt = await manager.create("clean-wt")
        assert count_worktree_changes(wt.path, wt.head_commit).status == "clean"
        assert not has_worktree_changes(wt.path, wt.head_commit)

    async def test_uncommitted_changes(self, manager):
        wt = await manager.create("dirty-wt")
        (Path(wt.path) / "dirty.txt").write_text("new")
        assert count_worktree_changes(wt.path, wt.head_commit).status == "dirty"
        assert has_worktree_changes(wt.path, wt.head_commit)

    async def test_new_commits(self, manager):
        wt = await manager.create("commit-wt")
        assert wt.head_commit, "head_commit should not be empty after create"
        (Path(wt.path) / "committed.txt").write_text("new")
        subprocess.run(["git", "add", "."], cwd=wt.path, capture_output=True, check=True)
        result = subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=t@t",
             "commit", "-m", "test"],
            cwd=wt.path, capture_output=True, text=True,
        )
        assert result.returncode == 0, f"commit failed: {result.stderr}"
        changes = count_worktree_changes(wt.path, wt.head_commit)
        assert changes.status == "dirty"
        assert changes.new_commits > 0

    async def test_auto_cleanup_removes_clean(self, manager):
        wt = await manager.create("auto-clean")
        result = await manager.auto_cleanup(wt.id, wt.head_commit)
        assert not result.kept
        assert wt.id not in manager.active

    async def test_auto_cleanup_keeps_dirty(self, manager):
        wt = await manager.create("auto-dirty")
        (Path(wt.path) / "file.txt").write_text("content")
        result = await manager.auto_cleanup(wt.id, wt.head_commit)
        assert result.kept
        assert result.path == wt.path
        assert wt.id in manager.active

    async def test_auto_cleanup_status_failure_preserves_worktree(
        self, manager, monkeypatch
    ):
        wt = await manager.create("auto-status-unknown")
        original_run_git = manager._run_git_async

        async def fail_status(args, cwd=None):
            if args[:2] == ["status", "--porcelain"]:
                return subprocess.CompletedProcess(
                    args=["git", *args],
                    returncode=128,
                    stdout="",
                    stderr="simulated status failure",
                )
            return await original_run_git(args, cwd)

        monkeypatch.setattr(manager, "_run_git_async", fail_status)

        result = await manager.auto_cleanup(wt.id, wt.head_commit)

        assert result.kept is True
        assert result.path == wt.path
        assert manager.active[wt.id] is wt
        assert Path(wt.path).exists()

    async def test_stale_cleanup_status_failure_preserves_worktree(
        self, manager, monkeypatch
    ):
        wt = await manager.create("stale-status-unknown")
        os.utime(wt.path, (1, 1))
        original_run_git = worktree_changes._run_git

        def fail_status(args, cwd):
            if args[:2] == ["status", "--porcelain"]:
                return subprocess.CompletedProcess(
                    args=["git", *args],
                    returncode=128,
                    stdout="",
                    stderr="simulated status failure",
                )
            return original_run_git(args, cwd)

        monkeypatch.setattr(worktree_changes, "_run_git", fail_status)

        removed = await cleanup_stale_worktrees(manager, cutoff_hours=1)

        assert removed == 0
        assert Path(wt.path).exists()

    async def test_stale_cleanup_removes_clean_worktree(
        self, manager, monkeypatch
    ):
        wt = await manager.create("stale-clean")
        os.utime(wt.path, (1, 1))
        monkeypatch.setattr(
            worktree_cleanup, "has_unpushed_commits", lambda path: False
        )

        removed = await cleanup_stale_worktrees(manager, cutoff_hours=1)

        assert removed == 1
        assert not Path(wt.path).exists()

    async def test_stale_cleanup_remove_failure_preserves_worktree(
        self, manager, monkeypatch
    ):
        wt = await manager.create("stale-remove-failure")
        os.utime(wt.path, (1, 1))
        monkeypatch.setattr(
            worktree_cleanup, "has_unpushed_commits", lambda path: False
        )

        async def fail_remove(name, *, force=False):
            raise WorktreeError("simulated stale removal failure")

        monkeypatch.setattr(manager, "remove", fail_remove)

        removed = await cleanup_stale_worktrees(manager, cutoff_hours=1)

        assert removed == 0
        assert Path(wt.path).exists()

    async def test_auto_cleanup_remove_failure_keeps_worktree(
        self, manager, monkeypatch
    ):
        wt = await manager.create("auto-remove-failure")
        original_run_git = manager._run_git_async

        async def fail_worktree_remove(args, cwd=None):
            if args[:2] == ["worktree", "remove"]:
                return subprocess.CompletedProcess(
                    args=["git", *args],
                    returncode=1,
                    stdout="",
                    stderr="simulated cleanup failure",
                )
            return await original_run_git(args, cwd)

        monkeypatch.setattr(manager, "_run_git_async", fail_worktree_remove)

        result = await manager.auto_cleanup(wt.id, wt.head_commit)

        assert result.kept is True
        assert result.path == wt.path
        assert result.branch == wt.branch
        assert manager.active[wt.id] is wt
        assert Path(wt.path).exists()

# =========================================================================
# D4. read_worktree_head_sha
# =========================================================================

class TestReadWorktreeHeadSha:
    @pytest.mark.asyncio
    async def test_valid_worktree(self, manager):
        wt = await manager.create("sha-test")
        sha = WorktreeManager.read_worktree_head_sha(wt.path)
        assert sha is not None
        assert len(sha) == 40

    def test_nonexistent_dir(self):
        sha = WorktreeManager.read_worktree_head_sha("/nonexistent/path")
        assert sha is None

    def test_not_a_worktree(self, tmp_path):
        sha = WorktreeManager.read_worktree_head_sha(str(tmp_path))
        assert sha is None


def test_windows_path_key_normalizes_drive_and_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worktree_metadata, "_path_module", lambda: ntpath)

    assert worktree_metadata._path_key(Path("C:/Repo/.git")) == (
        worktree_metadata._path_key(Path("c:/repo/.GIT"))
    )


def test_worktree_metadata_rejects_junction_like_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "worktree"
    root.mkdir()
    original = worktree_metadata._is_link_like
    monkeypatch.setattr(
        worktree_metadata,
        "_is_link_like",
        lambda path: path == root or original(path),
    )

    with pytest.raises(
        worktree_metadata.WorktreeMetadataError, match="ordinary directory"
    ):
        worktree_metadata.validate_git_worktree_metadata(root)


@pytest.mark.asyncio
class TestHiddenUntrackedFilesAreChanges:
    """status.showUntrackedFiles=no must not make new agent files look clean."""

    @pytest_asyncio.fixture
    async def worktree(self, manager, git_repo):
        subprocess.run(
            ["git", "config", "status.showUntrackedFiles", "no"],
            cwd=git_repo, check=True, capture_output=True,
        )
        wt = await manager.create("hidden-untracked")
        (Path(wt.path) / "new_feature.py").write_text("print('agent work')\n", encoding="utf-8")
        return wt

    async def test_change_count_includes_hidden_untracked_files(self, manager, worktree):
        _, changes = await manager.inspect_changes(worktree.id)

        assert changes.status == "dirty"
        assert count_worktree_changes(worktree.path, worktree.head_commit).status == "dirty"

    async def test_auto_cleanup_keeps_new_agent_files(self, manager, worktree):
        result = await manager.auto_cleanup(worktree.id, worktree.head_commit)

        assert result.kept
        assert (Path(worktree.path) / "new_feature.py").exists()

    async def test_unforced_remove_refuses(self, manager, worktree):
        with pytest.raises(WorktreeError, match="1 uncommitted"):
            await manager.remove(worktree.id)

        assert (Path(worktree.path) / "new_feature.py").exists()

    async def test_stale_cleanup_keeps_new_agent_files(self, manager, worktree, monkeypatch):
        os.utime(worktree.path, (1, 1))
        monkeypatch.setattr(worktree_cleanup, "has_unpushed_commits", lambda path: False)

        removed = await cleanup_stale_worktrees(manager, cutoff_hours=1)

        assert removed == 0
        assert (Path(worktree.path) / "new_feature.py").exists()
