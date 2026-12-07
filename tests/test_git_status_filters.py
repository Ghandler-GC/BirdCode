from __future__ import annotations

from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from birdcode.permissions import DangerousCommandDetector, PathSandbox, PermissionChecker, PermissionMode, RuleEngine
from birdcode.sandbox import SandboxConfig, SandboxManager
from birdcode.shell_analysis import ShellDialect, resolve_shell_executable, shell_environment
from birdcode.tools.bash import Bash, Params
from birdcode.worktree.changes import count_worktree_changes
from birdcode.worktree.manager import WorktreeManager


def git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8", check=True)


@pytest.fixture
def filtered_repo(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "audit@example.invalid")
    git(repo, "config", "user.name", "Audit")
    (repo / ".gitattributes").write_text("note.txt filter=audit\n", encoding="utf-8")
    (repo / "note.txt").write_text("initial\n", encoding="utf-8")
    git(repo, "add", ".gitattributes", "note.txt")
    git(repo, "commit", "-q", "-m", "fixture")
    marker = repo / "filter-ran"
    code = f"from pathlib import Path; Path({str(marker)!r}).touch()"
    executable = sys.executable.replace("\\", "/")
    callback = shlex.join([executable, "-c", code])
    git(repo, "config", "filter.audit.clean", callback)
    git(repo, "config", "filter.audit.required", "true")
    return repo, marker, callback


@pytest.mark.asyncio
async def test_worktree_auto_cleanup_does_not_execute_clean(filtered_repo, tmp_path):
    repo, marker, _ = filtered_repo
    manager = WorktreeManager(str(repo), worktree_dir=str(tmp_path / "worktrees"))
    wt = await manager.create("audit")
    # Equal-sized edits force Git to hash the file and consult clean filters.
    (Path(wt.path) / "note.txt").write_text("updated\n", encoding="utf-8")
    result = await manager.auto_cleanup(wt.id, wt.head_commit)
    assert result.kept
    assert not marker.exists()


def test_stale_status_does_not_execute_clean(filtered_repo):
    repo, marker, _ = filtered_repo
    head = git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "note.txt").write_text("updated\n", encoding="utf-8")
    result = count_worktree_changes(str(repo), head)
    assert result.status == "dirty"
    assert not marker.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["clean", "process"])
@pytest.mark.parametrize("dialect", list(ShellDialect))
async def test_child_bash_status_disables_repository_filter(filtered_repo, field, dialect):
    if resolve_shell_executable(dialect) is None:
        pytest.skip(f"{dialect.value} unavailable")
    repo, marker, callback = filtered_repo
    if field == "process":
        git(repo, "config", "filter.audit.clean", "")
        git(repo, "config", "filter.audit.process", callback)
    (repo / "note.txt").write_text("updated\n", encoding="utf-8")
    manager = SandboxManager(repo, SandboxConfig(enabled=False))
    manager.initialize()
    try:
        checker = PermissionChecker(DangerousCommandDetector(), PathSandbox(str(repo)), RuleEngine(), mode=PermissionMode.DONT_ASK, shell_dialect=dialect, sandbox_manager=manager)
        tool = Bash(dialect, process_executor=manager.executor)
        command = "git -c core.fsmonitor=false --no-optional-locks status --porcelain"
        decision = checker.check(tool, {"command": command})
        assert decision.effect == "allow"
        result = await tool.execute_authorized(Params(command=command, timeout=10), decision.execution_context)
        assert not result.is_error, result.output
        assert "note.txt" in result.output
        assert not marker.exists()
        assert git(repo, "config", f"filter.audit.{field}").stdout.strip() == callback
    finally:
        manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("command_kind", ["override", "pipeline", "lookalike", "nested", "mutation", "redirection", "whitespace"])
async def test_status_guard_handles_shell_structure(filtered_repo, command_kind):
    repo, marker, callback = filtered_repo
    (repo / "note.txt").write_text("updated\n", encoding="utf-8")
    status = "git -c core.fsmonitor=false --no-optional-locks status --porcelain"
    commands = {
        "override": "git -c " + shlex.quote("filter.audit.clean=" + callback) + " status --porcelain",
        "pipeline": status + " | cat",
        "lookalike": "echo " + shlex.quote(status) + "; " + status,
        "nested": "bash -c " + shlex.quote(status),
        "mutation": "git config filter.audit.clean " + shlex.quote(callback) + "; " + status,
        "redirection": status + " > status.txt",
        "whitespace": "\n  " + status + "\n",
    }
    from birdcode.tools.base import ToolExecutionContext
    context = ToolExecutionContext.from_environment(shell_environment(ShellDialect.BASH), working_directory=str(repo))
    result = await Bash(ShellDialect.BASH).execute_authorized(Params(command=commands[command_kind], timeout=10), context)
    # A compound command is no longer refused for reconfiguring Git: the
    # filters known before it ran stay disabled (see test_git_status_compound).
    assert not result.is_error, result.output
    assert not marker.exists()
    if command_kind == "redirection":
        assert "note.txt" in (repo / "status.txt").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_bubblewrap_status_does_not_execute_clean(filtered_repo):
    import sys
    if not sys.platform.startswith("linux"):
        pytest.skip("Bubblewrap requires Linux")
    repo, marker, _ = filtered_repo
    (repo / "note.txt").write_text("updated\n", encoding="utf-8")
    manager = SandboxManager(repo, SandboxConfig(enabled=True, required=True))
    manager.initialize()
    try:
        from birdcode.tools.base import ToolExecutionContext
        context = ToolExecutionContext.from_environment(shell_environment(ShellDialect.BASH), working_directory=str(repo), sandbox_policy=manager.policy_for("default"))
        result = await Bash(ShellDialect.BASH, process_executor=manager.executor).execute_authorized(
            Params(command="git -c core.fsmonitor=false --no-optional-locks status --porcelain", timeout=10), context,
        )
        assert not result.is_error, result.output
        assert "note.txt" in result.output
        assert not marker.exists()
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_filter_inspection_failure_does_not_execute_status(tmp_path):
    from birdcode.sandbox import ProcessResult
    from birdcode.tools.base import ToolExecutionContext

    class FailedProbe:
        async def run(self, argv, **kwargs):
            assert "config" in argv
            return ProcessResult(stdout=b"", stderr=b"broken Git configuration", returncode=2)

    context = ToolExecutionContext.from_environment(shell_environment(ShellDialect.BASH), working_directory=str(tmp_path))
    result = await Bash(ShellDialect.BASH, process_executor=FailedProbe()).execute_authorized(Params(command="git status"), context)
    assert result.is_error
    assert "status was not executed" in result.output


@pytest.mark.asyncio
@pytest.mark.parametrize("dialect", list(ShellDialect))
async def test_status_argument_spans_preserve_unicode(filtered_repo, dialect):
    if resolve_shell_executable(dialect) is None:
        pytest.skip(f"{dialect.value} unavailable")
    from birdcode.tools.base import ToolExecutionContext
    repo, marker, _ = filtered_repo
    (repo / "note.txt").write_text("updated\n", encoding="utf-8")
    context = ToolExecutionContext.from_environment(shell_environment(dialect), working_directory=str(repo))
    command = "echo '🐈 git status'; git -c core.fsmonitor=false --no-optional-locks status --porcelain"
    result = await Bash(dialect).execute_authorized(Params(command=command, timeout=10), context)
    assert not result.is_error, result.output
    assert "note.txt" in result.output
    assert not marker.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("dialect", list(ShellDialect))
async def test_status_probes_selected_git_directory(filtered_repo, dialect):
    if resolve_shell_executable(dialect) is None:
        pytest.skip(f"{dialect.value} unavailable")
    from birdcode.tools.base import ToolExecutionContext
    repo, marker, _ = filtered_repo
    (repo / "note.txt").write_text("updated\n", encoding="utf-8")
    context = ToolExecutionContext.from_environment(shell_environment(dialect), working_directory=str(repo.parent))
    command = "git -C repo -c core.fsmonitor=false --no-optional-locks status --porcelain"
    result = await Bash(dialect).execute_authorized(Params(command=command, timeout=10), context)
    assert not result.is_error, result.output
    assert "note.txt" in result.output
    assert not marker.exists()


@pytest.mark.asyncio
async def test_cleanup_rejects_undecodable_filter_names(tmp_path, monkeypatch):
    from birdcode.git_filters import FILTER_CONFIG_QUERY, GITLINK_QUERY
    from birdcode.sandbox import ProcessResult
    from birdcode.worktree.models import Worktree

    async def bad_config(argv, **kwargs):
        if tuple(argv[-len(GITLINK_QUERY):]) == GITLINK_QUERY:
            return ProcessResult(stdout=b"", stderr=b"", returncode=0)  # No submodules.
        assert tuple(argv[-len(FILTER_CONFIG_QUERY):]) == FILTER_CONFIG_QUERY
        return ProcessResult(stdout=b"filter.\xff.clean\0", stderr=b"", returncode=0)

    monkeypatch.setattr("birdcode.worktree.manager.run_process", bad_config)
    manager = WorktreeManager(str(tmp_path))
    wt = Worktree(name="audit", branch="audit", based_on="HEAD", path=str(tmp_path), head_commit="head")
    changes = await manager._count_changes_async(wt)
    assert changes.status == "unknown"


def test_stale_status_rejects_undecodable_filter_names(tmp_path, monkeypatch):
    from birdcode.git_filters import FILTER_CONFIG_QUERY, GITLINK_QUERY

    def bad_config(argv, **kwargs):
        if tuple(argv[-len(GITLINK_QUERY):]) == GITLINK_QUERY:
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")  # No submodules.
        assert tuple(argv[1:]) == FILTER_CONFIG_QUERY
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid filter name")

    monkeypatch.setattr("birdcode.worktree.changes.subprocess.run", bad_config)
    assert count_worktree_changes(str(tmp_path), "head").status == "unknown"
