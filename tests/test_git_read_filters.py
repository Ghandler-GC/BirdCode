"""Git commands that read work tree files keep repository filters off.

``git diff``, ``git blame`` and ``git ls-files -m`` compare work tree files
with the index and run the repository's clean or process filter on them, just
like ``git status``. Without a system sandbox, Plan and default modes
auto-allowed their read-only forms, so a filter configured in the repository
ran on the host without approval. They now get the same per-command filter
overrides as ``git status``.
"""

from __future__ import annotations

from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from birdcode.permissions import DangerousCommandDetector, PathSandbox, PermissionChecker, PermissionMode, RuleEngine
from birdcode.sandbox import SandboxConfig, SandboxManager
from birdcode.shell_analysis import ShellDialect, shell_environment
from birdcode.tools.base import ToolExecutionContext
from birdcode.tools.bash import Bash, Params


def git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8", check=True
    )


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
    callback = shlex.join([sys.executable, "-c", code])
    git(repo, "config", "filter.audit.clean", callback)
    git(repo, "config", "filter.audit.required", "true")
    # An equal-sized edit makes Git hash the file and consult the clean filter.
    (repo / "note.txt").write_text("updated\n", encoding="utf-8")
    return repo, marker, callback


_AUTO_ALLOWED = {
    "diff": ("git -c core.fsmonitor=false diff --no-ext-diff --no-textconv", "+updated"),
    "diff_stat": ("git -c core.fsmonitor=false diff --no-ext-diff --no-textconv --stat", "note.txt"),
    "diff_head": ("git -c core.fsmonitor=false diff --no-ext-diff --no-textconv HEAD", "+updated"),
    "blame": ("git -c core.fsmonitor=false blame --no-ext-diff --no-textconv note.txt", "Not Committed Yet"),
    "ls_files": ("git -c core.fsmonitor=false ls-files -m", "note.txt"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [PermissionMode.PLAN, PermissionMode.DEFAULT])
@pytest.mark.parametrize("kind", list(_AUTO_ALLOWED))
async def test_auto_allowed_git_reads_do_not_run_repository_filters(filtered_repo, mode, kind):
    repo, marker, callback = filtered_repo
    command, expected = _AUTO_ALLOWED[kind]
    manager = SandboxManager(repo, SandboxConfig(enabled=False))
    manager.initialize()
    try:
        checker = PermissionChecker(
            DangerousCommandDetector(), PathSandbox(str(repo)), RuleEngine(), mode=mode,
            shell_dialect=ShellDialect.BASH, sandbox_manager=manager,
        )
        tool = Bash(ShellDialect.BASH, process_executor=manager.executor)
        decision = checker.check(tool, {"command": command})
        assert decision.effect == "allow"

        result = await tool.execute_authorized(Params(command=command, timeout=10), decision.execution_context)

        assert not result.is_error, result.output
        assert expected in result.output
        assert not marker.exists()
        assert git(repo, "config", "filter.audit.clean").stdout.strip() == callback
    finally:
        manager.close()


async def _run(command: str, cwd: Path):
    context = ToolExecutionContext.from_environment(
        shell_environment(ShellDialect.BASH), working_directory=str(cwd)
    )
    return await Bash(ShellDialect.BASH).execute_authorized(Params(command=command, timeout=10), context)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        # Approved forms read the work tree the same way.
        "git diff",
        "git diff-files -p",
        "git diff-index -p HEAD",
        "git annotate note.txt",
        "git ls-files -t -m",
        "git diff --stat | cat",
        "bash -c 'git diff --stat'",
        "cd {repo} && git diff --stat",
    ],
)
async def test_approved_git_reads_do_not_run_repository_filters(filtered_repo, command):
    repo, marker, _callback = filtered_repo

    result = await _run(command.format(repo=shlex.quote(str(repo))), repo)

    assert not result.is_error, result.output
    assert "updated" in result.output or "note.txt" in result.output
    assert not marker.exists()


@pytest.mark.asyncio
async def test_a_process_filter_is_disabled_for_git_diff(filtered_repo):
    repo, marker, callback = filtered_repo
    git(repo, "config", "filter.audit.clean", "")
    git(repo, "config", "filter.audit.process", callback)

    result = await _run("git diff --stat", repo)

    assert not result.is_error, result.output
    assert not marker.exists()


@pytest.mark.asyncio
async def test_an_unknown_directory_names_the_git_command_in_the_refusal(filtered_repo):
    repo, marker, _callback = filtered_repo

    result = await _run("cd $HOME && git diff", repo)

    assert result.is_error
    assert "git diff" in result.output
    assert not marker.exists()
