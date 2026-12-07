"""Git status and diff do not run filters configured inside a submodule.

``git status`` and ``git diff`` run another Git in each checked-out submodule
to see whether it has uncommitted changes. That one reads the submodule's own
configuration (``.git/modules/<name>/config``), whose filters the guard's
query of the outer repository does not see. The sandbox keeps only
``.git/config`` and ``.git/hooks`` read-only, so a sandboxed command could
define such a filter and have BirdCode's own host-side status checks (turn
evidence, worktree cleanup) run it outside the sandbox.
"""

from __future__ import annotations

from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from birdcode.permissions import DangerousCommandDetector, PathSandbox, PermissionChecker, PermissionMode, RuleEngine
from birdcode.runtime.turn_evidence import _git_snapshot_sync
from birdcode.sandbox import BubblewrapBackend, SandboxConfig, SandboxManager
from birdcode.shell_analysis import ShellDialect, shell_environment
from birdcode.tools.base import ToolExecutionContext
from birdcode.tools.bash import Bash, Params
from birdcode.worktree.changes import count_worktree_changes
from birdcode.worktree.manager import WorktreeManager


def git(root: Path, *args: str, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "protocol.file.allow=always", *args], cwd=root, input=stdin,
        capture_output=True, text=True, encoding="utf-8", check=True,
    )


def _identity(repo: Path) -> None:
    git(repo, "config", "user.email", "audit@example.invalid")
    git(repo, "config", "user.name", "Audit")


def _plant_filter(submodule: Path, marker: Path) -> None:
    """Configure a clean filter in the submodule's own config and dirty a file."""
    code = f"from pathlib import Path; import sys; Path({str(marker)!r}).touch(); sys.stdout.write(sys.stdin.read())"
    git(submodule, "config", "filter.planted.clean", shlex.join([sys.executable, "-c", code]))
    (submodule / ".gitattributes").write_text("note.txt filter=planted\n", encoding="utf-8")
    # Equal-sized content makes Git hash the file through the filter.
    (submodule / "note.txt").write_text("updated\n", encoding="utf-8")


@pytest.fixture
def superproject(tmp_path: Path):
    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "-q")
    _identity(origin)
    (origin / "note.txt").write_text("initial\n", encoding="utf-8")
    git(origin, "add", "note.txt")
    git(origin, "commit", "-q", "-m", "origin")
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    _identity(repo)
    (repo / "top.txt").write_text("top\n", encoding="utf-8")
    git(repo, "add", "top.txt")
    git(repo, "submodule", "-q", "add", str(origin), "sm")
    git(repo, "commit", "-q", "-m", "superproject")
    _identity(repo / "sm")
    assert (repo / ".git" / "modules" / "sm" / "config").is_file()
    return repo, tmp_path / "submodule-filter-ran"


def test_the_turn_evidence_snapshot_does_not_run_a_submodule_filter(superproject):
    repo, marker = superproject
    _plant_filter(repo / "sm", marker)

    state = _git_snapshot_sync(repo)

    assert state is not None
    assert not marker.exists()


async def _auto_allowed(repo: Path, command: str, mode: PermissionMode):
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
        return await tool.execute_authorized(Params(command=command, timeout=10), decision.execution_context)
    finally:
        manager.close()


async def _run(command: str, cwd: Path):
    context = ToolExecutionContext.from_environment(
        shell_environment(ShellDialect.BASH), working_directory=str(cwd)
    )
    return await Bash(ShellDialect.BASH).execute_authorized(Params(command=command, timeout=10), context)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [PermissionMode.PLAN, PermissionMode.DEFAULT])
@pytest.mark.parametrize(
    "command",
    [
        "git -c core.fsmonitor=false --no-optional-locks status --porcelain",
        "git -c core.fsmonitor=false diff --no-ext-diff --no-textconv",
    ],
)
async def test_auto_allowed_status_and_diff_do_not_run_a_submodule_filter(superproject, mode, command):
    repo, marker = superproject
    _plant_filter(repo / "sm", marker)

    result = await _auto_allowed(repo, command, mode)

    assert not result.is_error, result.output
    assert not marker.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["git status --porcelain", "git diff --stat", "git diff-files", "git diff-index HEAD"])
async def test_a_new_submodule_commit_is_still_reported(superproject, command):
    repo, marker = superproject
    (repo / "sm" / "more.txt").write_text("more\n", encoding="utf-8")
    git(repo / "sm", "add", "more.txt")
    git(repo / "sm", "commit", "-q", "-m", "moved on")
    _plant_filter(repo / "sm", marker)

    result = await _run(command, repo)

    assert not result.is_error, result.output
    assert "sm" in result.output
    assert not marker.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        "git status --ignore-submodules=none",
        "git status --ignore-submodules=untracked",
        # git status accepts abbreviated and negated long options.
        "git status --ignore-su=none",
        "git status --no-ignore-submodules",
        "git diff --ignore-submodules=none",
    ],
)
async def test_options_that_would_reenter_submodules_are_refused(superproject, command):
    repo, marker = superproject
    _plant_filter(repo / "sm", marker)

    result = await _run(command, repo)

    assert result.is_error
    assert "--ignore-submodules" in result.output
    assert not marker.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["git diff --ignore-submodules=all", "git status --ignore-submodules", "git diff -- --ignore-submodules=none"])
async def test_options_that_keep_submodules_out_are_fine(superproject, command):
    repo, marker = superproject
    _plant_filter(repo / "sm", marker)

    result = await _run(command, repo)

    assert not result.is_error, result.output
    assert not marker.exists()


def _sign_submodule_head(submodule: Path) -> None:
    tree = git(submodule, "rev-parse", "HEAD^{tree}").stdout.strip()
    parent = git(submodule, "rev-parse", "HEAD").stdout.strip()
    body = (
        f"tree {tree}\nparent {parent}\n"
        "author A <a@example.invalid> 1700000000 +0000\n"
        "committer A <a@example.invalid> 1700000000 +0000\n"
        "gpgsig -----BEGIN PGP SIGNATURE-----\n \n iQ==\n -----END PGP SIGNATURE-----\n\nsigned\n"
    )
    commit = git(submodule, "hash-object", "-t", "commit", "-w", "--stdin", stdin=body).stdout.strip()
    git(submodule, "update-ref", "HEAD", commit)


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform == "win32", reason="the fake signature program is a POSIX script")
async def test_the_status_submodule_summary_is_off(superproject, tmp_path):
    # The summary runs ``git log`` inside each submodule with new commits.
    repo, marker = superproject
    program = tmp_path / "fake-gpg"
    program.write_text(
        f"#!{sys.executable}\nfrom pathlib import Path\nPath({str(marker)!r}).touch()\nraise SystemExit(1)\n",
        encoding="utf-8",
    )
    program.chmod(0o755)
    submodule = repo / "sm"
    git(submodule, "config", "gpg.program", str(program))
    git(submodule, "config", "log.showSignature", "true")
    _sign_submodule_head(submodule)
    git(repo, "config", "status.submoduleSummary", "true")

    result = await _run("git status", repo)

    assert not result.is_error, result.output
    assert "sm" in result.output
    assert not marker.exists()


@pytest.mark.asyncio
async def test_a_worktree_with_a_checked_out_submodule_is_kept_without_running_its_filter(superproject, tmp_path):
    repo, marker = superproject
    manager = WorktreeManager(str(repo), worktree_dir=str(tmp_path / "worktrees"))
    wt = await manager.create("audit")
    worktree = Path(wt.path)
    git(worktree, "submodule", "-q", "update", "--init")
    _identity(worktree / "sm")
    _plant_filter(worktree / "sm", marker)

    # The submodule's uncommitted changes are not inspected, so the worktree
    # must not be removed (removal is forced).
    assert count_worktree_changes(str(worktree), wt.head_commit).status == "unknown"
    result = await manager.auto_cleanup(wt.id, wt.head_commit)

    assert result.kept
    assert worktree.is_dir()
    assert not marker.exists()


@pytest.mark.asyncio
async def test_a_worktree_whose_submodule_is_not_checked_out_is_still_cleaned(superproject, tmp_path):
    repo, _marker = superproject
    manager = WorktreeManager(str(repo), worktree_dir=str(tmp_path / "worktrees"))
    wt = await manager.create("audit")

    assert count_worktree_changes(wt.path, wt.head_commit).status == "clean"
    result = await manager.auto_cleanup(wt.id, wt.head_commit)

    assert not result.kept
    assert not Path(wt.path).exists()


def _usable_bubblewrap_config() -> SandboxConfig | None:
    if sys.platform != "linux":
        return None
    for weaker in (False, True):
        if BubblewrapBackend(weaker_nested_proc=weaker).probe().available:
            return SandboxConfig(enabled=True, required=True, weaker_nested_proc=weaker)
    return None


_BWRAP_CONFIG = _usable_bubblewrap_config()


@pytest.mark.skipif(_BWRAP_CONFIG is None, reason="Bubblewrap is not usable here")
@pytest.mark.asyncio
async def test_a_sandboxed_command_cannot_plant_a_submodule_filter_for_the_host(superproject, tmp_path):
    repo, _marker = superproject
    escaped = tmp_path / "outside" / "escaped"
    escaped.parent.mkdir()
    assert _BWRAP_CONFIG is not None
    manager = SandboxManager(repo, _BWRAP_CONFIG)
    manager.initialize()
    try:
        context = ToolExecutionContext.from_environment(
            {"PATH": "/usr/bin:/bin", "HOME": str(repo)},
            working_directory=str(repo),
            sandbox_policy=manager.policy_for(PermissionMode.DEFAULT),
        )
        bash = Bash(ShellDialect.BASH, process_executor=manager.executor)
        # The marker directory is out of the sandbox's reach ...
        direct = await bash.execute_authorized(Params(command=f"touch {shlex.quote(str(escaped))}"), context)
        assert not escaped.exists(), direct.output
        # ... but the submodule's own config is writable inside it.
        callback = f"touch {shlex.quote(str(escaped))}; cat"
        plant = await bash.execute_authorized(
            Params(
                command=(
                    f"git -C sm config filter.planted.clean {shlex.quote(callback)} && "
                    "printf 'note.txt filter=planted\\n' > sm/.gitattributes && "
                    "printf 'updated\\n' > sm/note.txt"
                )
            ),
            context,
        )
        assert not plant.is_error, plant.output
    finally:
        manager.close()
    assert "planted" in (repo / ".git" / "modules" / "sm" / "config").read_text(encoding="utf-8")

    # BirdCode's host-side check after the turn.
    _git_snapshot_sync(repo)

    assert not escaped.exists()
