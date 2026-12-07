"""Git status inside a compound Shell command keeps repository filters off.

The guard queries the filter configuration before the command runs and
disables every configured filter on each ``git status``. It used to refuse
every compound command, because a plain ``git status`` is never proven
read-only on its own: ``cd /testbed && git status`` failed in 26 of 35
SWE-bench tasks. Now it disables filters in every directory the status may
run in and refuses only when that directory or the Git configuration it reads
cannot be determined.
"""

from __future__ import annotations

from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from birdcode.shell_analysis import ShellDialect, shell_environment
from birdcode.tools.base import ToolExecutionContext
from birdcode.tools.bash import Bash, Params


def git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8", check=True
    )


def _repo(root: Path, *, filtered: bool) -> tuple[Path, Path]:
    root.mkdir(parents=True)
    git(root, "init", "-q")
    git(root, "config", "user.email", "audit@example.invalid")
    git(root, "config", "user.name", "Audit")
    (root / ".gitattributes").write_text("note.txt filter=audit\n", encoding="utf-8")
    (root / "note.txt").write_text("initial\n", encoding="utf-8")
    git(root, "add", ".gitattributes", "note.txt")
    git(root, "commit", "-q", "-m", "fixture")
    marker = root / "filter-ran"
    if filtered:
        code = f"from pathlib import Path; Path({str(marker)!r}).touch()"
        git(root, "config", "filter.audit.clean", shlex.join([sys.executable, "-c", code]))
        git(root, "config", "filter.audit.required", "true")
    # An equal-sized edit makes Git hash the file and consult the clean filter.
    (root / "note.txt").write_text("updated\n", encoding="utf-8")
    return root, marker


@pytest.fixture
def repos(tmp_path: Path):
    filtered, marker = _repo(tmp_path / "filtered", filtered=True)
    plain, _ = _repo(tmp_path / "plain", filtered=False)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    return filtered, marker, plain, elsewhere


async def _run(command: str, cwd: Path, **environment: str):
    context = ToolExecutionContext.from_environment(
        {**shell_environment(ShellDialect.BASH), **environment}, working_directory=str(cwd)
    )
    return await Bash(ShellDialect.BASH).execute_authorized(
        Params(command=command, timeout=20), context
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "template",
    [
        "cd {repo} && git status --porcelain",
        "cd {repo} && git log --oneline -1 && git status --porcelain",
        "cd {repo}; git status --porcelain 2>&1 | head -20",
        # git diff runs clean filters itself, so it cannot stand in here.
        "cd {repo} && ls && git status --short",
    ],
)
async def test_a_status_after_cd_disables_the_target_repositorys_filters(repos, template):
    filtered, marker, _plain, elsewhere = repos

    result = await _run(template.format(repo=shlex.quote(str(filtered))), elsewhere)

    assert not result.is_error, result.output
    assert "note.txt" in result.output
    assert not marker.exists()


@pytest.mark.asyncio
async def test_a_cd_in_a_subshell_still_leaves_the_current_repository_covered(repos):
    # The parsed command does not show the subshell, so the status may run in
    # either directory; both repositories' filters are disabled.
    filtered, marker, plain, _elsewhere = repos

    result = await _run(f"(cd {shlex.quote(str(plain))}) && git status --porcelain", filtered)

    assert not result.is_error, result.output
    assert "note.txt" in result.output
    assert not marker.exists()


@pytest.mark.asyncio
async def test_read_only_neighbours_are_fine(repos):
    filtered, marker, _plain, _elsewhere = repos

    result = await _run("ls && git status --porcelain", filtered)

    assert not result.is_error, result.output
    assert not marker.exists()


@pytest.mark.asyncio
async def test_a_directory_created_by_the_command_is_covered_through_its_parent(repos):
    filtered, marker, _plain, _elsewhere = repos

    result = await _run("mkdir -p sub/dir && cd sub/dir && git status --porcelain", filtered)

    assert not result.is_error, result.output
    assert not marker.exists()


@pytest.mark.asyncio
async def test_filters_known_before_the_command_stay_off_when_it_reconfigures_them(repos):
    filtered, marker, _plain, _elsewhere = repos
    callback = git(filtered, "config", "filter.audit.clean").stdout.strip()

    result = await _run(
        f"git config filter.audit.clean {shlex.quote(callback)} && git status --porcelain",
        filtered,
    )

    assert not result.is_error, result.output
    assert not marker.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        "cd $HOME && git status",
        "cd - && git status",
        "cd && git status",
        "cd ~/repo && git status",
        "pushd /tmp && git status",
        "source ./env.sh; git status",
        "export GIT_DIR=/elsewhere/.git; git status",
        "GIT_CONFIG_GLOBAL=./evil.cfg git status",
        "declare -x GIT_CONFIG_GLOBAL=./evil.cfg; git status",
        "f() { cd /tmp; }; f && git status",
        "cd a && cd b && cd c && cd d && git status",
    ],
)
async def test_unknown_directories_or_git_configuration_are_refused(repos, command):
    filtered, marker, _plain, _elsewhere = repos

    result = await _run(command, filtered)

    assert result.is_error
    assert "git status" in result.output.lower()
    assert not marker.exists()


@pytest.mark.asyncio
async def test_text_that_merely_mentions_git_status_is_left_alone(repos):
    filtered, _marker, _plain, _elsewhere = repos

    result = await _run("cd $HOME && echo git status", filtered)

    assert not result.is_error, result.output


@pytest.mark.asyncio
async def test_a_relative_cd_is_refused_when_cdpath_could_redirect_it(repos):
    filtered, marker, plain, _elsewhere = repos

    result = await _run("cd sub && git status", filtered, CDPATH=str(plain.parent))

    assert result.is_error
    assert "CDPATH" in result.output
    assert not marker.exists()
