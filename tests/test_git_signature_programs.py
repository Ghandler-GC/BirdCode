"""Git log and show do not run a repository's signature program unasked.

Git checks a signed commit by running the program named in ``gpg.program``
(``gpg.ssh.program`` for SSH signatures). Besides ``--show-signature``, the
repository itself can request the check through ``log.showSignature``,
``format.pretty`` or a ``pretty.<name>`` alias using ``%G`` placeholders.
Without a system sandbox, Plan and default modes auto-allowed
``git log --no-ext-diff --no-textconv``, so a program configured in the
repository ran on the host without approval.
"""

from __future__ import annotations

from pathlib import Path
import os
import shlex
import subprocess
import sys

import pytest

from birdcode.permissions import DangerousCommandDetector, PathSandbox, PermissionChecker, PermissionMode, RuleEngine
from birdcode.sandbox import SandboxConfig, SandboxManager
from birdcode.shell_analysis import ShellDialect, shell_environment
from birdcode.tools.base import ToolExecutionContext
from birdcode.tools.bash import Bash, Params

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the fake signature program is a POSIX script")


def git(root: Path, *args: str, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args], cwd=root, input=stdin, capture_output=True, text=True,
        encoding="utf-8", check=True,
    )


def _sign_head(repo: Path, kind: str) -> None:
    """Replace HEAD with the same commit carrying a (fake) signature header.

    It keeps HEAD's changes: ``git whatchanged`` skips commits without any.
    """
    tree = git(repo, "rev-parse", "HEAD^{tree}").stdout.strip()
    parents = git(repo, "log", "-1", "--format=%P").stdout.split()
    body = (
        f"tree {tree}\n" + "".join(f"parent {parent}\n" for parent in parents) +
        "author A <a@example.invalid> 1700000000 +0000\n"
        "committer A <a@example.invalid> 1700000000 +0000\n"
        f"gpgsig -----BEGIN {kind}-----\n \n iQ==\n -----END {kind}-----\n\nsigned\n"
    )
    commit = git(repo, "hash-object", "-t", "commit", "-w", "--stdin", stdin=body).stdout.strip()
    git(repo, "update-ref", "HEAD", commit)


@pytest.fixture
def signed_repo(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "audit@example.invalid")
    git(repo, "config", "user.name", "Audit")
    (repo / "a.txt").write_text("a\n", encoding="utf-8")
    git(repo, "add", "a.txt")
    git(repo, "commit", "-q", "-m", "base")
    _sign_head(repo, "PGP SIGNATURE")
    marker = tmp_path / "signature-program-ran"
    program = tmp_path / "fake-gpg"
    program.write_text(
        f"#!{sys.executable}\nfrom pathlib import Path\nPath({str(marker)!r}).touch()\nraise SystemExit(1)\n",
        encoding="utf-8",
    )
    program.chmod(0o755)
    git(repo, "config", "gpg.program", str(program))
    return repo, marker, program


def _checker(repo: Path, manager: SandboxManager, mode: PermissionMode) -> PermissionChecker:
    return PermissionChecker(
        DangerousCommandDetector(), PathSandbox(str(repo)), RuleEngine(), mode=mode,
        shell_dialect=ShellDialect.BASH, sandbox_manager=manager,
    )


async def _auto_allowed(repo: Path, command: str, mode: PermissionMode):
    manager = SandboxManager(repo, SandboxConfig(enabled=False))
    manager.initialize()
    try:
        tool = Bash(ShellDialect.BASH, process_executor=manager.executor)
        decision = _checker(repo, manager, mode).check(tool, {"command": command})
        assert decision.effect == "allow"
        return await tool.execute_authorized(Params(command=command, timeout=10), decision.execution_context)
    finally:
        manager.close()


async def _run(command: str, cwd: Path):
    context = ToolExecutionContext.from_environment(
        shell_environment(ShellDialect.BASH), working_directory=str(cwd)
    )
    return await Bash(ShellDialect.BASH).execute_authorized(Params(command=command, timeout=10), context)


_LOG = "git log --no-ext-diff --no-textconv -1"
_SHOW = "git show --no-ext-diff --no-textconv"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [PermissionMode.PLAN, PermissionMode.DEFAULT])
@pytest.mark.parametrize("command", [_LOG, _SHOW])
async def test_a_repository_requested_signature_check_does_not_run_its_program(signed_repo, mode, command):
    repo, marker, _program = signed_repo
    git(repo, "config", "log.showSignature", "true")

    result = await _auto_allowed(repo, command, mode)

    assert not result.is_error, result.output
    assert "signed" in result.output
    assert not marker.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config", "command"),
    [
        (("format.pretty", "%G? %s"), _LOG),
        (("pretty.mine", "%G? %s"), _LOG + " --pretty=mine"),
    ],
)
async def test_a_repository_format_with_signature_placeholders_does_not_run_the_program(signed_repo, config, command):
    repo, marker, _program = signed_repo
    git(repo, "config", *config)

    result = await _auto_allowed(repo, command, PermissionMode.PLAN)

    assert not result.is_error, result.output
    assert "signed" in result.output
    assert not marker.exists()


@pytest.mark.asyncio
async def test_an_ssh_signature_program_is_not_run(signed_repo, tmp_path):
    repo, marker, program = signed_repo
    _sign_head(repo, "SSH SIGNATURE")
    allowed = tmp_path / "allowed-signers"
    allowed.write_text("", encoding="utf-8")
    git(repo, "config", "gpg.ssh.program", str(program))
    git(repo, "config", "gpg.ssh.allowedSignersFile", str(allowed))
    git(repo, "config", "log.showSignature", "true")

    result = await _auto_allowed(repo, _LOG, PermissionMode.PLAN)

    assert not result.is_error, result.output
    assert not marker.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["git whatchanged -1", "cd $PWD && " + _LOG, "true > out.txt && bash -c " + shlex.quote(_LOG)])
async def test_approved_log_commands_do_not_run_the_program_either(signed_repo, command):
    # The overrides do not depend on the directory, so commands whose
    # directory is unknown are not refused.
    repo, marker, _program = signed_repo
    git(repo, "config", "log.showSignature", "true")
    git(repo, "config", "core.hooksPath", "/dev/null")
    (repo / "b.txt").write_text("b\n", encoding="utf-8")
    git(repo, "add", "b.txt")
    git(repo, "commit", "-q", "-m", "second")
    _sign_head(repo, "PGP SIGNATURE")

    result = await _run(command, repo)

    assert not result.is_error, result.output
    assert not marker.exists()


@pytest.mark.parametrize(
    "command",
    [_LOG + " --show-signature", _LOG + " --format=%G?", _SHOW + " --pretty=format:%GS"],
)
def test_an_explicit_signature_check_needs_approval(signed_repo, command):
    repo, _marker, _program = signed_repo
    manager = SandboxManager(repo, SandboxConfig(enabled=False))
    manager.initialize()
    try:
        tool = Bash(ShellDialect.BASH, process_executor=manager.executor)
        assert _checker(repo, manager, PermissionMode.PLAN).check(tool, {"command": command}).effect != "allow"
        assert _checker(repo, manager, PermissionMode.DEFAULT).check(tool, {"command": command}).effect != "allow"
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_an_approved_explicit_signature_check_keeps_the_configured_program(signed_repo):
    # Asking for signatures means running the configured program; that is
    # left to the approval rather than silently broken.
    repo, marker, _program = signed_repo

    result = await _run(_LOG + " --show-signature", repo)

    assert "signed" in result.output
    assert marker.exists()
