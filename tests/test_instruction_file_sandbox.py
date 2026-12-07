from __future__ import annotations

import os
import platform
import shutil
from pathlib import Path

import pytest

from birdcode.permissions import (
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from birdcode.sandbox import (
    BackendAvailability,
    BubblewrapBackend,
    SandboxBackend,
    SandboxConfig,
    SandboxManager,
    SandboxMode,
)
from birdcode.tools.write_file import WriteFile


class _StubBackend(SandboxBackend):
    name = "stub"

    def probe(self) -> BackendAvailability:
        return BackendAvailability(True, "ready")

    def build_command(self, argv, *, policy, cwd):
        return tuple(argv)


@pytest.mark.parametrize("filename", ["AGENTS.md", "BIRDCODE.md"])
@pytest.mark.parametrize(
    ("mode", "expected_effect"),
    [
        (PermissionMode.DEFAULT, "ask"),
        (PermissionMode.ACCEPT_EDITS, "allow"),
        (PermissionMode.PLAN, "deny"),
    ],
)
def test_permission_modes_treat_project_instruction_files_as_workspace_files(
    tmp_path: Path,
    filename: str,
    mode: PermissionMode,
    expected_effect: str,
) -> None:
    checker = PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(tmp_path)),
        rule_engine=RuleEngine(),
        mode=mode,
    )

    decision = checker.check(
        WriteFile(),
        {"file_path": filename, "content": "updated\n"},
    )

    assert decision.effect == expected_effect


def test_workspace_write_policy_allows_project_instruction_files(
    tmp_path: Path,
) -> None:
    instruction_paths = (
        (tmp_path / "AGENTS.md").resolve(),
        (tmp_path / "BIRDCODE.md").resolve(),
    )
    for path in instruction_paths:
        path.write_text("original\n", encoding="utf-8")

    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=True, required=True),
        backend=_StubBackend(),
    )
    try:
        manager.initialize()
        policy = manager.policy_for(PermissionMode.ACCEPT_EDITS)
    finally:
        manager.close()

    assert policy.mode is SandboxMode.WORKSPACE_WRITE
    assert set(instruction_paths).isdisjoint(policy.protected_paths)
    assert all(
        not any(
            path == protected or path.is_relative_to(protected)
            for protected in policy.protected_directories
        )
        for path in instruction_paths
    )


@pytest.mark.asyncio
async def test_live_bubblewrap_can_write_project_instruction_files(
    tmp_path: Path,
) -> None:
    if platform.system() != "Linux" or shutil.which("bwrap") is None:
        pytest.skip("live bubblewrap integration requires Linux/WSL2 and bwrap")
    backend = BubblewrapBackend()
    availability = backend.probe()
    if not availability.available:
        pytest.skip(availability.reason)

    agents_path = tmp_path / "AGENTS.md"
    birdcode_path = tmp_path / "BIRDCODE.md"
    agents_path.write_text("original\n", encoding="utf-8")
    birdcode_path.write_text("original\n", encoding="utf-8")
    sandbox_home = tmp_path / "sandbox-home"
    sandbox_home.mkdir()

    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=True, required=True),
        backend=backend,
    )
    try:
        manager.initialize()
        result = await manager.executor.run(
            (
                "/bin/sh",
                "-c",
                (
                    "printf 'updated\\n' > AGENTS.md && "
                    "printf 'updated\\n' > BIRDCODE.md"
                ),
            ),
            policy=manager.policy_for(PermissionMode.ACCEPT_EDITS),
            cwd=tmp_path,
            env={"HOME": str(sandbox_home), "PATH": os.environ["PATH"]},
            timeout=10,
        )
    finally:
        manager.close()

    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert agents_path.read_text(encoding="utf-8") == "updated\n"
    assert birdcode_path.read_text(encoding="utf-8") == "updated\n"


def _workspace_write_policy(workspace: Path):
    manager = SandboxManager(
        workspace,
        SandboxConfig(enabled=True, required=True),
        backend=_StubBackend(),
    )
    try:
        manager.initialize()
        return manager.policy_for(PermissionMode.ACCEPT_EDITS)
    finally:
        manager.close()


def test_existing_shared_skills_directory_is_readonly_in_the_sandbox(
    tmp_path: Path,
) -> None:
    # Skills in .agents/skills are loaded by later sessions, like .birdcode/skills.
    skills = tmp_path / ".agents" / "skills"
    skills.mkdir(parents=True)
    notes = tmp_path / ".agents" / "notes"
    notes.mkdir()

    policy = _workspace_write_policy(tmp_path)

    assert skills.resolve() in policy.protected_directories
    assert not any(
        notes.resolve().is_relative_to(protected)
        for protected in policy.protected_directories
    )
    # Bound onto itself so it cannot be renamed and recreated around the
    # read-only skills tree; it stays writable for notes.
    assert (tmp_path / ".agents").resolve() in policy.writable_roots


def test_missing_shared_skills_directory_is_not_turned_into_a_mount_point(
    tmp_path: Path,
) -> None:
    policy = _workspace_write_policy(tmp_path)

    assert not any(
        path.is_relative_to((tmp_path / ".agents").resolve())
        for path in policy.protected_directories
    )
    assert not (tmp_path / ".agents").exists()
