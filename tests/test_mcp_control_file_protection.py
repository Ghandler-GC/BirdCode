from __future__ import annotations

from pathlib import Path

import pytest

from birdcode.permissions import (
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
    is_protected_rule_path,
)
from birdcode.project_trust import project_requires_trust, project_trust_inventory
from birdcode.sandbox import (
    BackendAvailability,
    SandboxBackend,
    SandboxConfig,
    SandboxManager,
)
from birdcode.tools.bash import Bash
from birdcode.tools.edit_file import EditFile
from birdcode.tools.write_file import WriteFile


def _checker(
    root: Path,
    mode: PermissionMode,
    *,
    rule_file: Path | None = None,
) -> PermissionChecker:
    return PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(root)),
        rule_engine=RuleEngine(project_rules_path=rule_file),
        mode=mode,
        shell_dialect="bash",
    )


@pytest.mark.parametrize(
    "relative_path",
    [".birdcode/mcp.yaml", ".birdcode/mcp.local.yaml"],
)
def test_project_mcp_config_is_a_project_trust_surface(
    tmp_path: Path, relative_path: str
) -> None:
    path = tmp_path / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("mcp: {}\n", encoding="utf-8")

    assert project_requires_trust(tmp_path)
    assert relative_path in project_trust_inventory(tmp_path)


@pytest.mark.parametrize(
    "value",
    [
        ".birdcode/config.yaml",
        ".birdcode/config.local.yaml",
        ".birdcode/mcp.yaml",
        ".birdcode/MCP.LOCAL.YAML",
        ".birdcode/rules/../mcp.yaml",
        str(Path.home() / ".birdcode" / "config.yaml"),
        str(Path.home() / ".birdcode" / "providers.yaml"),
        str(Path.home() / ".birdcode" / "mcp.yaml"),
        str(Path.home() / ".birdcode" / "mcp-state.yaml"),
        str(Path.home() / ".birdcode" / "mcp-state.yaml.lock"),
        str(Path.home() / ".birdcode" / "mcp-trust.yaml"),
        str(Path.home() / ".birdcode" / "mcp-rules.yaml"),
        str(Path.home() / ".birdcode" / "hook-state.yaml"),
        str(Path.home() / ".birdcode" / "hook-state.yaml.lock"),
    ],
)
def test_project_and_user_mcp_control_paths_are_hard_protected(
    tmp_path: Path, value: str
) -> None:
    assert is_protected_rule_path(tmp_path, value)


def test_mcp_control_symlink_is_protected_for_file_tools(tmp_path: Path) -> None:
    target = tmp_path / ".birdcode" / "mcp.yaml"
    target.parent.mkdir(parents=True)
    target.write_text("mcp: {}\n", encoding="utf-8")
    link = tmp_path / "mcp-alias"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlink creation is unavailable")

    for tool, arguments in (
        (WriteFile(), {"file_path": str(link), "content": "changed"}),
        (
            EditFile(),
            {
                "file_path": str(link),
                "old_string": "mcp: {}",
                "new_string": "mcp: {changed}",
            },
        ),
    ):
        decision = _checker(tmp_path, PermissionMode.DEFAULT).check(tool, arguments)
        assert decision.effect == "deny"


@pytest.mark.parametrize(
    "mode", [mode for mode in PermissionMode if mode is not PermissionMode.BYPASS]
)
def test_file_tools_cannot_write_project_mcp_config_in_any_mode(
    tmp_path: Path, mode: PermissionMode
) -> None:
    rule_file = tmp_path / ".birdcode" / "permissions.yaml"
    rule_file.parent.mkdir(parents=True)
    rule_file.write_text(
        '- rule: "WriteFile(*)"\n  effect: allow\n', encoding="utf-8"
    )
    decision = _checker(tmp_path, mode, rule_file=rule_file).check(
        WriteFile(),
        {"file_path": ".birdcode/mcp.yaml", "content": "changed"},
    )

    assert decision.effect == "deny"
    assert "权限规则文件" in decision.reason


def test_bypass_can_write_project_mcp_config(tmp_path: Path) -> None:
    decision = _checker(tmp_path, PermissionMode.BYPASS).check(
        WriteFile(),
        {"file_path": ".birdcode/mcp.yaml", "content": "changed"},
    )

    assert decision.effect == "allow"


@pytest.mark.parametrize(
    "relative_path",
    [
        str(Path.home() / ".birdcode" / "hook-state.yaml"),
        str(Path.home() / ".birdcode" / "hook-state.yaml.lock"),
    ],
)
def test_bypass_can_write_user_hook_state(
    tmp_path: Path, relative_path: str
) -> None:
    decision = _checker(tmp_path, PermissionMode.BYPASS).check(
        WriteFile(),
        {"file_path": relative_path, "content": "changed"},
    )

    assert decision.effect == "allow"


@pytest.mark.parametrize(
    "relative_path",
    [
        str(Path.home() / ".birdcode" / "hook-state.yaml"),
        str(Path.home() / ".birdcode" / "hook-state.yaml.lock"),
    ],
)
def test_default_file_tools_cannot_write_user_hook_state(
    tmp_path: Path, relative_path: str
) -> None:
    decision = _checker(tmp_path, PermissionMode.DEFAULT).check(
        WriteFile(),
        {"file_path": relative_path, "content": "changed"},
    )

    assert decision.effect == "deny"
    assert "权限规则文件" in decision.reason


@pytest.mark.parametrize(
    "relative_path",
    [".birdcode/mcp.yaml", ".birdcode/mcp.local.yaml", ".birdcode/MCP.YAML"],
)
def test_bypass_can_write_project_mcp_config_with_edit(
    tmp_path: Path, relative_path: str
) -> None:
    decision = _checker(tmp_path, PermissionMode.BYPASS).check(
        EditFile(),
        {
            "file_path": relative_path,
            "old_string": "old",
            "new_string": "new",
        },
    )

    assert decision.effect == "allow"


@pytest.mark.parametrize(
    "mode", [mode for mode in PermissionMode if mode is not PermissionMode.BYPASS]
)
@pytest.mark.parametrize(
    "command",
    [
        "echo changed > .birdcode/mcp.yaml",
        "echo changed > .birdcode/config.yaml",
        "echo changed > .birdcode/config.local.yaml",
        "cp source.txt .birdcode/mcp.local.yaml",
        "mv .birdcode/mcp.yaml backup.yaml",
        "rm .birdcode/mcp.yaml",
        "ln -sf source.txt .birdcode/mcp.yaml",
        "echo changed > .birdcode/rules/../mcp.local.yaml",
        "echo changed > .birdcode/MCP.YAML",
        "echo changed > ~/.birdcode/mcp-state.yaml",
        "echo changed > ~/.birdcode/config.yaml",
        "echo changed > ~/.birdcode/providers.yaml",
        "cp source.txt ~/.birdcode/mcp-rules.yaml",
        "rm ~/.birdcode/mcp-trust.yaml",
        "echo changed > ~/.birdcode/hook-state.yaml",
        "echo changed > ~/.birdcode/hook-state.yaml.lock",
    ],
)
def test_bash_cannot_modify_mcp_control_files_in_any_mode(
    tmp_path: Path, mode: PermissionMode, command: str
) -> None:
    decision = _checker(tmp_path, mode).check(Bash(), {"command": command})

    assert decision.effect == "deny"
    assert "权限规则文件" in decision.reason


def test_bash_symlink_targeting_mcp_config_is_protected(tmp_path: Path) -> None:
    target = tmp_path / ".birdcode" / "mcp.yaml"
    target.parent.mkdir(parents=True)
    target.write_text("mcp: {}\n", encoding="utf-8")
    link = tmp_path / "mcp-alias"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlink creation is unavailable")

    decision = _checker(tmp_path, PermissionMode.DEFAULT).check(
        Bash(), {"command": f"echo changed > {link}"}
    )

    assert decision.effect == "deny"


def test_bypass_allows_dynamic_redirection_that_could_target_control_file(
    tmp_path: Path,
) -> None:
    decision = _checker(tmp_path, PermissionMode.BYPASS).check(
        Bash(),
        {"command": 'a=.mew; b=code/mcp.yaml; echo changed > "$a$b"'},
    )

    assert decision.effect == "allow"


class _StubBackend(SandboxBackend):
    name = "stub"

    def probe(self) -> BackendAvailability:
        return BackendAvailability(True, "ready")

    def build_command(self, argv, *, policy, cwd):
        return tuple(argv)


def test_sandbox_policy_protects_project_and_user_mcp_controls(
    tmp_path: Path,
) -> None:
    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=True, required=True),
        backend=_StubBackend(),
    )
    try:
        manager.initialize()
        policy = manager.policy_for(PermissionMode.DEFAULT)
        protected = set(policy.protected_paths)
        protected_directories = set(policy.protected_directories)
    finally:
        manager.close()

    expected = {
        (tmp_path / ".birdcode" / "config.yaml").resolve(),
        (tmp_path / ".birdcode" / "config.local.yaml").resolve(),
        (tmp_path / ".birdcode" / "mcp.yaml").resolve(),
        (tmp_path / ".birdcode" / "mcp.local.yaml").resolve(),
        (Path.home() / ".birdcode" / "config.yaml").resolve(),
        (Path.home() / ".birdcode" / "providers.yaml").resolve(),
        (Path.home() / ".birdcode" / "mcp.yaml").resolve(),
        (Path.home() / ".birdcode" / "mcp-state.yaml").resolve(),
        (Path.home() / ".birdcode" / "mcp-state.yaml.lock").resolve(),
        (Path.home() / ".birdcode" / "mcp-trust.yaml").resolve(),
        (Path.home() / ".birdcode" / "mcp-rules.yaml").resolve(),
        (Path.home() / ".birdcode" / "hook-state.yaml").resolve(),
        (Path.home() / ".birdcode" / "hook-state.yaml.lock").resolve(),
        (tmp_path / ".birdcode" / "rules").resolve(),
        (tmp_path / ".birdcode" / "hooks").resolve(),
    }
    assert expected <= protected
    assert {
        (tmp_path / ".birdcode").resolve(),
        (Path.home() / ".birdcode").resolve(),
    } <= protected_directories
    assert {
        (tmp_path / ".birdcode").resolve(),
        (Path.home() / ".birdcode").resolve(),
    }.isdisjoint(protected)
