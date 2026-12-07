"""资源级权限：文件路径、敏感文件、环境变量和模式上限。"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from birdcode.permissions import (
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from birdcode.sandbox import SandboxMode, SandboxPolicy
from birdcode.shell_analysis import (
    ShellDialect,
    analyze_shell_command,
    shell_environment,
)
from birdcode.tools.base import ToolExecutionContext
from birdcode.tools.bash import Bash
from birdcode.tools.glob import Glob
from birdcode.tools.grep import Grep
from birdcode.tools.grep import Params as GrepParams
from birdcode.tools.read_file import ReadFile


def make_checker(
    project: Path,
    *,
    dialect: ShellDialect = ShellDialect.BASH,
    mode: PermissionMode = PermissionMode.DEFAULT,
    rule_engine: RuleEngine | None = None,
) -> PermissionChecker:
    return PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(project)),
        rule_engine=rule_engine or RuleEngine(),
        mode=mode,
        shell_dialect=dialect,
    )


class TestDedicatedToolPaths:
    @pytest.mark.asyncio
    async def test_grep_skips_sensitive_files_and_external_symlinks(
        self, tmp_path: Path
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()
        (project / "visible.txt").write_text("needle visible", encoding="utf-8")
        (project / ".env").write_text("needle secret", encoding="utf-8")
        outside = tmp_path / "outside.txt"
        outside.write_text("needle outside", encoding="utf-8")
        (project / "linked.txt").symlink_to(outside)
        policy = SandboxPolicy(
            workspace_roots=(project,),
            session_tmp=tmp_path / "session",
            mode=SandboxMode.READ_ONLY,
        )
        context = ToolExecutionContext.from_environment(
            {}, working_directory=str(project), sandbox_policy=policy
        )

        result = await Grep().execute_authorized(GrepParams(pattern="needle"), context)

        assert "visible.txt" in result.output
        assert "secret" not in result.output
        assert "outside" not in result.output

    @pytest.mark.parametrize(
        ("tool", "arguments"),
        [
            (Glob(), {"pattern": "*.txt", "path": "../outside"}),
            (Grep(), {"pattern": "secret", "path": "../outside", "include": "*.txt"}),
        ],
    )
    def test_search_tools_check_path_not_pattern(
        self, tmp_path: Path, tool: object, arguments: dict[str, str]
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()

        decision = make_checker(project).check(tool, arguments)  # type: ignore[arg-type]

        assert decision.effect == "deny"
        assert "沙箱" in decision.reason

    def test_system_temp_is_not_implicitly_allowed(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        unrelated_temp_file = tmp_path / "another-app" / "secret.txt"

        allowed, _ = PathSandbox(str(project)).check(str(unrelated_temp_file))

        assert allowed is False

    def test_explicit_session_temp_is_allowed(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        session_temp = tmp_path / "birdcode-session"
        session_temp.mkdir()

        allowed, _ = PathSandbox(str(project), extra_allowed=[str(session_temp)]).check(
            str(session_temp / "tool-output.txt")
        )

        assert allowed is True

    def test_sensitive_project_file_requires_confirmation(self, tmp_path: Path) -> None:
        sensitive = tmp_path / ".env"
        sensitive.write_text("TOKEN=secret", encoding="utf-8")

        decision = make_checker(tmp_path).check(
            ReadFile(), {"file_path": str(sensitive)}
        )

        assert decision.effect == "ask"
        assert "敏感" in decision.reason

    def test_sensitive_project_file_symlink_requires_confirmation(
        self, tmp_path: Path
    ) -> None:
        sensitive = tmp_path / ".env"
        sensitive.write_text("API_KEY=secret", encoding="utf-8")
        alias = tmp_path / "notes.txt"
        alias.symlink_to(sensitive)

        decision = make_checker(tmp_path).check(ReadFile(), {"file_path": str(alias)})

        assert decision.effect == "ask"
        assert "敏感" in decision.reason

    def test_allow_rule_does_not_silently_expose_sensitive_file(
        self, tmp_path: Path
    ) -> None:
        sensitive = tmp_path / ".env"
        sensitive.write_text("TOKEN=secret", encoding="utf-8")
        rules = tmp_path / "rules.yaml"
        rules.write_text('- rule: "ReadFile(*)"\n  effect: allow\n', encoding="utf-8")

        decision = make_checker(
            tmp_path, rule_engine=RuleEngine(project_rules_path=rules)
        ).check(ReadFile(), {"file_path": str(sensitive)})

        assert decision.effect == "ask"


class TestShellResourceAuthorization:
    def test_sensitive_project_file_symlink_via_shell_requires_confirmation(
        self, tmp_path: Path
    ) -> None:
        sensitive = tmp_path / ".env"
        sensitive.write_text("API_KEY=secret", encoding="utf-8")
        alias = tmp_path / "notes.txt"
        alias.symlink_to(sensitive)

        decision = make_checker(tmp_path).check(
            Bash(ShellDialect.BASH), {"command": "cat notes.txt"}
        )

        assert decision.effect == "ask"
        assert "敏感" in decision.reason

    def test_host_script_environment_resolves_project_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SCRIPT", "scripts/check.sh")

        decision = make_checker(tmp_path).check(
            Bash(ShellDialect.BASH), {"command": 'bash "$SCRIPT"'}
        )

        assert decision.effect == "ask"
        assert decision.execution_context is not None
        assert (
            decision.execution_context.environment_dict()["SCRIPT"]
            == "scripts/check.sh"
        )

    def test_host_script_environment_cannot_resolve_outside_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()
        monkeypatch.setenv("SCRIPT", "../outside/task.sh")

        decision = make_checker(project).check(
            Bash(ShellDialect.BASH), {"command": 'bash "$SCRIPT"'}
        )

        assert decision.effect == "deny"
        assert "沙箱" in decision.reason

    @pytest.mark.parametrize("name", ["BASH_ENV", "NODE_OPTIONS"])
    def test_shell_control_environment_is_not_inherited_for_script_paths(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
    ) -> None:
        monkeypatch.setenv(name, "scripts/injected.sh")

        decision = make_checker(tmp_path).check(
            Bash(ShellDialect.BASH), {"command": f'bash "${name}"'}
        )

        assert decision.effect == "deny"

    def test_sensitive_host_environment_remains_denied(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "scripts/not-a-real-secret.sh")

        decision = make_checker(tmp_path).check(
            Bash(ShellDialect.BASH), {"command": 'bash "$OPENAI_API_KEY"'}
        )

        assert decision.effect == "deny"
        assert "敏感环境变量" in decision.reason

    def test_bypass_allows_explicit_sensitive_host_environment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-secret")

        decision = make_checker(tmp_path, mode=PermissionMode.BYPASS).check(
            Bash(ShellDialect.BASH), {"command": "printenv OPENAI_API_KEY"}
        )

        assert decision.effect == "allow"
        assert decision.execution_context is not None
        assert decision.execution_context.environment_dict()["OPENAI_API_KEY"] == (
            "not-a-real-secret"
        )

    def test_dont_ask_denies_explicit_sensitive_host_environment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-secret")

        decision = make_checker(tmp_path, mode=PermissionMode.DONT_ASK).check(
            Bash(ShellDialect.BASH), {"command": "printenv OPENAI_API_KEY"}
        )

        assert decision.effect == "deny"

    def test_bypass_does_not_bulk_inherit_sensitive_environment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-secret")

        decision = make_checker(tmp_path, mode=PermissionMode.BYPASS).check(
            Bash(ShellDialect.BASH), {"command": "env"}
        )

        assert decision.effect == "allow"
        assert decision.execution_context is not None
        assert "OPENAI_API_KEY" not in decision.execution_context.environment_dict()

    def test_bypass_allows_dynamic_command_from_host_environment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("COMMAND", "printf safe")

        decision = make_checker(tmp_path, mode=PermissionMode.BYPASS).check(
            Bash(ShellDialect.BASH), {"command": 'bash -c "$COMMAND"'}
        )

        assert decision.effect == "allow"
        assert decision.execution_context is not None
        assert decision.execution_context.environment_dict()["COMMAND"] == "printf safe"

    def test_bypass_blocks_dangerous_dynamic_command_from_host_environment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("COMMAND", "rm -rf /")

        decision = make_checker(tmp_path, mode=PermissionMode.BYPASS).check(
            Bash(ShellDialect.BASH), {"command": 'bash -c "$COMMAND"'}
        )

        assert decision.effect == "deny"
        assert "危险命令" in decision.reason

    def test_bypass_allows_unresolved_shell_resource(self, tmp_path: Path) -> None:
        decision = make_checker(tmp_path, mode=PermissionMode.BYPASS).check(
            Bash(ShellDialect.BASH), {"command": 'bash "$MISSING_SCRIPT"'}
        )

        assert decision.effect == "allow"

    def test_dont_ask_denies_unresolved_shell_resource(self, tmp_path: Path) -> None:
        decision = make_checker(tmp_path, mode=PermissionMode.DONT_ASK).check(
            Bash(ShellDialect.BASH), {"command": 'bash "$MISSING_SCRIPT"'}
        )

        assert decision.effect == "deny"

    def test_bypass_allows_shell_file_outside_sandbox(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()

        decision = make_checker(project, mode=PermissionMode.BYPASS).check(
            Bash(ShellDialect.BASH), {"command": "cat ../outside.txt"}
        )

        assert decision.effect == "allow"

    def test_bypass_allows_sensitive_project_file(self, tmp_path: Path) -> None:
        sensitive = tmp_path / ".env"
        sensitive.write_text("TOKEN=not-a-real-secret", encoding="utf-8")

        decision = make_checker(tmp_path, mode=PermissionMode.BYPASS).check(
            ReadFile(), {"file_path": str(sensitive)}
        )

        assert decision.effect == "allow"

    def test_dont_ask_denies_sensitive_project_file(self, tmp_path: Path) -> None:
        sensitive = tmp_path / ".env"
        sensitive.write_text("TOKEN=not-a-real-secret", encoding="utf-8")

        decision = make_checker(tmp_path, mode=PermissionMode.DONT_ASK).check(
            ReadFile(), {"file_path": str(sensitive)}
        )

        assert decision.effect == "deny"

    def test_analysis_resolves_host_environment_without_losing_env_access(self) -> None:
        analysis = analyze_shell_command(
            'bash "$SCRIPT"',
            ShellDialect.BASH,
            environment={"SCRIPT": "scripts/check.sh"},
        )

        assert analysis.resources_complete is True
        assert ("file_read", "scripts/check.sh") in [
            (access.kind.value, access.target) for access in analysis.accesses
        ]
        assert ("env_read", "SCRIPT") in [
            (access.kind.value, access.target) for access in analysis.accesses
        ]

    @pytest.mark.skipif(
        not (
            __import__("shutil").which("pwsh")
            or __import__("shutil").which("powershell")
        ),
        reason="PowerShell parser is not installed",
    )
    def test_powershell_resolves_host_environment_script_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SCRIPT", "scripts/check.sh")

        decision = make_checker(tmp_path, dialect=ShellDialect.POWERSHELL).check(
            Bash(ShellDialect.POWERSHELL), {"command": 'bash "$env:SCRIPT"'}
        )

        assert decision.effect == "ask"

    @pytest.mark.parametrize(
        "command",
        [
            "bash ../outside/task.sh",
            "sh ../outside/task.sh",
            "python ../outside/task.py",
            "python3 ../outside/task.py",
            "node ../outside/task.js",
        ],
    )
    def test_script_interpreters_cannot_execute_outside_project(
        self, tmp_path: Path, command: str
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()

        decision = make_checker(project).check(
            Bash(ShellDialect.BASH), {"command": command}
        )

        assert decision.effect == "deny"
        assert "沙箱" in decision.reason

    def test_script_path_is_reported_as_a_file_read(self) -> None:
        analysis = analyze_shell_command("bash scripts/check.sh", ShellDialect.BASH)

        assert [(access.kind.value, access.target) for access in analysis.accesses] == [
            ("file_read", "scripts/check.sh")
        ]

    def test_unresolved_dynamic_bash_command_fails_closed(self, tmp_path: Path) -> None:
        decision = make_checker(tmp_path).check(
            Bash(ShellDialect.BASH), {"command": 'bash -c "$COMMAND"'}
        )

        assert decision.effect == "deny"
        assert "无法静态确定" in decision.reason

    def test_host_dynamic_bash_command_is_snapshotted_but_still_asks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("COMMAND", "printf safe")

        decision = make_checker(tmp_path).check(
            Bash(ShellDialect.BASH), {"command": 'bash -c "$COMMAND"'}
        )

        assert decision.effect == "ask"
        assert decision.execution_context is not None
        assert decision.execution_context.environment_dict()["COMMAND"] == "printf safe"

    @pytest.mark.parametrize(
        "mode",
        [
            PermissionMode.DEFAULT,
            PermissionMode.ACCEPT_EDITS,
            PermissionMode.CUSTOM,
            PermissionMode.DONT_ASK,
            PermissionMode.PLAN,
        ],
    )
    def test_host_dynamic_shell_command_cannot_read_outside_sandbox(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        mode: PermissionMode,
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()
        monkeypatch.setenv("COMMAND", "cat ../outside.txt")

        decision = make_checker(project, mode=mode).check(
            Bash(ShellDialect.BASH), {"command": 'bash -c "$COMMAND"'}
        )

        assert decision.effect == "deny"
        assert "沙箱" in decision.reason

    @pytest.mark.parametrize("mode", [PermissionMode.DEFAULT, PermissionMode.DONT_ASK])
    def test_static_assignment_shell_command_cannot_read_outside_sandbox(
        self, tmp_path: Path, mode: PermissionMode
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()

        decision = make_checker(project, mode=mode).check(
            Bash(ShellDialect.BASH),
            {"command": 'COMMAND="cat ../outside.txt"; bash -c "$COMMAND"'},
        )

        assert decision.effect == "deny"
        assert "沙箱" in decision.reason

    def test_bypass_can_run_nested_shell_command_outside_sandbox(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()
        monkeypatch.setenv("COMMAND", "cat ../outside.txt")

        decision = make_checker(project, mode=PermissionMode.BYPASS).check(
            Bash(ShellDialect.BASH), {"command": 'bash -c "$COMMAND"'}
        )

        assert decision.effect == "allow"

    @pytest.mark.parametrize(
        "command",
        [
            "bash -c 'cat ../outside.txt'",
            "sh -lc 'cat ../outside.txt'",
            "bash -c 'sh -c \"cat ../outside.txt\"'",
        ],
    )
    def test_literal_nested_shell_commands_report_file_resources(
        self, command: str
    ) -> None:
        analysis = analyze_shell_command(command, ShellDialect.BASH)

        assert analysis.resources_complete is True
        assert ("file_read", "../outside.txt") in [
            (access.kind.value, access.target) for access in analysis.accesses
        ]

    def test_nested_shell_environment_read_is_merged(self) -> None:
        analysis = analyze_shell_command(
            "bash -c 'printenv OPENAI_API_KEY'", ShellDialect.BASH
        )

        assert ("env_read", "OPENAI_API_KEY") in [
            (access.kind.value, access.target) for access in analysis.accesses
        ]

    @pytest.mark.skipif(
        not (
            __import__("shutil").which("pwsh")
            or __import__("shutil").which("powershell")
        ),
        reason="PowerShell parser is not installed",
    )
    def test_powershell_ast_recurses_into_bash_command_string(
        self, tmp_path: Path
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()
        command = "bash -c 'cat ../outside.txt'"

        analysis = analyze_shell_command(command, ShellDialect.POWERSHELL)
        decision = make_checker(project, dialect=ShellDialect.POWERSHELL).check(
            Bash(ShellDialect.POWERSHELL), {"command": command}
        )

        assert ("file_read", "../outside.txt") in [
            (access.kind.value, access.target) for access in analysis.accesses
        ]
        assert decision.effect == "deny"
        assert "沙箱" in decision.reason

    def test_nested_shell_recursion_limit_fails_closed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        command = 'bash -c "$COMMAND"'
        recursive_value = 'bash -c "$COMMAND"'
        monkeypatch.setenv("COMMAND", recursive_value)

        analysis = analyze_shell_command(
            command,
            ShellDialect.BASH,
            environment={"COMMAND": recursive_value},
        )
        decision = make_checker(tmp_path).check(
            Bash(ShellDialect.BASH), {"command": command}
        )

        assert analysis.resources_complete is False
        assert decision.effect == "deny"
        assert "无法静态确定" in decision.reason

    @pytest.mark.parametrize(
        "command",
        [
            "bash -c",
            "bash -c 'unterminated",
        ],
    )
    def test_invalid_nested_shell_fails_closed(
        self, tmp_path: Path, command: str
    ) -> None:
        analysis = analyze_shell_command(command, ShellDialect.BASH)
        decision = make_checker(tmp_path).check(
            Bash(ShellDialect.BASH), {"command": command}
        )

        assert analysis.resources_complete is False
        assert decision.effect == "deny"

    def test_oversized_nested_shell_fails_closed(self, tmp_path: Path) -> None:
        command = "bash -c '" + ("x" * (64 * 1024)) + "'"

        analysis = analyze_shell_command(command, ShellDialect.BASH)
        decision = make_checker(tmp_path).check(
            Bash(ShellDialect.BASH), {"command": command}
        )

        assert analysis.resources_complete is False
        assert decision.effect == "deny"

    @pytest.mark.parametrize(
        "command",
        [
            'SCRIPT=scripts/check.sh; bash "$SCRIPT"',
            'SCRIPT=scripts/check.sh; bash "${SCRIPT}"',
            "SCRIPT='scripts/check script.sh'; bash \"$SCRIPT\"",
            'TOKEN=scripts/check.sh; bash "$TOKEN"',
        ],
    )
    def test_static_assignment_resolves_dynamic_project_script_path(
        self, tmp_path: Path, command: str
    ) -> None:
        decision = make_checker(tmp_path).check(
            Bash(ShellDialect.BASH), {"command": command}
        )

        assert decision.effect == "ask"

    def test_static_assignment_reports_resolved_script_resource(self) -> None:
        analysis = analyze_shell_command(
            'SCRIPT=scripts/check.sh; bash "$SCRIPT"', ShellDialect.BASH
        )

        assert ("file_read", "scripts/check.sh") in [
            (access.kind.value, access.target) for access in analysis.accesses
        ]
        assert analysis.resources_complete is True

    def test_static_assignment_cannot_resolve_outside_script_path(
        self, tmp_path: Path
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()

        decision = make_checker(project).check(
            Bash(ShellDialect.BASH),
            {"command": 'SCRIPT=../outside/task.sh; bash "$SCRIPT"'},
        )

        assert decision.effect == "deny"
        assert "沙箱" in decision.reason

    @pytest.mark.parametrize(
        "command",
        [
            'SCRIPT=scripts/check.sh && bash "$SCRIPT"',
            "SCRIPT=scripts/check.sh; bash $SCRIPT",
            'SCRIPT=$(printf scripts/check.sh); bash "$SCRIPT"',
            'SCRIPT=scripts/check.sh; true; bash "$SCRIPT"',
            'SCRIPT=scripts/check.sh bash "$SCRIPT"',
            'SCRIPT=scripts/check.sh >assignment.log; bash "$SCRIPT"',
        ],
    )
    def test_ambiguous_script_variable_expansion_fails_closed(
        self, tmp_path: Path, command: str
    ) -> None:
        decision = make_checker(tmp_path).check(
            Bash(ShellDialect.BASH), {"command": command}
        )

        assert decision.effect == "deny"

    def test_dynamic_script_path_fails_closed(self, tmp_path: Path) -> None:
        decision = make_checker(tmp_path).check(
            Bash(ShellDialect.BASH), {"command": 'bash "$SCRIPT"'}
        )

        assert decision.effect == "deny"
        assert "静态确定" in decision.reason

    def test_bash_can_read_static_project_file(self, tmp_path: Path) -> None:
        (tmp_path / "README.md").write_text("hello", encoding="utf-8")

        decision = make_checker(tmp_path).check(
            Bash(ShellDialect.BASH), {"command": "cat README.md"}
        )

        assert decision.effect == "allow"

    def test_bash_cannot_read_outside_project(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_text("secret", encoding="utf-8")

        decision = make_checker(project).check(
            Bash(ShellDialect.BASH),
            {"command": "cat ../outside/secret.txt"},
        )

        assert decision.effect == "deny"
        assert "沙箱" in decision.reason

    def test_explicit_rule_cannot_override_shell_path_sandbox(
        self, tmp_path: Path
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()
        rules = tmp_path / "rules.yaml"
        rules.write_text('- rule: "Bash(cat *)"\n  effect: allow\n', encoding="utf-8")
        checker = make_checker(
            project,
            rule_engine=RuleEngine(project_rules_path=rules),
        )

        decision = checker.check(
            Bash(ShellDialect.BASH),
            {"command": "cat ../outside/secret.txt"},
        )

        assert decision.effect == "deny"

    def test_sensitive_project_file_via_shell_requires_confirmation(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / ".env").write_text("TOKEN=secret", encoding="utf-8")

        decision = make_checker(tmp_path).check(
            Bash(ShellDialect.BASH), {"command": "cat .env"}
        )

        assert decision.effect == "ask"
        assert "敏感" in decision.reason

    @pytest.mark.skipif(
        not (
            __import__("shutil").which("pwsh")
            or __import__("shutil").which("powershell")
        ),
        reason="PowerShell parser is not installed",
    )
    def test_powershell_static_file_uses_same_sandbox(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()

        decision = make_checker(project, dialect=ShellDialect.POWERSHELL).check(
            Bash(ShellDialect.POWERSHELL),
            {"command": "Get-Content '../outside/secret.txt'"},
        )

        assert decision.effect == "deny"
        assert "沙箱" in decision.reason

    @pytest.mark.skipif(
        not (
            __import__("shutil").which("pwsh")
            or __import__("shutil").which("powershell")
        ),
        reason="PowerShell parser is not installed",
    )
    @pytest.mark.parametrize(
        "command", ["cat '../outside/secret.txt'", "ls '../outside'"]
    )
    def test_powershell_file_aliases_use_same_sandbox(
        self, tmp_path: Path, command: str
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()

        decision = make_checker(project, dialect=ShellDialect.POWERSHELL).check(
            Bash(ShellDialect.POWERSHELL), {"command": command}
        )

        assert decision.effect == "deny"
        assert "沙箱" in decision.reason

    @pytest.mark.parametrize(
        "command",
        [
            'cat "$HOME/.ssh/id_rsa"',
            "cat ../outside/*.txt",
        ],
    )
    def test_unresolved_bash_file_paths_fail_closed(
        self, tmp_path: Path, command: str
    ) -> None:
        decision = make_checker(tmp_path).check(
            Bash(ShellDialect.BASH), {"command": command}
        )

        assert decision.effect == "deny"
        assert "静态确定" in decision.reason or "沙箱" in decision.reason

    @pytest.mark.parametrize(
        "command",
        [
            "grep -e secret ../outside/data.txt",
            "grep -f ../outside/patterns.txt README.md",
        ],
    )
    def test_grep_option_files_use_same_sandbox(
        self, tmp_path: Path, command: str
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()

        decision = make_checker(project).check(
            Bash(ShellDialect.BASH), {"command": command}
        )

        assert decision.effect == "deny"
        assert "沙箱" in decision.reason

    def test_analysis_reports_file_access(self) -> None:
        analysis = analyze_shell_command("cat README.md", ShellDialect.BASH)

        assert [(access.kind.value, access.target) for access in analysis.accesses] == [
            ("file_read", "README.md")
        ]

    @pytest.mark.parametrize(
        "command",
        [
            "comm ../outside/a.txt ../outside/b.txt",
            "uniq ../outside/data.txt",
            "cut -f 1 ../outside/data.txt",
            "test -e ../outside/secret.txt",
            "du --exclude-from=../outside/patterns.txt .",
        ],
    )
    def test_unmodelled_file_readers_are_not_auto_allowed(
        self, tmp_path: Path, command: str
    ) -> None:
        decision = make_checker(tmp_path).check(
            Bash(ShellDialect.BASH), {"command": command}
        )

        assert decision.effect == "ask"


class TestEnvironmentAuthorization:
    @pytest.mark.parametrize(
        "command",
        [
            "printenv OPENAI_API_KEY",
            "echo $ANTHROPIC_API_KEY",
        ],
    )
    def test_bash_sensitive_environment_reads_are_denied(
        self, tmp_path: Path, command: str
    ) -> None:
        decision = make_checker(tmp_path).check(
            Bash(ShellDialect.BASH), {"command": command}
        )

        assert decision.effect == "deny"
        assert "环境变量" in decision.reason

    @pytest.mark.skipif(
        not (
            __import__("shutil").which("pwsh")
            or __import__("shutil").which("powershell")
        ),
        reason="PowerShell parser is not installed",
    )
    @pytest.mark.parametrize(
        "command",
        [
            "Get-Item env:OPENAI_API_KEY",
            "Write-Output $env:ANTHROPIC_API_KEY",
        ],
    )
    def test_powershell_sensitive_environment_reads_are_denied(
        self, tmp_path: Path, command: str
    ) -> None:
        decision = make_checker(tmp_path, dialect=ShellDialect.POWERSHELL).check(
            Bash(ShellDialect.POWERSHELL), {"command": command}
        )

        assert decision.effect == "deny"
        assert "环境变量" in decision.reason

    def test_shell_child_environment_excludes_host_secrets(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
        monkeypatch.setenv("GITHUB_TOKEN", "gh-secret")

        environment = shell_environment(ShellDialect.BASH)

        assert "OPENAI_API_KEY" not in environment
        assert "GITHUB_TOKEN" not in environment
        if "PATH" in os.environ:
            assert environment["PATH"] == os.environ["PATH"]


class TestPermissionModeUpperBounds:
    def test_custom_mode_does_not_auto_allow_safe_shell(self, tmp_path: Path) -> None:
        decision = make_checker(tmp_path, mode=PermissionMode.CUSTOM).check(
            Bash(ShellDialect.BASH), {"command": "pwd"}
        )

        assert decision.effect == "ask"

    def test_plan_mode_allows_shell_proven_read_only(self, tmp_path: Path) -> None:
        decision = make_checker(tmp_path, mode=PermissionMode.PLAN).check(
            Bash(ShellDialect.BASH), {"command": "pwd"}
        )

        assert decision.effect == "allow"

    def test_plan_mode_denies_sensitive_read_without_prompt(
        self, tmp_path: Path
    ) -> None:
        sensitive = tmp_path / ".env"
        sensitive.write_text("TOKEN=secret", encoding="utf-8")

        decision = make_checker(tmp_path, mode=PermissionMode.PLAN).check(
            ReadFile(), {"file_path": str(sensitive)}
        )

        assert decision.effect == "deny"

    @pytest.mark.parametrize(
        "command",
        [
            "npm install example",
            'bash -c "$COMMAND"',
            "bash scripts/check.sh",
            "echo changed > output.txt",
        ],
    )
    def test_plan_mode_denies_shell_not_proven_read_only(
        self, tmp_path: Path, command: str
    ) -> None:
        decision = make_checker(tmp_path, mode=PermissionMode.PLAN).check(
            Bash(ShellDialect.BASH), {"command": command}
        )

        assert decision.effect == "deny"

    def test_allow_rule_cannot_override_plan_mode(self, tmp_path: Path) -> None:
        rules = tmp_path / "rules.yaml"
        rules.write_text('- rule: "Bash(*)"\n  effect: allow\n', encoding="utf-8")

        decision = make_checker(
            tmp_path,
            mode=PermissionMode.PLAN,
            rule_engine=RuleEngine(project_rules_path=rules),
        ).check(Bash(ShellDialect.BASH), {"command": "npm install example"})

        assert decision.effect == "deny"


class TestHardenedGitReadOnlyPolicy:
    def test_status_without_fsmonitor_override_is_not_auto_allowed(
        self, tmp_path: Path
    ) -> None:
        decision = make_checker(tmp_path).check(
            Bash(ShellDialect.BASH),
            {"command": "git --no-optional-locks status --short"},
        )
        assert decision.effect == "ask"

    @pytest.mark.parametrize(
        "command",
        [
            "git status",
            "git diff --stat",
            "git log -1",
        ],
    )
    def test_git_commands_with_implicit_side_effects_are_not_auto_allowed(
        self, tmp_path: Path, command: str
    ) -> None:
        decision = make_checker(tmp_path).check(
            Bash(ShellDialect.BASH), {"command": command}
        )

        assert decision.effect == "ask"

    @pytest.mark.parametrize(
        "command",
        [
            "git -c core.fsmonitor=false --no-optional-locks status --short",
            "git -c core.fsmonitor=false diff --no-ext-diff --no-textconv --stat",
            "git log --no-ext-diff --no-textconv -1",
        ],
    )
    def test_explicitly_hardened_git_queries_can_be_auto_allowed(
        self, tmp_path: Path, command: str
    ) -> None:
        decision = make_checker(tmp_path).check(
            Bash(ShellDialect.BASH), {"command": command}
        )

        assert decision.effect == "allow"
