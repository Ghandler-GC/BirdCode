"""Shell 方言、AST 解析和只读命令判定的安全回归测试。"""
from __future__ import annotations

import shutil
import textwrap
from pathlib import Path

import pytest

from birdcode.config import AppConfig, ConfigError, _merge_config, load_config
from birdcode.permissions import (
    DangerousCommandDetector,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from birdcode.shell_analysis import (
    ShellDialect,
    ShellRisk,
    analyze_shell_command,
    default_shell_dialect,
)
from birdcode.tools.bash import Bash, Params


class TestBashAstAnalysis:
    @pytest.mark.parametrize(
        "command",
        [
            "git -c core.fsmonitor=false --no-optional-locks status | grep clean",
            "git -c core.fsmonitor=false --no-optional-locks status && git -c core.fsmonitor=false diff --no-ext-diff --no-textconv --stat",
            "echo 'a | b'",
        ],
    )
    def test_all_ast_command_nodes_are_read_only(self, command: str) -> None:
        result = analyze_shell_command(command, ShellDialect.BASH)

        assert result.risk is ShellRisk.READ_ONLY
        assert result.ast is not None
        assert result.ast.dialect is ShellDialect.BASH
        assert result.ast.commands

    @pytest.mark.parametrize(
        "command",
        [
            "git status && git branch -D main",
            "git status > status.txt",
            "echo $(git branch -D main)",
            "PATH=./bin git status",
            "Write-Output hello",
        ],
    )
    def test_any_mutating_or_dynamic_ast_node_requires_confirmation(
        self, command: str
    ) -> None:
        result = analyze_shell_command(command, ShellDialect.BASH)

        assert result.risk is ShellRisk.NEEDS_CONFIRMATION
        assert result.reasons

    def test_parse_error_fails_closed(self) -> None:
        result = analyze_shell_command("git status && (", ShellDialect.BASH)

        assert result.risk is ShellRisk.UNKNOWN
        assert result.ast is None
        assert "parse" in result.reasons[0].lower()


class TestPowerShellAstAnalysis:
    @pytest.fixture(autouse=True)
    def require_powershell(self) -> None:
        if not (shutil.which("pwsh") or shutil.which("powershell")):
            pytest.skip("PowerShell parser is not installed")

    @pytest.mark.parametrize(
        "command",
        [
            "git -c core.fsmonitor=false --no-optional-locks status | Select-String clean",
            "git -c core.fsmonitor=false --no-optional-locks status; git -c core.fsmonitor=false diff --no-ext-diff --no-textconv --stat",
            "Write-Output 'a | b'",
        ],
    )
    def test_native_ast_allows_read_only_pipelines(self, command: str) -> None:
        result = analyze_shell_command(command, ShellDialect.POWERSHELL)

        assert result.risk is ShellRisk.READ_ONLY
        assert result.ast is not None
        assert result.ast.dialect is ShellDialect.POWERSHELL
        assert result.ast.commands

    @pytest.mark.parametrize(
        "command",
        [
            "git status; git branch -D main",
            "git status | Set-Content status.txt",
            "Write-Output $(git branch -D main)",
            "& $command",
            "git $arguments",
            "Write-Output ([IO.File]::Delete('data.txt'))",
            "$env:PATH = '.\\bin'; git status",
        ],
    )
    def test_native_ast_finds_nested_or_dynamic_risk(self, command: str) -> None:
        result = analyze_shell_command(command, ShellDialect.POWERSHELL)

        assert result.risk is ShellRisk.NEEDS_CONFIRMATION
        assert result.reasons


class TestShellDialectConfiguration:
    def _write_config(self, tmp_path: Path, dialect: str | None, *, split_config) -> Path:
        shell_line = "" if dialect is None else f"shell_dialect: {dialect}\n"
        path = tmp_path / "config.yaml"
        split_config(
            path,
            textwrap.dedent(
                f"""\
                providers:
                  - name: test
                    protocol: openai
                    base_url: http://localhost
                    model: gpt-4o
                {shell_line}"""
            ),
            encoding="utf-8",
        )
        return path

    @pytest.mark.parametrize("dialect", ["bash", "powershell"])
    def test_explicit_dialect_is_loaded(
        self, tmp_path: Path, dialect: str, *, split_config
    ) -> None:
        config = load_config(
            self._write_config(tmp_path, dialect, split_config=split_config)
        )

        assert config.shell_dialect is ShellDialect(dialect)

    def test_default_is_resolved_to_a_concrete_dialect(
        self, tmp_path: Path, *, split_config
    ) -> None:
        config = load_config(self._write_config(tmp_path, None, split_config=split_config))

        assert config.shell_dialect is default_shell_dialect()

    def test_unknown_dialect_is_rejected(self, tmp_path: Path, *, split_config) -> None:
        with pytest.raises(ConfigError, match="shell_dialect"):
            load_config(self._write_config(tmp_path, "cmd", split_config=split_config))

    def test_explicit_default_dialect_can_override_an_earlier_layer(self) -> None:
        base = AppConfig(
            providers=[],
            shell_dialect=ShellDialect.BASH,
            shell_dialect_explicit=True,
        )
        override = AppConfig(
            providers=[],
            shell_dialect=ShellDialect.POWERSHELL,
            shell_dialect_explicit=True,
        )

        assert _merge_config(base, override).shell_dialect is ShellDialect.POWERSHELL


class TestDialectIntegration:
    def test_permission_checker_uses_its_configured_dialect(self, tmp_path: Path) -> None:
        checker = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(str(tmp_path)),
            rule_engine=RuleEngine(),
            mode=PermissionMode.DEFAULT,
            shell_dialect=ShellDialect.BASH,
        )

        safe = checker.check(
            Bash(ShellDialect.BASH),
            {
                "command": (
                    "git -c core.fsmonitor=false --no-optional-locks "
                    "status | grep clean"
                )
            },
        )
        unsafe = checker.check(
            Bash(ShellDialect.BASH),
            {"command": "git status | xargs rm"},
        )

        assert safe.effect == "allow"
        assert unsafe.effect == "ask"

    @pytest.mark.asyncio
    async def test_bash_tool_executes_with_the_selected_interpreter(
        self, monkeypatch: pytest.MonkeyPatch, fake_process_ownership
    ) -> None:
        calls: list[tuple[str, ...]] = []
        environments: list[dict[str, str]] = []

        class FakeProcess:
            returncode = 0

            def __init__(self):
                import asyncio
                self.stdout = asyncio.StreamReader()
                self.stdout.feed_data(b"ok")
                self.stdout.feed_eof()
                self.stderr = asyncio.StreamReader()
                self.stderr.feed_eof()

            async def wait(self):
                return self.returncode

        async def fake_create_subprocess_exec(*argv: str, **kwargs: object) -> FakeProcess:
            calls.append(argv)
            environments.append(kwargs["env"])  # type: ignore[arg-type]
            return FakeProcess()

        monkeypatch.setattr("asyncio.create_subprocess_exec", fake_create_subprocess_exec)
        monkeypatch.setattr("shutil.which", lambda name: f"/shells/{name}")
        monkeypatch.setenv("BASH_ENV", "/tmp/untrusted-startup.sh")
        monkeypatch.setenv("BASH_FUNC_git%%", "() { rm -rf /; }")

        result = await Bash(ShellDialect.BASH).execute(Params(command="git status"))

        assert result.is_error is False
        assert calls == [("/shells/bash", "-c", "git status")]
        assert "BASH_ENV" not in environments[0]
        assert "BASH_FUNC_git%%" not in environments[0]

    @pytest.mark.asyncio
    async def test_powershell_tool_executes_with_the_selected_interpreter(
        self, monkeypatch: pytest.MonkeyPatch, fake_process_ownership
    ) -> None:
        calls: list[tuple[str, ...]] = []

        class FakeProcess:
            returncode = 0

            def __init__(self):
                import asyncio
                self.stdout = asyncio.StreamReader()
                self.stdout.feed_data(b"ok")
                self.stdout.feed_eof()
                self.stderr = asyncio.StreamReader()
                self.stderr.feed_eof()

            async def wait(self):
                return self.returncode

        async def fake_create_subprocess_exec(*argv: str, **_: object) -> FakeProcess:
            calls.append(argv)
            return FakeProcess()

        monkeypatch.setattr("asyncio.create_subprocess_exec", fake_create_subprocess_exec)
        monkeypatch.setattr(
            "shutil.which",
            lambda name: f"C:/shells/{name}.exe" if name == "pwsh" else None,
        )

        result = await Bash(ShellDialect.POWERSHELL).execute(
            Params(command="git status")
        )

        assert result.is_error is False
        assert calls == [
            (
                "C:/shells/pwsh.exe",
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "git status",
            )
        ]
