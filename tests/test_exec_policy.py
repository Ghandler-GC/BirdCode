"""结构化 Shell exec policy：token 前缀、决策和可执行文件约束。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import birdcode.permissions.rules as rules_module
from birdcode.permissions import (
    DangerousCommandDetector,
    HostExecutable,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    PrefixRule,
    RuleEngine,
    build_shell_prefix_rule,
    parse_exec_policy,
)
from birdcode.shell_analysis import ShellDialect
from birdcode.tools.bash import Bash


def make_checker(project: Path, rules_dir: Path) -> PermissionChecker:
    return PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(project)),
        rule_engine=RuleEngine(
            project_rules_path=rules_dir.parent / "permissions.yaml"
        ),
        mode=PermissionMode.DEFAULT,
        shell_dialect=ShellDialect.BASH,
    )


def write_rules(rules_dir: Path, source: str) -> Path:
    rules_dir.mkdir(parents=True, exist_ok=True)
    target = rules_dir / "policy.rules"
    target.write_text(source, encoding="utf-8")
    return target


class TestStructuredExecPolicy:
    def test_allow_prompt_and_forbidden_decisions(self, tmp_path: Path) -> None:
        rules_dir = tmp_path / ".birdcode" / "rules"
        write_rules(
            rules_dir,
            """
prefix_rule(pattern=["mew", "--version"], decision="allow")
prefix_rule(pattern=["mew", "inspect"], decision="prompt")
prefix_rule(pattern=["mew", "destroy"], decision="forbidden")
""",
        )
        checker = make_checker(tmp_path, rules_dir)

        allowed = checker.check(Bash(ShellDialect.BASH), {"command": "mew --version"})
        prompted = checker.check(Bash(ShellDialect.BASH), {"command": "mew inspect"})
        forbidden = checker.check(Bash(ShellDialect.BASH), {"command": "mew destroy"})

        assert allowed.effect == "allow"
        assert prompted.effect == "ask"
        assert forbidden.effect == "deny"

    @pytest.mark.parametrize(
        ("command", "expected"),
        [
            ("mew --version", "allow"),
            ('mew "--version"', "allow"),
            ("mew --version --json", "allow"),
            ("mew --version-extra", "ask"),
            ("mew --version && echo changed", "ask"),
            ("mew --version | echo changed", "ask"),
            ("mew --version > output.txt", "ask"),
            ('mew "$FLAG"', "ask"),
        ],
    )
    def test_prefix_matches_tokens_only_for_one_static_command(
        self, tmp_path: Path, command: str, expected: str
    ) -> None:
        rules_dir = tmp_path / ".birdcode" / "rules"
        write_rules(
            rules_dir,
            'prefix_rule(pattern=["mew", "--version"], decision="allow")\n',
        )

        decision = make_checker(tmp_path, rules_dir).check(
            Bash(ShellDialect.BASH), {"command": command}
        )

        assert decision.effect == expected

    @pytest.mark.parametrize(
        "command",
        [
            "bash -c 'mew --version > output.txt'",
            "bash -c 'mew --version && echo changed'",
            "bash -c 'mew --version | tee output.txt'",
        ],
    )
    def test_prefix_allow_rejects_complex_inline_shell(
        self, tmp_path: Path, command: str
    ) -> None:
        rules_dir = tmp_path / ".birdcode" / "rules"
        write_rules(
            rules_dir,
            'prefix_rule(pattern=["bash"], decision="allow")\n',
        )

        decision = make_checker(tmp_path, rules_dir).check(
            Bash(ShellDialect.BASH), {"command": command}
        )

        assert decision.effect == "ask"

    @pytest.mark.parametrize(
        ("decision_name", "expected"),
        [("prompt", "ask"), ("forbidden", "deny")],
    )
    def test_prefix_prompt_and_forbidden_keep_top_level_matching(
        self, tmp_path: Path, decision_name: str, expected: str
    ) -> None:
        rules_dir = tmp_path / ".birdcode" / "rules"
        write_rules(
            rules_dir,
            f'prefix_rule(pattern=["bash"], decision="{decision_name}")\n',
        )

        decision = make_checker(tmp_path, rules_dir).check(
            Bash(ShellDialect.BASH),
            {"command": "bash -c 'mew --version > output.txt'"},
        )

        assert decision.effect == expected

    def test_host_executable_restricts_resolved_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        allowed_dir = tmp_path / "approved"
        denied_dir = tmp_path / "other"
        allowed_dir.mkdir()
        denied_dir.mkdir()
        allowed_executable = allowed_dir / "mew.exe"
        denied_executable = denied_dir / "mew.exe"
        allowed_executable.write_text("placeholder", encoding="utf-8")
        denied_executable.write_text("placeholder", encoding="utf-8")
        rules_dir = tmp_path / ".birdcode" / "rules"
        write_rules(
            rules_dir,
            f"""
prefix_rule(
    pattern=["mew", "--version"],
    decision="allow",
    host_executable=host_executable("mew", paths=[{str(allowed_dir)!r}]),
)
""",
        )
        checker = make_checker(tmp_path, rules_dir)
        monkeypatch.setattr(
            rules_module,
            "shutil",
            SimpleNamespace(which=lambda _name: str(allowed_executable)),
            raising=False,
        )

        allowed = checker.check(Bash(ShellDialect.BASH), {"command": "mew --version"})

        monkeypatch.setattr(
            rules_module,
            "shutil",
            SimpleNamespace(which=lambda _name: str(denied_executable)),
            raising=False,
        )
        denied = checker.check(Bash(ShellDialect.BASH), {"command": "mew --version"})

        assert allowed.effect == "allow"
        assert denied.effect == "ask"

    def test_invalid_policy_fails_closed_without_executing_python(
        self, tmp_path: Path
    ) -> None:
        marker = tmp_path / "executed.txt"
        rules_dir = tmp_path / ".birdcode" / "rules"
        write_rules(
            rules_dir,
            (
                "prefix_rule(pattern=__import__('pathlib').Path("
                f"{str(marker)!r}).write_text('bad'), decision='allow')\n"
            ),
        )

        decision = make_checker(tmp_path, rules_dir).check(
            Bash(ShellDialect.BASH), {"command": "mew --version"}
        )

        assert decision.effect == "deny"
        assert marker.exists() is False

    @pytest.mark.parametrize(
        "source",
        [
            "assignment = 1",
            "other_rule()",
            "prefix_rule(['mew'], decision='allow')",
            "prefix_rule(pattern=['mew'])",
            "prefix_rule(pattern=['mew'], decision='sometimes')",
            "prefix_rule(pattern=[], decision='allow')",
            "prefix_rule(pattern=[1], decision='allow')",
            "prefix_rule(pattern=make_pattern(), decision='allow')",
            "prefix_rule(pattern=['mew'], decision='allow', extra=True)",
            "prefix_rule(pattern=['mew'], decision='allow', **{})",
            ("prefix_rule(pattern=['mew'], decision='allow', host_executable='mew')"),
            (
                "prefix_rule(pattern=['mew'], decision='allow', "
                "host_executable=other('mew', paths=['/bin']))"
            ),
            (
                "prefix_rule(pattern=['mew'], decision='allow', "
                "host_executable=host_executable())"
            ),
            (
                "prefix_rule(pattern=['mew'], decision='allow', "
                "host_executable=host_executable('mew', name='mew', "
                "paths=['/bin']))"
            ),
            (
                "prefix_rule(pattern=['mew'], decision='allow', "
                "host_executable=host_executable('mew', paths=['relative']))"
            ),
        ],
    )
    def test_invalid_dsl_shapes_are_rejected(self, source: str) -> None:
        with pytest.raises(ValueError):
            parse_exec_policy(source)

    def test_complex_command_cannot_be_persisted_as_prefix(self) -> None:
        rule = build_shell_prefix_rule(
            "mew --version && echo changed", ShellDialect.BASH
        )

        assert rule is None

    @pytest.mark.parametrize(
        "command",
        [
            "bash -c 'mew --version > output.txt'",
            "bash -c 'mew --version && echo changed'",
            "bash -c 'mew --version | tee output.txt'",
        ],
    )
    def test_complex_inline_shell_cannot_be_persisted_as_prefix(
        self, command: str
    ) -> None:
        assert build_shell_prefix_rule(command, ShellDialect.BASH) is None

    def test_static_inline_shell_can_be_persisted_as_prefix(self) -> None:
        rule = build_shell_prefix_rule(
            "bash -c 'mew --version'", ShellDialect.BASH
        )

        # "Always allow" covers the approved command only, so the rule is exact.
        assert rule == PrefixRule(
            ("bash", "-c", "mew --version"), "allow", exact=True
        )

    def test_host_executable_accepts_exact_file_and_rejects_missing_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        executable = tmp_path / "mew.exe"
        executable.write_text("placeholder", encoding="utf-8")
        constraint = HostExecutable("mew", (str(executable),))
        monkeypatch.setattr(
            rules_module,
            "shutil",
            SimpleNamespace(which=lambda _name: None),
        )

        assert constraint.matches(str(executable)) is True
        assert constraint.matches("other") is False
        assert constraint.matches("mew") is False

    def test_local_prefix_rule_is_deduplicated_and_cleared(
        self, tmp_path: Path
    ) -> None:
        local_yaml = tmp_path / ".birdcode" / "permissions.local.yaml"
        engine = RuleEngine(local_rules_path=local_yaml)
        rule = PrefixRule(("mew", "--version"), "allow")

        assert engine.append_local_prefix_rule(rule) is True
        assert engine.append_local_prefix_rule(rule) is True
        auto_rules = tmp_path / ".birdcode" / "rules" / "auto.rules"
        assert auto_rules.read_text(encoding="utf-8").count("prefix_rule(") == 1
        assert engine.clear_local_rules() is True
        assert auto_rules.read_text(encoding="utf-8") == ""

    def test_malformed_auto_rule_is_not_overwritten(self, tmp_path: Path) -> None:
        local_yaml = tmp_path / ".birdcode" / "permissions.local.yaml"
        auto_rules = tmp_path / ".birdcode" / "rules" / "auto.rules"
        auto_rules.parent.mkdir(parents=True)
        auto_rules.write_text("not valid policy", encoding="utf-8")
        engine = RuleEngine(local_rules_path=local_yaml)

        appended = engine.append_local_prefix_rule(
            PrefixRule(("mew", "--version"), "allow")
        )

        assert appended is False
        assert auto_rules.read_text(encoding="utf-8") == "not valid policy"

    def test_engine_without_local_path_cannot_persist_prefix(self) -> None:
        assert (
            RuleEngine().append_local_prefix_rule(PrefixRule(("mew",), "allow"))
            is False
        )


class TestExecPolicyCompatibility:
    def test_unknown_command_still_asks_without_policy(self, tmp_path: Path) -> None:
        checker = make_checker(tmp_path, tmp_path / ".birdcode" / "rules")

        decision = checker.check(Bash(ShellDialect.BASH), {"command": "mew --version"})

        assert decision.effect == "ask"

    def test_legacy_yaml_rule_still_works(self, tmp_path: Path) -> None:
        legacy = tmp_path / ".birdcode" / "permissions.yaml"
        legacy.parent.mkdir(parents=True)
        legacy.write_text('- rule: "Bash(mew *)"\n  effect: allow\n', encoding="utf-8")
        checker = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(str(tmp_path)),
            rule_engine=RuleEngine(project_rules_path=legacy),
            mode=PermissionMode.DEFAULT,
            shell_dialect=ShellDialect.BASH,
        )

        decision = checker.check(Bash(ShellDialect.BASH), {"command": "mew --version"})

        assert decision.effect == "allow"

    @pytest.mark.parametrize(
        ("command", "expected"),
        [
            ("mew --version > output.txt", "ask"),
            ("mew --version && echo changed", "ask"),
        ],
    )
    def test_legacy_yaml_allow_does_not_authorize_complex_shell(
        self, tmp_path: Path, command: str, expected: str
    ) -> None:
        legacy = tmp_path / ".birdcode" / "permissions.yaml"
        legacy.parent.mkdir(parents=True)
        legacy.write_text('- rule: "Bash(mew *)"\n  effect: allow\n', encoding="utf-8")
        checker = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(str(tmp_path)),
            rule_engine=RuleEngine(project_rules_path=legacy),
            mode=PermissionMode.DEFAULT,
            shell_dialect=ShellDialect.BASH,
        )

        decision = checker.check(Bash(ShellDialect.BASH), {"command": command})

        assert decision.effect == expected

    def test_legacy_yaml_deny_still_matches_complex_shell_text(
        self, tmp_path: Path
    ) -> None:
        legacy = tmp_path / ".birdcode" / "permissions.yaml"
        legacy.parent.mkdir(parents=True)
        legacy.write_text('- rule: "Bash(mew *)"\n  effect: deny\n', encoding="utf-8")
        checker = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(str(tmp_path)),
            rule_engine=RuleEngine(project_rules_path=legacy),
            mode=PermissionMode.DEFAULT,
            shell_dialect=ShellDialect.BASH,
        )

        decision = checker.check(
            Bash(ShellDialect.BASH), {"command": "mew --version > output.txt"}
        )

        assert decision.effect == "deny"

    @pytest.mark.parametrize(
        "command",
        [
            "bash -c 'mew --version > output.txt'",
            "bash -c 'mew --version && echo changed'",
            "bash -c 'mew --version | tee output.txt'",
        ],
    )
    def test_legacy_yaml_allow_does_not_authorize_complex_inline_shell(
        self, tmp_path: Path, command: str
    ) -> None:
        legacy = tmp_path / ".birdcode" / "permissions.yaml"
        legacy.parent.mkdir(parents=True)
        legacy.write_text('- rule: "Bash(bash *)"\n  effect: allow\n', encoding="utf-8")
        checker = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(str(tmp_path)),
            rule_engine=RuleEngine(project_rules_path=legacy),
            mode=PermissionMode.DEFAULT,
            shell_dialect=ShellDialect.BASH,
        )

        decision = checker.check(Bash(ShellDialect.BASH), {"command": command})

        assert decision.effect == "ask"

    def test_legacy_yaml_allow_keeps_static_inline_shell_compatibility(
        self, tmp_path: Path
    ) -> None:
        legacy = tmp_path / ".birdcode" / "permissions.yaml"
        legacy.parent.mkdir(parents=True)
        legacy.write_text('- rule: "Bash(bash *)"\n  effect: allow\n', encoding="utf-8")
        checker = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(str(tmp_path)),
            rule_engine=RuleEngine(project_rules_path=legacy),
            mode=PermissionMode.DEFAULT,
            shell_dialect=ShellDialect.BASH,
        )

        decision = checker.check(
            Bash(ShellDialect.BASH), {"command": "bash -c 'mew --version'"}
        )

        assert decision.effect == "allow"


class TestExecPolicyHardBoundaries:
    @pytest.mark.parametrize(
        ("command", "mode", "reason"),
        [
            ("cat ../outside.txt", PermissionMode.DEFAULT, "沙箱"),
            ("rm -rf /", PermissionMode.DEFAULT, "危险命令"),
            ("mew --version", PermissionMode.PLAN, "Plan mode"),
        ],
    )
    def test_allow_prefix_cannot_bypass_hard_boundary(
        self,
        tmp_path: Path,
        command: str,
        mode: PermissionMode,
        reason: str,
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()
        tokens = command.split()
        rules_dir = project / ".birdcode" / "rules"
        write_rules(
            rules_dir,
            f"prefix_rule(pattern={tokens!r}, decision='allow')\n",
        )
        checker = make_checker(project, rules_dir)
        checker.mode = mode

        decision = checker.check(Bash(ShellDialect.BASH), {"command": command})

        assert decision.effect == "deny"
        assert reason in decision.reason

    @pytest.mark.parametrize("mode", [PermissionMode.DONT_ASK, PermissionMode.PLAN])
    def test_prompt_rule_becomes_deny_in_noninteractive_mode(
        self, tmp_path: Path, mode: PermissionMode
    ) -> None:
        rules_dir = tmp_path / ".birdcode" / "rules"
        write_rules(
            rules_dir,
            'prefix_rule(pattern=["mew", "inspect"], decision="prompt")\n',
        )
        checker = make_checker(tmp_path, rules_dir)
        checker.mode = mode

        decision = checker.check(Bash(ShellDialect.BASH), {"command": "mew inspect"})

        assert decision.effect == "deny"


def write_local_rules(project: Path, source: str) -> None:
    auto_rules = project / ".birdcode" / "rules" / "auto.rules"
    auto_rules.parent.mkdir(parents=True, exist_ok=True)
    auto_rules.write_text(source, encoding="utf-8")


def make_layered_checker(project: Path) -> PermissionChecker:
    return PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(project)),
        rule_engine=RuleEngine(
            project_rules_path=project / ".birdcode" / "permissions.yaml",
            local_rules_path=project / ".birdcode" / "permissions.local.yaml",
        ),
        mode=PermissionMode.DEFAULT,
        shell_dialect=ShellDialect.BASH,
    )


class TestRestrictiveRulesInsideCompositeCommands:
    """forbidden/prompt 规则按每条子命令单独执行时的结论取最严格结果。"""

    @pytest.mark.parametrize(
        "command",
        [
            "git status && git push",
            "git push; echo done",
            "git status || git push origin main",
            "echo start | git push",
            "cd repo && git push > push.log",
            "FOO=1 git push",
            "if true; then git push; fi",
            "for remote in a b; do git push; done",
            "echo $(git push)",
            'git push origin "$(git branch --show-current)"',
            "bash -c 'git push'",
            "bash -c 'git status && git push'",
            "sh -c \"bash -c 'git push'\"",
            "env git push",
            "env GIT_TRACE=1 git push --force",
            "command git push",
            "sudo -u root git push",
            "env bash -c 'git push'",
            "/usr/bin/git push",
            "./bin/git push",
        ],
    )
    def test_forbidden_rule_denies_nested_or_wrapped_command(
        self, tmp_path: Path, command: str
    ) -> None:
        rules_dir = tmp_path / ".birdcode" / "rules"
        write_rules(
            rules_dir,
            'prefix_rule(pattern=["git", "push"], decision="forbidden")\n',
        )

        decision = make_checker(tmp_path, rules_dir).check(
            Bash(ShellDialect.BASH), {"command": command}
        )

        assert decision.effect == "deny"
        assert decision.reason == "权限规则拒绝"

    @pytest.mark.parametrize(
        "command",
        [
            "git status && echo push",
            "echo git push",
            "git pushx",
            "git -C repo status && git pull",
            '"$GIT" push',
            "bash -c 'echo git push'",
        ],
    )
    def test_forbidden_rule_does_not_match_other_commands(
        self, tmp_path: Path, command: str
    ) -> None:
        rules_dir = tmp_path / ".birdcode" / "rules"
        baseline = make_checker(tmp_path, rules_dir).check(
            Bash(ShellDialect.BASH), {"command": command}
        )
        write_rules(
            rules_dir,
            'prefix_rule(pattern=["git", "push"], decision="forbidden")\n',
        )

        decision = make_checker(tmp_path, rules_dir).check(
            Bash(ShellDialect.BASH), {"command": command}
        )

        assert (decision.effect, decision.reason) == (
            baseline.effect,
            baseline.reason,
        )

    @pytest.mark.parametrize("command", ["ls && pwd", "pwd; ls -la", "bash -c 'ls'"])
    def test_prompt_rule_stops_read_only_fast_path_inside_composite(
        self, tmp_path: Path, command: str
    ) -> None:
        rules_dir = tmp_path / ".birdcode" / "rules"
        write_rules(rules_dir, 'prefix_rule(pattern=["ls"], decision="prompt")\n')
        checker = make_checker(tmp_path, rules_dir)

        decision = checker.check(Bash(ShellDialect.BASH), {"command": command})

        assert decision.effect == "ask"
        assert decision.reason == "权限规则要求确认"

    def test_forbidden_wins_over_prompt_across_subcommands(
        self, tmp_path: Path
    ) -> None:
        rules_dir = tmp_path / ".birdcode" / "rules"
        write_rules(
            rules_dir,
            """
prefix_rule(pattern=["git", "status"], decision="prompt")
prefix_rule(pattern=["git", "push"], decision="forbidden")
""",
        )

        decision = make_checker(tmp_path, rules_dir).check(
            Bash(ShellDialect.BASH), {"command": "git status && git push"}
        )

        assert decision.effect == "deny"

    def test_allow_on_wrapper_does_not_authorize_forbidden_wrapped_command(
        self, tmp_path: Path
    ) -> None:
        rules_dir = tmp_path / ".birdcode" / "rules"
        write_rules(
            rules_dir,
            """
prefix_rule(pattern=["env"], decision="allow")
prefix_rule(pattern=["bash"], decision="allow")
prefix_rule(pattern=["git", "push"], decision="forbidden")
""",
        )
        checker = make_checker(tmp_path, rules_dir)

        wrapped = checker.check(Bash(ShellDialect.BASH), {"command": "env git push"})
        nested = checker.check(
            Bash(ShellDialect.BASH), {"command": "bash -c 'git push'"}
        )

        assert wrapped.effect == "deny"
        assert nested.effect == "deny"

    def test_allow_rules_still_only_authorize_one_static_command(
        self, tmp_path: Path
    ) -> None:
        # A non-destructive command: allow rules no longer clear `git push`.
        rules_dir = tmp_path / ".birdcode" / "rules"
        write_rules(
            rules_dir,
            """
prefix_rule(pattern=["git", "fetch"], decision="allow")
prefix_rule(pattern=["git", "status"], decision="allow")
""",
        )
        checker = make_checker(tmp_path, rules_dir)

        single = checker.check(Bash(ShellDialect.BASH), {"command": "git fetch"})
        composite = checker.check(
            Bash(ShellDialect.BASH), {"command": "git status && git fetch"}
        )

        assert single.effect == "allow"
        assert composite.effect == "ask"

    def test_local_allow_keeps_precedence_over_project_forbidden(
        self, tmp_path: Path
    ) -> None:
        # A non-destructive command: allow rules no longer clear `git push`.
        write_rules(
            tmp_path / ".birdcode" / "rules",
            'prefix_rule(pattern=["git", "fetch"], decision="forbidden")\n',
        )
        write_local_rules(
            tmp_path,
            'prefix_rule(pattern=["git", "fetch"], decision="allow")\n',
        )
        checker = make_layered_checker(tmp_path)

        single = checker.check(Bash(ShellDialect.BASH), {"command": "git fetch"})
        composite = checker.check(
            Bash(ShellDialect.BASH), {"command": "git status && git fetch"}
        )

        assert single.effect == "allow"
        assert composite.effect == "ask"

    def test_local_forbidden_overrides_project_allow_inside_composite(
        self, tmp_path: Path
    ) -> None:
        write_rules(
            tmp_path / ".birdcode" / "rules",
            'prefix_rule(pattern=["git", "push"], decision="allow")\n',
        )
        write_local_rules(
            tmp_path,
            'prefix_rule(pattern=["git", "push"], decision="forbidden")\n',
        )

        decision = make_layered_checker(tmp_path).check(
            Bash(ShellDialect.BASH), {"command": "git status && git push"}
        )

        assert decision.effect == "deny"

    def test_host_executable_constraint_applies_to_forbidden_subcommand(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        approved = tmp_path / "approved"
        approved.mkdir()
        restricted = approved / "mew"
        restricted.write_text("placeholder", encoding="utf-8")
        other = tmp_path / "other-mew"
        other.write_text("placeholder", encoding="utf-8")
        rules_dir = tmp_path / ".birdcode" / "rules"
        write_rules(
            rules_dir,
            f"""
prefix_rule(
    pattern=["mew", "destroy"],
    decision="forbidden",
    host_executable=host_executable("mew", paths=[{str(approved)!r}]),
)
""",
        )
        checker = make_checker(tmp_path, rules_dir)

        monkeypatch.setattr(
            rules_module,
            "shutil",
            SimpleNamespace(which=lambda _name: str(restricted)),
            raising=False,
        )
        matching = checker.check(
            Bash(ShellDialect.BASH), {"command": "echo hi && mew destroy"}
        )
        monkeypatch.setattr(
            rules_module,
            "shutil",
            SimpleNamespace(which=lambda _name: str(other)),
            raising=False,
        )
        other_binary = checker.check(
            Bash(ShellDialect.BASH), {"command": "echo hi && mew destroy"}
        )

        assert matching.effect == "deny"
        assert other_binary.effect == "ask"

    def test_legacy_yaml_deny_applies_to_each_subcommand(
        self, tmp_path: Path
    ) -> None:
        legacy = tmp_path / ".birdcode" / "permissions.yaml"
        legacy.parent.mkdir(parents=True)
        legacy.write_text(
            '- rule: "Bash(git push*)"\n  effect: deny\n', encoding="utf-8"
        )
        checker = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(str(tmp_path)),
            rule_engine=RuleEngine(project_rules_path=legacy),
            mode=PermissionMode.DEFAULT,
            shell_dialect=ShellDialect.BASH,
        )

        composite = checker.check(
            Bash(ShellDialect.BASH), {"command": "git status && git push origin"}
        )
        wrapped = checker.check(
            Bash(ShellDialect.BASH), {"command": "env bash -c 'git push'"}
        )

        assert composite.effect == "deny"
        assert wrapped.effect == "deny"

    @pytest.mark.parametrize(
        "command",
        ["/bin/rm a.txt", "rm\ta.txt", "ls && /usr/bin/rm -f a.txt", "env rm a.txt"],
    )
    def test_legacy_yaml_deny_matches_normalized_program_and_spacing(
        self, tmp_path: Path, command: str
    ) -> None:
        legacy = tmp_path / ".birdcode" / "permissions.yaml"
        legacy.parent.mkdir(parents=True)
        legacy.write_text('- rule: "Bash(rm *)"\n  effect: deny\n', encoding="utf-8")
        checker = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(str(tmp_path)),
            rule_engine=RuleEngine(project_rules_path=legacy),
            mode=PermissionMode.DEFAULT,
            shell_dialect=ShellDialect.BASH,
        )

        decision = checker.check(Bash(ShellDialect.BASH), {"command": command})

        assert decision.effect == "deny"

    def test_legacy_yaml_allow_still_requires_the_original_text(
        self, tmp_path: Path
    ) -> None:
        legacy = tmp_path / ".birdcode" / "permissions.yaml"
        legacy.parent.mkdir(parents=True)
        legacy.write_text('- rule: "Bash(mew *)"\n  effect: allow\n', encoding="utf-8")
        checker = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(str(tmp_path)),
            rule_engine=RuleEngine(project_rules_path=legacy),
            mode=PermissionMode.DEFAULT,
            shell_dialect=ShellDialect.BASH,
        )

        decision = checker.check(
            Bash(ShellDialect.BASH), {"command": "./bin/mew --version"}
        )

        assert decision.effect == "ask"
