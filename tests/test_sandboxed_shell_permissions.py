"""Shell 命令在强制系统沙箱内默认执行（路线 B）的权限与沙箱边界。"""

from __future__ import annotations

import shutil
import subprocess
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
)
from birdcode.sandbox.backend import UnsandboxedBackend
from birdcode.tools.bash import Bash


class EnforcedStubBackend(SandboxBackend):
    name = "stub"
    enforced = True

    def probe(self) -> BackendAvailability:
        return BackendAvailability(available=True, reason="ready")

    def build_command(self, argv, *, policy, cwd):
        return tuple(argv)


def _checker(
    tmp_path: Path,
    *,
    mode: PermissionMode = PermissionMode.DEFAULT,
    backend: SandboxBackend | None = None,
    rule_engine: RuleEngine | None = None,
    dialect: str = "bash",
):
    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=True, required=True),
        backend=backend or EnforcedStubBackend(),
    )
    manager.initialize(mode)
    checker = PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(tmp_path)),
        rule_engine=rule_engine or RuleEngine(),
        mode=mode,
        shell_dialect=dialect,
        sandbox_manager=manager,
    )
    return checker, manager


def _decide(checker: PermissionChecker, command: str, **arguments):
    return checker.check(Bash(checker.shell_dialect), {"command": command, **arguments})


@pytest.mark.parametrize(
    "command",
    [
        "git status",
        "git diff",
        "git log --oneline -5",
        "find . -name '*.py'",
        "sort README.md | uniq",
        "awk '{print $1}' README.md",
        "python3 -m pytest -q",
        "npm test",
        "sed -i 's/a/b/' README.md",
        "rm build/out.txt",
        "cat $(cat list.txt)",
        "echo hi > \"$OUT\"",
        "bash -c 'ls src'",
    ],
)
def test_enforced_sandbox_runs_ordinary_commands_without_prompt(
    tmp_path: Path, command: str
) -> None:
    checker, manager = _checker(tmp_path)
    try:
        decision = _decide(checker, command)
    finally:
        manager.close()

    assert decision.effect == "allow", decision.reason
    assert decision.reason == "在系统沙箱内执行"
    assert decision.execution_context is not None
    assert decision.execution_context.sandbox_policy is not None


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf src",
        "rm -f notes.txt",
        "find . -name '*.log' -delete",
        "find . -name '*.tmp' -exec rm -rf {} ;",
        "xargs rm -rf < list.txt",
        "sudo rm -r build",
        "git reset --hard HEAD",
        "git clean -fdx",
        "git checkout -- src/app.py",
        "git checkout .",
        "git restore src/app.py",
        "git push origin main",
        "git -C sub branch -D feature",
        "git stash drop",
        "bash -c 'rm -rf src'",
        "eval \"$CMD\"",
        "$TOOL src",
        "rm $FLAGS src",
        "sh -c \"$(cat run.txt)\"",
    ],
)
def test_enforced_sandbox_still_asks_for_destructive_workspace_operations(
    tmp_path: Path, command: str
) -> None:
    checker, manager = _checker(tmp_path)
    try:
        decision = _decide(checker, command)
    finally:
        manager.close()

    assert decision.effect == "ask", decision.reason
    assert decision.reason.startswith("需要用户确认：")


@pytest.mark.parametrize(
    "command",
    ["git clean -n", "git checkout -b topic", "git branch -d merged", "rm -i a.txt"],
)
def test_non_destructive_variants_of_destructive_programs_run(
    tmp_path: Path, command: str
) -> None:
    checker, manager = _checker(tmp_path)
    try:
        decision = _decide(checker, command)
    finally:
        manager.close()

    assert decision.effect == "allow", decision.reason


@pytest.mark.parametrize(
    ("command", "effect", "reason_part"),
    [
        ("cat ~/.ssh/id_rsa", "deny", "路径沙箱拦截"),
        ("cat ../outside.txt", "deny", "路径沙箱拦截"),
        ("echo x > .birdcode/rules/allow.yaml", "deny", "权限规则文件"),
        ("rm -rf /", "deny", ""),
    ],
)
def test_static_boundaries_still_apply_inside_enforced_sandbox(
    tmp_path: Path, command: str, effect: str, reason_part: str
) -> None:
    checker, manager = _checker(tmp_path)
    try:
        decision = _decide(checker, command)
    finally:
        manager.close()

    assert decision.effect == effect, decision.reason
    assert reason_part in decision.reason


def test_sensitive_environment_read_is_still_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    checker, manager = _checker(tmp_path)
    try:
        decision = _decide(checker, "echo $AWS_SECRET_ACCESS_KEY")
    finally:
        manager.close()

    assert decision.effect == "deny"
    assert "敏感环境变量" in decision.reason


def test_user_ask_rule_still_wins(tmp_path: Path) -> None:
    rules_dir = tmp_path / ".birdcode" / "rules"
    rules_dir.mkdir(parents=True)
    (rules_dir / "policy.rules").write_text(
        'prefix_rule(pattern=["npm"], decision="prompt")\n', encoding="utf-8"
    )
    rules = RuleEngine(project_rules_path=rules_dir.parent / "permissions.yaml")
    checker, manager = _checker(tmp_path, rule_engine=rules)
    try:
        decision = _decide(checker, "npm test")
    finally:
        manager.close()

    assert decision.effect == "ask"
    assert decision.reason == "权限规则要求确认"


def test_detached_background_still_asks(tmp_path: Path) -> None:
    checker, manager = _checker(tmp_path)
    try:
        decision = _decide(
            checker, "python3 -m http.server", execution_mode="detached_background"
        )
    finally:
        manager.close()

    assert decision.effect == "ask"


def test_accept_edits_mode_also_runs_in_sandbox(tmp_path: Path) -> None:
    checker, manager = _checker(tmp_path, mode=PermissionMode.ACCEPT_EDITS)
    try:
        decision = _decide(checker, "npm test")
    finally:
        manager.close()

    assert decision.effect == "allow"
    assert decision.reason == "在系统沙箱内执行"


@pytest.mark.parametrize(
    ("mode", "effect"),
    [(PermissionMode.PLAN, "deny"), (PermissionMode.DONT_ASK, "deny")],
)
def test_plan_and_dont_ask_keep_read_only_proof(
    tmp_path: Path, mode: PermissionMode, effect: str
) -> None:
    checker, manager = _checker(tmp_path, mode=mode)
    try:
        decision = _decide(checker, "npm test")
    finally:
        manager.close()

    assert decision.effect == effect


def test_unenforced_sandbox_keeps_strict_behaviour(tmp_path: Path) -> None:
    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=False, required=False),
        backend=UnsandboxedBackend(),
    )
    manager.initialize(PermissionMode.DEFAULT)
    checker = PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(tmp_path)),
        rule_engine=RuleEngine(),
        mode=PermissionMode.DEFAULT,
        shell_dialect="bash",
        sandbox_manager=manager,
    )
    try:
        assert manager.status.enforced is False
        assert _decide(checker, "npm test").effect == "ask"
        unresolved = _decide(checker, "cat $(cat list.txt)")
    finally:
        manager.close()

    assert unresolved.effect == "deny"
    assert "无法静态确定" in unresolved.reason


def test_without_sandbox_manager_keeps_strict_behaviour(tmp_path: Path) -> None:
    checker = PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(tmp_path)),
        rule_engine=RuleEngine(),
        mode=PermissionMode.DEFAULT,
        shell_dialect="bash",
    )

    assert _decide(checker, "npm test").effect == "ask"


def test_policy_protects_git_config_hooks_and_directory(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=True, required=True),
        backend=EnforcedStubBackend(),
    )
    try:
        manager.initialize()
        policy = manager.policy_for(PermissionMode.DEFAULT)
    finally:
        manager.close()

    git_dir = (tmp_path / ".git").resolve()
    assert git_dir / "config" in policy.protected_paths
    assert git_dir / "hooks" in policy.protected_directories
    assert git_dir in policy.git_writable_paths


def _usable_bubblewrap_config() -> SandboxConfig | None:
    if shutil.which("bwrap") is None or shutil.which("git") is None:
        return None
    for weaker in (False, True):
        if BubblewrapBackend(weaker_nested_proc=weaker).probe().available:
            return SandboxConfig(
                enabled=True, required=True, weaker_nested_proc=weaker
            )
    return None


_BWRAP_CONFIG = _usable_bubblewrap_config()


@pytest.mark.skipif(_BWRAP_CONFIG is None, reason="Bubblewrap is not usable here")
@pytest.mark.asyncio
async def test_bubblewrap_keeps_git_hooks_and_config_out_of_reach(
    tmp_path: Path,
) -> None:
    from birdcode.tools.base import ToolExecutionContext
    from birdcode.tools.bash import Params

    workspace = tmp_path / "repo"
    workspace.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    (workspace / "a.txt").write_text("a\n", encoding="utf-8")
    config_before = (workspace / ".git" / "config").read_bytes()
    assert _BWRAP_CONFIG is not None
    manager = SandboxManager(workspace, _BWRAP_CONFIG)
    try:
        manager.initialize()
        context = ToolExecutionContext.from_environment(
            {"PATH": "/usr/bin:/bin", "HOME": str(workspace)},
            working_directory=str(workspace),
            sandbox_policy=manager.policy_for(PermissionMode.DEFAULT),
        )
        bash = Bash("bash", process_executor=manager.executor)
        attack = await bash.execute_authorized(
            Params(
                command=(
                    "echo evil > .git/hooks/pre-commit; "
                    "echo '[core]' >> .git/config; "
                    "mv .git .git-moved; "
                    "git config core.hooksPath /tmp; true"
                )
            ),
            context,
        )
        commit = await bash.execute_authorized(
            Params(
                command=(
                    "git add a.txt && git -c user.email=t@e -c user.name=t "
                    "commit -qm base && git log --oneline | wc -l"
                )
            ),
            context,
        )
        (workspace / "a.txt").write_text("changed\n", encoding="utf-8")
        status = await bash.execute_authorized(
            Params(command="git status --short"), context
        )
        diff = await bash.execute_authorized(
            Params(command="git diff --stat"), context
        )
    finally:
        manager.close()

    assert not (workspace / ".git" / "hooks" / "pre-commit").exists(), attack.output
    assert (workspace / ".git" / "config").read_bytes() == config_before
    assert (workspace / ".git").is_dir()
    assert not (workspace / ".git-moved").exists()
    assert commit.is_error is False, commit.output
    assert "1" in commit.output
    assert status.is_error is False, status.output
    assert "M a.txt" in status.output
    assert diff.is_error is False, diff.output
    assert "1 file changed" in diff.output
