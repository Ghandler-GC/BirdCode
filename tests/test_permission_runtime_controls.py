from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import pytest

from birdcode.permissions import DangerousCommandDetector, PathSandbox, PermissionChecker, PermissionMode, RuleEngine
from birdcode.sandbox import SandboxConfig, SandboxManager, SandboxUnavailableError
from birdcode.sandbox.backend import UnavailableBackend
from birdcode.tools.bash import Bash
from birdcode.tools.write_file import WriteFile
from birdcode.validator import validate_config_structure


def checker(root: Path, mode=PermissionMode.DEFAULT, **kwargs):
    return PermissionChecker(
        DangerousCommandDetector(), PathSandbox(str(root)),
        RuleEngine(project_rules_path=root / ".birdcode" / "rules.yaml"), mode=mode,
        **kwargs,
    )


@pytest.mark.parametrize("mode", ["plan", "bypassPermissions", "dontAsk"])
def test_config_cannot_select_startup_permission_mode(mode):
    assert validate_config_structure({"permission_mode": mode})["permission_mode"] == "default"


def test_config_cannot_disable_or_make_sandbox_optional():
    assert validate_config_structure({"sandbox": {"enabled": False, "required": False}})["sandbox"] == {
        "enabled": True, "required": True, "network_access": False,
        "weaker_nested_proc": False,
    }


def test_missing_sandbox_requires_explicit_runtime_consent(tmp_path):
    manager = SandboxManager(tmp_path, backend=UnavailableBackend("stub", "missing"))
    try:
        with pytest.raises(SandboxUnavailableError):
            manager.initialize()
        manager.allow_unsandboxed()
        status = manager.initialize()
        assert status.enforced is False
        assert manager.policy_for(PermissionMode.DEFAULT).mode.value == "workspace-write"
    finally:
        manager.close()


def test_new_rules_name_reads_legacy_and_writes_new_file(tmp_path):
    control = tmp_path / ".birdcode"
    control.mkdir()
    legacy = control / "permissions.local.yaml"
    legacy.write_text("- rule: WriteFile(*)\n  effect: deny\n")
    engine = RuleEngine(local_rules_path=control / "rules.local.yaml")
    assert engine.evaluate("WriteFile", "a.txt") == "deny"
    from birdcode.permissions.rules import parse_rule
    assert engine.append_local_rule(parse_rule("ReadFile(*)", "allow"))
    assert (control / "rules.local.yaml").exists()
    assert engine.evaluate("WriteFile", "a.txt") == "deny"
    assert engine.evaluate("ReadFile", "a.txt") == "allow"


def test_reset_clears_legacy_rules_without_falling_back(tmp_path):
    control = tmp_path / ".birdcode"
    control.mkdir()
    (control / "permissions.local.yaml").write_text("- rule: ReadFile(*)\n  effect: allow\n")
    engine = RuleEngine(local_rules_path=control / "rules.local.yaml")
    assert engine.clear_local_rules()
    assert (control / "rules.local.yaml").exists()
    assert engine.evaluate("ReadFile", "a.txt") is None


def test_changed_permission_rules_require_new_startup_trust(tmp_path):
    from birdcode.project_trust import ProjectTrustStore, UntrustedProjectError, ensure_project_trusted
    root = tmp_path / "project"
    control = root / ".birdcode"
    control.mkdir(parents=True)
    path = control / "rules.yaml"
    path.write_text("[]")
    store = ProjectTrustStore(tmp_path / "trust.json")
    store.trust(root)
    assert store.is_trusted(root)
    path.write_text("- rule: WriteFile(*)\n  effect: allow\n")
    assert not store.is_trusted(root)
    with pytest.raises(UntrustedProjectError):
        ensure_project_trusted(root, store=store, input_fn=lambda _: "n", output_fn=lambda _: None)
    assert ensure_project_trusted(root, store=store, input_fn=lambda _: "y", output_fn=lambda _: None)
    assert store.is_trusted(root)


@pytest.mark.parametrize("filename", ["rules.yaml", "rules.local.yaml", "permissions.yaml"])
def test_rules_writes_require_full_access(tmp_path, filename):
    args = {"file_path": f".birdcode/{filename}", "content": "[]"}
    assert checker(tmp_path).check(WriteFile(), args).effect == "deny"
    assert checker(tmp_path, PermissionMode.BYPASS).check(WriteFile(), args).effect == "allow"
    command = {"command": f"echo '[]' > .birdcode/{filename}"}
    assert checker(tmp_path).check(Bash(), command).effect == "deny"
    assert checker(tmp_path, PermissionMode.BYPASS).check(Bash(), command).effect == "allow"


def test_child_mode_is_capped_after_parent_lowers_permissions(tmp_path):
    parent = checker(tmp_path, PermissionMode.BYPASS)
    child = checker(tmp_path, PermissionMode.BYPASS, parent_checker=parent)
    parent.mode = PermissionMode.PLAN
    assert child.mode is PermissionMode.PLAN
    assert child.check(WriteFile(), {"file_path": "a.txt", "content": "a"}).effect == "deny"
    assert child.derive().mode is PermissionMode.PLAN


def test_child_cannot_switch_above_parent(tmp_path):
    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
    parent = checker(tmp_path)
    child = checker(tmp_path, parent_checker=parent)
    agent = object.__new__(LangChainRuntimeAgent)
    agent.permission_checker = child
    agent.permission_mode = PermissionMode.DEFAULT
    agent.hook_engine = None
    agent.execution_boundary_changed = None
    agent.work_dir = str(tmp_path)
    with pytest.raises(ValueError, match="父|parent"):
        agent.set_permission_mode(PermissionMode.BYPASS)
    assert agent.permission_mode is PermissionMode.DEFAULT


@pytest.mark.parametrize("parent_mode", list(PermissionMode))
@pytest.mark.parametrize("requested_mode", list(PermissionMode))
def test_child_creation_is_never_wider_than_parent(tmp_path, parent_mode, requested_mode):
    from birdcode.permissions.child_policy import permission_mode_widens
    parent = checker(tmp_path, parent_mode)
    child = checker(tmp_path, requested_mode, parent_checker=parent)
    assert not permission_mode_widens(parent_mode, child.mode)


@pytest.mark.parametrize("answer, allowed", [("y", True), ("n", False), ("", False)])
def test_startup_without_sandbox_requires_a_user_choice(tmp_path, monkeypatch, answer, allowed):
    from birdcode.__main__ import _initialize_sandbox
    manager = SandboxManager(tmp_path, backend=UnavailableBackend("stub", "missing"))
    prompts = []
    monkeypatch.setattr("builtins.input", lambda prompt: prompts.append(prompt) or answer)
    try:
        if allowed:
            assert not _initialize_sandbox(manager, PermissionMode.DEFAULT, interactive=True).enforced
        else:
            with pytest.raises(SandboxUnavailableError):
                _initialize_sandbox(manager, PermissionMode.DEFAULT, interactive=True)
        assert len(prompts) == 1
    finally:
        manager.close()


def test_noninteractive_missing_sandbox_requires_runtime_flag(tmp_path):
    from birdcode.__main__ import _initialize_sandbox
    manager = SandboxManager(tmp_path, backend=UnavailableBackend("stub", "missing"))
    try:
        with pytest.raises(SandboxUnavailableError):
            _initialize_sandbox(manager, PermissionMode.DEFAULT)
        assert not _initialize_sandbox(manager, PermissionMode.DEFAULT, allow_no_sandbox=True).enforced
    finally:
        manager.close()


def test_full_access_rule_edits_are_reviewed_before_returning_to_default(tmp_path):
    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
    from birdcode.permissions.rules import PermissionRulesChangedError
    agent = object.__new__(LangChainRuntimeAgent)
    agent.permission_checker = checker(tmp_path)
    agent.permission_mode = PermissionMode.DEFAULT
    agent.hook_engine = None
    agent.execution_boundary_changed = None
    agent.work_dir = str(tmp_path)
    agent.set_permission_mode(PermissionMode.BYPASS)
    path = tmp_path / ".birdcode" / "rules.yaml"
    path.parent.mkdir()
    path.write_text("- rule: WriteFile(*)\n  effect: allow\n")
    # Re-selecting Full Access must retain the original review baseline.
    agent.set_permission_mode(PermissionMode.BYPASS)
    with pytest.raises(PermissionRulesChangedError, match="WriteFile"):
        agent.set_permission_mode(PermissionMode.DEFAULT)
    assert agent.permission_mode is PermissionMode.BYPASS
    path.write_text("- rule: WriteFile(*)\n  effect: deny\n")
    with pytest.raises(ValueError, match="再次变化"):
        agent.accept_permission_rule_changes()
    with pytest.raises(PermissionRulesChangedError):
        agent.set_permission_mode(PermissionMode.DEFAULT)
    agent.accept_permission_rule_changes()
    agent.set_permission_mode(PermissionMode.DEFAULT)
    assert agent.permission_mode is PermissionMode.DEFAULT


def test_permissions_command_keeps_the_old_name_as_an_alias():
    from birdcode.commands import CommandRegistry
    from birdcode.commands.handlers import register_all_commands
    registry = CommandRegistry()
    register_all_commands(registry)
    assert registry.find("permissions") is registry.find("permission")
    assert registry.find("permissions").name == "permissions"


def test_pane_child_cannot_raise_its_inherited_mode(tmp_path):
    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
    agent = object.__new__(LangChainRuntimeAgent)
    agent.permission_checker = checker(tmp_path, mode_ceiling=PermissionMode.DEFAULT)
    agent.permission_mode = PermissionMode.DEFAULT
    with pytest.raises(ValueError, match="父"):
        agent.set_permission_mode(PermissionMode.BYPASS)


def test_parent_cannot_lower_permissions_while_independent_child_is_live(tmp_path):
    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
    from birdcode.teams.manager import TeamManager
    from birdcode.teams.models import AgentTeam, TeammateInfo, TeammateState
    manager = TeamManager()
    member = TeammateInfo("child", "child-id", "worker", "model", str(tmp_path), "tmux")
    manager._teams["team"] = AgentTeam("team", "parent-id", members=[member])
    agent = object.__new__(LangChainRuntimeAgent)
    agent.permission_checker = checker(tmp_path, PermissionMode.BYPASS)
    agent.permission_mode = PermissionMode.BYPASS
    agent._team_manager = manager
    agent.hook_engine = None
    agent.execution_boundary_changed = None
    agent.work_dir = str(tmp_path)
    with pytest.raises(ValueError, match="先停止"):
        agent.set_permission_mode(PermissionMode.DEFAULT)
    assert agent.permission_mode is PermissionMode.BYPASS
    member.set_state(TeammateState.STOPPED)
    agent.set_permission_mode(PermissionMode.DEFAULT)
    assert agent.permission_mode is PermissionMode.DEFAULT


@pytest.mark.asyncio
async def test_skill_fork_keeps_the_live_parent_permission_ceiling(tmp_path, monkeypatch):
    from birdcode.skills.executor import SkillExecutor
    from birdcode.skills.parser import SkillDef
    from birdcode.tools import ToolRegistry
    from birdcode.runtime.events import StreamText

    parent_checker = checker(tmp_path, PermissionMode.BYPASS)
    parent = SimpleNamespace(
        registry=ToolRegistry(), permission_checker=parent_checker,
        model=None, work_dir=str(tmp_path), max_iterations=1, context_window=1000,
        recovery_state=None, hook_engine=None, task_supervisor=None,
    )

    class Child:
        def __init__(self, **kwargs):
            self.checker = kwargs["permission_checker"]

        async def run(self, _conversation):
            parent_checker.mode = PermissionMode.PLAN
            assert self.checker.mode is PermissionMode.PLAN
            with pytest.raises(ValueError):
                self.checker.validate_mode(PermissionMode.BYPASS)
            yield StreamText("done")

        async def close(self, **kwargs):
            pass

    monkeypatch.setattr("birdcode.langgraph_runtime.agent.LangChainRuntimeAgent", Child)
    skill = SkillDef(name="fork", description="test", prompt_body="test", mode="fork", context="none")
    assert await SkillExecutor(parent, "openai").execute_fork(skill, "") == "done"


@pytest.mark.asyncio
async def test_failed_turn_keeps_submitted_user_message_visible():
    from birdcode.conversation import ConversationManager
    from birdcode.line_terminal import LineTerminalRunner, LineTranscript

    class Agent:
        async def run(self, _conversation):
            raise RuntimeError("worker failed")
            yield

    output = io.StringIO()
    runner = LineTerminalRunner(Agent(), transcript=LineTranscript(output), input_fn=lambda _: None)
    await runner._run_turn("你好", ConversationManager())
    assert "你好" in output.getvalue()
    assert "worker failed" in output.getvalue()


def test_no_sandbox_warning_is_not_a_persistent_status_label():
    from birdcode.line_terminal import LineTerminalRunner
    runner = LineTerminalRunner(SimpleNamespace(permission_mode=PermissionMode.DEFAULT, work_dir="."), input_fn=lambda _: None)
    assert "No sandbox" not in runner._render_statusline()
    assert "UNSANDBOXED" not in runner._render_statusline()


@pytest.mark.asyncio
async def test_home_worker_can_save_history_without_opening_control_files(tmp_path, monkeypatch):
    from birdcode.file_worker import FileWorkerClient
    from birdcode.file_worker.history import RemoteFileHistory
    from birdcode.sandbox import BubblewrapBackend
    from birdcode.tools.base import ToolExecutionContext

    backend = BubblewrapBackend()
    if not backend.probe().available:
        pytest.skip("requires working Bubblewrap")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    control = home / ".birdcode"
    control.mkdir()
    providers = control / "providers.yaml"
    providers.write_text("secret")
    manager = SandboxManager(home, SandboxConfig(required=True), backend=backend)
    manager.initialize()
    worker = FileWorkerClient(manager.backend)
    context = ToolExecutionContext(working_directory=str(home), sandbox_policy=manager.policy_for(PermissionMode.DEFAULT), execution_scope_id="main")
    history = RemoteFileHistory(worker, lambda: context)
    history.configure(workspace_root=home, session_id="home-history", storage_root=control)
    try:
        await worker.create_scope(context, scope_id="main")
        await history.begin_request(0, "你好", context)
        assert (control / "file-history" / "home-history" / "state.json").exists()
        result = await worker.execute("WriteFile", {
            "file_path": str(control / "file-history" / "home-history" / "model.txt"), "content": "changed",
        }, context)
        assert result.is_error
        result = await worker.execute("WriteFile", {"file_path": str(providers), "content": "changed"}, context)
        assert result.is_error
        policy = manager.policy_for(PermissionMode.DEFAULT)
        result = await manager.executor.run(("/bin/sh", "-c", "echo changed > .birdcode/providers.yaml"), policy=policy, cwd=home, env={}, timeout=10)
        assert result.returncode != 0
        assert providers.read_text() == "secret"
    finally:
        await worker.close()
        manager.close()
