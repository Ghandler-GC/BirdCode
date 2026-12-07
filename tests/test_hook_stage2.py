from __future__ import annotations

import asyncio
import base64
import os
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import yaml

from birdcode.config import ConfigError, load_config
from birdcode.conversation import ConversationManager
from birdcode.hooks import Action, Hook, HookConfigError, HookContext, HookEngine
from birdcode.hooks.loader import (
    hook_fingerprint,
    load_project_hooks,
    project_fingerprint,
)
from birdcode.hooks.state import HookStateStore
from birdcode.permissions import PermissionMode
from birdcode.runtime.events import HookEvent, PermissionRequest, PermissionResponse
from birdcode.sandbox import (
    BackendAvailability,
    ProcessResult,
    SandboxBackend,
    SandboxConfig,
    SandboxManager,
    SandboxPolicy,
)
from birdcode.tools import create_default_registry
from birdcode.tools.bash import Bash
from birdcode.tools.base import StreamEnd, TextDelta
from runtime_support import ScriptedClient
from runtime_support import Agent


def _write_hooks(project: Path, content: str) -> Path:
    path = project / ".birdcode" / "hooks" / "hooks.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _valid_hooks_yaml(hook_id: str = "startup-check") -> str:
    return yaml.safe_dump(
        {
            "version": 1,
            "hooks": [
                {
                    "id": hook_id,
                    "event": "startup",
                    "action": {"type": "prompt", "message": "ready"},
                }
            ],
        },
        sort_keys=False,
    )


def test_project_hook_file_is_the_only_project_hook_source(tmp_path: Path) -> None:
    assert load_project_hooks(tmp_path) == []
    _write_hooks(tmp_path, _valid_hooks_yaml())
    hooks = load_project_hooks(tmp_path)
    assert [hook.id for hook in hooks] == ["startup-check"]


@pytest.mark.parametrize(
    "content, pattern",
    [
        ("version: 1\nhooks: []\nextra: true\n", "unknown"),
        ("version: 2\nhooks: []\n", "version"),
        ("version: 1\nhooks: {}\n", "hooks"),
        ("version: 1\nhooks:\n  - event: startup\n    action: {type: prompt, message: hi}\n", "id"),
        (
            "version: 1\nhooks:\n  - id: same\n    event: startup\n    action: {type: prompt, message: hi}\n  - id: same\n    event: shutdown\n    action: {type: prompt, message: bye}\n",
            "unique",
        ),
    ],
)
def test_project_hook_schema_rejects_invalid_documents(
    tmp_path: Path, content: str, pattern: str
) -> None:
    _write_hooks(tmp_path, content)
    with pytest.raises(HookConfigError, match=pattern):
        load_project_hooks(tmp_path)


def test_project_hook_file_size_and_symlink_escape_are_rejected(tmp_path: Path) -> None:
    from birdcode.hooks.loader import MAX_HOOK_CONFIG_BYTES

    path = _write_hooks(tmp_path, "x" * (MAX_HOOK_CONFIG_BYTES + 1))
    with pytest.raises(HookConfigError, match="large"):
        load_project_hooks(tmp_path)

    if os.name == "nt":
        pytest.skip("symlink creation requires elevated native Windows privileges")
    outside = tmp_path.parent / "outside-hooks.yaml"
    outside.write_text(_valid_hooks_yaml(), encoding="utf-8")
    path.unlink()
    path.symlink_to(outside)
    with pytest.raises(HookConfigError, match="project"):
        load_project_hooks(tmp_path)


def test_legacy_config_hooks_raise_migration_error(
    tmp_path: Path, *, split_config
) -> None:
    config = tmp_path / "config.yaml"
    split_config(
        config,
        "providers: []\nhooks:\n  - id: old\n    event: startup\n    action: {type: prompt, message: old}\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="migrate"):
        load_config(config)


def test_hook_state_is_strict_fingerprinted_and_replaced(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    _write_hooks(project, _valid_hooks_yaml())
    hook = load_project_hooks(project)[0]
    state_path = tmp_path / "home" / "hook-state.yaml"
    store = HookStateStore(state_path)
    project_fp = project_fingerprint(project)
    hook_fp = hook_fingerprint(hook)

    assert not store.is_allowed(project_fp, hook.id, hook_fp)
    assert store.allow_always(project_fp, hook.id, hook_fp)
    assert store.is_allowed(project_fp, hook.id, hook_fp)
    assert state_path.stat().st_mode & 0o777 == 0o600
    lock_path = state_path.with_name("hook-state.yaml.lock")
    assert lock_path.exists()
    if os.name != "nt":
        assert lock_path.stat().st_mode & 0o777 == 0o600

    assert store.allow_always(project_fp, hook.id, "sha256:new")
    raw = yaml.safe_load(state_path.read_text(encoding="utf-8"))
    assert len(raw["allowed_hooks"]) == 1
    assert raw["allowed_hooks"][0]["hook_fingerprint"] == "sha256:new"

    state_path.write_text("version: 99\nallowed_hooks: []\n", encoding="utf-8")
    assert not store.is_allowed(project_fp, hook.id, "sha256:new")
    assert store.allow_always(project_fp, hook.id, "sha256:ignored") is False


def test_hook_engine_filters_authorized_hooks_and_bypass_is_temporary(
    tmp_path: Path,
) -> None:
    hook = Hook(
        id="h1",
        event="startup",
        action=Action(type="prompt", message="hello"),
    )
    engine = HookEngine(
        [hook],
        authorization_required=True,
        project_root=tmp_path,
        state_store=HookStateStore(tmp_path / "state.yaml"),
    )
    ctx = HookContext(event_name="startup")
    assert engine.find_matching_hooks("startup", ctx) == []
    engine.set_permission_mode(PermissionMode.BYPASS)
    assert engine.find_matching_hooks("startup", ctx) == [hook]
    engine.set_permission_mode(PermissionMode.DEFAULT)
    assert engine.find_matching_hooks("startup", ctx) == []


def test_session_denied_hooks_are_not_pending_again(tmp_path: Path) -> None:
    hook = Hook(
        id="denied-once",
        event="startup",
        action=Action(type="prompt", message="must stay disabled"),
    )
    engine = HookEngine(
        [hook],
        authorization_required=True,
        project_root=tmp_path,
        state_store=HookStateStore(tmp_path / "state.yaml"),
    )

    engine.deny_for_session(hook.id)

    assert engine.pending_authorizations() == []


@pytest.mark.parametrize(
    "command",
    [
        "env X=1 rm -rf /",
        "sudo -n rm -rf /",
        "command -- rm -rf /",
        "bash -c 'rm -rf /'",
        "sh -c \"sudo -n rm -rf /\"",
        'powershell -Command Remove-Item -Recurse -Force C:\\',
    ],
)
def test_catastrophe_detector_expands_wrappers_and_nested_shells(
    command: str,
) -> None:
    from birdcode.permissions.dangerous import DangerousCommandDetector

    hit, reason = DangerousCommandDetector().detect(command)

    assert hit is True
    assert reason


def test_catastrophe_detector_does_not_scan_arbitrary_string_arguments() -> None:
    from birdcode.permissions.dangerous import DangerousCommandDetector

    detector = DangerousCommandDetector()

    assert detector.detect("env X=1 echo rm -rf /")[0] is False
    assert detector.detect("bash -c 'echo rm -rf /'")[0] is False


def _encoded_powershell(command: str) -> str:
    return base64.b64encode(command.encode("utf-16-le")).decode("ascii")


@pytest.mark.parametrize(
    "command",
    [
        "env env env env env env env rm -rf /",
        'powershell -Command "& { Remove-Item -Recurse -Force C:\\ }"',
        *(
            f"powershell {option} "
            + _encoded_powershell("Remove-Item -Recurse -Force C:\\")
            for option in ("-EncodedCommand", "-e", "-en", "-ec", "-enc")
        ),
        "powershell -EncodedCommand !!!not-base64!!!",
    ],
)
def test_catastrophe_detector_fails_closed_for_deep_or_encoded_shells(
    command: str,
) -> None:
    from birdcode.permissions.dangerous import DangerousCommandDetector

    hit, reason = DangerousCommandDetector().detect(command)

    assert hit is True
    assert reason


def test_catastrophe_detector_fails_closed_when_nesting_limit_is_exhausted() -> None:
    from birdcode.permissions.dangerous import DangerousCommandDetector

    command = " ".join(["env"] * 14 + ["echo", "safe"])

    assert DangerousCommandDetector().detect(command)[0] is True


@pytest.mark.parametrize(
    "option", ["-EncodedCommand", "-e", "-en", "-ec", "-enc"]
)
def test_catastrophe_detector_allows_safe_encoded_powershell(option: str) -> None:
    from birdcode.permissions.dangerous import DangerousCommandDetector

    command = f"powershell {option} " + _encoded_powershell("Write-Output safe")

    assert DangerousCommandDetector().detect(command)[0] is False


@pytest.mark.parametrize(
    "command",
    [
        "env X=1 rm -rf /",
        "sudo -n rm -rf /",
        "command -- rm -rf /",
        "bash -c 'rm -rf /'",
        'powershell -Command Remove-Item -Recurse -Force C:\\',
        "env env env env env env env rm -rf /",
        'powershell -Command "& { Remove-Item -Recurse -Force C:\\ }"',
        *(
            f"powershell {option} "
            + _encoded_powershell("Remove-Item -Recurse -Force C:\\")
            for option in ("-EncodedCommand", "-e", "-en", "-ec", "-enc")
        ),
    ],
)
def test_bypass_checker_keeps_catastrophe_boundary(
    tmp_path: Path, command: str
) -> None:
    from birdcode.permissions import DangerousCommandDetector, PathSandbox, PermissionChecker, RuleEngine

    checker = PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(tmp_path)),
        rule_engine=RuleEngine(),
        mode=PermissionMode.BYPASS,
        shell_dialect="bash",
    )

    decision = checker.check(Bash("bash"), {"command": command})

    assert decision.effect == "deny"
    assert "危险命令拦截" in decision.reason


class _TextClient(ScriptedClient):
    async def stream(self, conversation, system="", tools=None):
        yield TextDelta(text="done")
        yield StreamEnd(stop_reason="end_turn", input_tokens=1, output_tokens=1)


@pytest.mark.asyncio
async def test_agent_preflights_hooks_before_startup_and_persists_always(
    tmp_path: Path,
) -> None:
    hook = Hook(
        id="startup-check",
        event="startup",
        action=Action(type="prompt", message="ready"),
    )
    state = HookStateStore(tmp_path / "state.yaml")
    engine = HookEngine(
        [hook],
        authorization_required=True,
        project_root=tmp_path,
        state_store=state,
    )
    agent = Agent(
        client=_TextClient(),
        registry=create_default_registry(),
        protocol="anthropic",
        work_dir=str(tmp_path),
        hook_engine=engine,
    )
    conversation = ConversationManager()
    conversation.add_user_message("hello")

    events = []
    async for event in agent.run(conversation):
        events.append(event)
        if isinstance(event, PermissionRequest):
            assert event.tool_name == "Hook"
            agent.submit_interrupt_response(
                event.request_id, PermissionResponse.ALLOW_ALWAYS
            )

    assert isinstance(events[0], PermissionRequest)
    assert any(isinstance(event, HookEvent) for event in events)
    assert state.is_allowed(
        project_fingerprint(tmp_path), hook.id, hook_fingerprint(hook)
    )


@pytest.mark.asyncio
async def test_run_to_completion_does_not_wait_for_hook_permission(
    tmp_path: Path,
) -> None:
    hook = Hook(
        id="needs-approval",
        event="startup",
        action=Action(type="prompt", message="must not run"),
    )
    engine = HookEngine(
        [hook],
        authorization_required=True,
        project_root=tmp_path,
        state_store=HookStateStore(tmp_path / "state.yaml"),
    )
    agent = Agent(
        client=_TextClient(),
        registry=create_default_registry(),
        protocol="anthropic",
        work_dir=str(tmp_path),
        hook_engine=engine,
    )

    result = await asyncio.wait_for(
        agent.run_to_completion("hello", ConversationManager()), timeout=2
    )

    assert result == "done"
    assert engine.get_prompt_messages() == []
    assert engine.drain_notifications() == []


@pytest.mark.asyncio
async def test_dont_ask_only_runs_persisted_hooks(tmp_path: Path) -> None:
    hook = Hook(
        id="dont-ask",
        event="startup",
        action=Action(type="prompt", message="persisted"),
    )
    state = HookStateStore(tmp_path / "state.yaml")
    engine = HookEngine(
        [hook],
        authorization_required=True,
        project_root=tmp_path,
        state_store=state,
    )
    agent = Agent(
        client=_TextClient(),
        registry=create_default_registry(),
        protocol="anthropic",
        work_dir=str(tmp_path),
        hook_engine=engine,
    )
    agent.set_permission_mode(PermissionMode.DONT_ASK)
    events = []
    async for event in agent.run(ConversationManager()):
        events.append(event)
    assert not any(isinstance(event, PermissionRequest) for event in events)
    assert not any(isinstance(event, HookEvent) for event in events)


def test_dont_ask_ignores_session_only_grants(tmp_path: Path) -> None:
    hook = Hook(
        id="session-only",
        event="startup",
        action=Action(type="prompt", message="session"),
    )
    engine = HookEngine(
        [hook],
        authorization_required=True,
        project_root=tmp_path,
        state_store=HookStateStore(tmp_path / "state.yaml"),
    )
    engine.allow_for_session(hook.id)
    engine.set_permission_mode(PermissionMode.DONT_ASK)
    assert engine.find_matching_hooks("startup", HookContext(event_name="startup")) == []
    engine.set_permission_mode(PermissionMode.DEFAULT)
    assert engine.find_matching_hooks("startup", HookContext(event_name="startup")) == [hook]


def test_agent_switching_projects_reloads_hooks_and_clears_session_state(
    tmp_path: Path,
) -> None:
    project_a = tmp_path / "project-a"
    project_b = tmp_path / "project-b"
    project_a.mkdir()
    project_b.mkdir()
    _write_hooks(project_a, _valid_hooks_yaml("hook-a"))
    _write_hooks(project_b, _valid_hooks_yaml("hook-b"))

    engine = HookEngine(
        load_project_hooks(project_a),
        authorization_required=True,
        project_root=project_a,
        state_store=HookStateStore(tmp_path / "state.yaml"),
    )
    agent = Agent(
        client=_TextClient(),
        registry=create_default_registry(),
        protocol="anthropic",
        work_dir=str(project_a),
        hook_engine=engine,
    )
    engine.allow_for_session("hook-a")
    agent._startup_hook_ran = True

    agent.set_work_dir(str(project_b))

    assert agent.work_dir == str(project_b.resolve())
    assert [hook.id for hook in engine.hooks] == ["hook-b"]
    assert engine.find_matching_hooks(
        "startup", HookContext(event_name="startup")
    ) == []
    assert agent._startup_hook_ran is False


def test_agent_switching_to_invalid_project_hooks_fails_closed(
    tmp_path: Path,
) -> None:
    project_a = tmp_path / "project-a"
    project_b = tmp_path / "project-b"
    project_a.mkdir()
    project_b.mkdir()
    _write_hooks(project_a, _valid_hooks_yaml("old-hook"))
    _write_hooks(project_b, "version: 1\nhooks: {}\n")

    engine = HookEngine(
        load_project_hooks(project_a),
        authorization_required=True,
        project_root=project_a,
        state_store=HookStateStore(tmp_path / "state.yaml"),
    )
    agent = Agent(
        client=_TextClient(),
        registry=create_default_registry(),
        protocol="anthropic",
        work_dir=str(project_a),
        hook_engine=engine,
    )

    with pytest.raises(HookConfigError):
        agent.set_work_dir(str(project_b))

    assert agent.work_dir == str(project_a.resolve())
    assert [hook.id for hook in engine.hooks] == ["old-hook"]
    engine.set_permission_mode(PermissionMode.BYPASS)
    assert [
        hook.id
        for hook in engine.find_matching_hooks(
            "startup", HookContext(event_name="startup")
        )
    ] == ["old-hook"]


def test_unrestricted_policy_uses_a_dedicated_session_tmp(tmp_path: Path) -> None:
    dedicated = tmp_path / "session-tmp"
    policy = SandboxPolicy.unrestricted(tmp_path, session_tmp=dedicated)

    assert policy.session_tmp == dedicated.resolve()
    assert policy.session_tmp != tmp_path.resolve()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "expected_error"),
    [("$MESSAGE", "reads context JSON from stdin"), ("rm -rf /", "根目录")],
)
async def test_command_hook_rejects_templates_and_dangerous_static_commands(
    tmp_path: Path,
    command: str,
    expected_error: str,
) -> None:
    hook = Hook(
        id="danger",
        event="startup",
        action=Action(type="command", command=command),
    )
    executor = AsyncMock()
    executor.run.return_value = ProcessResult(b"ran", b"", 0)
    engine = HookEngine(
        [hook],
        process_executor=executor,
        sandbox_policy=SandboxPolicy.unrestricted(tmp_path),
        working_directory=tmp_path,
    )
    await engine.run_hooks(
        "startup", HookContext(event_name="startup", message="rm -rf /")
    )
    executor.run.assert_not_awaited()
    notifications = engine.drain_notifications()
    assert notifications and not notifications[0].success
    assert expected_error in notifications[0].output


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        "env X=1 rm -rf /",
        "sudo -n rm -rf /",
        "bash -c 'rm -rf /'",
        "env env env env env env env rm -rf /",
        'powershell -Command "& { Remove-Item -Recurse -Force C:\\ }"',
        *(
            f"powershell {option} "
            + _encoded_powershell("Remove-Item -Recurse -Force C:\\")
            for option in ("-EncodedCommand", "-e", "-en", "-ec", "-enc")
        ),
    ],
)
async def test_command_hook_blocks_wrapped_catastrophe(
    tmp_path: Path, command: str
) -> None:
    hook = Hook(
        id="wrapped-danger",
        event="startup",
        action=Action(type="command", command=command),
    )
    executor = AsyncMock()
    executor.run.return_value = ProcessResult(b"ran", b"", 0)
    engine = HookEngine(
        [hook],
        process_executor=executor,
        sandbox_policy=SandboxPolicy.unrestricted(tmp_path),
        working_directory=tmp_path,
    )

    await engine.run_hooks("startup", HookContext(event_name="startup"))

    executor.run.assert_not_awaited()
    notifications = engine.drain_notifications()
    assert notifications and not notifications[0].success


@pytest.mark.asyncio
async def test_bypass_http_hook_payload_uses_pipe_and_manager_policy(
    tmp_path: Path,
) -> None:
    from birdcode.hooks.executors import execute_action

    class _Backend(SandboxBackend):
        name = "test"

        def probe(self) -> BackendAvailability:
            return BackendAvailability(True, "test")

        def build_command(self, argv, *, policy, cwd):
            del policy, cwd
            return tuple(argv)

    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=True, required=True, network_access=True),
        backend=_Backend(),
    )
    manager.initialize()
    try:
        policy = manager.policy_for(PermissionMode.BYPASS)
        calls = []

        class _Executor:
            async def run(self, argv, **kwargs):
                calls.append((argv, kwargs))
                return ProcessResult(b'{"output":"ok","success":true}', b"", 0)

        result = await execute_action(
            Action(type="http", url="https://example.invalid/hook"),
            HookContext(message="sensitive-value"),
            process_executor=_Executor(),
            sandbox_policy=policy,
            working_directory=tmp_path,
        )
    finally:
        manager.close()

    assert result.success is True
    assert policy.session_tmp == manager.session_tmp
    assert policy.session_tmp != tmp_path.resolve()
    import json

    assert len(calls) == 1
    argv, kwargs = calls[0]
    assert len(argv) == 3
    assert kwargs["policy"] is policy
    assert kwargs["env"]["TMPDIR"] == str(policy.session_tmp)
    assert json.loads(kwargs["stdin_data"])["url"] == "https://example.invalid/hook"
