from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from unittest.mock import patch

import pytest

from birdcode.permissions import PermissionMode
from birdcode.sandbox import SandboxMode, SandboxPolicy
from birdcode.teams.backend_detect import BackendDetectionError, detect_backend
from birdcode.teams.child_launch import (
    TeamChildLaunchError,
    prepare_team_child_launch,
)
from birdcode.teams.models import BackendType


class _RecordingBackend:
    name = "recording"

    def __init__(self, *, enforced: bool) -> None:
        self.enforced = enforced
        self.calls: list[tuple[tuple[str, ...], SandboxPolicy, Path]] = []

    def build_command(self, argv, *, policy, cwd):
        resolved_cwd = Path(cwd).resolve()
        self.calls.append((tuple(argv), policy, resolved_cwd))
        return ("sandbox-wrapper", *argv)


class _FakeSandboxManager:
    def __init__(self, root: Path, backend: _RecordingBackend, *, network_access: bool = False) -> None:
        self.root = root.resolve()
        self.backend = backend
        self.session_tmp = (root / "session").resolve()
        self.session_tmp.mkdir(parents=True)
        self.control_tmp = (root / "control").resolve()
        self.control_tmp.mkdir()
        self.policies: list[SandboxPolicy] = []
        self.network_access = network_access

    def policy_for(self, mode, *, workspace_root=None):
        workspace = Path(workspace_root or self.root).resolve()
        policy = SandboxPolicy(
            workspace_roots=(workspace,),
            session_tmp=self.session_tmp,
            network_access=self.network_access,
        ).with_mode(
            {
                PermissionMode.PLAN: SandboxMode.READ_ONLY,
                PermissionMode.BYPASS: SandboxMode.FULL_ACCESS,
            }.get(PermissionMode(mode), SandboxMode.WORKSPACE_WRITE)
        )
        self.policies.append(policy)
        return policy


def _prepare(
    tmp_path: Path,
    *,
    backend: _RecordingBackend,
    parent_mode: PermissionMode = PermissionMode.DEFAULT,
    requested_mode: PermissionMode = PermissionMode.DONT_ASK,
    network_access: bool = False,
):
    worktree = tmp_path / "worktree"
    team_dir = tmp_path / "home" / ".birdcode" / "teams" / "alpha"
    project = tmp_path / "project"
    for path in (worktree, team_dir, project):
        path.mkdir(parents=True)
    manager = _FakeSandboxManager(tmp_path, backend, network_access=network_access)
    launch = prepare_team_child_launch(
        sandbox_manager=manager,
        parent_mode=parent_mode,
        requested_mode=requested_mode,
        worktree_path=worktree,
        team_dir=team_dir,
        parent_project_root=project,
        team_name="alpha; touch /tmp/injected",
        teammate_name="worker $(id)",
        agent_id="agent-123",
        agent_type="reviewer; echo bad",
        provider_name="openai",
        provider_protocol="openai",
        model="model $(uname)",
        prompt="secret prompt'; touch /tmp/pwned; echo '",
        api_key="sk-test-secret",
        base_environment={
            "PATH": "/usr/bin",
            "HOME": str(tmp_path / "home"),
            "LANG": "C.UTF-8",
            "OPENAI_API_KEY": "parent-key-that-must-be-replaced",
            "UNRELATED_SECRET": "must-not-be-inherited",
        },
    )
    return launch, manager, worktree, team_dir


def test_tmux_mode_selects_tmux_for_interactive_session() -> None:
    with patch.dict(os.environ, {"TMUX": "/tmp/tmux,1,0"}, clear=True):
        assert detect_backend("tmux", is_interactive=True) is BackendType.TMUX


def test_tmux_mode_uses_iterm2_panes_inside_iterm2() -> None:
    with (
        patch.dict(os.environ, {"TERM_PROGRAM": "iTerm.app"}, clear=True),
        patch("birdcode.teams.backend_detect.shutil.which", return_value="/usr/bin/it2"),
    ):
        assert detect_backend("tmux", is_interactive=True) is BackendType.ITERM2


def test_in_process_and_noninteractive_modes_never_select_a_pane() -> None:
    with patch.dict(os.environ, {"TMUX": "/tmp/tmux,1,0"}, clear=True):
        assert detect_backend("in-process", is_interactive=True) is BackendType.IN_PROCESS
        assert detect_backend("", is_interactive=False) is BackendType.IN_PROCESS


def test_tmux_mode_fails_when_no_pane_backend_exists() -> None:
    with (
        patch.dict(os.environ, {}, clear=True),
        patch("birdcode.teams.backend_detect.shutil.which", return_value=None),
        pytest.raises(BackendDetectionError),
    ):
        detect_backend("tmux", is_interactive=True)


def test_non_bypass_pane_launch_uses_host_controller_and_required_tool_sandbox(
    tmp_path: Path,
) -> None:
    backend = _RecordingBackend(enforced=True)
    launch, manager, worktree, team_dir = _prepare(tmp_path, backend=backend)

    assert launch.permission_mode is PermissionMode.DEFAULT
    assert launch.sandboxed is True
    assert backend.calls == []
    policy = manager.policies[0]
    assert policy.workspace_roots == (worktree.resolve(),)
    assert launch.command.startswith("'") or "python" in launch.command

    raw = json.loads(launch.spec_path.read_text(encoding="utf-8"))
    assert raw["argv"][0] != "sandbox-wrapper"
    assert raw["cwd"] == str(worktree.resolve())
    assert raw["env"]["BIRDCODE_TEAM_DIR"] == str(team_dir.resolve())
    assert "--internal-team-child" in raw["argv"]
    assert "secret prompt" not in raw["argv"]
    assert raw["env"]["BIRDCODE_PERMISSION_MODE"] == "default"
    assert raw["env"]["BIRDCODE_INTERNAL_TEAM_CHILD"] == "1"
    assert raw["env"]["BIRDCODE_TEAM_PROMPT"].startswith("secret prompt")
    assert "BIRDCODE_INHERITED_SANDBOX" not in raw["env"]
    assert raw["env"]["BIRDCODE_TEAM_TOOL_NETWORK_ACCESS"] == "0"
    assert raw["env"]["TMPDIR"] == str(manager.session_tmp)
    assert raw["env"]["OPENAI_API_KEY"] == "sk-test-secret"
    assert "UNRELATED_SECRET" not in raw["env"]
    assert policy.network_access is False
    assert launch.spec_path.parent == manager.control_tmp
    assert launch.ready_path.parent == manager.control_tmp


def test_pane_launch_inherits_explicit_parent_network_access(tmp_path: Path) -> None:
    launch, manager, _worktree, _team_dir = _prepare(
        tmp_path,
        backend=_RecordingBackend(enforced=True),
        network_access=True,
    )

    assert manager.policies[0].network_access is True
    assert json.loads(launch.spec_path.read_text())["env"]["BIRDCODE_TEAM_TOOL_NETWORK_ACCESS"] == "1"


def test_pane_shell_command_contains_no_prompt_credentials_or_identity_text(
    tmp_path: Path,
) -> None:
    launch, _manager, _worktree, _team_dir = _prepare(
        tmp_path, backend=_RecordingBackend(enforced=True)
    )

    forbidden = (
        "secret prompt",
        "sk-test-secret",
        "touch /tmp/injected",
        "worker $(id)",
        "reviewer; echo bad",
        "model $(uname)",
    )
    assert all(value not in launch.command for value in forbidden)
    assert launch.spec_path.is_absolute()
    assert stat.S_IMODE(launch.spec_path.stat().st_mode) == 0o600


def test_non_bypass_pane_launch_fails_closed_without_enforced_backend(
    tmp_path: Path,
) -> None:
    with pytest.raises(TeamChildLaunchError, match="sandbox"):
        _prepare(tmp_path, backend=_RecordingBackend(enforced=False))


def test_requested_bypass_cannot_widen_a_default_parent(tmp_path: Path) -> None:
    launch, _manager, _worktree, _team_dir = _prepare(
        tmp_path,
        backend=_RecordingBackend(enforced=True),
        parent_mode=PermissionMode.DEFAULT,
        requested_mode=PermissionMode.BYPASS,
    )
    assert launch.permission_mode is PermissionMode.DEFAULT
    assert launch.sandboxed is True


def test_user_bypass_launches_child_without_outer_sandbox(tmp_path: Path) -> None:
    backend = _RecordingBackend(enforced=False)
    launch, _manager, _worktree, _team_dir = _prepare(
        tmp_path,
        backend=backend,
        parent_mode=PermissionMode.BYPASS,
        requested_mode=PermissionMode.BYPASS,
    )

    assert launch.permission_mode is PermissionMode.BYPASS
    assert launch.sandboxed is False
    assert backend.calls == []
    raw = json.loads(launch.spec_path.read_text(encoding="utf-8"))
    assert raw["argv"][0] != "sandbox-wrapper"
    assert "BIRDCODE_INHERITED_SANDBOX" not in raw["env"]


def test_production_teammate_request_preserves_explicit_parent_bypass() -> None:
    from birdcode.tools.agent_tool import teammate_requested_permission_mode

    assert (
        teammate_requested_permission_mode(PermissionMode.BYPASS)
        is PermissionMode.BYPASS
    )
    assert (
        teammate_requested_permission_mode(PermissionMode.DEFAULT)
        is PermissionMode.DONT_ASK
    )


def test_child_instruction_sections_keep_project_role_and_team_order() -> None:
    from birdcode.tools.agent_tool import (
        TEAMMATE_ADDENDUM,
        compose_child_instructions,
    )

    instructions = compose_child_instructions(
        "PROJECT_INSTRUCTIONS_UNIQUE",
        "ROLE_INSTRUCTIONS_UNIQUE",
        TEAMMATE_ADDENDUM,
    )

    assert instructions.index("PROJECT_INSTRUCTIONS_UNIQUE") < instructions.index(
        "ROLE_INSTRUCTIONS_UNIQUE"
    )
    assert instructions.index("ROLE_INSTRUCTIONS_UNIQUE") < instructions.index(
        "You are running as an agent in a team"
    )


def test_private_child_context_requires_marker_and_absolute_paths(tmp_path: Path) -> None:
    from birdcode.__main__ import (
        _load_internal_team_child_context,
        _team_child_sandbox_config,
    )
    from birdcode.sandbox import SandboxConfig

    environment = {
        "BIRDCODE_INTERNAL_TEAM_CHILD": "1",
        "BIRDCODE_PERMISSION_MODE": "default",
        "BIRDCODE_TEAM_NAME": "alpha",
        "BIRDCODE_TEAMMATE_NAME": "worker",
        "BIRDCODE_TEAM_AGENT_ID": "agent-1",
        "BIRDCODE_TEAM_AGENT_TYPE": "reviewer",
        "BIRDCODE_TEAM_WORKTREE": str(tmp_path / "worktree"),
        "BIRDCODE_TEAM_DIR": str(tmp_path / "team"),
        "BIRDCODE_PARENT_PROJECT_ROOT": str(tmp_path / "project"),
        "BIRDCODE_PROVIDER_NAME": "openai",
        "BIRDCODE_MODEL": "gpt-test",
        "BIRDCODE_TEAM_PROMPT": "review this",
        "BIRDCODE_TEAM_READY_FILE": str(tmp_path / "ready"),
        "BIRDCODE_TEAM_TOOL_NETWORK_ACCESS": "0",
    }
    for name in ("worktree", "team", "project"):
        (tmp_path / name).mkdir()
    context = _load_internal_team_child_context(environment)
    config = _team_child_sandbox_config(context, SandboxConfig(enabled=False, network_access=True))
    assert config.enabled and config.required
    assert config.network_access is False
    with patch.dict(environment, {"BIRDCODE_INHERITED_SANDBOX": "1"}):
        with pytest.raises(ValueError, match="no longer supported"):
            _load_internal_team_child_context(environment)

    environment["BIRDCODE_TEAM_WORKTREE"] = "relative"
    with pytest.raises(ValueError, match="absolute"):
        _load_internal_team_child_context(environment)


def test_tmux_receives_only_prebuilt_launcher_command() -> None:
    from birdcode.teams.spawn_tmux import spawn_tmux_teammate

    calls: list[tuple[str, ...]] = []

    def fake_tmux(*args: str) -> str:
        calls.append(args)
        return "%1"

    with patch("birdcode.teams.spawn_tmux._run_tmux", side_effect=fake_tmux):
        spawn_tmux_teammate(
            team_name="alpha",
            teammate_name="worker",
            launch_command="/trusted/python -I /trusted/launcher.py /tmp/spec.json",
        )

    rendered = "\n".join(" ".join(call) for call in calls)
    assert "/trusted/python -I /trusted/launcher.py /tmp/spec.json" in rendered
    assert "send-keys" not in rendered
