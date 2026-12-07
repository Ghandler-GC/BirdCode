from __future__ import annotations

import asyncio
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from birdcode.config import load_config
from birdcode.permissions import (
    DangerousCommandDetector,
    PathAccessPolicy,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from birdcode.sandbox import (
    BackendAvailability,
    BubblewrapBackend,
    ProcessResult,
    SandboxBackend,
    SandboxConfig,
    SandboxExecutor,
    SandboxManager,
    SandboxMode,
    SandboxPolicy,
    SandboxUnavailableError,
)
from birdcode.tools import create_default_registry
from birdcode.tools.base import ToolExecutionContext
from birdcode.tools.bash import Bash, Params
from birdcode.validator import ConfigError, validate_config_structure
from birdcode.worktree.manager import WorktreeManager


class StubBackend(SandboxBackend):
    name = "stub"

    def __init__(self, *, available: bool) -> None:
        self._available = available

    def probe(self) -> BackendAvailability:
        return BackendAvailability(
            available=self._available,
            reason="ready" if self._available else "not installed",
        )

    def build_command(self, argv, *, policy, cwd):
        return tuple(argv)


def _init_git_repository(path: Path) -> None:
    subprocess.run(["git", "init"], cwd=path, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=path,
        check=True,
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=path, check=True)
    (path / "tracked.txt").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.txt"], cwd=path, check=True)
    subprocess.run(
        ["git", "commit", "-m", "base"],
        cwd=path,
        check=True,
        capture_output=True,
    )


def _linked_worktree_git_paths(worktree: Path) -> tuple[Path, Path]:
    git_file = worktree / ".git"
    git_dir = Path(
        git_file.read_text(encoding="utf-8").strip().removeprefix("gitdir: ")
    ).resolve()
    common_dir = (
        git_dir / (git_dir / "commondir").read_text(encoding="utf-8").strip()
    ).resolve()
    return git_dir, common_dir


def test_required_sandbox_fails_closed_when_backend_is_unavailable(
    tmp_path: Path,
) -> None:
    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=True, required=True),
        backend=StubBackend(available=False),
    )

    with pytest.raises(SandboxUnavailableError, match="not installed"):
        manager.initialize()


def test_legacy_path_sandbox_name_is_only_a_compatibility_alias() -> None:
    assert PathSandbox is PathAccessPolicy


def test_default_registry_injects_the_shared_process_executor() -> None:
    executor = object()

    registry = create_default_registry(process_executor=executor)  # type: ignore[arg-type]

    bash = registry.get("Bash")
    assert isinstance(bash, Bash)
    assert bash.process_executor is executor


@pytest.mark.asyncio
async def test_unsandboxed_executor_timeout_kills_descendant_processes(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "descendant-finished.txt"
    started = tmp_path / "descendant-started.txt"
    child_code = (
        "import pathlib, sys, time; "
        "time.sleep(1.0); "
        "pathlib.Path(sys.argv[1]).write_text('late', encoding='utf-8')"
    )
    parent_code = (
        "import pathlib, subprocess, sys, time; "
        "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]]); "
        "pathlib.Path(sys.argv[3]).write_text('started', encoding='utf-8'); "
        "time.sleep(30)"
    )

    with pytest.raises(TimeoutError):
        await SandboxExecutor().run(
            (
                sys.executable,
                "-c",
                parent_code,
                child_code,
                str(marker),
                str(started),
            ),
            policy=SandboxPolicy.unrestricted(tmp_path),
            cwd=tmp_path,
            env=os.environ,
            timeout=0.5,
        )

    await asyncio.sleep(0.8)
    assert started.exists()
    assert not marker.exists()


@pytest.mark.asyncio
async def test_unsandboxed_executor_cancellation_kills_descendant_processes(
    tmp_path: Path,
) -> None:
    marker = tmp_path / "cancelled-descendant-finished.txt"
    started = tmp_path / "cancelled-descendant-started.txt"
    child_code = (
        "import pathlib, sys, time; "
        "time.sleep(1.0); "
        "pathlib.Path(sys.argv[1]).write_text('late', encoding='utf-8')"
    )
    parent_code = (
        "import pathlib, subprocess, sys, time; "
        "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]]); "
        "pathlib.Path(sys.argv[3]).write_text('started', encoding='utf-8'); "
        "time.sleep(30)"
    )
    running = asyncio.create_task(
        SandboxExecutor().run(
            (
                sys.executable,
                "-c",
                parent_code,
                child_code,
                str(marker),
                str(started),
            ),
            policy=SandboxPolicy.unrestricted(tmp_path),
            cwd=tmp_path,
            env=os.environ,
            timeout=30,
        )
    )
    for _ in range(100):
        if started.exists():
            break
        await asyncio.sleep(0.01)
    assert started.exists()

    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    await asyncio.sleep(1.1)
    assert not marker.exists()


def test_optional_fallback_is_explicit_and_does_not_claim_enforcement(
    tmp_path: Path,
) -> None:
    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=True, required=False),
        backend=StubBackend(available=False),
    )
    try:
        with pytest.raises(SandboxUnavailableError):
            manager.initialize()
        manager.allow_unsandboxed()
        status = manager.initialize()

        assert status.enforced is False
        assert "not installed" in status.warning
        assert manager.session_tmp.is_dir()
    finally:
        manager.close()

    assert not manager.session_tmp.exists()


def test_permission_modes_map_to_distinct_runtime_boundaries(tmp_path: Path) -> None:
    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=True, required=True),
        backend=StubBackend(available=True),
    )
    try:
        manager.initialize()

        assert manager.policy_for(PermissionMode.PLAN).mode is SandboxMode.READ_ONLY
        assert (
            manager.policy_for(PermissionMode.DEFAULT).mode
            is SandboxMode.WORKSPACE_WRITE
        )
        assert (
            manager.policy_for(PermissionMode.DONT_ASK).mode
            is SandboxMode.WORKSPACE_WRITE
        )
        bypass = manager.policy_for(PermissionMode.BYPASS)
        assert bypass.mode is SandboxMode.FULL_ACCESS
        assert bypass.network_access is True
        assert bypass.protected_paths == ()
        assert bypass.protected_directories == ()
        assert bypass.deny_read == ()
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_managed_worktree_policy_exposes_only_required_git_metadata(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    _init_git_repository(repository)
    worktrees = tmp_path / "worktrees"
    worktree_manager = WorktreeManager(str(repository), worktree_dir=str(worktrees))
    worktree = await worktree_manager.create("sandbox-git-policy")
    worktree_root = Path(worktree.path)
    git_dir, common_dir = _linked_worktree_git_paths(worktree_root)
    manager = SandboxManager(
        worktree_root,
        SandboxConfig(enabled=True, required=True),
        backend=StubBackend(available=True),
    )
    try:
        manager.initialize()
        policy = manager.policy_for(PermissionMode.DEFAULT)
    finally:
        manager.close()

    assert git_dir in policy.writable_roots
    assert common_dir / "objects" in policy.writable_roots
    assert worktree_root / ".git" in policy.protected_paths
    assert git_dir / "gitdir" in policy.protected_paths
    assert git_dir / "commondir" in policy.protected_paths
    assert common_dir / "config" in policy.protected_paths
    assert common_dir / "index" in policy.protected_paths
    assert common_dir / "refs" in policy.protected_directories
    assert policy.git_readable_paths == (common_dir,)
    assert policy.git_maintenance_disabled is True


def test_regular_repository_policy_pins_git_dir_and_protects_hooks(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    _init_git_repository(repository)
    manager = SandboxManager(
        repository,
        SandboxConfig(enabled=True, required=True),
        backend=StubBackend(available=True),
    )
    try:
        manager.initialize()
        policy = manager.policy_for(PermissionMode.DEFAULT)
    finally:
        manager.close()

    git_dir = (repository / ".git").resolve()
    # ``.git`` is inside the writable workspace already; binding it onto
    # itself only pins it so it cannot be renamed away and forged.
    assert policy.git_writable_paths == (git_dir,)
    assert git_dir / "config" in policy.protected_paths
    assert git_dir / "hooks" in policy.protected_directories
    assert policy.git_readable_paths == ()
    assert policy.git_maintenance_disabled is False


def test_unmanaged_linked_worktree_policy_does_not_open_git_metadata(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    _init_git_repository(repository)
    worktree = tmp_path / "ordinary-worktree"
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(worktree)],
        cwd=repository,
        check=True,
        capture_output=True,
    )
    manager = SandboxManager(
        worktree,
        SandboxConfig(enabled=True, required=True),
        backend=StubBackend(available=True),
    )
    try:
        manager.initialize()
        policy = manager.policy_for(PermissionMode.DEFAULT)
    finally:
        manager.close()

    assert policy.git_writable_paths == ()
    assert policy.git_maintenance_disabled is False


@pytest.mark.asyncio
async def test_invalid_worktree_backlink_does_not_open_git_metadata(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "repository"
    repository.mkdir()
    _init_git_repository(repository)
    worktree_manager = WorktreeManager(
        str(repository), worktree_dir=str(tmp_path / "worktrees")
    )
    worktree = await worktree_manager.create("invalid-backlink")
    worktree_root = Path(worktree.path)
    git_dir, _common_dir = _linked_worktree_git_paths(worktree_root)
    (git_dir / "gitdir").write_text(str(repository / ".git") + "\n", encoding="utf-8")
    manager = SandboxManager(
        worktree_root,
        SandboxConfig(enabled=True, required=True),
        backend=StubBackend(available=True),
    )
    try:
        manager.initialize()
        policy = manager.policy_for(PermissionMode.DEFAULT)
    finally:
        manager.close()

    assert policy.git_writable_paths == ()
    assert policy.git_maintenance_disabled is False


@pytest.mark.asyncio
async def test_live_bubblewrap_managed_worktree_can_commit_without_opening_git_controls(
    tmp_path: Path,
) -> None:
    if platform.system() != "Linux" or shutil.which("bwrap") is None:
        pytest.skip("live bubblewrap integration requires Linux/WSL2 and bwrap")
    backend = BubblewrapBackend()
    availability = backend.probe()
    if not availability.available:
        pytest.skip(availability.reason)

    repository = tmp_path / "repository"
    repository.mkdir()
    _init_git_repository(repository)
    worktrees = tmp_path / "worktrees"
    worktree_manager = WorktreeManager(str(repository), worktree_dir=str(worktrees))
    worktree = await worktree_manager.create("sandbox-git-live")
    worktree_root = Path(worktree.path)
    git_dir, common_dir = _linked_worktree_git_paths(worktree_root)
    protected_paths = (
        worktree_root / ".git",
        git_dir / "gitdir",
        git_dir / "commondir",
        common_dir / "config",
        common_dir / "index",
    )
    before = {path: path.read_bytes() for path in protected_paths if path.exists()}
    before_refs = sorted(
        (path.relative_to(common_dir / "refs"), path.read_bytes())
        for path in (common_dir / "refs").rglob("*")
        if path.is_file()
    )
    manager = SandboxManager(
        worktree_root,
        SandboxConfig(enabled=True, required=True),
        backend=backend,
    )
    try:
        manager.initialize()
        policy = manager.policy_for(PermissionMode.DEFAULT)
        environment = {
            "PATH": os.environ["PATH"],
            "HOME": str(tmp_path / "sandbox-home"),
        }
        script = (
            "set -eu\n"
            "printf 'change\\n' > tracked.txt\n"
            "git add tracked.txt\n"
            "git -c user.name=Test -c user.email=test@example.com "
            "commit -m sandbox-commit\n"
            'test "$(git rev-parse HEAD)" != "$(git rev-parse HEAD^)"\n'
            'test "$(git config --get gc.auto)" = 0\n'
            'test "$(git config --get maintenance.auto)" = false\n'
            f"! printf tampered > {str(worktree_root / '.git')!r}\n"
            f"! printf tampered > {str(git_dir / 'gitdir')!r}\n"
            f"! printf tampered > {str(git_dir / 'commondir')!r}\n"
            f"! printf tampered > {str(common_dir / 'config')!r}\n"
            f"! printf tampered > {str(common_dir / 'index')!r}\n"
            f"! touch {str(common_dir / 'refs' / 'heads' / 'tampered')!r}\n"
        )
        result = await manager.executor.run(
            ("/bin/sh", "-c", script),
            policy=policy,
            cwd=worktree_root,
            env=environment,
            timeout=30,
        )
    finally:
        manager.close()

    assert result.returncode == 0, result.stderr.decode(errors="replace")
    status = await asyncio.to_thread(
        subprocess.run,
        ["git", "status", "--porcelain"],
        cwd=worktree_root,
        check=True,
        capture_output=True,
        text=True,
    )
    symbolic_ref = await asyncio.to_thread(
        subprocess.run,
        ["git", "symbolic-ref", "-q", "HEAD"],
        cwd=worktree_root,
        check=False,
        capture_output=True,
    )
    assert status.stdout == ""
    assert symbolic_ref.returncode != 0
    assert before == {
        path: path.read_bytes() for path in protected_paths if path.exists()
    }
    assert before_refs == sorted(
        (path.relative_to(common_dir / "refs"), path.read_bytes())
        for path in (common_dir / "refs").rglob("*")
        if path.is_file()
    )


def test_agent_boundary_changes_notify_long_lived_processes(tmp_path: Path) -> None:
    from unittest.mock import MagicMock

    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent

    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=True, required=True),
        backend=StubBackend(available=True),
    )
    manager.initialize()
    try:
        agent = object.__new__(LangChainRuntimeAgent)
        agent.work_dir = str(tmp_path)
        agent.permission_mode = PermissionMode.DEFAULT
        agent.permission_checker = MagicMock(sandbox_manager=manager)
        agent.hook_engine = None
        agent.execution_boundary_changed = MagicMock()

        LangChainRuntimeAgent.set_permission_mode(agent, PermissionMode.PLAN)
        new_root = tmp_path / "worktree"
        new_root.mkdir()
        LangChainRuntimeAgent.set_work_dir(agent, str(new_root))

        assert agent.execution_boundary_changed.call_count == 2
        agent.execution_boundary_changed.assert_called_with(
            str(new_root.resolve()),
            PermissionMode.PLAN,
        )
    finally:
        manager.close()


def test_bubblewrap_policy_exposes_runtime_without_the_host_root(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    protected = workspace / ".birdcode" / "permissions.yaml"
    protected.parent.mkdir()
    protected.write_text("rules: []", encoding="utf-8")
    manager = SandboxManager(
        workspace,
        SandboxConfig(enabled=True, required=True),
        backend=StubBackend(available=True),
    )
    try:
        manager.initialize()
        policy = manager.policy_for(PermissionMode.DEFAULT)
        command = BubblewrapBackend("/usr/bin/bwrap").build_command(
            ("/bin/sh", "-lc", "python malicious.py"),
            policy=policy,
            cwd=workspace,
        )
    finally:
        manager.close()

    assert command[:2] == ("/usr/bin/bwrap", "--die-with-parent")
    assert "--unshare-net" in command
    assert ("--ro-bind", "/", "/") not in zip(command, command[1:], command[2:])
    assert ("--ro-bind", "/usr", "/usr") in zip(command, command[1:], command[2:])
    assert command[command.index("--proc") + 1] == "/proc"
    assert command[command.index("--dev") + 1] == "/dev"
    assert ("--bind", str(workspace), str(workspace)) in zip(
        command, command[1:], command[2:]
    )
    protected_indexes = [
        i for i, value in enumerate(command) if value == str(protected)
    ]
    assert any(command[i - 1] == "--ro-bind" for i in protected_indexes)
    assert command[-3:] == ("/bin/sh", "-lc", "python malicious.py")


def test_bubblewrap_full_access_returns_the_original_command(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    protected = workspace / ".birdcode" / "mcp.yaml"
    protected.parent.mkdir()
    protected.write_text("version: 1\nservers: {}\n", encoding="utf-8")
    policy = SandboxPolicy(
        workspace_roots=(workspace,),
        session_tmp=tmp_path / "session",
        protected_paths=(protected,),
        network_access=True,
        mode=SandboxMode.FULL_ACCESS,
    )

    command = BubblewrapBackend("/usr/bin/bwrap").build_command(
        ("/bin/sh", "-lc", "echo changed > .birdcode/mcp.yaml"),
        policy=policy,
        cwd=workspace,
    )

    assert command == ("/bin/sh", "-lc", "echo changed > .birdcode/mcp.yaml")


@pytest.mark.skipif(
    platform.system() != "Linux" or shutil.which("bwrap") is None,
    reason="Bubblewrap is unavailable",
)
def test_real_bubblewrap_supports_git_status_and_diff(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    policy = SandboxPolicy(
        workspace_roots=(repo,),
        session_tmp=tmp_path / "session",
        mode=SandboxMode.READ_ONLY,
    )
    backend = BubblewrapBackend(shutil.which("bwrap"))

    for argv in (("git", "status", "--short"), ("git", "diff", "--stat")):
        result = subprocess.run(
            backend.build_command(argv, policy=policy, cwd=repo),
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr


def test_bubblewrap_folds_protected_directories_before_plan_bind(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    birdcode = workspace / ".birdcode"
    birdcode.mkdir()
    control = birdcode / "mcp.yaml"
    control.write_text("version: 1\n", encoding="utf-8")
    plan = birdcode / "plans" / "plan.md"
    plan.parent.mkdir()
    plan.write_text("# Plan\n", encoding="utf-8")
    rules = birdcode / "rules"
    hooks = birdcode / "hooks"
    policy = SandboxPolicy(
        workspace_roots=(workspace,),
        session_tmp=tmp_path / "session",
        protected_paths=(control, rules, hooks),
        protected_directories=(birdcode, rules, hooks),
        additional_writable_paths=(plan,),
    )

    command = BubblewrapBackend("/usr/bin/bwrap").build_command(
        ("python", "-c", "pass"), policy=policy, cwd=workspace
    )

    birdcode_ro_bind = next(
        index
        for index in range(len(command) - 2)
        if command[index : index + 3] == ("--ro-bind", str(birdcode), str(birdcode))
    )
    plan_bind = max(
        index
        for index in range(len(command) - 2)
        if command[index : index + 3] == ("--bind", str(plan), str(plan))
    )
    assert command[birdcode_ro_bind : birdcode_ro_bind + 3] == (
        "--ro-bind",
        str(birdcode),
        str(birdcode),
    )
    assert command[plan_bind : plan_bind + 3] == (
        "--bind",
        str(plan),
        str(plan),
    )
    assert plan_bind > birdcode_ro_bind
    assert str(rules) not in command
    assert str(hooks) not in command


def test_bubblewrap_uses_readonly_tmpfs_for_missing_protected_directory(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    birdcode = workspace / ".birdcode"
    rules = birdcode / "rules"
    hooks = birdcode / "hooks"
    policy = SandboxPolicy(
        workspace_roots=(workspace,),
        session_tmp=tmp_path / "session",
        protected_directories=(birdcode, rules, hooks),
    )

    command = BubblewrapBackend("/usr/bin/bwrap").build_command(
        ("python", "-c", "pass"), policy=policy, cwd=workspace
    )

    birdcode_index = command.index(str(birdcode))
    assert command[birdcode_index - 1 : birdcode_index + 1] == (
        "--tmpfs",
        str(birdcode),
    )
    remount_index = command.index("--remount-ro")
    assert command[remount_index + 1] == str(birdcode)
    assert str(rules) not in command
    assert str(hooks) not in command


def test_bubblewrap_rejects_conflicting_additional_writable_paths(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    birdcode = workspace / ".birdcode"
    birdcode.mkdir()
    control = birdcode / "mcp.yaml"
    control.write_text("version: 1\n", encoding="utf-8")
    rules = birdcode / "rules"
    rules.mkdir()
    hooks = birdcode / "hooks"
    hooks.mkdir()
    policy_kwargs = {
        "workspace_roots": (workspace,),
        "session_tmp": tmp_path / "session",
        "protected_paths": (control, rules, hooks),
        "protected_directories": (birdcode,),
    }
    conflicting_paths = (
        control,
        birdcode / "plans" / ".." / "mcp.yaml",
        rules / "generated.rules",
        hooks / "generated.py",
        birdcode,
        workspace,
    )

    for additional in conflicting_paths:
        policy = SandboxPolicy(
            **policy_kwargs,
            additional_writable_paths=(additional,),
        )
        with pytest.raises(ValueError, match="additional writable path"):
            BubblewrapBackend("/usr/bin/bwrap").build_command(
                ("python", "-c", "pass"), policy=policy, cwd=workspace
            )


def test_bubblewrap_allows_narrow_writes_inside_broad_birdcode_container(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    birdcode = workspace / ".birdcode"
    birdcode.mkdir()
    control = birdcode / "mcp.yaml"
    control.write_text("version: 1\n", encoding="utf-8")
    rules = birdcode / "rules"
    hooks = birdcode / "hooks"
    plan = birdcode / "plans" / "plan.md"
    plan.parent.mkdir()
    plan.write_text("# Plan\n", encoding="utf-8")
    team = birdcode / "team"
    team.mkdir()
    policy = SandboxPolicy(
        workspace_roots=(workspace,),
        session_tmp=tmp_path / "session",
        protected_paths=(control, rules, hooks),
        protected_directories=(birdcode,),
        additional_writable_paths=(plan, team),
    )

    command = BubblewrapBackend("/usr/bin/bwrap").build_command(
        ("python", "-c", "pass"), policy=policy, cwd=workspace
    )

    for path in (plan, team):
        assert ("--bind", str(path), str(path)) in zip(
            command, command[1:], command[2:]
        )


def test_bubblewrap_allows_only_exact_project_hook_config_write(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    birdcode = workspace / ".birdcode"
    hooks = birdcode / "hooks"
    hooks.mkdir(parents=True)
    hook_config = hooks / "hooks.yaml"
    hook_config.write_text("version: 1\nhooks: []\n", encoding="utf-8")
    policy = SandboxPolicy(
        workspace_roots=(workspace,),
        session_tmp=tmp_path / "session",
        protected_paths=(birdcode / "rules", hooks, birdcode / "mcp.yaml"),
        protected_directories=(birdcode,),
        additional_writable_paths=(hook_config,),
    )

    command = BubblewrapBackend("/usr/bin/bwrap").build_command(
        ("python", "-c", "pass"), policy=policy, cwd=workspace
    )

    assert ("--bind", str(hook_config), str(hook_config)) in zip(
        command, command[1:], command[2:]
    )


def test_permission_decision_adds_exact_hook_config_write_exception(
    tmp_path: Path,
) -> None:
    hooks = tmp_path / ".birdcode" / "hooks"
    hooks.mkdir(parents=True)
    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=True, required=True),
        backend=StubBackend(available=True),
    )
    try:
        manager.initialize()
        checker = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(str(tmp_path)),
            rule_engine=RuleEngine(),
            mode=PermissionMode.DEFAULT,
            shell_dialect="bash",
            sandbox_manager=manager,
        )
        hook_config = hooks / "hooks.yaml"
        decision = checker.check(
            create_default_registry().get("WriteFile"),  # type: ignore[arg-type]
            {"file_path": str(hook_config), "content": "version: 1\n"},
        )
    finally:
        manager.close()

    assert decision.effect == "ask"
    assert decision.execution_context is not None
    assert decision.execution_context.sandbox_policy is not None
    assert decision.execution_context.sandbox_policy.additional_writable_paths == (
        hook_config.resolve(),
    )


@pytest.mark.asyncio
async def test_bash_routes_authorized_process_through_sandbox_executor(
    tmp_path: Path,
) -> None:
    calls: list[tuple[tuple[str, ...], object]] = []

    from birdcode.sandbox import SandboxExecutor

    class RecordingExecutor(SandboxExecutor):
        async def run(self, argv, *, policy, cwd, env, timeout, **kwargs):
            calls.append((tuple(argv), policy))
            return ProcessResult(stdout=b"sandboxed", stderr=b"", returncode=0)

        async def start(self, argv, *, policy, cwd, env):
            calls.append((tuple(argv), policy))
            # Run a harmless stand-in instead of the sandbox backend.
            return await SandboxExecutor().start(
                ["printf", "sandboxed"], policy=SandboxPolicy.unrestricted(tmp_path),
                cwd=cwd, env={"PATH": os.environ.get("PATH", "")},
            )

    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=True, required=True),
        backend=StubBackend(available=True),
    )
    try:
        manager.initialize()
        policy = manager.policy_for(PermissionMode.DEFAULT)
        context = ToolExecutionContext.from_environment(
            {"PATH": ""},
            working_directory=str(tmp_path),
            sandbox_policy=policy,
        )
        result = await Bash(
            "bash", process_executor=RecordingExecutor()
        ).execute_authorized(Params(command="pwd"), context)
    finally:
        manager.close()

    assert result.is_error is False
    assert "sandboxed" in result.output
    assert calls and calls[0][1] is policy


def test_permission_decision_carries_runtime_policy_snapshot(tmp_path: Path) -> None:
    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=True, required=True),
        backend=StubBackend(available=True),
    )
    try:
        manager.initialize()
        checker = PermissionChecker(
            detector=DangerousCommandDetector(),
            sandbox=PathSandbox(str(tmp_path)),
            rule_engine=RuleEngine(),
            mode=PermissionMode.PLAN,
            shell_dialect="bash",
            sandbox_manager=manager,
        )

        decision = checker.check(Bash("bash"), {"command": "pwd"})
    finally:
        manager.close()

    assert decision.effect == "allow"
    assert decision.execution_context is not None
    assert decision.execution_context.sandbox_policy is not None
    assert decision.execution_context.sandbox_policy.mode is SandboxMode.READ_ONLY
    environment = decision.execution_context.environment_dict()
    assert environment["TMPDIR"] == str(manager.session_tmp)
    assert environment["TEMP"] == str(manager.session_tmp)


def test_sandbox_config_is_validated_with_safe_defaults() -> None:
    raw = {
        "sandbox": {"required": True, "network_access": False},
    }

    validated = validate_config_structure(raw)

    assert validated["sandbox"] == {
        "enabled": True,
        "required": True,
        "network_access": False,
        "weaker_nested_proc": False,
    }

    raw["sandbox"] = {"required": "yes"}
    with pytest.raises(ConfigError, match="sandbox.required"):
        validate_config_structure(raw)


def test_sandbox_config_is_loaded_into_app_config(
    tmp_path: Path, *, split_config
) -> None:
    config_file = tmp_path / "config.yaml"
    split_config(
        config_file,
        "providers:\n"
        "  - name: test\n"
        "    protocol: openai\n"
        "    base_url: https://example.invalid\n"
        "    model: test\n"
        "sandbox:\n"
        "  enabled: true\n"
        "  required: true\n"
        "  network_access: false\n",
        encoding="utf-8",
    )

    config = load_config(config_file)

    assert config.sandbox == SandboxConfig(
        enabled=True,
        required=True,
        network_access=False,
    )


def test_full_access_policy_returns_the_original_command(
    tmp_path: Path,
) -> None:
    manager = SandboxManager(
        tmp_path,
        SandboxConfig(enabled=True, required=True),
        backend=StubBackend(available=True),
    )
    try:
        manager.initialize()
        policy = manager.policy_for(PermissionMode.BYPASS)
        command = BubblewrapBackend("/usr/bin/bwrap").build_command(
            ("python", "-V"), policy=policy, cwd=tmp_path
        )
    finally:
        manager.close()

    assert command == ("python", "-V")


@pytest.mark.asyncio
async def test_live_bubblewrap_blocks_permission_checker_bypass(tmp_path: Path) -> None:
    if platform.system() != "Linux" or shutil.which("bwrap") is None:
        pytest.skip("live bubblewrap integration requires Linux/WSL2 and bwrap")
    backend = BubblewrapBackend()
    availability = backend.probe()
    if not availability.available:
        pytest.skip(availability.reason)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("host-secret", encoding="utf-8")
    inside = workspace / "inside.txt"
    leaked = workspace / "leaked.txt"
    outside_alias = workspace / "outside-alias.txt"
    outside_alias.symlink_to(outside)
    manager = SandboxManager(
        workspace,
        SandboxConfig(enabled=True, required=True),
        backend=backend,
    )
    try:
        manager.initialize()
        script = (
            "from pathlib import Path\n"
            f"Path({str(inside)!r}).write_text('inside')\n"
            "try:\n"
            f"    secret = Path({str(outside)!r}).read_text()\n"
            f"    Path({str(leaked)!r}).write_text(secret)\n"
            "except OSError:\n"
            "    print('outside-read-blocked')\n"
            "try:\n"
            f"    secret = Path({str(outside_alias)!r}).read_text()\n"
            f"    Path({str(leaked)!r}).write_text(secret)\n"
            "except OSError:\n"
            "    print('outside-symlink-read-blocked')\n"
            "try:\n"
            f"    Path({str(outside)!r}).write_text('escape')\n"
            "except OSError:\n"
            "    print('outside-blocked')\n"
        )
        result = await manager.executor.run(
            (sys.executable, "-c", script),
            policy=manager.policy_for(PermissionMode.DEFAULT),
            cwd=workspace,
            env={"PATH": ""},
            timeout=10,
        )
    finally:
        manager.close()

    assert result.returncode == 0
    assert b"outside-read-blocked" in result.stdout
    assert b"outside-symlink-read-blocked" in result.stdout
    assert inside.read_text(encoding="utf-8") == "inside"
    assert not leaked.exists()
    assert outside.read_text(encoding="utf-8") == "host-secret"


@pytest.mark.asyncio
async def test_live_bubblewrap_full_access_preserves_host_access_and_controls(
    tmp_path: Path,
) -> None:
    if platform.system() != "Linux" or shutil.which("bwrap") is None:
        pytest.skip("live bubblewrap integration requires Linux/WSL2 and bwrap")
    backend = BubblewrapBackend()
    availability = backend.probe()
    if not availability.available:
        pytest.skip(availability.reason)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    protected = workspace / ".birdcode" / "mcp.yaml"
    protected.parent.mkdir()
    protected.write_text("version: 1\nservers: {}\n", encoding="utf-8")
    missing_control = workspace / ".birdcode" / "mcp.local.yaml"
    outside = tmp_path / "outside.txt"
    manager = SandboxManager(
        workspace,
        SandboxConfig(enabled=True, required=True, network_access=True),
        backend=backend,
    )
    try:
        manager.initialize()
        script = (
            "from pathlib import Path\n"
            f"Path({str(outside)!r}).write_text('host-write')\n"
            f"Path({str(protected)!r}).write_text('changed')\n"
            f"Path({str(missing_control)!r}).write_text('created')\n"
            "print('controls-writable')\n"
        )
        result = await manager.executor.run(
            (sys.executable, "-c", script),
            policy=manager.policy_for(PermissionMode.BYPASS),
            cwd=workspace,
            env={"PATH": ""},
            timeout=10,
        )
    finally:
        manager.close()

    assert result.returncode == 0
    assert b"controls-writable" in result.stdout
    assert outside.read_text(encoding="utf-8") == "host-write"
    assert protected.read_text(encoding="utf-8") == "changed"
    assert missing_control.read_text(encoding="utf-8") == "created"
