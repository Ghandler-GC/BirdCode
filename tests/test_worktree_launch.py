from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from birdcode.__main__ import _build_parser
from birdcode.agents.tool_filter import ASYNC_AGENT_ALLOWED_TOOLS
from birdcode.memory.session import SessionManager, SessionMeta
from birdcode.worktree.launch import prepare_launch_context, resume_launch_context
from birdcode.worktree.manager import WorktreeManager


def _init_git_repo(path: Path) -> None:
    subprocess.run(["git", "init"], cwd=path, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=path,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"], cwd=path, check=True
    )
    (path / "tracked.txt").write_text("base", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=path, check=True)
    subprocess.run(
        ["git", "commit", "-m", "base"],
        cwd=path,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git_repo(repo)
    return repo


@pytest.fixture(autouse=True)
def restore_working_directory() -> None:
    original = Path.cwd()
    original_chdir = os.chdir
    try:
        yield
    finally:
        original_chdir(original)


def test_cli_accepts_workspace_bound_launch_options(git_repo: Path) -> None:
    args = _build_parser().parse_args(["-C", str(git_repo), "--worktree"])

    assert args.cd == str(git_repo)
    assert args.worktree is True
    assert args.worktree_base == "HEAD"


def test_cli_accepts_explicit_worktree_management_commands(git_repo: Path) -> None:
    parser = _build_parser()

    listed = parser.parse_args(["-C", str(git_repo), "worktree", "list"])
    resumed = parser.parse_args(
        ["-C", str(git_repo), "worktree", "resume", "wt-123"]
    )
    removed = parser.parse_args(
        ["-C", str(git_repo), "worktree", "remove", "wt-123", "--force"]
    )

    assert listed.worktree_action == "list"
    assert resumed.worktree_action == "resume"
    assert resumed.worktree_id == "wt-123"
    assert removed.worktree_action == "remove"
    assert removed.force is True


@pytest.mark.asyncio
async def test_explicit_resume_uses_existing_worktree_without_owning_it(
    git_repo: Path, tmp_path: Path
) -> None:
    home = tmp_path / "home"
    created = await prepare_launch_context(
        git_repo, use_worktree=True, home=home
    )
    assert created.managed_worktree_id is not None
    assert created.worktree_root is not None

    resumed = await resume_launch_context(
        git_repo, created.managed_worktree_id, home=home
    )
    await resumed.discard_if_unclaimed()

    assert resumed.workspace_root == created.worktree_root
    assert created.worktree_root.exists()


def test_cli_lists_and_removes_managed_worktrees(
    git_repo: Path, tmp_path: Path
) -> None:
    home = tmp_path / "home"
    context = asyncio.run(
        prepare_launch_context(git_repo, use_worktree=True, home=home)
    )
    assert context.managed_worktree_id is not None
    environment = {**os.environ, "HOME": str(home)}
    root = Path(__file__).parents[1]

    listed = subprocess.run(
        [sys.executable, "-m", "birdcode", "-C", str(git_repo), "worktree", "list"],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    removed = subprocess.run(
        [
            sys.executable,
            "-m",
            "birdcode",
            "-C",
            str(git_repo),
            "worktree",
            "remove",
            context.managed_worktree_id,
        ],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert listed.returncode == 0
    assert context.managed_worktree_id in listed.stdout
    assert "session-" in listed.stdout
    assert removed.returncode == 0
    assert context.worktree_root is not None
    assert not context.worktree_root.exists()


def test_cli_does_not_leave_worktree_when_runtime_config_fails(
    git_repo: Path, tmp_path: Path
) -> None:
    home = tmp_path / "home"
    environment = {**os.environ, "HOME": str(home)}

    result = subprocess.run(
        [sys.executable, "-m", "birdcode", "-C", str(git_repo), "--worktree"],
        cwd=Path(__file__).parents[1],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 1
    assert "No user provider file found" in result.stderr
    assert "~/.birdcode/providers.yaml" in result.stderr
    worktrees = list((home / ".birdcode" / "worktrees").glob("*/wt-*"))
    assert worktrees == []


def test_cli_rolls_back_worktree_when_destination_config_is_invalid(
    git_repo: Path, tmp_path: Path, *, split_config
) -> None:
    project_config = git_repo / ".birdcode" / "config.yaml"
    project_config.parent.mkdir()
    project_config.write_text(
        "worktree:\n  symlink_directories:\n    - .venv\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=git_repo, check=True)
    subprocess.run(
        ["git", "commit", "-m", "old config"],
        cwd=git_repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "branch", "old-config"], cwd=git_repo, check=True)
    project_config.write_text("worktree:\n  stale_cutoff_hours: 12\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=git_repo, check=True)
    subprocess.run(
        ["git", "commit", "-m", "current config"],
        cwd=git_repo,
        check=True,
        capture_output=True,
    )
    home = tmp_path / "home"
    user_config = home / ".birdcode" / "config.yaml"
    user_config.parent.mkdir(parents=True)
    split_config(
        user_config,
        "providers:\n"
        "  - name: test\n"
        "    protocol: openai\n"
        "    base_url: http://localhost\n"
        "    model: test\n",
        encoding="utf-8",
    )
    environment = {**os.environ, "HOME": str(home)}

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "birdcode",
            "-C",
            str(git_repo),
            "--trust-project",
            "--worktree",
            "--worktree-base",
            "old-config",
        ],
        cwd=Path(__file__).parents[1],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 1
    assert "symlink_directories" in result.stderr
    assert list((home / ".birdcode" / "worktrees").glob("*/wt-*")) == []


def test_cli_loads_hooks_from_target_commit_and_rolls_back_on_failure(
    git_repo: Path, tmp_path: Path, *, split_config
) -> None:
    hook_file = git_repo / ".birdcode" / "hooks" / "hooks.yaml"
    hook_file.parent.mkdir(parents=True)
    hook_file.write_text("version: 2\nhooks: []\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=git_repo, check=True)
    subprocess.run(
        ["git", "commit", "-m", "invalid target hooks"],
        cwd=git_repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "branch", "invalid-hooks"], cwd=git_repo, check=True)
    hook_file.unlink()
    subprocess.run(["git", "add", "."], cwd=git_repo, check=True)
    subprocess.run(
        ["git", "commit", "-m", "valid source"],
        cwd=git_repo,
        check=True,
        capture_output=True,
    )
    home = tmp_path / "home"
    user_config = home / ".birdcode" / "config.yaml"
    user_config.parent.mkdir(parents=True)
    split_config(
        user_config,
        "providers:\n"
        "  - name: test\n"
        "    protocol: openai\n"
        "    base_url: http://localhost\n"
        "    model: test\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "birdcode",
            "-C",
            str(git_repo),
            "--trust-project",
            "--worktree",
            "--worktree-base",
            "invalid-hooks",
            "-p",
            "hello",
        ],
        cwd=Path(__file__).parents[1],
        env={**os.environ, "HOME": str(home)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 1
    assert "Hook config" in result.stderr
    assert list((home / ".birdcode" / "worktrees").glob("*/wt-*")) == []


def test_cli_rolls_back_worktree_when_runtime_construction_fails(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    import birdcode.__main__ as entrypoint

    home = tmp_path / "home"
    user_config = home / ".birdcode" / "config.yaml"
    user_config.parent.mkdir(parents=True)
    split_config(
        user_config,
        "providers:\n"
        "  - name: test\n"
        "    protocol: openai\n"
        "    base_url: http://localhost\n"
        "    model: test\n"
        "    api_key: test-key\n"
        "sandbox:\n"
        "  enabled: false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "birdcode",
            "-C",
            str(git_repo),
            "--trust-project",
            "--worktree",
            "-p",
            "hello",
        ],
    )

    with (
        patch(
            "birdcode.langgraph_runtime.agent.LangChainRuntimeAgent",
            side_effect=RuntimeError("runtime construction failed"),
        ),
        pytest.raises(RuntimeError, match="runtime construction failed"),
    ):
        entrypoint.main()

    assert list((home / ".birdcode" / "worktrees").glob("*/wt-*")) == []


def test_cli_rolls_back_worktree_when_sandbox_initialization_raises(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    import birdcode.__main__ as entrypoint

    home = tmp_path / "home"
    user_config = home / ".birdcode" / "config.yaml"
    user_config.parent.mkdir(parents=True)
    split_config(
        user_config,
        "providers:\n"
        "  - name: test\n"
        "    protocol: openai\n"
        "    base_url: http://localhost\n"
        "    model: test\n"
        "    api_key: test-key\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "birdcode",
            "-C",
            str(git_repo),
            "--trust-project",
            "--worktree",
            "-p",
            "hello",
        ],
    )

    with (
        patch.object(
            entrypoint.SandboxManager,
            "initialize",
            side_effect=OSError("sandbox initialization failed"),
        ),
        pytest.raises(OSError, match="sandbox initialization failed"),
    ):
        entrypoint.main()

    assert list((home / ".birdcode" / "worktrees").glob("*/wt-*")) == []


def test_cli_rolls_back_worktree_when_sandbox_construction_raises(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    import birdcode.__main__ as entrypoint

    home = tmp_path / "home"
    user_config = home / ".birdcode" / "config.yaml"
    user_config.parent.mkdir(parents=True)
    split_config(
        user_config,
        "providers:\n"
        "  - name: test\n"
        "    protocol: openai\n"
        "    base_url: http://localhost\n"
        "    model: test\n"
        "    api_key: test-key\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "birdcode",
            "-C",
            str(git_repo),
            "--trust-project",
            "--worktree",
            "-p",
            "hello",
        ],
    )

    with (
        patch.object(
            entrypoint,
            "SandboxManager",
            side_effect=RuntimeError("sandbox construction failed"),
        ),
        pytest.raises(RuntimeError, match="sandbox construction failed"),
    ):
        entrypoint.main()

    assert list((home / ".birdcode" / "worktrees").glob("*/wt-*")) == []


def test_cli_rolls_back_worktree_when_entering_target_fails(
    git_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    import birdcode.__main__ as entrypoint

    home = tmp_path / "home"
    user_config = home / ".birdcode" / "config.yaml"
    user_config.parent.mkdir(parents=True)
    split_config(
        user_config,
        "providers:\n"
        "  - name: test\n"
        "    protocol: openai\n"
        "    base_url: http://localhost\n"
        "    model: test\n"
        "    api_key: test-key\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "birdcode",
            "-C",
            str(git_repo),
            "--trust-project",
            "--worktree",
            "-p",
            "hello",
        ],
    )
    original_chdir = os.chdir

    def fail_for_managed_worktree(path: str | os.PathLike[str]) -> None:
        if Path(path).name.startswith("wt-"):
            raise OSError("cannot enter managed worktree")
        original_chdir(path)

    monkeypatch.setattr(os, "chdir", fail_for_managed_worktree)

    with pytest.raises(SystemExit):
        entrypoint.main()

    assert list((home / ".birdcode" / "worktrees").glob("*/wt-*")) == []


@pytest.mark.asyncio
async def test_managed_launch_creates_external_detached_worktree(
    git_repo: Path, tmp_path: Path
) -> None:
    home = tmp_path / "home"

    context = await prepare_launch_context(
        git_repo,
        use_worktree=True,
        base_ref="HEAD",
        home=home,
    )

    expected_parent = home / ".birdcode" / "worktrees" / context.repository_id
    assert context.repository_root == git_repo.resolve()
    assert context.worktree_root is not None
    assert context.worktree_root.parent == expected_parent
    assert context.managed_worktree_id == context.worktree_root.name
    assert not context.workspace_root.is_relative_to(git_repo.resolve())
    symbolic_ref = await asyncio.to_thread(
        subprocess.run,
        ["git", "symbolic-ref", "-q", "HEAD"],
        cwd=context.workspace_root,
        capture_output=True,
        check=False,
    )
    assert symbolic_ref.returncode != 0


@pytest.mark.asyncio
async def test_normal_launch_keeps_selected_workspace(git_repo: Path) -> None:
    context = await prepare_launch_context(git_repo, use_worktree=False)

    assert context.repository_root == git_repo.resolve()
    assert context.workspace_root == git_repo.resolve()
    assert context.managed_worktree_id is None
    assert context.worktree_root is None


def test_worktree_is_not_a_model_visible_workspace_switch() -> None:
    assert "EnterWorktree" not in ASYNC_AGENT_ALLOWED_TOOLS
    assert "ExitWorktree" not in ASYNC_AGENT_ALLOWED_TOOLS
    assert not hasattr(WorktreeManager, "enter")
    assert not hasattr(WorktreeManager, "exit")


def test_non_git_workspace_can_initialize_without_creating_a_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    workspace = tmp_path / "notes"
    workspace.mkdir()
    monkeypatch.setenv("HOME", str(home))

    manager = WorktreeManager(str(workspace))

    assert Path(manager.worktree_dir).is_relative_to(
        home / ".birdcode" / "worktrees"
    )


@pytest.mark.asyncio
async def test_session_metadata_records_its_workspace_binding(
    git_repo: Path, tmp_path: Path
) -> None:
    context = await prepare_launch_context(
        git_repo,
        use_worktree=True,
        home=tmp_path / "home",
    )
    manager = SessionManager(
        str(context.workspace_root),
        repository_root=context.repository_root,
        managed_worktree_id=context.managed_worktree_id,
    )

    session = manager.create()
    loaded = SessionMeta.load(
        context.workspace_root
        / ".birdcode"
        / "sessions"
        / f"{session.session_id}.meta"
    )

    assert loaded is not None
    assert loaded.repository_root == str(context.repository_root)
    assert loaded.workspace_root == str(context.workspace_root)
    assert loaded.managed_worktree_id == context.managed_worktree_id


@pytest.mark.asyncio
async def test_managed_launch_does_not_copy_or_link_local_artifacts(
    git_repo: Path, tmp_path: Path
) -> None:
    (git_repo / ".env").write_text("SECRET=value", encoding="utf-8")
    (git_repo / "settings.local.json").write_text("{}", encoding="utf-8")
    (git_repo / ".venv").mkdir()
    (git_repo / "ignored.txt").write_text("local", encoding="utf-8")
    (git_repo / ".gitignore").write_text(".env\n.venv/\nignored.txt\n", encoding="utf-8")
    (git_repo / ".worktreeinclude").write_text("ignored.txt\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore", ".worktreeinclude"], cwd=git_repo, check=True)
    subprocess.run(
        ["git", "commit", "-m", "ignore local files"],
        cwd=git_repo,
        check=True,
        capture_output=True,
    )
    context = await prepare_launch_context(
        git_repo,
        use_worktree=True,
        home=tmp_path / "home",
    )

    assert not (context.workspace_root / ".env").exists()
    assert not (context.workspace_root / "settings.local.json").exists()
    assert not (context.workspace_root / ".venv").exists()
    assert not (context.workspace_root / "ignored.txt").exists()


@pytest.mark.asyncio
async def test_managed_launch_preserves_selected_repository_subdirectory(
    git_repo: Path, tmp_path: Path
) -> None:
    selected = git_repo / "packages" / "web"
    selected.mkdir(parents=True)
    (selected / "app.py").write_text("print('ok')", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=git_repo, check=True)
    subprocess.run(
        ["git", "commit", "-m", "add nested package"],
        cwd=git_repo,
        check=True,
        capture_output=True,
    )

    context = await prepare_launch_context(
        selected,
        use_worktree=True,
        home=tmp_path / "home",
    )

    assert context.worktree_root is not None
    assert context.workspace_root == context.worktree_root / "packages" / "web"
    assert (context.workspace_root / "app.py").exists()


@pytest.mark.asyncio
async def test_unclaimed_managed_launch_can_be_discarded(
    git_repo: Path, tmp_path: Path
) -> None:
    context = await prepare_launch_context(
        git_repo,
        use_worktree=True,
        home=tmp_path / "home",
    )
    assert context.worktree_root is not None
    worktree_root = context.worktree_root

    await context.discard_if_unclaimed()

    assert not worktree_root.exists()


def test_session_resume_rejects_metadata_from_another_workspace(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first_manager = SessionManager(str(first))
    session = first_manager.create()
    second_sessions = second / ".birdcode" / "sessions"
    second_sessions.mkdir(parents=True)
    shutil.copy2(
        first / ".birdcode" / "sessions" / f"{session.session_id}.meta",
        second_sessions,
    )

    assert SessionManager(str(second)).resume(session.session_id) is None
