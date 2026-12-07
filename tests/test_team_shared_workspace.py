"""In-process teammates work in the lead's project directory.

Every teammate sees the others' edits at once, so dependent tasks and the
lead's acceptance check look at the real result and nothing has to be merged
back. Each teammate keeps its own read records, so a file another teammate
changed after you read it must be read again before you can edit it.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from birdcode.agents.parser import AgentDef
from birdcode.tools import ToolRegistry


def _parent(tmp_path: Path):
    from birdcode.filehistory import FileHistory
    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent as Agent
    from birdcode.permissions import PermissionMode
    from birdcode.shell_analysis import ShellDialect
    from birdcode.tools.edit_file import EditFile
    from birdcode.tools.file_state_cache import FileStateCache
    from birdcode.tools.read_file import ReadFile
    from birdcode.tools.write_file import WriteFile

    root = tmp_path / "project"
    root.mkdir()
    (root / "BIRDCODE.md").write_text("PROJECT_INSTRUCTIONS_UNIQUE", encoding="utf-8")
    state = FileStateCache()
    history = FileHistory(str(root), "lead-session", storage_root=str(root / ".birdcode")).for_scope("lead")
    registry = ToolRegistry()
    registry.register(ReadFile(file_state_cache=state))
    registry.register(WriteFile(file_state_cache=state, file_history=history))
    registry.register(EditFile(file_state_cache=state, file_history=history))
    parent = Agent(registry=registry, protocol="anthropic", work_dir=str(root))
    parent.file_history = history
    parent.permission_mode = PermissionMode.DEFAULT
    parent.permission_checker = MagicMock()
    parent.permission_checker.shell_dialect = ShellDialect.BASH
    parent.permission_checker.mcp_policy = None
    parent.permission_checker.sandbox_manager = None
    parent._full_registry = None
    parent.max_iterations = 10
    parent.context_window = 1000
    parent.hook_engine = None
    parent.task_supervisor = None
    parent.agent_id = "lead"
    parent.trace_id = "trace"
    parent.project_instructions_content = "PROJECT_INSTRUCTIONS_UNIQUE"
    return parent, root, state


def _agent_tool(parent):
    from birdcode.teams.models import AgentTeam, BackendType
    from birdcode.tools.agent_tool import AgentTool

    definition = AgentDef(
        agent_type="general-purpose",
        when_to_use="work",
        permission_mode="default",
        tools=["ReadFile", "WriteFile", "EditFile"],
    )
    loader = MagicMock()
    loader.get.return_value = definition
    team = AgentTeam(name="team", lead_agent_id="lead")
    team_manager = MagicMock()
    team_manager.get_team.return_value = team
    team_manager.detect_backend.return_value = BackendType.IN_PROCESS
    worktree_manager = MagicMock()
    worktree_manager.create = AsyncMock(side_effect=AssertionError("no worktree for in-process teammates"))
    task_manager = MagicMock()
    children: list = []

    def launch(**kwargs):
        children.append(kwargs["agent"])
        return f"task-{len(children)}"

    task_manager.launch.side_effect = launch
    trace_manager = MagicMock()
    trace_manager.create.side_effect = [MagicMock(agent_id="a-id"), MagicMock(agent_id="b-id")]
    tool = AgentTool(
        agent_loader=loader,
        task_manager=task_manager,
        trace_manager=trace_manager,
        parent_agent=parent,
        worktree_manager=worktree_manager,
        team_manager=team_manager,
    )
    return tool, team_manager, worktree_manager, children


async def _spawn(tool, name: str):
    from birdcode.tools.agent_tool import AgentToolParams

    return await tool.execute(
        AgentToolParams(prompt="work", description="work", name=name, team_name="team")
    )


@pytest.mark.asyncio
async def test_in_process_teammate_works_in_the_lead_project_directory(tmp_path: Path) -> None:
    parent, root, parent_state = _parent(tmp_path)
    tool, team_manager, worktree_manager, children = _agent_tool(parent)

    result = await _spawn(tool, "worker")

    assert not result.is_error, result.output
    worktree_manager.create.assert_not_awaited()
    [child] = children
    assert Path(child.work_dir) == root
    member = team_manager.register_member.call_args.args[1]
    assert member.worktree_path == ""
    # Its history is recorded so deleting the team can remove it.
    assert member.session_id == child.session_id
    assert member.checkpoint_path == str(child.checkpoint_path)
    assert member.session_dir == str(child.session_dir)
    assert str(root) in result.output and "Worktree" not in result.output
    assert "end your turn" in result.output and "sleep" in result.output
    # Own read records; history recorded under the lead's project.
    read_tool = child.registry.get("ReadFile")
    assert read_tool._state_cache is not parent_state
    assert child.file_history is not parent.file_history
    assert Path(child.file_history._coordinator.workspace_root) == root.resolve()
    assert "PROJECT_INSTRUCTIONS_UNIQUE" in child.instructions_content
    assert "isolated Git worktree" not in child.instructions_content
    assert "share the project directory" in child.instructions_content


@pytest.mark.asyncio
async def test_teammate_cannot_overwrite_a_file_another_teammate_changed_after_its_read(
    tmp_path: Path,
) -> None:
    from birdcode.tools.base import ToolExecutionContext
    from birdcode.tools.edit_file import Params as EditParams
    from birdcode.tools.read_file import Params as ReadParams

    parent, root, _state = _parent(tmp_path)
    tool, _manager, _worktrees, children = _agent_tool(parent)
    await _spawn(tool, "a")
    await _spawn(tool, "b")
    a, b = children
    target = root / "textkit.py"
    target.write_text("def slugify(): pass\ndef word_count(): pass\n", encoding="utf-8")
    context = ToolExecutionContext(working_directory=str(root))

    async def read(agent):
        return await agent.registry.get("ReadFile").execute_authorized(ReadParams(file_path="textkit.py"), context)

    async def edit(agent, old: str, new: str):
        return await agent.registry.get("EditFile").execute_authorized(
            EditParams(file_path="textkit.py", old_string=old, new_string=new), context
        )

    assert not (await read(a)).is_error
    assert not (await read(b)).is_error
    assert not (await edit(b, "def word_count(): pass", "def word_count(): return 0")).is_error

    stale = await edit(a, "def slugify(): pass", "def slugify(): return ''")

    assert stale.is_error and "modified since last read" in stale.output
    assert "return 0" in target.read_text(encoding="utf-8")
    # While b's turn is still running the file stays b's, so /rewind can tell
    # whose version to restore; the refusal says so in terms a model can act on.
    assert not (await read(a)).is_error
    busy = await edit(a, "def slugify(): pass", "def slugify(): return ''")
    assert busy.is_error and "another agent" in busy.output and "other files" in busy.output
    # Once b's turn ends, a can edit after reading again, keeping b's change.
    b.file_history.make_snapshot(1, "b finished its turn")
    assert not (await read(a)).is_error
    assert not (await edit(a, "def slugify(): pass", "def slugify(): return ''")).is_error
    final = target.read_text(encoding="utf-8")
    assert "return ''" in final and "return 0" in final


def test_worktree_sub_agent_file_worker_keeps_history_where_the_sandbox_allows(tmp_path: Path) -> None:
    """A worktree child must not keep backups in the lead project's .birdcode.

    The worker only accepts history inside its own workspace's .birdcode or the
    session temp dir. Inheriting the lead's storage made every worktree child
    fail to start under an enforced sandbox ("not a managed history root").
    """
    from types import SimpleNamespace

    from birdcode.file_worker import FileWorkerClient
    from birdcode.sandbox import SandboxMode, SandboxPolicy
    from birdcode.tools.agent_tool import AgentTool

    project = tmp_path / "project"
    worktree = tmp_path / "worktree"
    session_tmp = tmp_path / "session-tmp"
    for path in (project, worktree, session_tmp):
        path.mkdir()
    lead_worker = FileWorkerClient(object())
    lead_worker.configure_history(
        workspace_root=project, session_id="lead-session", storage_root=project / ".birdcode"
    )
    parent = SimpleNamespace(
        file_worker=lead_worker,
        permission_checker=SimpleNamespace(sandbox_manager=SimpleNamespace(session_tmp=str(session_tmp))),
    )
    tool = AgentTool.__new__(AgentTool)
    tool._parent_agent = parent
    policy = SandboxPolicy(
        workspace_roots=(worktree.resolve(),),
        session_tmp=session_tmp.resolve(),
        mode=SandboxMode.WORKSPACE_WRITE,
    )

    child = tool._derive_worktree_file_worker(worktree)

    assert child is not None and child._history is not None
    assert Path(child._history.storage_root).is_relative_to(session_tmp.resolve())
    launched = child._worker_launch_policy(policy, child._history)
    assert any(Path(p).is_relative_to(session_tmp.resolve()) for p in launched.additional_writable_paths)
    assert not (worktree / ".birdcode").exists()


# ── write scopes ────────────────────────────────────────────────────────


def _store(tmp_path: Path):
    from birdcode.teams.shared_task import SharedTaskStore

    store = SharedTaskStore(tmp_path / "tasks.json")
    store.init_empty()
    return store


def test_overlapping_write_scopes_of_concurrent_tasks_are_reported(tmp_path: Path) -> None:
    store = _store(tmp_path)
    a = store.create(title="slugify", write_scopes=["textkit.py"])
    b = store.create(title="word_count", write_scopes=["./textkit.py"])
    c = store.create(title="docs", write_scopes=["docs/"])
    d = store.create(title="api docs", write_scopes=["docs/api.md"])
    store.create(title="tests", write_scopes=["tests/"])

    pairs = {(x.id, y.id): shared for x, y, shared in store.write_overlaps()}

    assert pairs == {(a.id, b.id): ["textkit.py"], (c.id, d.id): ["docs/api.md"]}


def test_ordered_or_finished_tasks_do_not_count_as_overlapping(tmp_path: Path) -> None:
    store = _store(tmp_path)
    a = store.create(title="implement", write_scopes=["textkit.py"])
    store.create(title="fix after review", write_scopes=["textkit.py"], blocked_by=[a.id])
    later = store.create(title="third", write_scopes=["textkit.py"])
    # Indirect order also counts: third waits on the second.
    store.update(later.id, add_blocked_by=["2"])
    assert store.write_overlaps() == []

    other = store.create(title="parallel", write_scopes=["textkit.py"])
    assert [(x.id, y.id) for x, y, _ in store.write_overlaps()] == [(a.id, other.id), ("2", other.id), (later.id, other.id)]
    store.update(other.id, status="cancelled")
    assert store.write_overlaps() == []


def test_write_scopes_show_on_the_board_and_in_the_lead_snapshot(tmp_path: Path) -> None:
    import asyncio

    from birdcode.teams.manager import TeamManager
    from birdcode.tools.lead_team_tools import build_lead_team_tools

    from test_team_lead_dispatch import _add_team, _member

    manager = TeamManager()
    _add_team(manager, tmp_path, "alpha", [_member("a"), _member("b")])
    tools = {tool.name: tool for tool in build_lead_team_tools(manager)}

    def run(name, **params):
        tool = tools[name]
        return asyncio.run(tool.execute(tool.params_model(**params)))

    run("TaskCreate", title="slugify", write_scopes=["textkit.py"])
    second = run("TaskCreate", title="word_count", write_scopes=["textkit.py"])
    assert "重叠" in second.output and "[1]" in second.output

    listed = run("TaskList").output
    assert "writes: textkit.py" in listed and "重叠" in listed

    manager.on_teammate_turn_completed("a-id", "idle")
    [note] = manager.drain_lead_mailbox()
    assert "改动范围重叠" in note and "[1] slugify" in note and "[2] word_count" in note

    # Replacing the scope clears the warning.
    run("TaskUpdate", task_id="2", write_scopes=["tests/test_textkit.py"])
    assert "重叠" not in run("TaskList").output


@pytest.mark.asyncio
async def test_prompt_mode_shutdown_stops_teammates_and_deletes_the_team(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from birdcode.__main__ import _shutdown_lead_teams
    from birdcode.teams.manager import TeamManager
    from birdcode.teams.models import TeammateState

    from test_team_lead_dispatch import _member

    monkeypatch.setattr("pathlib.Path.home", classmethod(lambda cls: tmp_path))
    manager = TeamManager()
    team = manager.create_team(name="alpha", lead_agent_id="lead")
    manager.register_member(team.name, _member("worker", state=TeammateState.RUNNING))
    team_dir = tmp_path / ".birdcode" / "teams" / team.name
    assert team_dir.exists()

    class _Tasks:
        stopped = False

        async def shutdown(self):
            # Cancelling a teammate's task reports it stopped.
            self.stopped = True
            manager.on_teammate_stopped("worker-id")
            return []

    tasks = _Tasks()
    await _shutdown_lead_teams(tasks, manager)

    assert tasks.stopped
    assert manager._teams == {}
    assert not team_dir.exists()
