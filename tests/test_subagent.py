"""SubAgent 系统的测试（第 12 章）。"""

from __future__ import annotations

import asyncio
import textwrap
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from birdcode.agents.parser import (
    AgentDef,
    AgentParseError,
    parse_agent_file,
    parse_frontmatter,
)
from birdcode.agents.loader import AgentLoader
from birdcode.agents.tool_filter import (
    ALL_AGENT_DISALLOWED_TOOLS,
    ASYNC_AGENT_ALLOWED_TOOLS,
    resolve_agent_tools,
)
from birdcode.agents.fork import (
    FORK_BOILERPLATE_TAG,
    ForkError,
    build_forked_messages,
)
from birdcode.agents.trace import TraceManager, TraceNode
from birdcode.agents.task_manager import BackgroundTask, TaskManager
from birdcode.agents.notification import (
    format_task_notification,
    inject_task_notifications,
)
from birdcode.conversation import (
    ConversationManager,
    Message,
    ToolResultBlock,
    ToolUseBlock,
)
from birdcode.tools import ToolRegistry
from birdcode.tools.base import Tool, ToolResult

# =====================================================================
# 辅助函数
# =====================================================================


@pytest.mark.asyncio
async def test_cancelled_worktree_records_preserved_location_for_user() -> None:
    from birdcode.runtime.cancellation import CancellationStatus
    from birdcode.tools.agent_tool import AgentTool

    tool = object.__new__(AgentTool)
    tool._worktree_manager = MagicMock()
    tool._worktree_manager.auto_cleanup = AsyncMock(
        return_value=MagicMock(
            kept=True,
            path="/tmp/birdcode-worktree",
            branch="agent-change",
        )
    )
    worktree = MagicMock(
        id="wt-cancelled",
        head_commit="base-head",
        path="/tmp/birdcode-worktree",
        branch="agent-change",
    )

    await tool._record_cancelled_worktree(worktree)

    assert tool.last_cancellation.status is CancellationStatus.CONFIRMED
    assert "Worktree preserved at /tmp/birdcode-worktree" in (
        tool.last_cancellation.message
    )
    assert "branch agent-change" in tool.last_cancellation.message
    assert "/tmp/birdcode-worktree" in tool.last_cancellation.user_text("Agent")


class DummyTool(Tool):
    params_model = MagicMock

    def __init__(self, name: str, category: str = "read"):
        self.name = name
        self.description = f"Dummy {name}"
        self.category = category
        self.is_concurrency_safe = True
        self.is_system_tool = False

    def get_schema(self):
        return {"name": self.name, "description": self.description, "input_schema": {}}

    async def execute(self, params):
        return ToolResult(output=f"{self.name} executed")


def make_registry(*tool_names: str) -> ToolRegistry:
    reg = ToolRegistry()
    for name in tool_names:
        reg.register(DummyTool(name))
    return reg


def make_agent_md(
    name: str = "test-agent",
    description: str = "A test agent",
    body: str = "You are a test agent.",
    **extra_fields: str,
) -> str:
    lines = [f"name: {name}", f"description: {description}"]
    for k, v in extra_fields.items():
        lines.append(f"{k}: {v}")
    frontmatter = "\n".join(lines)
    return f"---\n{frontmatter}\n---\n\n{body}"


# =====================================================================
# 1. Agent 定义解析
# =====================================================================


class TestAgentParser:
    def test_parse_valid_agent(self, tmp_path: Path):
        md = make_agent_md(
            name="security-reviewer",
            description="Security review agent",
            model="haiku",
            maxTurns="20",
        )
        f = tmp_path / "security-reviewer.md"
        f.write_text(md)
        agent_def = parse_agent_file(f)
        assert agent_def.agent_type == "security-reviewer"
        assert agent_def.when_to_use == "Security review agent"
        assert agent_def.model == "haiku"
        assert agent_def.max_turns == 20
        assert agent_def.system_prompt == "You are a test agent."

    def test_parse_missing_name(self, tmp_path: Path):
        f = tmp_path / "bad.md"
        f.write_text("---\ndescription: test\n---\nbody")
        with pytest.raises(AgentParseError, match="name"):
            parse_agent_file(f)

    def test_parse_missing_description(self, tmp_path: Path):
        f = tmp_path / "bad.md"
        f.write_text("---\nname: test\n---\nbody")
        with pytest.raises(AgentParseError, match="description"):
            parse_agent_file(f)

    def test_parse_invalid_model(self, tmp_path: Path):
        f = tmp_path / "bad.md"
        f.write_text("---\nname: t\ndescription: t\nmodel: gpt-4\n---\nbody")
        with pytest.raises(AgentParseError, match="model"):
            parse_agent_file(f)

    def test_parse_invalid_permission_mode(self, tmp_path: Path):
        f = tmp_path / "bad.md"
        f.write_text("---\nname: t\ndescription: t\npermissionMode: yolo\n---\nbody")
        with pytest.raises(AgentParseError, match="permissionMode"):
            parse_agent_file(f)

    def test_parse_invalid_max_turns(self, tmp_path: Path):
        f = tmp_path / "bad.md"
        f.write_text("---\nname: t\ndescription: t\nmaxTurns: -5\n---\nbody")
        with pytest.raises(AgentParseError, match="maxTurns"):
            parse_agent_file(f)

    def test_parse_bad_yaml(self, tmp_path: Path):
        f = tmp_path / "bad.md"
        f.write_text("---\n: :\n---\nbody")
        with pytest.raises(AgentParseError):
            parse_agent_file(f)

    def test_parse_no_frontmatter(self, tmp_path: Path):
        f = tmp_path / "bad.md"
        f.write_text("just text no frontmatter")
        with pytest.raises(AgentParseError, match="frontmatter"):
            parse_agent_file(f)

    def test_parse_disallowed_tools(self, tmp_path: Path):
        md = textwrap.dedent("""\
        ---
        name: reader
        description: Read-only agent
        disallowedTools:
          - EditFile
          - WriteFile
          - Bash
        ---
        Read only.
        """)
        f = tmp_path / "reader.md"
        f.write_text(md)
        agent_def = parse_agent_file(f)
        assert agent_def.disallowed_tools == ["EditFile", "WriteFile", "Bash"]

    def test_unset_max_turns_inherits_the_parent_limit(self):
        unset = AgentDef(agent_type="x", when_to_use="y")
        assert unset.iteration_limit(None) is None
        assert unset.iteration_limit(40) == 40
        limited = AgentDef(agent_type="x", when_to_use="y", max_turns=7)
        assert limited.iteration_limit(None) == 7
        assert limited.iteration_limit(40) == 7

    def test_parse_default_values(self, tmp_path: Path):
        md = make_agent_md()
        f = tmp_path / "default.md"
        f.write_text(md)
        agent_def = parse_agent_file(f)
        assert agent_def.model == "inherit"
        assert agent_def.max_turns is None
        assert agent_def.permission_mode == "default"
        assert agent_def.background is False
        assert agent_def.tools == []
        assert agent_def.disallowed_tools == []

    def test_frontmatter_parse(self):
        raw = "---\nname: x\ndescription: y\n---\nbody text"
        meta, body = parse_frontmatter(raw)
        assert meta == {"name": "x", "description": "y"}
        assert body == "body text"

    def test_valid_permission_modes(self, tmp_path: Path):
        for mode in ("default", "acceptEdits", "dontAsk"):
            f = tmp_path / f"{mode}.md"
            f.write_text(
                f"---\nname: t\ndescription: t\npermissionMode: {mode}\n---\nbody"
            )
            agent_def = parse_agent_file(f)
            assert agent_def.permission_mode == mode

    def test_valid_models(self, tmp_path: Path):
        for model in ("inherit", "haiku", "sonnet", "opus"):
            f = tmp_path / f"{model}.md"
            f.write_text(f"---\nname: t\ndescription: t\nmodel: {model}\n---\nbody")
            agent_def = parse_agent_file(f)
            assert agent_def.model == model


# =====================================================================
# 2. Agent 加载器
# =====================================================================


class TestAgentLoader:
    def test_load_builtins(self, tmp_path: Path):
        loader = AgentLoader(str(tmp_path))
        agents = loader.load_all()
        assert "Explore" in agents
        assert "Plan" in agents
        assert "general-purpose" in agents
        assert agents["Explore"].model == "inherit"
        assert agents["Explore"].max_turns == 30

    def test_verification_disabled_by_default(self, tmp_path: Path):
        loader = AgentLoader(str(tmp_path), enable_verification=False)
        agents = loader.load_all()
        assert "Verification" not in agents

    def test_verification_enabled(self, tmp_path: Path):
        loader = AgentLoader(str(tmp_path), enable_verification=True)
        agents = loader.load_all()
        assert "Verification" in agents

    def test_project_overrides_builtin(self, tmp_path: Path):
        agents_dir = tmp_path / ".birdcode" / "agents"
        agents_dir.mkdir(parents=True)
        custom_md = make_agent_md(
            name="Explore",
            description="Custom Explore",
            body="Custom system prompt.",
        )
        (agents_dir / "explore.md").write_text(custom_md)

        loader = AgentLoader(str(tmp_path))
        agents = loader.load_all()
        assert agents["Explore"].when_to_use == "Custom Explore"
        assert agents["Explore"].source == "project"

    def test_worktree_agents_fall_back_to_source_project(self, tmp_path: Path):
        workspace = tmp_path / "worktree"
        source = tmp_path / "source"
        workspace.mkdir()
        agents_dir = source / ".birdcode" / "agents"
        agents_dir.mkdir(parents=True)
        (agents_dir / "local.md").write_text(
            make_agent_md(name="local", description="Source local")
        )

        agents = AgentLoader(
            str(workspace), fallback_project_root=str(source)
        ).load_all()

        assert agents["local"].when_to_use == "Source local"

    def test_get_returns_agent(self, tmp_path: Path):
        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        explore = loader.get("Explore")
        assert explore is not None
        assert explore.agent_type == "Explore"

    def test_get_unknown_returns_none(self, tmp_path: Path):
        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        assert loader.get("nonexistent") is None

    def test_get_discovers_agent_added_after_initial_load(self, tmp_path: Path):
        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        agents_dir = tmp_path / ".birdcode" / "agents"
        agents_dir.mkdir(parents=True)
        (agents_dir / "later.md").write_text(
            make_agent_md(name="later", description="Added later")
        )

        agent = loader.get("later")

        assert agent is not None
        assert agent.when_to_use == "Added later"

    def test_get_project_agent_added_later_overrides_user_and_deletion_falls_back(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        user_agents = tmp_path / "user-agents"
        user_agents.mkdir()
        user_agent = user_agents / "explore.md"
        user_agent.write_text(make_agent_md(name="Explore", description="User Explore"))
        monkeypatch.setattr("birdcode.agents.loader.USER_AGENTS_DIR", str(user_agents))
        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        original = loader.get("Explore")
        assert original is not None
        assert original.when_to_use == "User Explore"
        assert original.source == "user"

        agents_dir = tmp_path / ".birdcode" / "agents"
        agents_dir.mkdir(parents=True)
        project_agent = agents_dir / "explore.md"
        project_agent.write_text(
            make_agent_md(name="Explore", description="Project Explore")
        )

        overridden = loader.get("Explore")
        assert overridden is not None
        assert overridden.when_to_use == "Project Explore"
        assert overridden.source == "project"

        project_agent.unlink()
        fallback = loader.get("Explore")
        assert fallback is not None
        assert fallback.when_to_use == original.when_to_use
        assert fallback.source == "user"

    def test_frontmatter_rename_at_same_path_overrides_user_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        user_agents = tmp_path / "user-agents"
        user_agents.mkdir()
        (user_agents / "explore.md").write_text(
            make_agent_md(name="Explore", description="User Explore")
        )
        monkeypatch.setattr("birdcode.agents.loader.USER_AGENTS_DIR", str(user_agents))
        project_agents = tmp_path / ".birdcode" / "agents"
        project_agents.mkdir(parents=True)
        project_file = project_agents / "unchanged.md"
        project_file.write_text(
            make_agent_md(name="project-old", description="Old project")
        )
        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        assert loader.get("Explore").when_to_use == "User Explore"

        project_file.write_text(
            make_agent_md(name="Explore", description="Renamed project")
        )

        renamed = loader.get("Explore")
        assert renamed.when_to_use == "Renamed project"
        assert renamed.source == "project"

    def test_get_drops_deleted_agent_from_cache(self, tmp_path: Path):
        agents_dir = tmp_path / ".birdcode" / "agents"
        agents_dir.mkdir(parents=True)
        agent_file = agents_dir / "temporary.md"
        agent_file.write_text(make_agent_md(name="temporary"))
        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        agent_file.unlink()

        assert loader.get("temporary") is None

    def test_get_reindexes_agent_after_file_and_frontmatter_rename(
        self, tmp_path: Path
    ):
        agents_dir = tmp_path / ".birdcode" / "agents"
        agents_dir.mkdir(parents=True)
        old_file = agents_dir / "old.md"
        old_file.write_text(make_agent_md(name="old"))
        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        new_file = old_file.rename(agents_dir / "new.md")
        new_file.write_text(make_agent_md(name="new"))

        assert loader.get("old") is None
        assert loader.get("new") is not None

    def test_list_agents(self, tmp_path: Path):
        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        agent_list = loader.list_agents()
        names = [name for name, _ in agent_list]
        assert "Explore" in names
        assert "Plan" in names
        assert "general-purpose" in names

    def test_hot_reload(self, tmp_path: Path):
        agents_dir = tmp_path / ".birdcode" / "agents"
        agents_dir.mkdir(parents=True)
        f = agents_dir / "custom.md"
        f.write_text(make_agent_md(name="custom", description="v1"))

        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        assert loader.get("custom").when_to_use == "v1"

        f.write_text(make_agent_md(name="custom", description="v2"))
        assert loader.get("custom").when_to_use == "v2"

    def test_hot_reload_falls_back_to_last_valid_agent_then_recovers(
        self, tmp_path: Path
    ):
        agents_dir = tmp_path / ".birdcode" / "agents"
        agents_dir.mkdir(parents=True)
        agent_file = agents_dir / "custom.md"
        agent_file.write_text(make_agent_md(name="custom", description="v1"))
        loader = AgentLoader(str(tmp_path))
        loader.load_all()
        assert loader.get("custom").when_to_use == "v1"

        agent_file.write_text("broken content without frontmatter", encoding="utf-8")
        cached = loader.get("custom")
        assert cached is not None
        assert cached.when_to_use == "v1"

        agent_file.write_text(make_agent_md(name="custom", description="v2"))
        recovered = loader.get("custom")
        assert recovered is not None
        assert recovered.when_to_use == "v2"

    def test_bad_file_skipped(self, tmp_path: Path):
        agents_dir = tmp_path / ".birdcode" / "agents"
        agents_dir.mkdir(parents=True)
        (agents_dir / "bad.md").write_text("no frontmatter")
        (agents_dir / "good.md").write_text(
            make_agent_md(name="good", description="ok")
        )

        loader = AgentLoader(str(tmp_path))
        agents = loader.load_all()
        assert "good" in agents
        assert "bad" not in agents


# =====================================================================
# 3. 工具过滤
# =====================================================================


class TestToolFilter:
    def test_global_disallowed(self):
        reg = make_registry("ReadFile", "Agent", "Bash", "AskUserQuestion")
        definition = AgentDef(agent_type="test", when_to_use="test", source="builtin")
        filtered = resolve_agent_tools(reg, definition)
        names = {t.name for t in filtered.list_tools()}
        assert "Agent" not in names
        assert "AskUserQuestion" not in names
        assert "ReadFile" in names
        assert "Bash" in names

    def test_disallowed_tools_in_definition(self):
        reg = make_registry("ReadFile", "EditFile", "WriteFile", "Bash", "Grep")
        definition = AgentDef(
            agent_type="test",
            when_to_use="test",
            disallowed_tools=["EditFile", "WriteFile", "Bash"],
            source="builtin",
        )
        filtered = resolve_agent_tools(reg, definition)
        names = {t.name for t in filtered.list_tools()}
        assert names == {"ReadFile", "Grep"}

    def test_tools_whitelist(self):
        reg = make_registry("ReadFile", "EditFile", "WriteFile", "Bash", "Grep")
        definition = AgentDef(
            agent_type="test",
            when_to_use="test",
            tools=["ReadFile", "Grep"],
            source="builtin",
        )
        filtered = resolve_agent_tools(reg, definition)
        names = {t.name for t in filtered.list_tools()}
        assert names == {"ReadFile", "Grep"}

    def test_background_whitelist(self):
        reg = make_registry(
            "ReadFile",
            "EditFile",
            "WriteFile",
            "Bash",
            "Grep",
            "Agent",
            "SomeOtherTool",
        )
        definition = AgentDef(agent_type="test", when_to_use="test", source="builtin")
        filtered = resolve_agent_tools(reg, definition, is_background=True)
        names = {t.name for t in filtered.list_tools()}
        assert "Agent" not in names
        assert "SomeOtherTool" not in names
        for name in names:
            assert name in ASYNC_AGENT_ALLOWED_TOOLS

    def test_combined_whitelist_and_blacklist(self):
        reg = make_registry("ReadFile", "EditFile", "WriteFile", "Bash", "Grep")
        definition = AgentDef(
            agent_type="test",
            when_to_use="test",
            tools=["ReadFile", "EditFile", "Grep"],
            disallowed_tools=["EditFile"],
            source="builtin",
        )
        filtered = resolve_agent_tools(reg, definition)
        names = {t.name for t in filtered.list_tools()}
        assert names == {"ReadFile", "Grep"}

    def test_custom_agent_extra_restrictions(self):
        reg = make_registry("ReadFile", "EnterPlanMode", "ExitPlanMode")
        definition = AgentDef(agent_type="test", when_to_use="test", source="project")
        filtered = resolve_agent_tools(reg, definition)
        names = {t.name for t in filtered.list_tools()}
        assert "EnterPlanMode" not in names
        assert "ExitPlanMode" not in names
        assert "ReadFile" in names

    def test_builtin_no_custom_restrictions(self):
        # EnterPlanMode 现在已归入 ALL_AGENT_DISALLOWED（与 Go 版本保持一致），
        # 所以应当用一个只在 CUSTOM 而不在 ALL 中的工具，来验证内置 agent
        # 会跳过 custom 这一层。由于 Go 版本会把 ALL 克隆进 CUSTOM，
        # 这里只验证内置 agent 仍然能拿到正常的工具。
        reg = make_registry("ReadFile", "Bash", "Grep")
        definition = AgentDef(agent_type="test", when_to_use="test", source="builtin")
        filtered = resolve_agent_tools(reg, definition)
        names = {t.name for t in filtered.list_tools()}
        assert "ReadFile" in names
        assert "Bash" in names


# =====================================================================
# 4. Fork 模式
# =====================================================================


class TestForkMode:
    def test_basic_fork(self):
        conv = ConversationManager()
        conv.add_user_message("Hello")
        conv.add_assistant_message("Hi there!")
        conv.add_user_message("Do something")

        forked = build_forked_messages(conv, "Write tests")
        messages = forked.history
        assert len(messages) == 4  # 3 条原始消息 + 1 条 fork 任务
        assert FORK_BOILERPLATE_TAG in messages[-1].content
        assert "Write tests" in messages[-1].content

    def test_fork_preserves_history(self):
        conv = ConversationManager()
        conv.add_user_message("msg1")
        conv.add_assistant_message("resp1")
        conv.add_user_message("msg2")
        conv.add_assistant_message("resp2")

        forked = build_forked_messages(conv, "task")
        assert forked.history[0].content == "msg1"
        assert forked.history[1].content == "resp1"
        assert forked.history[2].content == "msg2"
        assert forked.history[3].content == "resp2"

    def test_fork_wraps_pending_tool_use(self):
        conv = ConversationManager()
        conv.add_user_message("Hello")
        conv.add_assistant_message(
            "Let me check",
            [
                ToolUseBlock(
                    tool_use_id="tu1",
                    tool_name="ReadFile",
                    arguments={"file_path": "x"},
                )
            ],
        )

        forked = build_forked_messages(conv, "task")
        # 应当包含：user、assistant+tool_use、占位的 tool_result、fork 任务
        assert len(forked.history) == 4
        placeholder = forked.history[2]
        assert placeholder.role == "user"
        assert len(placeholder.tool_results) == 1
        assert placeholder.tool_results[0].tool_use_id == "tu1"
        assert placeholder.tool_results[0].content == "interrupted"

    def test_no_double_fork(self):
        conv = ConversationManager()
        conv.add_user_message(f"test {FORK_BOILERPLATE_TAG}")
        with pytest.raises(ForkError, match="Cannot fork"):
            build_forked_messages(conv, "task")

    def test_fork_is_deep_copy(self):
        conv = ConversationManager()
        conv.add_user_message("original")

        forked = build_forked_messages(conv, "task")
        forked.add_user_message("extra")
        assert len(conv.history) == 1
        assert len(forked.history) == 3  # 原始消息 + fork 任务 + 额外消息


# =====================================================================
# 5. Trace 管理器
# =====================================================================


class TestTraceManager:
    def test_create_node(self):
        tm = TraceManager()
        node = tm.create("Explore", parent_id="parent1", trace_id="trace1")
        assert node.agent_type == "Explore"
        assert node.parent_id == "parent1"
        assert node.trace_id == "trace1"
        assert node.status == "running"

    def test_auto_trace_id(self):
        tm = TraceManager()
        node = tm.create("test")
        assert node.trace_id is not None
        assert len(node.trace_id) > 0

    def test_update_tokens(self):
        tm = TraceManager()
        node = tm.create("test")
        tm.update(node.agent_id, input_tokens=100, output_tokens=50)
        updated = tm.get(node.agent_id)
        assert updated.input_tokens == 100
        assert updated.output_tokens == 50

    def test_complete(self):
        tm = TraceManager()
        node = tm.create("test")
        tm.complete(node.agent_id, "completed")
        updated = tm.get(node.agent_id)
        assert updated.status == "completed"
        assert updated.end_time is not None

    def test_get_tree(self):
        tm = TraceManager()
        n1 = tm.create("agent1", trace_id="trace-x")
        n2 = tm.create("agent2", parent_id=n1.agent_id, trace_id="trace-x")
        n3 = tm.create("agent3", trace_id="trace-y")

        tree = tm.get_tree("trace-x")
        ids = {n.agent_id for n in tree}
        assert n1.agent_id in ids
        assert n2.agent_id in ids
        assert n3.agent_id not in ids

    def test_get_total_tokens(self):
        tm = TraceManager()
        n1 = tm.create("a1", trace_id="t1")
        n2 = tm.create("a2", trace_id="t1")
        tm.update(n1.agent_id, input_tokens=100, output_tokens=50)
        tm.update(n2.agent_id, input_tokens=200, output_tokens=80)

        total_in, total_out = tm.get_total_tokens("t1")
        assert total_in == 300
        assert total_out == 130

    def test_get_nonexistent(self):
        tm = TraceManager()
        assert tm.get("nope") is None

    def test_update_nonexistent_is_noop(self):
        tm = TraceManager()
        tm.update("nope", input_tokens=100)

    def test_complete_nonexistent_is_noop(self):
        tm = TraceManager()
        tm.complete("nope", "failed")


# =====================================================================
# 6. 任务管理器
# =====================================================================


class TestTaskManager:
    @pytest.fixture
    def mock_agent(self):
        agent = MagicMock()
        agent.total_input_tokens = 100
        agent.total_output_tokens = 50
        agent.run_to_completion = AsyncMock(return_value="task done")
        # 普通（非团队）subagent：team_name 为空，否则 _run_background 会进入
        # 团队空闲循环（每秒一轮、最多 60 次），后台任务永远走不到 finally 的
        # notify_queue.put，poll_completed 便收不到完成通知。
        agent.team_name = ""
        agent._team_manager = None
        return agent

    @pytest.mark.asyncio
    async def test_launch_and_complete(self, mock_agent):
        tm = TaskManager()
        task_id = tm.launch(mock_agent, "do something", name="test-task")
        assert task_id is not None

        bg = tm.get(task_id)
        assert bg is not None
        assert bg.name == "test-task"
        assert bg.status == "running"

        # 等待任务完成
        await asyncio.sleep(0.1)
        bg = tm.get(task_id)
        assert bg.status == "completed"
        assert bg.result == "task done"

    @pytest.mark.asyncio
    async def test_poll_completed(self, mock_agent):
        tm = TaskManager()
        task_id = tm.launch(mock_agent, "do something")
        await asyncio.sleep(0.1)

        completed = tm.poll_completed()
        assert len(completed) == 1
        assert completed[0].id == task_id

        # 第二次轮询返回空
        assert tm.poll_completed() == []

    @pytest.mark.asyncio
    async def test_cancel(self, mock_agent):
        async def long_running(*a, **kw):
            await asyncio.sleep(10)
            return "done"

        mock_agent.run_to_completion = long_running
        tm = TaskManager()
        task_id = tm.launch(mock_agent, "long task")
        await asyncio.sleep(0.1)

        assert tm.cancel(task_id) is True
        await asyncio.sleep(0.2)

        bg = tm.get(task_id)
        assert bg.status == "cancelled"

    @pytest.mark.asyncio
    async def test_failed_task(self):
        agent = MagicMock()
        agent.total_input_tokens = 0
        agent.total_output_tokens = 0
        agent.run_to_completion = AsyncMock(side_effect=RuntimeError("boom"))

        tm = TaskManager()
        task_id = tm.launch(agent, "will fail")
        await asyncio.sleep(0.1)

        bg = tm.get(task_id)
        assert bg.status == "failed"
        assert "boom" in bg.result

    @pytest.mark.asyncio
    async def test_list_tasks(self, mock_agent):
        tm = TaskManager()
        tm.launch(mock_agent, "task1", name="t1")
        tm.launch(mock_agent, "task2", name="t2")
        tasks = tm.list_tasks()
        assert len(tasks) == 2
        names = {t.name for t in tasks}
        assert names == {"t1", "t2"}
        await asyncio.sleep(0.1)  # 让后台任务跑完

    def test_cancel_nonexistent(self):
        tm = TaskManager()
        assert tm.cancel("nope") is False


# =====================================================================
# 7. 通知
# =====================================================================


class TestNotification:
    def test_format_notification(self):
        bg = BackgroundTask(
            id="abc123",
            name="test-agent",
            agent=MagicMock(),
            task="do stuff",
            status="completed",
            result="All done!",
            start_time=100.0,
            end_time=130.0,
        )
        text = format_task_notification(bg)
        assert "<task-notification>" in text
        assert "abc123" in text
        assert "test-agent" in text
        assert "completed" in text
        assert "All done!" in text
        assert "</task-notification>" in text

    def test_truncate_long_result(self):
        bg = BackgroundTask(
            id="x",
            name="long",
            agent=MagicMock(),
            task="t",
            status="completed",
            result="x" * 10000,
            start_time=100.0,
            end_time=105.0,
        )
        text = format_task_notification(bg)
        assert "truncated" in text

    def test_inject_notifications(self):
        conv = ConversationManager()
        bg1 = BackgroundTask(
            id="t1",
            name="a1",
            agent=MagicMock(),
            task="t",
            status="completed",
            result="r1",
            start_time=100.0,
            end_time=105.0,
        )
        bg2 = BackgroundTask(
            id="t2",
            name="a2",
            agent=MagicMock(),
            task="t",
            status="failed",
            result="r2",
            start_time=100.0,
            end_time=110.0,
        )
        inject_task_notifications(conv, [bg1, bg2])
        assert len(conv.history) == 2
        assert conv.history[0].role == "user"
        assert "<task-notification>" in conv.history[0].content
        assert "t1" in conv.history[0].content
        assert "t2" in conv.history[1].content


# =====================================================================
# 8. 配置
# =====================================================================


class TestConfig:
    def test_enable_fork_default(self, tmp_path: Path, *, split_config):
        from birdcode.config import load_config

        cfg = tmp_path / "config.yaml"
        split_config(
            cfg,
            textwrap.dedent("""\
        providers:
          - name: test
            protocol: anthropic
            base_url: https://api.example.com
            model: claude-3
        """),
        )
        config = load_config(cfg)
        assert config.enable_fork is False
        assert config.enable_verification_agent is False

    def test_enable_fork_true(self, tmp_path: Path, *, split_config):
        from birdcode.config import load_config

        cfg = tmp_path / "config.yaml"
        split_config(
            cfg,
            textwrap.dedent("""\
        providers:
          - name: test
            protocol: anthropic
            base_url: https://api.example.com
            model: claude-3
        enable_fork: true
        enable_verification_agent: true
        """),
        )
        config = load_config(cfg)
        assert config.enable_fork is True
        assert config.enable_verification_agent is True


# =====================================================================
# 9. 权限模式
# =====================================================================


class TestPermissionMode:
    def test_dont_ask_mode(self):
        from birdcode.permissions.modes import PermissionMode, mode_decide

        assert PermissionMode.DONT_ASK.value == "dontAsk"
        assert mode_decide(PermissionMode.DONT_ASK, "read") == "allow"
        assert mode_decide(PermissionMode.DONT_ASK, "write") == "allow"
        assert mode_decide(PermissionMode.DONT_ASK, "command") == "allow"


# =====================================================================
# 10. AgentTool 参数
# =====================================================================


class TestAgentToolParams:
    def test_required_fields(self):
        from birdcode.tools.agent_tool import AgentToolParams

        params = AgentToolParams(prompt="do this", description="test")
        assert params.prompt == "do this"
        assert params.subagent_type == "general-purpose"
        assert params.context_mode == "fresh"
        assert params.run_in_background is None

    def test_context_mode_schema_is_explicit(self):
        from birdcode.tools.agent_tool import AgentToolParams

        schema = AgentToolParams.model_json_schema()
        properties = schema["properties"]
        expected_descriptions = {
            "prompt",
            "description",
            "subagent_type",
            "context_mode",
            "provider",
            "model",
            "run_in_background",
            "name",
            "isolation",
            "team_name",
        }
        assert expected_descriptions == properties.keys()
        for field_name in expected_descriptions:
            assert properties[field_name]["description"].strip()
        assert properties["subagent_type"]["default"] == "general-purpose"
        assert properties["context_mode"]["default"] == "fresh"
        assert properties["run_in_background"]["default"] is None
        assert "fresh" in properties["context_mode"]["description"]
        assert "fork" in properties["context_mode"]["description"]
        assert schema["additionalProperties"] is False

    @pytest.mark.parametrize(
        "overrides",
        [
            {"subagent_type": ""},
            {"subagent_type": None},
            {"fork": True},
            {"context_mode": "clone"},
            {"isolation": "shared"},
        ],
    )
    def test_rejects_invalid_or_legacy_fields(self, overrides):
        from pydantic import ValidationError

        from birdcode.tools.agent_tool import AgentToolParams

        payload = {"prompt": "do", "description": "test"}
        payload.update(overrides)
        with pytest.raises(ValidationError):
            AgentToolParams(**payload)

    def test_optional_fields(self):
        from birdcode.tools.agent_tool import AgentToolParams

        params = AgentToolParams(
            prompt="do",
            description="test",
            subagent_type="Explore",
            provider="anthropic-main",
            model="haiku",
            run_in_background=True,
            name="my-agent",
            isolation="worktree",
        )
        assert params.subagent_type == "Explore"
        assert params.provider == "anthropic-main"
        assert params.model == "haiku"
        assert params.run_in_background is True
        assert params.name == "my-agent"
        assert params.isolation == "worktree"

    @pytest.mark.parametrize("model_alias", ["haiku", "sonnet", "opus"])
    def test_provider_agnostic_model_aliases_inherit_current_model(
        self, model_alias: str
    ):
        from birdcode.config import ProviderConfig
        from birdcode.tools.agent_tool import AgentTool, AgentToolParams

        parent = MagicMock()
        parent.client = object()
        parent.model = object()
        provider = ProviderConfig(
            name="openai-primary",
            protocol="openai",
            base_url="https://api.openai.com/v1",
            model="gpt-5",
            api_key="test-key",
        )
        tool = AgentTool(
            agent_loader=MagicMock(),
            task_manager=MagicMock(),
            trace_manager=MagicMock(),
            parent_agent=parent,
            provider_config=provider,
        )
        params = AgentToolParams(
            prompt="inspect",
            description="inspect",
            model=model_alias,
        )
        definition = AgentDef(
            agent_type="Explore",
            when_to_use="explore",
            model=model_alias,
        )

        assert tool._select_langchain_model(params, definition) is parent.model

    def test_child_can_select_a_different_configured_provider(self):
        from birdcode.config import ProviderConfig
        from birdcode.tools.agent_tool import AgentTool, AgentToolParams

        parent = MagicMock()
        parent.client = MagicMock()
        parent.model = MagicMock()
        openai = ProviderConfig(
            name="openai-main",
            protocol="openai",
            base_url="https://api.openai.com/v1",
            model="gpt-5",
            api_key="openai-key",
        )
        anthropic = ProviderConfig(
            name="anthropic-main",
            protocol="anthropic",
            base_url="https://api.anthropic.com",
            model="claude-sonnet-4-6",
            api_key="anthropic-key",
        )
        tool = AgentTool(
            agent_loader=MagicMock(),
            task_manager=MagicMock(),
            trace_manager=MagicMock(),
            parent_agent=parent,
            provider_config=openai,
            provider_configs=[openai, anthropic],
        )
        params = AgentToolParams(
            prompt="inspect",
            description="inspect",
            provider="anthropic-main",
        )
        definition = AgentDef(agent_type="Explore", when_to_use="explore")

        selected = tool._resolve_provider(params, definition)

        assert selected is anthropic
        assert tool._effective_model(params, definition, selected) == "claude-sonnet-4-6"

    def test_unknown_child_provider_is_rejected(self):
        from birdcode.config import ProviderConfig
        from birdcode.tools.agent_tool import AgentTool, AgentToolParams

        provider = ProviderConfig(
            name="openai-main",
            protocol="openai",
            base_url="https://api.openai.com/v1",
            model="gpt-5",
            api_key="test-key",
        )
        tool = AgentTool(
            agent_loader=MagicMock(),
            task_manager=MagicMock(),
            trace_manager=MagicMock(),
            parent_agent=MagicMock(),
            provider_config=provider,
            provider_configs=[provider],
        )
        params = AgentToolParams(
            prompt="inspect",
            description="inspect",
            provider="missing-provider",
        )
        definition = AgentDef(agent_type="Explore", when_to_use="explore")

        with pytest.raises(ValueError, match="Unknown provider"):
            tool._resolve_provider(params, definition)

    def test_child_langchain_model_uses_selected_provider(self):
        from birdcode.config import ProviderConfig
        from birdcode.tools.agent_tool import AgentTool, AgentToolParams

        openai = ProviderConfig(
            name="openai-main",
            protocol="openai",
            base_url="https://api.openai.com/v1",
            model="gpt-5",
            api_key="openai-key",
        )
        anthropic = ProviderConfig(
            name="anthropic-main",
            protocol="anthropic",
            base_url="https://api.anthropic.com",
            model="claude-sonnet-4-6",
            api_key="anthropic-key",
        )
        parent = MagicMock(model=MagicMock())
        tool = AgentTool(
            agent_loader=MagicMock(),
            task_manager=MagicMock(),
            trace_manager=MagicMock(),
            parent_agent=parent,
            provider_config=openai,
            provider_configs=[openai, anthropic],
        )
        params = AgentToolParams(
            prompt="inspect",
            description="inspect",
            provider="anthropic-main",
        )
        definition = AgentDef(agent_type="Explore", when_to_use="explore")

        with patch(
            "birdcode.langgraph_runtime.models.create_langchain_chat_model",
            return_value="anthropic-chat-model",
        ) as create:
            assert tool._select_langchain_model(params, definition) == "anthropic-chat-model"

        selected = create.call_args.args[0]
        assert selected.protocol == "anthropic"
        assert selected.model == "claude-sonnet-4-6"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("context_mode", ["fresh", "fork"])
    @pytest.mark.parametrize(
        ("role_background", "run_in_background"),
        [
            (False, None),
            (False, False),
            (False, True),
            (True, None),
            (True, False),
            (True, True),
        ],
    )
    async def test_named_role_context_mode_respects_background_request(
        self,
        tmp_path: Path,
        context_mode: str,
        role_background: bool,
        run_in_background: bool | None,
    ):
        from birdcode.permissions import PermissionMode, RuleEngine
        from birdcode.shell_analysis import ShellDialect
        from birdcode.tools.agent_tool import AgentTool, AgentToolParams

        definition = AgentDef(
            agent_type="Explore",
            when_to_use="explore",
            permission_mode="default",
            system_prompt="ROLE_INSTRUCTIONS_UNIQUE",
            tools=["ReadFile"],
            disallowed_tools=["Bash"],
            background=role_background,
        )
        loader = MagicMock()
        loader.get.return_value = definition
        parent = MagicMock()
        parent.permission_mode = PermissionMode.DEFAULT
        parent.permission_checker.shell_dialect = ShellDialect.BASH
        parent.permission_checker.mcp_policy = None
        parent.permission_checker.sandbox_manager = None
        rules_path = tmp_path / ".birdcode" / "permissions.yaml"
        rules_path.parent.mkdir(parents=True)
        rules_path.write_text(
            "- rule: ReadFile(*)\n  effect: deny\n",
            encoding="utf-8",
        )
        parent.permission_checker.rule_engine = RuleEngine(
            project_rules_path=rules_path
        )
        parent.permission_checker.control_roots = (tmp_path,)
        parent.registry = make_registry("ReadFile", "Bash")
        parent._full_registry = None
        parent.protocol = "anthropic"
        parent.work_dir = str(tmp_path)
        parent.max_iterations = 10
        parent.context_window = 1000
        parent.hook_engine = None
        parent.task_supervisor = None
        parent.agent_id = "parent"
        parent.trace_id = "trace"
        parent.client = MagicMock()
        parent.instructions_content = "PROJECT_INSTRUCTIONS_UNIQUE"
        parent._current_conversation = ConversationManager()
        parent._current_conversation.add_user_message("earlier context")

        task_manager = MagicMock()
        task_manager.launch.return_value = "task-1"
        trace_manager = MagicMock()
        trace_manager.create.return_value = MagicMock(agent_id="child")
        captured: dict[str, object] = {}

        class FakeAgent:
            def __init__(self, **kwargs):
                captured["agent"] = self
                captured["registry"] = kwargs["registry"]
                captured["instructions_content"] = kwargs["instructions_content"]
                captured["permission_checker"] = kwargs["permission_checker"]
                captured["max_iterations"] = kwargs["max_iterations"]
                self.parent_id = None
                self.trace_id = None
                self.agent_id = "child"
                self.total_input_tokens = 0
                self.total_output_tokens = 0

            async def run_to_completion(self, prompt: str, conversation=None) -> str:
                captured["prompt"] = prompt
                captured["conversation"] = conversation
                return "done"

        tool = AgentTool(
            agent_loader=loader,
            task_manager=task_manager,
            trace_manager=trace_manager,
            parent_agent=parent,
            enable_fork=True,
        )

        with patch("birdcode.langgraph_runtime.agent.LangChainRuntimeAgent", FakeAgent):
            result = await tool.execute(
                AgentToolParams(
                    prompt="inspect the earlier result",
                    description="inspect",
                    subagent_type="Explore",
                    context_mode=context_mode,
                    **(
                        {}
                        if run_in_background is None
                        else {"run_in_background": run_in_background}
                    ),
                )
            )

        assert result.is_error is False
        assert f"Context: {context_mode}" in result.output
        should_background = (
            definition.background if run_in_background is None else run_in_background
        )
        if should_background:
            task_manager.launch.assert_called_once()
            launch_kwargs = task_manager.launch.call_args.kwargs
            assert launch_kwargs["task"] == (
                "" if context_mode == "fork" else "inspect the earlier result"
            )
            fork_conversation = launch_kwargs["fork_conversation"]
        else:
            task_manager.launch.assert_not_called()
            assert result.output.endswith("done")
            fork_conversation = (
                captured["conversation"] if context_mode == "fork" else None
            )
        # The role sets no maxTurns, so the child inherits the parent's limit.
        assert captured["max_iterations"] == parent.max_iterations
        assert captured["instructions_content"] == (
            "PROJECT_INSTRUCTIONS_UNIQUE\n\nROLE_INSTRUCTIONS_UNIQUE"
        )
        child_checker = captured["permission_checker"]
        assert child_checker.rule_engine is parent.permission_checker.rule_engine
        assert child_checker.rule_engine.evaluate("ReadFile", "README.md") == "deny"
        if context_mode == "fork":
            assert fork_conversation is not None
            assert "earlier context" in fork_conversation.history[0].content
            assert "inspect the earlier result" in fork_conversation.history[-1].content
            fork_text = chr(10).join(
                message.content for message in fork_conversation.history
            )
            assert "ROLE_INSTRUCTIONS_UNIQUE" in fork_text
        else:
            assert fork_conversation is None
            assert captured.get("conversation") is None
        assert [tool.name for tool in captured["registry"].list_tools()] == ["ReadFile"]

    @pytest.mark.asyncio
    async def test_fresh_role_runs_inline_even_when_fork_enabled(self, tmp_path: Path):
        from birdcode.permissions import PermissionMode
        from birdcode.shell_analysis import ShellDialect
        from birdcode.tools.agent_tool import AgentTool, AgentToolParams

        definition = AgentDef(
            agent_type="Explore",
            when_to_use="explore",
            permission_mode="default",
            system_prompt="TEAM_ROLE_INSTRUCTIONS_UNIQUE",
        )
        loader = MagicMock()
        loader.get.return_value = definition
        parent = MagicMock()
        parent.permission_mode = PermissionMode.DEFAULT
        parent.permission_checker.shell_dialect = ShellDialect.BASH
        parent.permission_checker.mcp_policy = None
        parent.permission_checker.sandbox_manager = None
        parent.registry = make_registry("ReadFile")
        parent._full_registry = None
        parent.protocol = "anthropic"
        parent.work_dir = str(tmp_path)
        parent.max_iterations = 10
        parent.context_window = 1000
        parent.hook_engine = None
        parent.task_supervisor = None
        parent.agent_id = "parent"
        parent.trace_id = "trace"
        parent.client = MagicMock()
        task_manager = MagicMock()
        trace_manager = MagicMock()
        trace_manager.create.return_value = MagicMock(agent_id="child")
        captured: dict[str, object] = {}

        class FakeAgent:
            def __init__(self, **kwargs):
                captured["agent"] = self
                self.parent_id = None
                self.trace_id = None
                self.agent_id = "child"
                self.total_input_tokens = 0
                self.total_output_tokens = 0

            async def run_to_completion(self, prompt: str) -> str:
                captured["prompt"] = prompt
                return "done"

        tool = AgentTool(
            agent_loader=loader,
            task_manager=task_manager,
            trace_manager=trace_manager,
            parent_agent=parent,
            enable_fork=True,
        )

        with patch("birdcode.langgraph_runtime.agent.LangChainRuntimeAgent", FakeAgent):
            result = await tool.execute(
                AgentToolParams(
                    prompt="independent inspection",
                    description="inspect",
                    subagent_type="Explore",
                )
            )

        assert "Context: fresh" in result.output
        assert result.output.endswith("done")
        task_manager.launch.assert_not_called()
        assert captured["prompt"] == "independent inspection"

    @pytest.mark.asyncio
    async def test_worktree_fork_fails_before_creating_worktree(self, tmp_path: Path):
        from birdcode.permissions import PermissionMode
        from birdcode.shell_analysis import ShellDialect
        from birdcode.tools.agent_tool import AgentTool, AgentToolParams

        definition = AgentDef(
            agent_type="worker",
            when_to_use="worker",
            permission_mode="default",
            isolation="worktree",
        )
        loader = MagicMock()
        loader.get.return_value = definition
        worktree_manager = MagicMock()
        parent = MagicMock()
        parent.permission_mode = PermissionMode.DEFAULT
        parent.permission_checker.shell_dialect = ShellDialect.BASH
        parent.registry = make_registry("ReadFile")
        parent.work_dir = str(tmp_path)

        tool = AgentTool(
            agent_loader=loader,
            task_manager=MagicMock(),
            trace_manager=MagicMock(),
            parent_agent=parent,
            enable_fork=True,
            worktree_manager=worktree_manager,
        )

        result = await tool.execute(
            AgentToolParams(
                prompt="fork in worktree",
                description="test",
                subagent_type="worker",
                context_mode="fork",
            )
        )

        assert result.is_error is True
        assert "fork" in result.output.lower()
        worktree_manager.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_in_process_teammate_fork_keeps_named_role(self, tmp_path: Path):
        from birdcode.permissions import PermissionMode
        from birdcode.shell_analysis import ShellDialect
        from birdcode.teams.models import AgentTeam, BackendType
        from birdcode.tools.agent_tool import AgentTool, AgentToolParams

        definition = AgentDef(
            agent_type="Explore",
            when_to_use="explore",
            permission_mode="default",
            system_prompt="TEAM_ROLE_INSTRUCTIONS_UNIQUE",
        )
        loader = MagicMock()
        loader.get.return_value = definition
        team = AgentTeam(name="team", lead_agent_id="parent")
        team_manager = MagicMock()
        team_manager.get_team.return_value = team
        team_manager.detect_backend.return_value = BackendType.IN_PROCESS
        worktree_root = tmp_path / "worktree"
        worktree_root.mkdir()
        (worktree_root / "BIRDCODE.md").write_text(
            "TEAM_PROJECT_INSTRUCTIONS_UNIQUE",
            encoding="utf-8",
        )
        worktree_manager = MagicMock()
        worktree_manager.create = AsyncMock(
            return_value=MagicMock(path=str(worktree_root))
        )

        parent = MagicMock()
        parent.permission_mode = PermissionMode.DEFAULT
        parent.permission_checker.shell_dialect = ShellDialect.BASH
        parent.permission_checker.mcp_policy = None
        parent.permission_checker.sandbox_manager = None
        parent.registry = make_registry("ReadFile", "Bash")
        parent._full_registry = None
        parent.protocol = "anthropic"
        parent.work_dir = str(tmp_path)
        parent.max_iterations = 10
        parent.context_window = 1000
        parent.hook_engine = None
        parent.task_supervisor = None
        parent.agent_id = "parent"
        parent.trace_id = "trace"
        parent.client = MagicMock()
        parent.instructions_content = "PARENT_PROJECT_INSTRUCTIONS_UNIQUE"
        parent._current_conversation = ConversationManager()
        parent._current_conversation.add_user_message("team context")

        task_manager = MagicMock()
        task_manager.launch.return_value = "task-1"
        trace_manager = MagicMock()
        trace_manager.create.return_value = MagicMock(agent_id="child")
        captured: dict[str, object] = {}

        class FakeAgent:
            def __init__(self, **kwargs):
                captured["agent"] = self
                captured["instructions_content"] = kwargs["instructions_content"]
                self.parent_id = None
                self.trace_id = None
                self.agent_id = "child"
                self.total_input_tokens = 0
                self.total_output_tokens = 0

        tool = AgentTool(
            agent_loader=loader,
            task_manager=task_manager,
            trace_manager=trace_manager,
            parent_agent=parent,
            enable_fork=True,
            worktree_manager=worktree_manager,
            team_manager=team_manager,
        )

        with patch("birdcode.langgraph_runtime.agent.LangChainRuntimeAgent", FakeAgent):
            result = await tool.execute(
                AgentToolParams(
                    prompt="continue the team context",
                    description="continue",
                    subagent_type="Explore",
                    context_mode="fork",
                    team_name="team",
                )
            )

        assert result.is_error is False
        # In-process teammates share the lead's project directory.
        worktree_manager.create.assert_not_awaited()
        task_manager.launch.assert_called_once()
        launch_kwargs = task_manager.launch.call_args.kwargs
        assert launch_kwargs["task"] == ""
        assert launch_kwargs["fork_conversation"] is not None
        fork_conversation = launch_kwargs["fork_conversation"]
        assert "team context" in fork_conversation.history[0].content
        assert "continue the team context" in fork_conversation.history[-1].content
        fork_text = chr(10).join(
            message.content for message in fork_conversation.history
        )
        assert "TEAM_ROLE_INSTRUCTIONS_UNIQUE" in fork_text
        assert "You are running as an agent in a team" in fork_text
        child_instructions = captured["instructions_content"]
        assert "TEAM_PROJECT_INSTRUCTIONS_UNIQUE" not in child_instructions
        assert child_instructions.index("PARENT_PROJECT_INSTRUCTIONS_UNIQUE") < (
            child_instructions.index("TEAM_ROLE_INSTRUCTIONS_UNIQUE")
        )
        assert child_instructions.index("TEAM_ROLE_INSTRUCTIONS_UNIQUE") < (
            child_instructions.index("You are running as an agent in a team")
        )
        assert team_manager.register_member.call_args.args[1].agent_type == "Explore"

    @pytest.mark.asyncio
    async def test_pane_teammate_fork_rejected_before_worktree_creation(
        self, tmp_path: Path
    ):
        from birdcode.permissions import PermissionMode
        from birdcode.shell_analysis import ShellDialect
        from birdcode.teams.models import AgentTeam, BackendType
        from birdcode.tools.agent_tool import AgentTool, AgentToolParams

        definition = AgentDef(
            agent_type="Explore",
            when_to_use="explore",
            permission_mode="default",
        )
        loader = MagicMock()
        loader.get.return_value = definition
        team = AgentTeam(name="team", lead_agent_id="parent")
        team_manager = MagicMock()
        team_manager.get_team.return_value = team
        team_manager.detect_backend.return_value = BackendType.TMUX
        worktree_manager = MagicMock()
        worktree_manager.create = AsyncMock()

        parent = MagicMock()
        parent.permission_mode = PermissionMode.DEFAULT
        parent.permission_checker.shell_dialect = ShellDialect.BASH
        parent.registry = make_registry("ReadFile")
        parent.work_dir = str(tmp_path)
        parent._current_conversation = ConversationManager()
        parent._current_conversation.add_user_message("pane context")

        tool = AgentTool(
            agent_loader=loader,
            task_manager=MagicMock(),
            trace_manager=MagicMock(),
            parent_agent=parent,
            enable_fork=True,
            worktree_manager=worktree_manager,
            team_manager=team_manager,
        )

        result = await tool.execute(
            AgentToolParams(
                prompt="fork pane teammate",
                description="test",
                subagent_type="Explore",
                context_mode="fork",
                team_name="team",
            )
        )

        assert result.is_error is True
        assert "fork" in result.output.lower()
        worktree_manager.create.assert_not_awaited()
        team_manager.register_member.assert_not_called()

    @pytest.mark.asyncio
    async def test_plan_parent_forces_child_plan_mode_and_shell_dialect(
        self, tmp_path: Path
    ):
        from birdcode.permissions import PermissionMode
        from birdcode.shell_analysis import ShellDialect
        from birdcode.tools.agent_tool import AgentTool, AgentToolParams

        definition = AgentDef(
            agent_type="test",
            when_to_use="test",
            permission_mode="dontAsk",
            source="builtin",
        )
        loader = MagicMock()
        loader.get.return_value = definition

        parent = MagicMock()
        parent.permission_mode = PermissionMode.PLAN
        parent.permission_checker.shell_dialect = ShellDialect.BASH
        parent.registry = make_registry("ReadFile", "Bash")
        parent._full_registry = None
        parent.protocol = "anthropic"
        parent.work_dir = str(tmp_path)
        parent.max_iterations = 10
        parent.context_window = 1000
        parent.hook_engine = None
        parent.agent_id = "parent"
        parent.trace_id = "trace"

        captured: dict[str, object] = {}

        class FakeAgent:
            def __init__(self, **kwargs):
                captured["checker"] = kwargs["permission_checker"]
                self.parent_id = None
                self.trace_id = None
                self.agent_id = "child"
                self.total_input_tokens = 0
                self.total_output_tokens = 0

            async def run_to_completion(self, prompt: str) -> str:
                return "done"

        tool = AgentTool(
            agent_loader=loader,
            task_manager=TaskManager(),
            trace_manager=TraceManager(),
            parent_agent=parent,
        )

        with patch("birdcode.langgraph_runtime.agent.LangChainRuntimeAgent", FakeAgent):
            result = await tool.execute(
                AgentToolParams(
                    prompt="inspect",
                    description="inspect",
                    subagent_type="test",
                )
            )

        checker = captured["checker"]
        assert result.is_error is False
        assert checker.mode is PermissionMode.PLAN
        assert checker.shell_dialect is ShellDialect.BASH


# =====================================================================
# 11. Agent（run_to_completion 基础功能、agent_id、trace_id）
# =====================================================================


class TestAgentExtensions:
    def test_agent_has_id(self):
        from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent as Agent

        registry = ToolRegistry()
        agent = Agent(model=MagicMock(), registry=registry, protocol="anthropic")
        assert agent.agent_id is not None
        assert len(agent.agent_id) > 0
        assert agent.parent_id is None
        assert agent.trace_id is None

    def test_agent_catalog(self):
        from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent as Agent

        registry = ToolRegistry()
        agent = Agent(model=MagicMock(), registry=registry, protocol="anthropic")
        agent.set_agent_catalog("## Agents\n- Explore")
        assert agent._agent_catalog == "## Agents\n- Explore"


def test_file_state_cache_clone_is_independent(tmp_path: Path):
    from birdcode.tools.file_state_cache import FileStateCache

    path = tmp_path / "tracked.txt"
    path.write_text("original", encoding="utf-8")
    mtime_ns = path.stat().st_mtime_ns

    parent = FileStateCache()
    parent.record(str(path), mtime_ns)

    clone = parent.clone()
    clone.record(str(path), mtime_ns + 1)

    assert parent._cache[str(path)] == mtime_ns


@pytest.mark.asyncio
async def test_agent_tool_runtime_isolation_fresh_file_tools(tmp_path: Path):
    from birdcode.context import create_replacement_state
    from birdcode.permissions import PermissionMode
    from birdcode.shell_analysis import ShellDialect
    from birdcode.tools.agent_tool import AgentTool, AgentToolParams
    from birdcode.tools.edit_file import EditFile
    from birdcode.tools.file_state_cache import FileStateCache
    from birdcode.tools.read_file import ReadFile
    from birdcode.tools.write_file import WriteFile

    parent_state = FileStateCache()
    tracked = tmp_path / "parent.txt"
    parent_state.record(str(tracked), 1)

    parent_read = ReadFile(file_state_cache=parent_state)
    parent_write = WriteFile(file_state_cache=parent_state)
    parent_edit = EditFile(file_state_cache=parent_state)
    parent_registry = ToolRegistry()
    for file_tool in (parent_read, parent_write, parent_edit):
        parent_registry.register(file_tool)

    definition = AgentDef(
        agent_type="Explore",
        when_to_use="explore",
        permission_mode="default",
        tools=["ReadFile", "WriteFile", "EditFile"],
    )
    loader = MagicMock()
    loader.get.return_value = definition

    parent = MagicMock()
    parent.permission_mode = PermissionMode.DEFAULT
    parent.permission_checker = MagicMock()
    parent.permission_checker.shell_dialect = ShellDialect.BASH
    parent.permission_checker.mcp_policy = None
    parent.permission_checker.sandbox_manager = None
    parent.permission_checker.rule_engine = MagicMock()
    parent.registry = parent_registry
    parent._full_registry = None
    parent.protocol = "anthropic"
    parent.work_dir = str(tmp_path)
    parent.max_iterations = 10
    parent.context_window = 1000
    parent.hook_engine = None
    parent.task_supervisor = None
    parent.agent_id = "parent"
    parent.trace_id = "trace"
    parent.client = MagicMock()
    parent.replacement_state = create_replacement_state()

    task_manager = MagicMock()
    trace_manager = MagicMock()
    trace_manager.create.return_value = MagicMock(agent_id="child")
    tool = AgentTool(
        agent_loader=loader,
        task_manager=task_manager,
        trace_manager=trace_manager,
        parent_agent=parent,
    )
    captured: dict[str, object] = {}

    async def capture_run(child_agent, prompt: str, conversation=None) -> str:
        captured["agent"] = child_agent
        return "done"

    with patch(
        "birdcode.langgraph_runtime.agent.LangChainRuntimeAgent.run_to_completion",
        new=capture_run,
    ):
        result = await tool.execute(
            AgentToolParams(
                prompt="inspect independently",
                description="inspect",
                subagent_type="Explore",
                context_mode="fresh",
            )
        )

    assert result.is_error is False
    child = captured["agent"]
    child_read = child.registry.get("ReadFile")
    child_write = child.registry.get("WriteFile")
    child_edit = child.registry.get("EditFile")
    assert isinstance(child_read, ReadFile)
    assert isinstance(child_write, WriteFile)
    assert isinstance(child_edit, EditFile)
    assert child_read is not parent_read
    assert child_write is not parent_write
    assert child_edit is not parent_edit
    child_state = child_read._state_cache
    assert child_state is child_write._state_cache
    assert child_state is child_edit._state_cache
    assert child_state is not parent_state
    assert child_state._cache == {}

    child_state.record(str(tmp_path / "child.txt"), 2)
    assert str(tmp_path / "child.txt") not in parent_state._cache


@pytest.mark.asyncio
async def test_agent_tool_runtime_isolation_fork_file_tools(tmp_path: Path):
    from birdcode.context import create_replacement_state
    from birdcode.permissions import PermissionMode
    from birdcode.shell_analysis import ShellDialect
    from birdcode.tools.agent_tool import AgentTool, AgentToolParams
    from birdcode.tools.edit_file import EditFile
    from birdcode.tools.file_state_cache import FileStateCache
    from birdcode.tools.read_file import ReadFile
    from birdcode.tools.write_file import WriteFile

    parent_state = FileStateCache()
    tracked = tmp_path / "parent.txt"
    parent_state.record(str(tracked), 1)

    parent_read = ReadFile(file_state_cache=parent_state)
    parent_write = WriteFile(file_state_cache=parent_state)
    parent_edit = EditFile(file_state_cache=parent_state)
    parent_registry = ToolRegistry()
    for file_tool in (parent_read, parent_write, parent_edit):
        parent_registry.register(file_tool)

    definition = AgentDef(
        agent_type="Explore",
        when_to_use="explore",
        permission_mode="default",
        tools=["ReadFile", "WriteFile", "EditFile"],
    )
    loader = MagicMock()
    loader.get.return_value = definition

    parent = MagicMock()
    parent.permission_mode = PermissionMode.DEFAULT
    parent.permission_checker = MagicMock()
    parent.permission_checker.shell_dialect = ShellDialect.BASH
    parent.permission_checker.mcp_policy = None
    parent.permission_checker.sandbox_manager = None
    parent.registry = parent_registry
    parent._full_registry = None
    parent.protocol = "anthropic"
    parent.work_dir = str(tmp_path)
    parent.max_iterations = 10
    parent.context_window = 1000
    parent.hook_engine = None
    parent.task_supervisor = None
    parent.agent_id = "parent"
    parent.trace_id = "trace"
    parent.client = MagicMock()
    parent.replacement_state = create_replacement_state()
    parent._current_conversation = ConversationManager()
    parent._current_conversation.add_user_message("parent context")

    task_manager = MagicMock()
    task_manager.launch.return_value = "task-1"
    trace_manager = MagicMock()
    trace_manager.create.return_value = MagicMock(agent_id="child")
    tool = AgentTool(
        agent_loader=loader,
        task_manager=task_manager,
        trace_manager=trace_manager,
        parent_agent=parent,
        enable_fork=True,
    )

    result = await tool.execute(
        AgentToolParams(
            prompt="continue from the parent snapshot",
            description="continue",
            subagent_type="Explore",
            context_mode="fork",
            run_in_background=True,
        )
    )

    assert result.is_error is False
    child = task_manager.launch.call_args.kwargs["agent"]
    child_read = child.registry.get("ReadFile")
    child_write = child.registry.get("WriteFile")
    child_edit = child.registry.get("EditFile")
    assert isinstance(child_read, ReadFile)
    assert isinstance(child_write, WriteFile)
    assert isinstance(child_edit, EditFile)
    assert child_read is not parent_read
    assert child_write is not parent_write
    assert child_edit is not parent_edit
    child_state = child_read._state_cache
    assert child_state is child_write._state_cache
    assert child_state is child_edit._state_cache
    assert child_state is not parent_state
    assert child_state._cache == {str(tracked): 1}

    child_state.record(str(tracked), 2)
    assert parent_state._cache[str(tracked)] == 1
    parent_state.record(str(tracked), 3)
    assert child_state._cache[str(tracked)] == 2


@pytest.mark.asyncio
async def test_agent_tool_runtime_isolation_child_hook_engine(tmp_path: Path):
    from birdcode.context import create_replacement_state
    from birdcode.hooks.engine import HookEngine, HookNotification
    from birdcode.permissions import PermissionMode
    from birdcode.sandbox.policy import SandboxPolicy
    from birdcode.shell_analysis import ShellDialect
    from birdcode.tools.agent_tool import AgentTool, AgentToolParams

    parent_working_directory = str(tmp_path / "parent-hook-working")
    parent_policy = SandboxPolicy(
        workspace_roots=(tmp_path,),
        session_tmp=tmp_path / "parent-session-tmp",
    )
    parent_hook = HookEngine(
        working_directory=parent_working_directory,
        sandbox_policy=parent_policy,
    )
    parent_mode = PermissionMode.ACCEPT_EDITS
    parent_hook.set_permission_mode(parent_mode)
    parent_hook._prompt_messages.append("parent prompt")
    parent_notification = HookNotification(
        hook_id="parent-hook",
        event="post_receive",
        output="parent notification",
        success=True,
    )
    parent_hook._notifications.append(parent_notification)
    parent_prompts = list(parent_hook._prompt_messages)
    parent_notifications = list(parent_hook._notifications)

    child_policy = SandboxPolicy(
        workspace_roots=(tmp_path,),
        session_tmp=tmp_path / "child-session-tmp",
    )
    sandbox_manager = MagicMock()
    sandbox_manager.policy_for.return_value = child_policy

    definition = AgentDef(
        agent_type="Explore",
        when_to_use="explore",
        permission_mode="default",
    )
    loader = MagicMock()
    loader.get.return_value = definition

    parent = MagicMock()
    parent.permission_mode = parent_mode
    parent.permission_checker = MagicMock()
    parent.permission_checker.shell_dialect = ShellDialect.BASH
    parent.permission_checker.mcp_policy = None
    parent.permission_checker.sandbox_manager = sandbox_manager
    parent.registry = ToolRegistry()
    parent._full_registry = None
    parent.protocol = "anthropic"
    parent.work_dir = str(tmp_path)
    parent.max_iterations = 10
    parent.context_window = 1000
    parent.hook_engine = parent_hook
    parent.task_supervisor = None
    parent.agent_id = "parent"
    parent.trace_id = "trace"
    parent.client = MagicMock()
    parent.replacement_state = create_replacement_state()

    task_manager = MagicMock()
    trace_manager = MagicMock()
    trace_manager.create.return_value = MagicMock(agent_id="child")
    tool = AgentTool(
        agent_loader=loader,
        task_manager=task_manager,
        trace_manager=trace_manager,
        parent_agent=parent,
    )
    captured: dict[str, object] = {}

    async def capture_run(child_agent, prompt: str, conversation=None) -> str:
        captured["agent"] = child_agent
        return "done"

    with patch(
        "birdcode.langgraph_runtime.agent.LangChainRuntimeAgent.run_to_completion",
        new=capture_run,
    ):
        result = await tool.execute(
            AgentToolParams(
                prompt="inspect independently",
                description="inspect",
                subagent_type="Explore",
                context_mode="fresh",
            )
        )

    assert result.is_error is False
    child = captured["agent"]
    assert child.hook_engine is not parent_hook
    assert parent_hook.permission_mode is parent_mode
    assert parent_hook.working_directory == parent_working_directory
    assert parent_hook.sandbox_policy is parent_policy
    assert parent_hook._prompt_messages == parent_prompts
    assert parent_hook._notifications == parent_notifications


class _ScopeRecordingFileWorker:
    def __init__(self) -> None:
        self.events: list[tuple[str, str | None, str | None]] = []

    async def create_scope(
        self,
        context=None,
        *,
        scope_id: str | None = None,
        parent_scope_id: str | None = None,
    ) -> str:
        self.events.append(("create_scope", scope_id, parent_scope_id))
        return scope_id or "generated-scope"

    async def close_scope(self, scope_id: str, context=None) -> None:
        self.events.append(("close_scope", scope_id, None))

    async def execute(self, tool_name, arguments, context) -> ToolResult:
        return ToolResult(output=f"{tool_name} executed")


def _make_scope_agent_tool(
    tmp_path: Path, worker: _ScopeRecordingFileWorker, *, enable_fork: bool
):
    from birdcode.context import create_replacement_state
    from birdcode.permissions import PermissionMode
    from birdcode.shell_analysis import ShellDialect
    from birdcode.tools.agent_tool import AgentTool
    from birdcode.tools.read_file import ReadFile

    definition = AgentDef(
        agent_type="Explore",
        when_to_use="explore",
        permission_mode="default",
        tools=["ReadFile"],
    )
    loader = MagicMock()
    loader.get.return_value = definition

    parent_registry = ToolRegistry()
    parent_registry.register(ReadFile(file_worker=worker))

    parent = MagicMock()
    parent.permission_mode = PermissionMode.DEFAULT
    parent.permission_checker = MagicMock()
    parent.permission_checker.shell_dialect = ShellDialect.BASH
    parent.permission_checker.mcp_policy = None
    parent.permission_checker.sandbox_manager = None
    parent.registry = parent_registry
    parent._full_registry = None
    parent.protocol = "anthropic"
    parent.work_dir = str(tmp_path)
    parent.max_iterations = 10
    parent.context_window = 1000
    parent.hook_engine = None
    parent.task_supervisor = None
    parent.agent_id = "parent"
    parent.execution_scope_id = "parent-scope"
    parent.trace_id = "trace"
    parent.client = MagicMock()
    parent.file_worker = worker
    parent.replacement_state = create_replacement_state()
    parent._current_conversation = ConversationManager()
    parent._current_conversation.add_user_message("parent context")

    task_manager = MagicMock()
    trace_manager = MagicMock()
    trace_manager.create.return_value = MagicMock(agent_id="child")
    tool = AgentTool(
        agent_loader=loader,
        task_manager=task_manager,
        trace_manager=trace_manager,
        parent_agent=parent,
        enable_fork=enable_fork,
    )
    return tool, parent, task_manager


@pytest.mark.asyncio
async def test_agent_tool_creates_fresh_scope_before_child_run(tmp_path: Path):
    from birdcode.tools.agent_tool import AgentToolParams
    from birdcode.tools.base import ToolExecutionContext

    worker = _ScopeRecordingFileWorker()
    tool, _parent, _task_manager = _make_scope_agent_tool(
        tmp_path, worker, enable_fork=True
    )
    captured: dict[str, object] = {}

    async def capture_run(child, prompt: str, conversation=None) -> str:
        captured["child"] = child
        worker.events.append(("run", child.execution_scope_id, None))
        return "done"

    with patch(
        "birdcode.langgraph_runtime.agent.LangChainRuntimeAgent.run_to_completion",
        new=capture_run,
    ):
        result = await tool.execute_authorized(
            AgentToolParams(
                prompt="inspect independently",
                description="inspect",
                subagent_type="Explore",
            ),
            ToolExecutionContext(working_directory=str(tmp_path)),
        )

    assert result.is_error is False
    child = captured["child"]
    assert worker.events[:2] == [
        ("create_scope", child.execution_scope_id, None),
        ("run", child.execution_scope_id, None),
    ]


@pytest.mark.asyncio
async def test_agent_tool_creates_parent_then_fork_scope_before_launch(
    tmp_path: Path,
):
    from birdcode.tools.agent_tool import AgentToolParams
    from birdcode.tools.base import ToolExecutionContext

    worker = _ScopeRecordingFileWorker()
    tool, parent, task_manager = _make_scope_agent_tool(
        tmp_path, worker, enable_fork=True
    )

    def record_launch(**kwargs):
        child = kwargs["agent"]
        worker.events.append(("launch", child.execution_scope_id, None))
        return "task-1"

    task_manager.launch.side_effect = record_launch
    result = await tool.execute_authorized(
        AgentToolParams(
            prompt="continue from parent",
            description="continue",
            subagent_type="Explore",
            context_mode="fork",
            run_in_background=True,
        ),
        ToolExecutionContext(working_directory=str(tmp_path)),
    )

    assert result.is_error is False
    child = task_manager.launch.call_args.kwargs["agent"]
    assert worker.events[:3] == [
        ("create_scope", parent.execution_scope_id, None),
        ("create_scope", child.execution_scope_id, parent.execution_scope_id),
        ("launch", child.execution_scope_id, None),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("raises", [False, True])
async def test_agent_tool_closes_foreground_scope_on_success_or_error(
    tmp_path: Path, raises: bool
):
    from birdcode.tools.agent_tool import AgentToolParams
    from birdcode.tools.base import ToolExecutionContext

    worker = _ScopeRecordingFileWorker()
    tool, _parent, _task_manager = _make_scope_agent_tool(
        tmp_path, worker, enable_fork=False
    )
    captured: dict[str, object] = {}

    async def run_child(child, prompt: str, conversation=None) -> str:
        captured["child"] = child
        worker.events.append(("run", child.execution_scope_id, None))
        if raises:
            raise RuntimeError("child failed")
        return "done"

    with patch(
        "birdcode.langgraph_runtime.agent.LangChainRuntimeAgent.run_to_completion",
        new=run_child,
    ):
        result = await tool.execute_authorized(
            AgentToolParams(
                prompt="inspect",
                description="inspect",
                subagent_type="Explore",
            ),
            ToolExecutionContext(working_directory=str(tmp_path)),
        )

    child = captured["child"]
    assert result.is_error is raises
    assert worker.events == [
        ("create_scope", child.execution_scope_id, None),
        ("run", child.execution_scope_id, None),
        ("close_scope", child.execution_scope_id, None),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "error", "cancel"])
async def test_task_manager_closes_agent_scope_in_all_outcomes(
    outcome: str,
):
    from birdcode.agents.task_manager import TaskManager
    from birdcode.tools.base import ToolExecutionContext

    worker = _ScopeRecordingFileWorker()

    class ScopedAgent:
        agent_id = "background-agent"
        execution_scope_id = "background-scope"
        team_name = ""
        _team_manager = None
        total_input_tokens = 0
        total_output_tokens = 0

        async def run_to_completion(self, *args, **kwargs) -> str:
            worker.events.append(("run", self.execution_scope_id, None))
            if outcome == "error":
                raise RuntimeError("background failed")
            if outcome == "cancel":
                await asyncio.Event().wait()
            return "done"

        async def close_execution_scope(self) -> None:
            await worker.close_scope(
                self.execution_scope_id,
                ToolExecutionContext(),
            )

    manager = TaskManager()
    task_id = manager.launch(ScopedAgent(), "background task")
    async_task = manager._async_tasks[task_id]

    if outcome == "cancel":
        await asyncio.sleep(0)
        assert manager.cancel(task_id) is True
        with pytest.raises(asyncio.CancelledError):
            await async_task
    else:
        await async_task

    background = manager.get(task_id)
    assert background is not None
    expected_status = {
        "success": "completed",
        "error": "failed",
        "cancel": "cancelled",
    }[outcome]
    assert background.status == expected_status
    assert worker.events == [
        ("run", "background-scope", None),
        ("close_scope", "background-scope", None),
    ]


def test_agent_tool_params_schema_excludes_execution_scope_id():
    from birdcode.tools.agent_tool import AgentToolParams

    properties = AgentToolParams.model_json_schema()["properties"]
    assert "execution_scope_id" not in properties


@pytest.mark.asyncio
async def test_agent_file_tools_receive_agent_execution_scope(tmp_path: Path):
    """The unified secure tool path binds the agent's stable scope."""

    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent as Agent
    from birdcode.langgraph_runtime.tools import BirdCodeSecureToolNode
    from birdcode.permissions import Decision, PermissionMode
    from birdcode.tools.base import ToolExecutionContext
    from birdcode.tools.read_file import ReadFile

    class FakeFileWorker:
        def __init__(self) -> None:
            self.contexts: list[ToolExecutionContext] = []

        async def execute(
            self,
            tool_name: str,
            arguments: dict[str, object],
            context: ToolExecutionContext,
        ) -> ToolResult:
            self.contexts.append(context)
            return ToolResult(output=f"{tool_name} executed")

    worker = FakeFileWorker()
    registry = ToolRegistry()
    registry.register(ReadFile(file_worker=worker))

    checker = MagicMock()
    checker.mode = PermissionMode.DEFAULT
    checker.sandbox_manager = None
    checker.check.return_value = Decision(
        effect="allow",
        reason="test",
        execution_context=ToolExecutionContext(
            working_directory=str(tmp_path),
        ),
    )
    agent = Agent(
        registry=registry,
        protocol="anthropic",
        work_dir=str(tmp_path),
        permission_checker=checker,
    )
    node = BirdCodeSecureToolNode(
        registry,
        permission_checker=checker,
        execution_scope_id=agent.execution_scope_id,
        execution_scope_initializer=agent._initialize_execution_scope,
    )

    update = await node(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "read-1",
                            "name": "ReadFile",
                            "args": {"file_path": "tracked.txt"},
                        }
                    ],
                )
            ]
        }
    )

    assert update["messages"][0].status == "success"
    assert len(worker.contexts) == 1
    assert all(
        context.execution_scope_id == agent.execution_scope_id
        for context in worker.contexts
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("context_mode", ["fresh", "fork"])
async def test_agent_tool_child_history_view_is_scoped_and_isolated(
    tmp_path: Path, context_mode: str
):
    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent as Agent
    from birdcode.filehistory import FileHistory, ScopedFileHistory
    from birdcode.tools.agent_tool import AgentTool, AgentToolParams
    from birdcode.tools.edit_file import EditFile
    from birdcode.tools.write_file import WriteFile

    root_history = FileHistory(
        str(tmp_path),
        "agent-history-session",
        storage_root=str(tmp_path / "history-storage"),
    )
    parent_history = root_history.for_scope("parent-agent")
    parent_history.make_snapshot(10, "parent message")

    parent_registry = ToolRegistry()
    parent_registry.register(WriteFile(file_history=parent_history))
    parent_registry.register(EditFile(file_history=parent_history))
    parent = Agent(
        registry=parent_registry,
        protocol="anthropic",
        work_dir=str(tmp_path),
    )
    parent.file_history = parent_history
    parent._current_conversation = ConversationManager()
    parent._current_conversation.add_user_message("parent context")

    definition = AgentDef(
        agent_type="Explore",
        when_to_use="explore",
        permission_mode="default",
        tools=["WriteFile", "EditFile"],
    )
    loader = MagicMock()
    loader.get.return_value = definition
    task_manager = MagicMock()
    task_manager.launch.return_value = "task-1"
    trace_manager = MagicMock()
    trace_manager.create.return_value = MagicMock(agent_id="child-agent")
    tool = AgentTool(
        agent_loader=loader,
        task_manager=task_manager,
        trace_manager=trace_manager,
        parent_agent=parent,
        enable_fork=True,
    )
    captured: dict[str, object] = {}

    async def capture_run(child, prompt: str, conversation=None) -> str:
        captured["child"] = child
        assert isinstance(child.file_history, ScopedFileHistory)
        child.file_history.make_snapshot(99, "child message")
        return "done"

    params = AgentToolParams(
        prompt="work in an isolated history",
        description="history isolation",
        subagent_type="Explore",
        context_mode=context_mode,
        **({"run_in_background": True} if context_mode == "fork" else {}),
    )
    with patch(
        "birdcode.langgraph_runtime.agent.LangChainRuntimeAgent.run_to_completion",
        new=capture_run,
    ):
        result = await tool.execute(params)

    assert result.is_error is False
    if context_mode == "fork":
        child = task_manager.launch.call_args.kwargs["agent"]
        assert isinstance(child.file_history, ScopedFileHistory)
        child.file_history.make_snapshot(99, "child message")
    else:
        child = captured["child"]

    assert isinstance(parent.file_history, ScopedFileHistory)
    assert isinstance(child.file_history, ScopedFileHistory)
    assert child.file_history is not parent.file_history
    assert child.registry.get("WriteFile").file_history is child.file_history
    assert child.registry.get("EditFile").file_history is child.file_history
    assert [
        snapshot.message_index for snapshot in parent.file_history.get_snapshots()
    ] == [10]
    assert [
        snapshot.message_index for snapshot in child.file_history.get_snapshots()
    ] == [99]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "expected_status"),
    [("success", "completed"), ("error", "failed"), ("cancel", "cancelled")],
)
async def test_agent_tool_foreground_close_passes_terminal_status(
    tmp_path: Path, outcome: str, expected_status: str
):
    from birdcode.tools.agent_tool import AgentToolParams
    from birdcode.tools.base import ToolExecutionContext

    worker = _ScopeRecordingFileWorker()
    tool, _parent, _task_manager = _make_scope_agent_tool(
        tmp_path, worker, enable_fork=False
    )
    captured: dict[str, object] = {}

    async def run_child(child, prompt: str, conversation=None) -> str:
        captured["child"] = child
        child.close_execution_scope = AsyncMock()
        if outcome == "error":
            raise RuntimeError("child failed")
        if outcome == "cancel":
            raise asyncio.CancelledError()
        return "done"

    params = AgentToolParams(
        prompt="inspect",
        description="inspect",
        subagent_type="Explore",
    )
    context = ToolExecutionContext(working_directory=str(tmp_path))
    with patch(
        "birdcode.langgraph_runtime.agent.LangChainRuntimeAgent.run_to_completion",
        new=run_child,
    ):
        if outcome == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await tool.execute_authorized(params, context)
        else:
            result = await tool.execute_authorized(params, context)
            assert result.is_error is (outcome == "error")

    child = captured["child"]
    close_call = child.close_execution_scope.await_args
    assert close_call is not None
    passed_status = close_call.kwargs.get("status")
    if passed_status is None and close_call.args:
        passed_status = close_call.args[0]
    assert passed_status == expected_status


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "expected_status"),
    [("success", "completed"), ("error", "failed"), ("cancel", "cancelled")],
)
async def test_task_manager_close_passes_terminal_status(
    outcome: str, expected_status: str
):
    class StatusAgent:
        agent_id = "background-agent"
        team_name = ""
        _team_manager = None
        total_input_tokens = 0
        total_output_tokens = 0

        def __init__(self) -> None:
            self.closed_statuses: list[str | None] = []

        async def run_to_completion(self, *args, **kwargs) -> str:
            if outcome == "error":
                raise RuntimeError("background failed")
            if outcome == "cancel":
                await asyncio.Event().wait()
            return "done"

        async def close_execution_scope(self, status: str | None = None) -> None:
            self.closed_statuses.append(status)

    manager = TaskManager()
    agent = StatusAgent()
    task_id = manager.launch(agent, "background task")
    async_task = manager._async_tasks[task_id]

    if outcome == "cancel":
        await asyncio.sleep(0)
        assert manager.cancel(task_id) is True
        with pytest.raises(asyncio.CancelledError):
            await async_task
    else:
        await async_task

    assert agent.closed_statuses == [expected_status]


class _RemoteSnapshotWorker:
    def __init__(self, *, fail_create: bool = False) -> None:
        self.fail_create = fail_create
        self.events: list[tuple[str, str | None, str | None]] = []
        self.close_statuses: dict[str, str] = {}

    async def create_scope(
        self,
        context=None,
        *,
        scope_id: str | None = None,
        parent_scope_id: str | None = None,
        task_id: str | None = None,
    ) -> str:
        del context, task_id
        self.events.append(("scope.create", scope_id, parent_scope_id))
        if self.fail_create:
            raise RuntimeError("scope create failed")
        return scope_id or "generated-scope"

    async def close_scope(
        self, scope_id: str, context=None, *, status: str = "completed"
    ) -> None:
        del context
        self.close_statuses[scope_id] = status
        self.events.append(("scope.close", scope_id, None))

    async def request(self, method, params, context):
        self.events.append((method, params.get("scope_id"), context.execution_scope_id))
        if method == "history.get_snapshots":
            return []
        return None


class _FinalTextModel:
    def bind(self, **kwargs):
        del kwargs
        return self

    def bind_tools(self, tools, **kwargs):
        del tools, kwargs
        return self

    async def ainvoke(self, messages, **kwargs):
        del messages, kwargs
        return AIMessage(content="done")


def _make_remote_snapshot_agent(tmp_path: Path, *, fail_create: bool = False):
    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent as Agent
    from birdcode.file_worker.history import RemoteFileHistory
    from birdcode.permissions import (
        DangerousCommandDetector,
        PathSandbox,
        PermissionChecker,
        PermissionMode,
        RuleEngine,
    )
    from birdcode.tools.read_file import ReadFile

    worker = _RemoteSnapshotWorker(fail_create=fail_create)
    checker = PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(tmp_path)),
        rule_engine=RuleEngine(),
        mode=PermissionMode.DEFAULT,
    )
    registry = ToolRegistry()
    registry.register(ReadFile(file_worker=worker))
    agent = Agent(
        model=_FinalTextModel(),
        registry=registry,
        protocol="anthropic",
        work_dir=str(tmp_path),
        permission_checker=checker,
        checkpointer=InMemorySaver(),
    )
    root_history = RemoteFileHistory(worker, checker._execution_context)
    agent.file_history = root_history.for_scope(agent.execution_scope_id)
    return agent, worker


@pytest.mark.asyncio
async def test_agent_tool_foreground_fork_reuses_scope_metadata_and_closes_child(
    tmp_path: Path,
):
    from birdcode.tools.agent_tool import AgentTool, AgentToolParams
    from birdcode.tools.base import ToolExecutionContext

    parent, worker = _make_remote_snapshot_agent(tmp_path)
    parent._current_conversation = ConversationManager()
    parent._current_conversation.add_user_message("parent context")

    definition = AgentDef(
        agent_type="Explore",
        when_to_use="explore",
        permission_mode="default",
        tools=["ReadFile"],
    )
    loader = MagicMock()
    loader.get.return_value = definition
    task_manager = MagicMock()
    trace_manager = MagicMock()
    trace_manager.create.return_value = MagicMock(agent_id="child-agent")
    tool = AgentTool(
        agent_loader=loader,
        task_manager=task_manager,
        trace_manager=trace_manager,
        parent_agent=parent,
        enable_fork=True,
    )

    result = await tool.execute_authorized(
        AgentToolParams(
            prompt="continue from parent",
            description="continue",
            subagent_type="Explore",
            context_mode="fork",
            run_in_background=False,
        ),
        ToolExecutionContext(working_directory=str(tmp_path)),
    )

    assert result.is_error is False
    task_manager.launch.assert_not_called()
    assert [event[0] for event in worker.events] == [
        "scope.create",
        "scope.create",
        "history.begin_request",
        "history.make_snapshot",
        "scope.close",
    ]
    parent_scope_id = parent.execution_scope_id
    child_scope_id = worker.events[1][1]
    assert worker.events[0][1:] == (parent_scope_id, None)
    assert worker.events[1][1:] == (child_scope_id, parent_scope_id)
    assert child_scope_id is not None
    assert worker.close_statuses == {child_scope_id: "completed"}


@pytest.mark.asyncio
async def test_agent_run_ensures_remote_scope_before_final_snapshot(tmp_path: Path):
    agent, worker = _make_remote_snapshot_agent(tmp_path)
    conversation = ConversationManager()
    conversation.add_user_message("answer without file tools")

    [event async for event in agent.run(conversation)]

    assert [event[0] for event in worker.events] == [
        "scope.create",
        "history.begin_request",
        "history.make_snapshot",
    ]
    assert worker.events[0][1] == agent.execution_scope_id
    assert worker.events[1][1:] == (
        agent.execution_scope_id,
        agent.execution_scope_id,
    )


@pytest.mark.asyncio
async def test_agent_run_to_completion_ensures_remote_scope_before_final_snapshot(
    tmp_path: Path,
):
    agent, worker = _make_remote_snapshot_agent(tmp_path)

    result = await agent.run_to_completion("answer without file tools")

    assert result == "done"
    assert [event[0] for event in worker.events] == [
        "scope.create",
        "history.begin_request",
        "history.make_snapshot",
    ]
    assert worker.events[0][1] == agent.execution_scope_id
    assert worker.events[1][1:] == (
        agent.execution_scope_id,
        agent.execution_scope_id,
    )


@pytest.mark.asyncio
async def test_agent_remote_snapshot_scope_creation_failure_is_visible_and_skips_snapshot(
    tmp_path: Path,
):
    agent, worker = _make_remote_snapshot_agent(tmp_path, fail_create=True)

    with pytest.raises(RuntimeError, match="scope create failed"):
        await agent.run_to_completion("answer without file tools")

    assert [event[0] for event in worker.events] == ["scope.create"]


@pytest.mark.asyncio
async def test_worktree_child_rebinds_file_tools_and_history_without_parent_state(
    tmp_path: Path,
):
    """A worktree child must own empty file state and a worktree-root history."""

    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent as Agent
    from birdcode.filehistory import FileHistory
    from birdcode.permissions import PermissionMode
    from birdcode.shell_analysis import ShellDialect
    from birdcode.tools.agent_tool import AgentTool, AgentToolParams
    from birdcode.tools.edit_file import EditFile, Params as EditParams
    from birdcode.tools.file_state_cache import FileStateCache
    from birdcode.tools.read_file import ReadFile, Params as ReadParams
    from birdcode.tools.write_file import WriteFile
    from birdcode.tools.base import ToolExecutionContext

    parent_root = tmp_path / "parent"
    worktree_root = tmp_path / "worktree"
    parent_root.mkdir()
    worktree_root.mkdir()
    (worktree_root / "BIRDCODE.md").write_text(
        "WORKTREE_PROJECT_INSTRUCTIONS_UNIQUE",
        encoding="utf-8",
    )
    parent_state = FileStateCache()
    parent_file = parent_root / "parent.txt"
    parent_file.write_text("parent", encoding="utf-8")
    parent_state.record(str(parent_file), parent_file.stat().st_mtime_ns)
    parent_history = FileHistory(
        str(parent_root), "parent-session", storage_root=str(tmp_path / "history")
    ).for_scope("parent-scope")

    parent_registry = ToolRegistry()
    parent_registry.register(ReadFile(file_state_cache=parent_state))
    parent_registry.register(
        WriteFile(file_state_cache=parent_state, file_history=parent_history)
    )
    parent_registry.register(
        EditFile(file_state_cache=parent_state, file_history=parent_history)
    )
    parent = Agent(
        registry=parent_registry,
        protocol="anthropic",
        work_dir=str(parent_root),
        instructions_content="PARENT_PROJECT_INSTRUCTIONS_UNIQUE",
    )
    parent.file_history = parent_history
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
    parent.agent_id = "parent"
    parent.trace_id = "trace"
    parent._current_conversation = ConversationManager()

    definition = AgentDef(
        agent_type="Explore",
        when_to_use="explore",
        permission_mode="default",
        system_prompt="WORKTREE_ROLE_INSTRUCTIONS_UNIQUE",
        tools=["ReadFile", "WriteFile", "EditFile"],
    )
    loader = MagicMock()
    loader.get.return_value = definition
    worktree_manager = MagicMock()
    worktree_manager.create = AsyncMock(
        return_value=MagicMock(path=str(worktree_root), head_commit="head")
    )
    worktree_manager.auto_cleanup = AsyncMock(return_value=MagicMock(kept=False))
    trace_manager = MagicMock()
    trace_manager.create.return_value = MagicMock(agent_id="child")
    captured: dict[str, object] = {}

    async def run_child(child: Agent, task: str) -> str:
        captured["child"] = child
        child_read = child.registry.get("ReadFile")
        child_edit = child.registry.get("EditFile")
        assert isinstance(child_read, ReadFile)
        assert isinstance(child_edit, EditFile)
        assert child_read._state_cache._cache == {}
        target = worktree_root / "child.txt"
        target.write_text("before", encoding="utf-8")
        context = ToolExecutionContext(working_directory=str(worktree_root))
        read = await child_read.execute_authorized(
            ReadParams(file_path="child.txt"), context
        )
        edit = await child_edit.execute_authorized(
            EditParams(file_path="child.txt", old_string="before", new_string="after"),
            context,
        )
        assert not read.is_error
        assert not edit.is_error
        child.file_history.make_snapshot(1, "child edit")
        return task

    tool = AgentTool(
        agent_loader=loader,
        task_manager=MagicMock(),
        trace_manager=trace_manager,
        parent_agent=parent,
        worktree_manager=worktree_manager,
    )
    with patch(
        "birdcode.langgraph_runtime.agent.LangChainRuntimeAgent.run_to_completion",
        new=run_child,
    ):
        result = await tool.execute(
            AgentToolParams(
                prompt="edit child file",
                description="edit",
                subagent_type="Explore",
                isolation="worktree",
            )
        )

    assert not result.is_error
    child = captured["child"]
    child_read = child.registry.get("ReadFile")
    child_write = child.registry.get("WriteFile")
    child_edit = child.registry.get("EditFile")
    assert child_read is not parent_registry.get("ReadFile")
    assert child_write is not parent_registry.get("WriteFile")
    assert child_edit is not parent_registry.get("EditFile")
    assert (
        child_read._state_cache is child_write._state_cache is child_edit._state_cache
    )
    assert child_read._state_cache is not parent_state
    assert str(parent_file.resolve()) not in child_read._state_cache._cache
    assert (
        str(worktree_root.joinpath("child.txt").resolve())
        in child_read._state_cache._cache
    )
    assert (
        child_read._state_cache._cache[
            str(worktree_root.joinpath("child.txt").resolve())
        ]
        == worktree_root.joinpath("child.txt").stat().st_mtime_ns
    )
    assert worktree_root.joinpath("child.txt").read_text(encoding="utf-8") == "after"
    assert child.file_history is not parent.file_history
    assert child.file_history._coordinator.workspace_root == worktree_root.resolve()
    assert [s.message_index for s in parent.file_history.get_snapshots()] == []
    assert [s.message_index for s in child.file_history.get_snapshots()] == [1]
    parent.permission_checker.rule_engine.derive_for_worktree.assert_called_once_with(
        worktree_root
    )
    assert (
        child.permission_checker.rule_engine
        is parent.permission_checker.rule_engine.derive_for_worktree.return_value
    )
    assert child.instructions_content.index(
        "WORKTREE_PROJECT_INSTRUCTIONS_UNIQUE"
    ) < child.instructions_content.index("WORKTREE_ROLE_INSTRUCTIONS_UNIQUE")


@pytest.mark.asyncio
async def test_worktree_child_hook_load_failure_removes_unclaimed_worktree(
    tmp_path: Path,
):
    from birdcode.hooks import HookConfigError
    from birdcode.permissions import PermissionMode
    from birdcode.shell_analysis import ShellDialect
    from birdcode.tools.agent_tool import AgentTool, AgentToolParams

    worktree_root = tmp_path / "worktree"
    worktree_root.mkdir()
    definition = AgentDef(
        agent_type="Explore",
        when_to_use="explore",
        permission_mode="default",
        isolation="worktree",
    )
    loader = MagicMock()
    loader.get.return_value = definition
    parent = MagicMock()
    parent.permission_mode = PermissionMode.DEFAULT
    parent.permission_checker.shell_dialect = ShellDialect.BASH
    parent.permission_checker.mcp_policy = None
    parent.permission_checker.sandbox_manager = None
    parent.registry = make_registry("ReadFile")
    parent._full_registry = None
    parent.protocol = "anthropic"
    parent.work_dir = str(tmp_path)
    parent.max_iterations = 10
    parent.context_window = 1000
    parent.hook_engine = MagicMock()
    parent.task_supervisor = None
    parent.agent_id = "parent"
    parent.trace_id = "trace"
    parent.client = MagicMock()
    worktree = MagicMock(
        id="wt-test",
        path=str(worktree_root),
        head_commit="head",
    )
    worktree_manager = MagicMock()
    worktree_manager.repo_root = str(tmp_path)
    worktree_manager.create = AsyncMock(return_value=worktree)
    worktree_manager.remove = AsyncMock()
    tool = AgentTool(
        agent_loader=loader,
        task_manager=MagicMock(),
        trace_manager=MagicMock(),
        parent_agent=parent,
        worktree_manager=worktree_manager,
    )

    with patch(
        "birdcode.tools.agent_tool.load_project_hooks",
        side_effect=HookConfigError("invalid target hook"),
    ):
        result = await tool.execute(
            AgentToolParams(
                prompt="inspect",
                description="inspect",
                subagent_type="Explore",
                isolation="worktree",
            )
        )

    assert result.is_error is True
    assert "invalid target hook" in result.output
    worktree_manager.remove.assert_awaited_once_with("wt-test", force=True)


@pytest.mark.asyncio
async def test_teammate_hook_load_failure_removes_unclaimed_worktree(
    tmp_path: Path,
):
    from birdcode.hooks import HookConfigError
    from birdcode.permissions import PermissionMode
    from birdcode.shell_analysis import ShellDialect
    from birdcode.teams.models import AgentTeam, BackendType
    from birdcode.tools.agent_tool import AgentTool, AgentToolParams

    worktree_root = tmp_path / "worktree"
    worktree_root.mkdir()
    definition = AgentDef(
        agent_type="Explore",
        when_to_use="explore",
        permission_mode="default",
    )
    loader = MagicMock()
    loader.get.return_value = definition
    parent = MagicMock()
    parent.permission_mode = PermissionMode.DEFAULT
    parent.permission_checker.shell_dialect = ShellDialect.BASH
    parent.permission_checker.mcp_policy = None
    parent.permission_checker.sandbox_manager = None
    parent.permission_checker.control_roots = (tmp_path,)
    parent.registry = make_registry("ReadFile")
    parent._full_registry = None
    parent.protocol = "anthropic"
    parent.work_dir = str(tmp_path)
    parent.max_iterations = 10
    parent.context_window = 1000
    parent.hook_engine = MagicMock()
    parent.task_supervisor = None
    parent.agent_id = "parent"
    parent.trace_id = "trace"
    parent.client = MagicMock()
    team = AgentTeam(name="team", lead_agent_id="parent")
    team_manager = MagicMock()
    team_manager.get_team.return_value = team
    # Pane teammates still run in their own worktree; in-process ones share the project.
    team_manager.detect_backend.return_value = BackendType.TMUX
    worktree = MagicMock(
        id="wt-team",
        path=str(worktree_root),
        head_commit="head",
    )
    worktree_manager = MagicMock()
    worktree_manager.repo_root = str(tmp_path)
    worktree_manager.create = AsyncMock(return_value=worktree)
    worktree_manager.remove = AsyncMock()
    tool = AgentTool(
        agent_loader=loader,
        task_manager=MagicMock(),
        trace_manager=MagicMock(),
        parent_agent=parent,
        worktree_manager=worktree_manager,
        team_manager=team_manager,
    )

    with patch(
        "birdcode.tools.agent_tool.load_project_hooks",
        side_effect=HookConfigError("invalid teammate hook"),
    ):
        result = await tool.execute(
            AgentToolParams(
                prompt="inspect",
                description="inspect",
                subagent_type="Explore",
                team_name="team",
            )
        )

    assert result.is_error is True
    assert "invalid teammate hook" in result.output
    worktree_manager.remove.assert_awaited_once_with("wt-team", force=True)


