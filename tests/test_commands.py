"""Slash Command 框架测试——registry、parser、补全、handler。"""
from __future__ import annotations

import ast
import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from birdcode.commands.parser import complete, parse_command
from birdcode.commands.registry import (
    Command,
    CommandContext,
    CommandRegistry,
    CommandType,
    UIController,
)
from birdcode.conversation import ConversationManager

# ---------------------------------------------------------------------------
# 测试夹具（Fixtures）
# ---------------------------------------------------------------------------

def _make_command(
    name: str,
    aliases: list[str] | None = None,
    hidden: bool = False,
    handler: Any = None,
    arg_prompt: str = "",
) -> Command:
    return Command(
        name=name,
        aliases=aliases or [],
        description=f"Test {name}",
        type=CommandType.LOCAL,
        handler=handler or AsyncMock(),
        hidden=hidden,
        arg_prompt=arg_prompt,
    )

class MockUI:
    def __init__(self) -> None:
        self.messages: list[str] = []
        self.sent_messages: list[str] = []
        self._plan_mode = False

    def add_system_message(self, text: str) -> None:
        self.messages.append(text)

    def send_user_message(self, text: str) -> None:
        self.sent_messages.append(text)

    def set_plan_mode(self, enabled: bool) -> None:
        self._plan_mode = enabled

    def get_token_count(self) -> tuple[int, int]:
        return 10000, 5000

    def refresh_status(self) -> None:
        pass

def _make_context(args: str = "", ui: MockUI | None = None) -> CommandContext:
    return CommandContext(
        args=args,
        agent=None,
        conversation=None,
        session=None,
        session_manager=None,
        memory_manager=None,
        ui=ui or MockUI(),
        config={},
    )

# ---------------------------------------------------------------------------
# parse_command
# ---------------------------------------------------------------------------

class TestParseCommand:
    def test_normal_command(self) -> None:
        name, args, is_cmd = parse_command("/help")
        assert is_cmd is True
        assert name == "help"
        assert args == ""

    def test_command_with_args(self) -> None:
        name, args, is_cmd = parse_command("/compact 保留数据库相关内容")
        assert is_cmd is True
        assert name == "compact"
        assert args == "保留数据库相关内容"

    def test_command_case_insensitive(self) -> None:
        name, args, is_cmd = parse_command("/HELP")
        assert name == "help"
        assert is_cmd is True

    def test_only_slash(self) -> None:
        name, args, is_cmd = parse_command("/")
        assert is_cmd is True
        assert name == ""
        assert args == ""

    def test_not_a_command(self) -> None:
        name, args, is_cmd = parse_command("hello world")
        assert is_cmd is False
        assert name == ""
        assert args == ""

    def test_empty_input(self) -> None:
        name, args, is_cmd = parse_command("")
        assert is_cmd is False

    def test_whitespace_input(self) -> None:
        name, args, is_cmd = parse_command("   ")
        assert is_cmd is False

    def test_command_with_leading_spaces(self) -> None:
        name, args, is_cmd = parse_command("  /help  ")
        assert is_cmd is True
        assert name == "help"

    def test_command_with_multiple_args(self) -> None:
        name, args, is_cmd = parse_command("/session resume abc123")
        assert name == "session"
        assert args == "resume abc123"

# ---------------------------------------------------------------------------
# CommandRegistry
# ---------------------------------------------------------------------------

class TestCommandRegistry:
    def test_register_and_find(self) -> None:
        registry = CommandRegistry()
        cmd = _make_command("help", aliases=["h", "?"])
        registry.register_sync(cmd)
        assert registry.find("help") is cmd

    def test_find_by_alias(self) -> None:
        registry = CommandRegistry()
        cmd = _make_command("help", aliases=["h", "?"])
        registry.register_sync(cmd)
        assert registry.find("h") is cmd
        assert registry.find("?") is cmd

    def test_find_unknown(self) -> None:
        registry = CommandRegistry()
        assert registry.find("nonexistent") is None

    def test_list_commands_excludes_hidden(self) -> None:
        registry = CommandRegistry()
        registry.register_sync(_make_command("visible"))
        registry.register_sync(_make_command("secret", hidden=True))
        cmds = registry.list_commands()
        assert len(cmds) == 1
        assert cmds[0].name == "visible"

    def test_alias_conflict_raises(self) -> None:
        registry = CommandRegistry()
        registry.register_sync(_make_command("help", aliases=["h"]))
        with pytest.raises(ValueError, match="conflicts"):
            registry.register_sync(_make_command("hints", aliases=["h"]))

    def test_name_conflict_raises(self) -> None:
        registry = CommandRegistry()
        registry.register_sync(_make_command("help"))
        with pytest.raises(ValueError, match="conflicts"):
            registry.register_sync(_make_command("help"))

    def test_name_alias_cross_conflict(self) -> None:
        registry = CommandRegistry()
        registry.register_sync(_make_command("help", aliases=["h"]))
        with pytest.raises(ValueError, match="conflicts"):
            registry.register_sync(_make_command("h"))

    @pytest.mark.asyncio
    async def test_async_register(self) -> None:
        registry = CommandRegistry()
        cmd = _make_command("test")
        await registry.register(cmd)
        assert registry.find("test") is cmd

    @pytest.mark.asyncio
    async def test_async_register_conflict(self) -> None:
        registry = CommandRegistry()
        await registry.register(_make_command("test"))
        with pytest.raises(ValueError, match="conflicts"):
            await registry.register(_make_command("test"))

# ---------------------------------------------------------------------------
# complete
# ---------------------------------------------------------------------------

class TestComplete:
    def _build_registry(self) -> CommandRegistry:
        registry = CommandRegistry()
        registry.register_sync(_make_command("help", aliases=["h", "?"]))
        registry.register_sync(_make_command("compact", aliases=["c"]))
        registry.register_sync(_make_command("session"))
        registry.register_sync(_make_command("status", aliases=["s"]))
        registry.register_sync(_make_command("secret", hidden=True))
        return registry

    @staticmethod
    def _values(matches: list[tuple[str, str]]) -> list[str]:
        return [v for _, v in matches]

    def test_empty_prefix(self) -> None:
        registry = self._build_registry()
        matches = complete(registry, "/")
        values = self._values(matches)
        assert "/help" in values
        assert "/compact" in values
        assert "/secret" not in values

    def test_prefix_match(self) -> None:
        registry = self._build_registry()
        matches = complete(registry, "/com")
        assert self._values(matches) == ["/compact"]

    def test_multiple_matches(self) -> None:
        registry = self._build_registry()
        matches = complete(registry, "/s")
        values = self._values(matches)
        assert "/session" in values
        assert "/status" in values

    def test_alias_match(self) -> None:
        registry = self._build_registry()
        matches = complete(registry, "/h")
        values = self._values(matches)
        assert "/help" in values

    def test_no_match(self) -> None:
        registry = self._build_registry()
        matches = complete(registry, "/xyz")
        assert matches == []

    def test_hidden_excluded(self) -> None:
        registry = self._build_registry()
        matches = complete(registry, "/sec")
        assert matches == []

# ---------------------------------------------------------------------------
# Handler 测试
# ---------------------------------------------------------------------------

class TestHelpHandler:
    @pytest.mark.asyncio
    async def test_list_all(self) -> None:
        from birdcode.commands.handlers import register_all_commands
        from birdcode.commands.handlers.help import handle_help

        registry = CommandRegistry()
        register_all_commands(registry)
        ui = MockUI()
        ctx = _make_context(args="", ui=ui)
        ctx.config = {"registry": registry}
        await handle_help(ctx)
        assert len(ui.messages) == 1
        assert "可用命令" in ui.messages[0]
        assert "/help" in ui.messages[0]
        assert "/compact" in ui.messages[0]

    @pytest.mark.asyncio
    async def test_help_specific_command(self) -> None:
        from birdcode.commands.handlers import register_all_commands
        from birdcode.commands.handlers.help import handle_help

        registry = CommandRegistry()
        register_all_commands(registry)
        ui = MockUI()
        ctx = _make_context(args="compact", ui=ui)
        ctx.config = {"registry": registry}
        await handle_help(ctx)
        assert len(ui.messages) == 1
        assert "compact" in ui.messages[0]

    @pytest.mark.asyncio
    async def test_help_unknown_command(self) -> None:
        from birdcode.commands.handlers import register_all_commands
        from birdcode.commands.handlers.help import handle_help

        registry = CommandRegistry()
        register_all_commands(registry)
        ui = MockUI()
        ctx = _make_context(args="nonexistent", ui=ui)
        ctx.config = {"registry": registry}
        await handle_help(ctx)
        assert "未知命令" in ui.messages[0]


class TestCompactHandler:
    @pytest.mark.asyncio
    async def test_passes_requested_focus_to_runtime(self) -> None:
        from birdcode.commands.handlers.compact import handle_compact
        from birdcode.runtime.events import ErrorEvent

        ui = MockUI()
        conversation = ConversationManager()
        agent = SimpleNamespace(
            manual_compact=AsyncMock(return_value=ErrorEvent("expected test result"))
        )
        ctx = _make_context(args="  保留权限系统设计  ", ui=ui)
        ctx.agent = agent
        ctx.conversation = conversation

        await handle_compact(ctx)

        agent.manual_compact.assert_awaited_once_with(
            conversation, "保留权限系统设计"
        )

class TestPlanDoHandlers:

    @pytest.mark.asyncio
    async def test_plan_switches_mode(self) -> None:
        from birdcode.commands.handlers.plan import handle_plan

        ui = MockUI()
        ctx = _make_context(args="", ui=ui)
        await handle_plan(ctx)
        assert ui._plan_mode is True
        assert "Plan 模式" in ui.messages[0]

    @pytest.mark.asyncio
    async def test_plan_with_args_sends_message(self) -> None:
        from birdcode.commands.handlers.plan import handle_plan

        ui = MockUI()
        ctx = _make_context(args="设计登录模块", ui=ui)
        await handle_plan(ctx)
        assert ui._plan_mode is True
        assert "设计登录模块" in ui.sent_messages

    @pytest.mark.asyncio
    async def test_do_switches_back(self) -> None:
        from birdcode.commands.handlers.do import handle_do

        ui = MockUI()
        ctx = _make_context(args="", ui=ui)
        await handle_do(ctx)
        assert ui._plan_mode is False
        assert "执行模式" in ui.messages[0]

class TestSkillHandler:
    @pytest.mark.asyncio
    async def test_skill_list_no_loader(self) -> None:
        from birdcode.commands.handlers.skill import handle_skill

        ui = MockUI()
        ctx = _make_context(args="list", ui=ui)
        await handle_skill(ctx)
        assert "未初始化" in ui.messages[0]

    @pytest.mark.asyncio
    async def test_skill_list_with_loader(self) -> None:
        from birdcode.commands.handlers.skill import handle_skill

        ui = MockUI()
        ctx = _make_context(args="list", ui=ui)
        loader = MagicMock()
        loader.get_catalog.return_value = [("commit", "分析 git diff")]
        loader.get_source_label.return_value = "builtin"
        ctx.config = {"skill_loader": loader}
        await handle_skill(ctx)
        assert "commit" in ui.messages[0]
        assert "builtin" in ui.messages[0]

    @pytest.mark.asyncio
    async def test_skill_unknown_subcmd(self) -> None:
        from birdcode.commands.handlers.skill import handle_skill

        ui = MockUI()
        ctx = _make_context(args="foobar", ui=ui)
        loader = MagicMock()
        ctx.config = {"skill_loader": loader}
        await handle_skill(ctx)
        assert "未知子命令" in ui.messages[0]

class TestStatusHandler:

    @pytest.mark.asyncio
    async def test_status_output(self) -> None:
        from birdcode.commands.handlers.status import handle_status

        ui = MockUI()
        agent = MagicMock()
        agent.permission_mode = MagicMock()
        agent.permission_mode.value = "default"
        agent.context_window = 200_000
        agent.registry = MagicMock()
        agent.registry.list_tools.return_value = []
        agent.registry.is_enabled.return_value = True
        agent.work_dir = "/test"

        ctx = _make_context(args="", ui=ui)
        ctx.agent = agent
        ctx.memory_manager = MagicMock()
        ctx.memory_manager.load.return_value = ""

        await handle_status(ctx)
        assert "BirdCode 状态" in ui.messages[0]
        assert "Default" in ui.messages[0]

    @pytest.mark.asyncio
    async def test_status_context_usage_comes_from_conversation_current_tokens(self) -> None:
        from birdcode.commands.handlers.status import handle_status
        from birdcode.conversation import ConversationManager

        ui = MockUI()
        conversation = ConversationManager()
        conversation.add_user_message("current prompt")
        conversation.record_usage_anchor(input_tokens=120, output_tokens=30)

        agent = MagicMock()
        agent.permission_mode.value = "default"
        agent.context_window = 1_000
        agent.registry.list_tools.return_value = []
        agent.work_dir = "/test"

        ctx = _make_context(args="", ui=ui)
        ctx.agent = agent
        ctx.conversation = conversation

        await handle_status(ctx)

        assert "150 / 1,000（15%）" in ui.messages[0]
        assert "10,000 / 1,000" not in ui.messages[0]

class TestSessionHandler:
    @pytest.mark.asyncio
    async def test_session_no_manager(self) -> None:
        from birdcode.commands.handlers.session import handle_session

        ui = MockUI()
        ctx = _make_context(args="", ui=ui)
        ctx.session_manager = None
        await handle_session(ctx)
        assert "未初始化" in ui.messages[0]

    @pytest.mark.asyncio
    async def test_session_list_empty(self) -> None:
        from birdcode.commands.handlers.session import handle_session

        ui = MockUI()
        sm = MagicMock()
        sm.list.return_value = []
        ctx = _make_context(args="list", ui=ui)
        ctx.session_manager = sm
        ctx.agent = MagicMock()
        await handle_session(ctx)
        assert "没有已保存的会话" in ui.messages[0]

    @pytest.mark.asyncio
    async def test_session_unknown_sub(self) -> None:
        from birdcode.commands.handlers.session import handle_session

        ui = MockUI()
        ctx = _make_context(args="foobar", ui=ui)
        ctx.session_manager = MagicMock()
        ctx.agent = MagicMock()
        await handle_session(ctx)
        assert "用法" in ui.messages[0]

class TestMemoryHandler:
    @pytest.mark.asyncio
    async def test_memory_display(self, tmp_path, monkeypatch) -> None:
        from birdcode.commands.handlers.memory import handle_memory
        from birdcode.memory.store import MemoryStore

        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
        store = MemoryStore(tmp_path / "project")
        store.write_consolidated("project", "## 命令\n- make test", "- 测试用 make test")
        ui = MockUI()
        ctx = _make_context(args="", ui=ui)
        ctx.memory_manager = store
        await handle_memory(ctx)
        assert "测试用 make test" in ui.messages[0]
        assert "暂无记忆" in ui.messages[0]  # the user scope is still empty

    @pytest.mark.asyncio
    async def test_memory_display_lists_entries_forgotten_by_disuse(self, tmp_path, monkeypatch) -> None:
        from birdcode.commands.handlers.memory import handle_memory
        from birdcode.memory.store import MemoryStore

        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
        store = MemoryStore(tmp_path / "project")
        store.write_consolidated("project", "## 命令\n- [p2] make test", "- 测试用 make test [p2]")
        usage = store.load_usage("project")
        usage["forgotten"] = [{"id": "p1", "text": "旧命令 old-cmd", "date": "2026-11-15"}]
        store.save_usage("project", usage)
        ui = MockUI()
        ctx = _make_context(args="", ui=ui)
        ctx.memory_manager = store
        await handle_memory(ctx)
        assert "长期未用而删除" in ui.messages[0]
        assert "旧命令 old-cmd" in ui.messages[0]

    @pytest.mark.asyncio
    async def test_memory_clear_requires_confirmation(self) -> None:
        from birdcode.commands.handlers.memory import handle_memory

        ui = MockUI()
        mm = MagicMock()
        ctx = _make_context(args="clear", ui=ui)
        ctx.memory_manager = mm
        await handle_memory(ctx)
        mm.clear.assert_not_called()
        assert "/memory clear --yes" in ui.messages[0]

    @pytest.mark.asyncio
    async def test_memory_clear(self) -> None:
        from birdcode.commands.handlers.memory import handle_memory

        ui = MockUI()
        mm = MagicMock()
        agent = MagicMock()
        ctx = _make_context(args="clear --yes", ui=ui)
        ctx.memory_manager = mm
        ctx.agent = agent
        await handle_memory(ctx)
        mm.clear.assert_called_once()
        agent.refresh_memory_snapshot.assert_called_once()
        assert "清空" in ui.messages[0]

    @pytest.mark.asyncio
    async def test_memory_no_manager(self) -> None:
        from birdcode.commands.handlers.memory import handle_memory

        ui = MockUI()
        ctx = _make_context(args="", ui=ui)
        ctx.memory_manager = None
        await handle_memory(ctx)
        assert "未启用" in ui.messages[0]

# ---------------------------------------------------------------------------
# 集成测试：register_all_commands
# ---------------------------------------------------------------------------

class TestRegisterAllCommands:
    def test_all_commands_registered(self) -> None:
        from birdcode.commands.handlers import register_all_commands

        registry = CommandRegistry()
        register_all_commands(registry)
        cmds = registry.list_commands()
        names = {c.name for c in cmds}
        expected = {
            "help", "compact", "clear", "plan", "do", "goal",
            "session", "resume", "mcp", "memory", "permissions",
            "rewind", "status", "skill", "diff", "processes", "tools",
        }
        assert names == expected

    def test_no_alias_conflicts(self) -> None:
        from birdcode.commands.handlers import register_all_commands

        registry = CommandRegistry()
        register_all_commands(registry)

    def test_aliases_work(self) -> None:
        from birdcode.commands.handlers import register_all_commands

        registry = CommandRegistry()
        register_all_commands(registry)
        assert registry.find("h") is not None
        assert registry.find("h").name == "help"
        assert registry.find("c").name == "compact"
        assert registry.find("p").name == "plan"
        assert registry.find("d").name == "do"
        assert registry.find("s").name == "status"
        assert registry.find("?").name == "help"


def test_test_command_classes_have_unique_top_level_names() -> None:
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    class_names = [
        node.name for node in tree.body if isinstance(node, ast.ClassDef)
    ]
    assert len(class_names) == len(set(class_names))


class TestSessionResumeHandler:
    @pytest.mark.asyncio
    async def test_resume_old_session_injects_time_gap_warning(self) -> None:
        from birdcode.commands.handlers.session import handle_session
        from birdcode.conversation import Message

        ui = MockUI()
        old_session = MagicMock()
        restored_session = MagicMock()
        restored_session.meta.message_count = 2
        restored_session.meta.input_tokens = 120
        restored_session.meta.output_tokens = 30
        session_manager = MagicMock()
        session_manager.resume.return_value = SimpleNamespace(
            session=restored_session,
            messages=[Message(role="user", content="old question")],
            last_active=datetime.now(timezone.utc) - timedelta(days=2),
        )
        set_conversation = MagicMock()
        render_restored = AsyncMock()
        ctx = _make_context(args="resume old-session", ui=ui)
        ctx.session = old_session
        ctx.session_manager = session_manager
        ctx.agent = MagicMock()
        ctx.agent.has_session = AsyncMock(return_value=True)
        ctx.agent.has_pending_interrupt = AsyncMock(return_value=True)
        ctx.agent.replace_session = AsyncMock()
        restored_conversation = ConversationManager()
        restored_conversation.add_user_message("old question")
        ctx.agent.restore_conversation = AsyncMock(return_value=restored_conversation)
        history_seen_during_recovery = []

        async def resume_interrupted(conversation) -> None:
            history_seen_during_recovery.extend(
                message.content for message in conversation.history
            )

        ctx.config = {
            "set_session": MagicMock(),
            "set_conversation": set_conversation,
            "render_restored": render_restored,
            "resume_interrupted": resume_interrupted,
        }

        await handle_session(ctx)

        ctx.agent.replace_session.assert_awaited_once_with(
            "old-session", input_tokens=120, output_tokens=30
        )
        ctx.agent.has_pending_interrupt.assert_awaited_once_with()
        assert history_seen_during_recovery == ["old question"]
        restored_conversation = set_conversation.call_args.args[0]
        assert any(
            "代码可能有变更" in message.content
            for message in restored_conversation.history
        )
        assert any("代码可能有变更" in message for message in ui.messages)

    @pytest.mark.asyncio
    async def test_resume_rejects_catalog_without_sqlite_checkpoint(self) -> None:
        from birdcode.commands.handlers.session import handle_session

        ui = MockUI()
        session_manager = MagicMock()
        session_manager.resume.return_value = SimpleNamespace(
            session=MagicMock(),
            messages=[],
            last_active=datetime.now(timezone.utc),
        )
        ctx = _make_context(args="resume orphan-session", ui=ui)
        ctx.session_manager = session_manager
        ctx.agent = MagicMock()
        ctx.agent.has_session = AsyncMock(return_value=False)
        ctx.agent.replace_session = AsyncMock()

        await handle_session(ctx)

        ctx.agent.replace_session.assert_not_awaited()
        assert "SQLite" in ui.messages[-1]

    @pytest.mark.asyncio
    async def test_resume_command_resolves_number_in_a_later_command(self) -> None:
        """The terminal builds a fresh config for every command, so the number
        typed after a listing must not depend on state the listing stored."""
        from birdcode.commands.handlers import register_all_commands

        registry = CommandRegistry()
        register_all_commands(registry)
        command = registry.find("resume")
        assert command is not None

        now = datetime.now(timezone.utc)

        def meta(session_id: str, title: str, count: int, minutes_ago: int):
            return SimpleNamespace(
                id=session_id,
                title=title,
                message_count=count,
                last_active=now - timedelta(minutes=minutes_ago),
            )

        session_manager = MagicMock()
        session_manager.list.return_value = [
            meta("session_20261126_100000_cur0", "", 0, 0),
            meta("session_20261126_090000_emp1", "", 0, 1),
            meta("session_20261126_080000_aaaa", "修复登录", 6, 2),
            meta("session_20261126_070000_bbbb", "补测试", 4, 3),
        ]
        session_manager.resume.return_value = SimpleNamespace(
            session=MagicMock(),
            messages=[],
            last_active=now,
        )
        current = MagicMock()
        current.session_id = "session_20261126_100000_cur0"

        def fresh_context(args: str, ui: MockUI) -> CommandContext:
            ctx = _make_context(args=args, ui=ui)
            ctx.session = current
            ctx.session_manager = session_manager
            ctx.agent = MagicMock()
            ctx.agent.has_session = AsyncMock(return_value=False)
            ctx.agent.replace_session = AsyncMock()
            ctx.config = {}
            return ctx

        ui = MockUI()
        await command.handler(fresh_context("", ui))
        listing = ui.messages[-1]
        assert "可恢复的会话" in listing
        assert "1. session_20261126_080000_aaaa  修复登录" in listing
        assert "2. session_20261126_070000_bbbb  补测试" in listing
        assert "cur0" not in listing
        assert "emp1" not in listing

        await command.handler(fresh_context("2", ui))
        session_manager.resume.assert_called_once_with("session_20261126_070000_bbbb")

        session_manager.resume.reset_mock()
        await command.handler(fresh_context("3", ui))
        session_manager.resume.assert_not_called()
        assert "没有序号 3" in ui.messages[-1]


@pytest.mark.asyncio
async def test_line_entrypoint_rebinds_file_worker_with_dynamic_agent_boundary() -> None:
    from birdcode.runtime.assembly import install_execution_boundary_sync

    calls = []
    class Sandbox:
        def policy_for(self, mode, *, workspace_root):
            calls.append((mode, workspace_root))
            return (mode, workspace_root)

    class Worker:
        async def rebind(self, context):
            calls.append(("file-worker", context.working_directory, context.sandbox_policy))

    agent = type("Agent", (), {})()
    agent.work_dir = "/restored/worktree"
    agent.permission_mode = "plan"
    tracker = install_execution_boundary_sync(
        agent, Sandbox(), file_worker=Worker(), mcp_manager=None
    )

    agent.execution_boundary_changed(agent.work_dir, agent.permission_mode)
    await tracker.drain()

    assert calls == [
        ("plan", "/restored/worktree"),
        ("file-worker", "/restored/worktree", ("plan", "/restored/worktree")),
    ]
    await tracker.close()


@pytest.mark.parametrize(
    ("zone", "expected"),
    [("Asia/Shanghai", "2026-11-27 02:30"), ("America/New_York", "2026-11-26 13:30")],
)
@pytest.mark.asyncio
async def test_session_lists_show_times_in_the_machine_time_zone(
    monkeypatch, zone: str, expected: str
) -> None:
    """Session times are stored in UTC but shown in the machine's own zone."""
    import time

    from birdcode.commands.handlers.session import handle_session

    monkeypatch.setenv("TZ", zone)
    time.tzset()
    try:
        session_manager = MagicMock()
        session_manager.list.return_value = [
            SimpleNamespace(
                id="session_aware",
                title="aware",
                message_count=2,
                last_active=datetime(2026, 11, 26, 18, 30, tzinfo=timezone.utc),
            ),
            SimpleNamespace(
                # older metadata may carry a time without a zone; it is UTC
                id="session_naive",
                title="naive",
                message_count=2,
                last_active=datetime(2026, 11, 26, 18, 30),
            ),
        ]
        current = SimpleNamespace(
            session_id="session_current",
            meta=SimpleNamespace(
                id="session_current",
                title="current",
                message_count=1,
                total_tokens=0,
                last_active=datetime(2026, 11, 26, 18, 30, tzinfo=timezone.utc),
            ),
        )
        for args in ("", "list", "resume"):
            ui = MockUI()
            ctx = _make_context(args=args, ui=ui)
            ctx.session = current
            ctx.session_manager = session_manager
            ctx.agent = MagicMock()
            await handle_session(ctx)
            text = ui.messages[-1]
            assert expected in text, (args, text)
            assert "18:30" not in text, (args, text)
    finally:
        monkeypatch.undo()
        time.tzset()
