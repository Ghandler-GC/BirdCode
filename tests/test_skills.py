"""Skill 系统的测试 —— 包括 parser、loader、executor 以及 LoadSkill 工具。"""
from __future__ import annotations

import asyncio
import json
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from birdcode.permissions import PermissionMode
from birdcode.runtime.events import (
    AskUserEvent,
    ErrorEvent,
    PermissionAnswer,
    PermissionRequest,
    PermissionResponse,
    PlanApprovalRequest,
    StreamText,
)
from birdcode.skills.executor import (
    SkillDependencyError,
    SkillExecutor,
    filter_tool_registry,
)
from birdcode.skills.loader import SkillLoader
from birdcode.skills.parser import (
    SkillDef,
    SkillParseError,
    parse_frontmatter,
    parse_skill_file,
    substitute_arguments,
)
from birdcode.tools import ToolRegistry
from birdcode.tools.base import Tool, ToolResult

# ---------------------------------------------------------------------------
# 辅助工具
# ---------------------------------------------------------------------------

VALID_SKILL_MD = textwrap.dedent("""\
    ---
    name: test-skill
    description: A test skill
    allowedTools:
      - Bash
      - ReadFile
    mode: inline
    ---

    # Task

    Do something.

    $ARGUMENTS
""")

FORK_SKILL_MD = textwrap.dedent("""\
    ---
    name: review
    description: Review code
    mode: fork
    context: none
    allowedTools:
      - ReadFile
    ---

    Review the code changes.

    $ARGUMENTS
""")

class FakeTool(Tool):

    def __init__(self, name: str, system: bool = False) -> None:
        self.name = name
        self.description = f"Fake {name}"
        from pydantic import BaseModel

        class P(BaseModel):
            pass

        self.params_model = P
        self.category = "read"
        self.is_concurrency_safe = False
        self.is_system_tool = system

    async def execute(self, params) -> ToolResult:
        return ToolResult(output="ok")

# ---------------------------------------------------------------------------
# Parser 测试
# ---------------------------------------------------------------------------

class TestParseFrontmatter:
    def test_valid(self) -> None:
        meta, body = parse_frontmatter(VALID_SKILL_MD)
        assert meta["name"] == "test-skill"
        assert meta["description"] == "A test skill"
        assert "Do something" in body

    def test_missing_opening(self) -> None:
        with pytest.raises(SkillParseError, match="Missing YAML frontmatter"):
            parse_frontmatter("no frontmatter here")

    def test_unclosed(self) -> None:
        with pytest.raises(SkillParseError, match="Unclosed YAML"):
            parse_frontmatter("---\nname: foo\n")

    def test_invalid_yaml(self) -> None:
        with pytest.raises(SkillParseError, match="Invalid YAML"):
            parse_frontmatter("---\n: :\n  bad: [yaml\n---\nbody")

    def test_non_dict_frontmatter(self) -> None:
        with pytest.raises(SkillParseError, match="must be a YAML mapping"):
            parse_frontmatter("---\n- list\n- item\n---\nbody")

class TestParseSkillFile:
    def test_valid_file(self, tmp_path: Path) -> None:
        f = tmp_path / "test.md"
        f.write_text(VALID_SKILL_MD)
        skill = parse_skill_file(f)
        assert skill.name == "test-skill"
        assert skill.description == "A test skill"
        assert skill.mode == "inline"
        assert skill.allowed_tools == ["Bash", "ReadFile"]
        assert "$ARGUMENTS" in skill.prompt_body

    def test_missing_name(self, tmp_path: Path) -> None:
        f = tmp_path / "bad.md"
        f.write_text("---\ndescription: oops\n---\nbody")
        with pytest.raises(SkillParseError, match="Missing required field 'name'"):
            parse_skill_file(f)

    def test_missing_description(self, tmp_path: Path) -> None:
        f = tmp_path / "bad.md"
        f.write_text("---\nname: foo\n---\nbody")
        with pytest.raises(SkillParseError, match="Missing required field 'description'"):
            parse_skill_file(f)

    def test_invalid_name_format(self, tmp_path: Path) -> None:
        f = tmp_path / "bad.md"
        f.write_text("---\nname: UPPER\ndescription: x\n---\nbody")
        with pytest.raises(SkillParseError, match="Invalid skill name"):
            parse_skill_file(f)

    def test_invalid_mode(self, tmp_path: Path) -> None:
        f = tmp_path / "bad.md"
        f.write_text("---\nname: foo\ndescription: x\nmode: bad\n---\nbody")
        with pytest.raises(SkillParseError, match="Invalid mode"):
            parse_skill_file(f)

    def test_nonexistent_file(self, tmp_path: Path) -> None:
        with pytest.raises(SkillParseError, match="Cannot read"):
            parse_skill_file(tmp_path / "nope.md")

    def test_fork_mode_with_context(self, tmp_path: Path) -> None:
        f = tmp_path / "fork.md"
        f.write_text(FORK_SKILL_MD)
        skill = parse_skill_file(f)
        assert skill.mode == "fork"
        assert skill.context == "none"

class TestSubstituteArguments:
    def test_with_args(self) -> None:
        result = substitute_arguments("Do $ARGUMENTS now", "something cool")
        assert result == "Do something cool now"

    def test_without_args(self) -> None:
        result = substitute_arguments("Do $ARGUMENTS now", "")
        assert result == "Do  now"

    def test_no_placeholder(self) -> None:
        result = substitute_arguments("No placeholder here", "args")
        assert result == "No placeholder here"

    def test_multiple_placeholders(self) -> None:
        result = substitute_arguments("$ARGUMENTS and $ARGUMENTS", "x")
        assert result == "x and x"

# ---------------------------------------------------------------------------
# Loader 测试
# ---------------------------------------------------------------------------

class TestSkillLoader:
    def test_load_builtins(self) -> None:
        loader = SkillLoader("/nonexistent")
        skills = loader.load_all()
        assert "commit" in skills
        assert "review" in skills
        assert "test" in skills
        assert skills["commit"].mode == "inline"
        assert skills["review"].mode == "fork"

    def test_project_overrides_builtin(self, tmp_path: Path) -> None:
        skills_dir = tmp_path / ".birdcode" / "skills"
        skills_dir.mkdir(parents=True)
        custom = skills_dir / "commit.md"
        custom.write_text(textwrap.dedent("""\
            ---
            name: commit
            description: Custom commit
            mode: inline
            ---
            Custom prompt
        """))
        loader = SkillLoader(str(tmp_path))
        skills = loader.load_all()
        assert skills["commit"].description == "Custom commit"
        assert "Custom prompt" in skills["commit"].prompt_body

    def test_worktree_skills_fall_back_to_source_project(self, tmp_path: Path) -> None:
        workspace = tmp_path / "worktree"
        source = tmp_path / "source"
        workspace.mkdir()
        skills_dir = source / ".birdcode" / "skills"
        skills_dir.mkdir(parents=True)
        (skills_dir / "local.md").write_text(
            "---\nname: local\ndescription: Source local\n---\nLocal prompt\n",
            encoding="utf-8",
        )

        skills = SkillLoader(
            str(workspace), fallback_project_root=str(source)
        ).load_all()

        assert skills["local"].description == "Source local"

    def test_agents_skills_directory_is_a_project_source(self, tmp_path: Path) -> None:
        skills_dir = tmp_path / ".agents" / "skills" / "shared"
        skills_dir.mkdir(parents=True)
        (skills_dir / "SKILL.md").write_text(
            "---\nname: shared\ndescription: Shared skill\n---\nShared prompt\n",
            encoding="utf-8",
        )

        loader = SkillLoader(str(tmp_path))
        skills = loader.load_all()

        assert skills["shared"].description == "Shared skill"
        assert skills["shared"].is_directory is True
        assert loader.get_source_label("shared") == "project"

    @staticmethod
    def _late_skill(root: Path, relative: str) -> None:
        directory = root / relative / "late"
        directory.mkdir(parents=True)
        (directory / "SKILL.md").write_text(
            "---\nname: late\ndescription: Late skill\n---\nLate prompt\n",
            encoding="utf-8",
        )

    def test_agents_skills_created_mid_session_wait_for_the_next_session(
        self, tmp_path: Path
    ) -> None:
        # A missing .agents/skills is not read-only in the sandbox, so a
        # command could create it and write a skill the same session loads.
        loader = SkillLoader(str(tmp_path))
        loader.load_all()

        self._late_skill(tmp_path, ".agents/skills")

        assert loader.get("late") is None
        assert "late" not in dict(loader.get_catalog())
        assert "late" in SkillLoader(str(tmp_path)).load_all()

    def test_existing_agents_skills_picks_up_new_skills(self, tmp_path: Path) -> None:
        (tmp_path / ".agents" / "skills").mkdir(parents=True)
        loader = SkillLoader(str(tmp_path))
        loader.load_all()

        self._late_skill(tmp_path, ".agents/skills")

        assert loader.get("late") is not None

    def test_birdcode_skills_created_mid_session_are_still_loaded(
        self, tmp_path: Path
    ) -> None:
        # .birdcode/ is read-only in the sandbox even before it exists.
        loader = SkillLoader(str(tmp_path))
        loader.load_all()

        self._late_skill(tmp_path, ".birdcode/skills")

        assert loader.get("late") is not None

    def test_birdcode_skills_win_over_agents_skills_with_the_same_name(
        self, tmp_path: Path
    ) -> None:
        for relative, description in (
            (".birdcode/skills", "BirdCode copy"),
            (".agents/skills", "Shared copy"),
        ):
            directory = tmp_path / relative
            directory.mkdir(parents=True)
            (directory / "dup.md").write_text(
                f"---\nname: dup\ndescription: {description}\n---\nbody\n",
                encoding="utf-8",
            )

        skills = SkillLoader(str(tmp_path)).load_all()

        assert skills["dup"].description == "BirdCode copy"

    def test_user_agents_skills_directory_is_a_user_source(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        home = tmp_path / "home"
        user_dir = home / ".agents" / "skills"
        user_dir.mkdir(parents=True)
        (user_dir / "mine.md").write_text(
            "---\nname: mine\ndescription: User shared skill\n---\nbody\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("HOME", str(home))
        project = tmp_path / "project"
        project.mkdir()

        loader = SkillLoader(str(project))
        skills = loader.load_all()

        assert skills["mine"].description == "User shared skill"
        assert loader.get_source_label("mine") == "user"

    def test_catalog(self) -> None:
        loader = SkillLoader("/nonexistent")
        loader.load_all()
        catalog = loader.get_catalog()
        names = [n for n, _ in catalog]
        assert "commit" in names
        assert "review" in names
        assert "test" in names

    def test_get_returns_skill(self) -> None:
        loader = SkillLoader("/nonexistent")
        loader.load_all()
        skill = loader.get("commit")
        assert skill is not None
        assert skill.name == "commit"

    def test_get_unknown(self) -> None:
        loader = SkillLoader("/nonexistent")
        loader.load_all()
        assert loader.get("nonexistent") is None

    def test_get_discovers_skill_added_after_initial_load(self, tmp_path: Path) -> None:
        loader = SkillLoader(str(tmp_path))
        loader.load_all()
        skills_dir = tmp_path / ".birdcode" / "skills"
        skills_dir.mkdir(parents=True)
        (skills_dir / "later.md").write_text(
            "---\nname: later\ndescription: Added later\n---\nPrompt\n",
            encoding="utf-8",
        )

        skill = loader.get("later")

        assert skill is not None
        assert skill.description == "Added later"

    def test_get_project_skill_added_later_overrides_user_and_deletion_falls_back(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        user_skills = tmp_path / "user-skills"
        user_skills.mkdir()
        user_skill = user_skills / "commit.md"
        user_skill.write_text(
            "---\nname: commit\ndescription: User commit\n---\nUser prompt\n",
            encoding="utf-8",
        )
        monkeypatch.setattr("birdcode.skills.loader.USER_SKILLS_DIR", str(user_skills))
        loader = SkillLoader(str(tmp_path))
        loader.load_all()
        original = loader.get("commit")
        assert original is not None
        assert original.description == "User commit"

        skills_dir = tmp_path / ".birdcode" / "skills"
        skills_dir.mkdir(parents=True)
        project_skill = skills_dir / "commit.md"
        project_skill.write_text(
            "---\nname: commit\ndescription: Project commit\n---\nProject prompt\n",
            encoding="utf-8",
        )

        overridden = loader.get("commit")
        assert overridden is not None
        assert overridden.description == "Project commit"

        project_skill.unlink()
        fallback = loader.get("commit")
        assert fallback is not None
        assert fallback.description == original.description
        assert fallback.source_path == original.source_path

    def test_frontmatter_rename_at_same_path_overrides_user_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        user_skills = tmp_path / "user-skills"
        user_skills.mkdir()
        (user_skills / "commit.md").write_text(
            "---\nname: commit\ndescription: User commit\n---\nUser prompt\n",
            encoding="utf-8",
        )
        monkeypatch.setattr("birdcode.skills.loader.USER_SKILLS_DIR", str(user_skills))
        project_skills = tmp_path / ".birdcode" / "skills"
        project_skills.mkdir(parents=True)
        project_file = project_skills / "unchanged.md"
        project_file.write_text(
            "---\nname: project-old\ndescription: Old project\n---\nOld\n",
            encoding="utf-8",
        )
        loader = SkillLoader(str(tmp_path))
        loader.load_all()
        assert loader.get("commit").description == "User commit"

        project_file.write_text(
            "---\nname: commit\ndescription: Renamed project\n---\nNew\n",
            encoding="utf-8",
        )

        assert loader.get("commit").description == "Renamed project"

    def test_get_drops_deleted_skill_from_cache(self, tmp_path: Path) -> None:
        skills_dir = tmp_path / ".birdcode" / "skills"
        skills_dir.mkdir(parents=True)
        skill_file = skills_dir / "temporary.md"
        skill_file.write_text(
            "---\nname: temporary\ndescription: Temporary\n---\nPrompt\n",
            encoding="utf-8",
        )
        loader = SkillLoader(str(tmp_path))
        loader.load_all()
        skill_file.unlink()

        assert loader.get("temporary") is None

    def test_get_reindexes_skill_after_file_and_frontmatter_rename(
        self, tmp_path: Path
    ) -> None:
        skills_dir = tmp_path / ".birdcode" / "skills"
        skills_dir.mkdir(parents=True)
        old_file = skills_dir / "old.md"
        old_file.write_text(
            "---\nname: old\ndescription: Old\n---\nPrompt\n",
            encoding="utf-8",
        )
        loader = SkillLoader(str(tmp_path))
        loader.load_all()
        new_file = old_file.rename(skills_dir / "new.md")
        new_file.write_text(
            "---\nname: new\ndescription: New\n---\nPrompt\n",
            encoding="utf-8",
        )

        assert loader.get("old") is None
        assert loader.get("new") is not None

    def test_hot_reload(self, tmp_path: Path) -> None:
        skills_dir = tmp_path / ".birdcode" / "skills"
        skills_dir.mkdir(parents=True)
        f = skills_dir / "custom.md"
        f.write_text(textwrap.dedent("""\
            ---
            name: custom
            description: v1
            ---
            Prompt v1
        """))
        loader = SkillLoader(str(tmp_path))
        loader.load_all()
        assert loader.get("custom").description == "v1"

        f.write_text(textwrap.dedent("""\
            ---
            name: custom
            description: v2
            ---
            Prompt v2
        """))
        skill = loader.get("custom")
        assert skill.description == "v2"
        assert "v2" in skill.prompt_body

    def test_hot_reload_fallback_on_error(self, tmp_path: Path) -> None:
        skills_dir = tmp_path / ".birdcode" / "skills"
        skills_dir.mkdir(parents=True)
        f = skills_dir / "custom.md"
        f.write_text(textwrap.dedent("""\
            ---
            name: custom
            description: good
            ---
            Good prompt
        """))
        loader = SkillLoader(str(tmp_path))
        loader.load_all()

        f.write_text("broken content no frontmatter")
        skill = loader.get("custom")
        assert skill is not None
        assert skill.description == "good"

    def test_directory_skill_detected(self, tmp_path: Path) -> None:
        skills_dir = tmp_path / ".birdcode" / "skills"
        skill_dir = skills_dir / "my-skill"
        skill_dir.mkdir(parents=True)
        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text(textwrap.dedent("""\
            ---
            name: my-skill
            description: A directory skill
            ---
            SOP here
        """))
        loader = SkillLoader(str(tmp_path))
        skills = loader.load_all()
        assert "my-skill" in skills
        assert skills["my-skill"].is_directory is True

    def test_source_label(self, tmp_path: Path) -> None:
        loader = SkillLoader(str(tmp_path))
        loader.load_all()
        assert loader.get_source_label("commit") == "builtin"
        assert loader.get_source_label("nonexistent") == "unknown"

    def test_malformed_file_skipped(self, tmp_path: Path) -> None:
        skills_dir = tmp_path / ".birdcode" / "skills"
        skills_dir.mkdir(parents=True)
        bad = skills_dir / "broken.md"
        bad.write_text("not valid frontmatter")
        good = skills_dir / "valid.md"
        good.write_text(textwrap.dedent("""\
            ---
            name: valid
            description: Works fine
            ---
            Prompt
        """))
        loader = SkillLoader(str(tmp_path))
        skills = loader.load_all()
        assert "valid" in skills
        assert "broken" not in skills

    def test_reload(self) -> None:
        loader = SkillLoader("/nonexistent")
        loader.load_all()
        skills = loader.reload()
        assert "commit" in skills


class TestSkillExecutorForkLifecycle:
    @staticmethod
    def _parent() -> tuple[MagicMock, MagicMock, object, object]:
        parent = MagicMock()
        parent.registry = ToolRegistry()
        parent.permission_checker = MagicMock()
        parent.permission_checker.derive.return_value = MagicMock()
        parent.permission_mode = PermissionMode.DEFAULT
        parent.model = MagicMock()
        parent.work_dir = "/tmp/birdcode-skill-test"
        parent.max_iterations = 3
        parent.context_window = 1000
        parent.recovery_state = None
        parent._conversation = None
        parent_hook_engine = MagicMock()
        child_hook_engine = MagicMock()
        parent_hook_engine.derive_for_agent.return_value = child_hook_engine
        parent.hook_engine = parent_hook_engine
        parent_task_supervisor = object()
        parent.task_supervisor = parent_task_supervisor
        skill = SkillDef(
            name="forked",
            description="fork",
            prompt_body="inspect",
            mode="fork",
            context="none",
        )
        return parent, skill, child_hook_engine, parent_task_supervisor

    @pytest.mark.asyncio
    async def test_fork_inherits_hook_and_task_supervisor(self) -> None:
        parent, skill, child_hook_engine, parent_task_supervisor = self._parent()
        created: list[object] = []

        class FakeAgent:
            def __init__(self, **kwargs):
                created.append(self)
                self.kwargs = kwargs

            async def run(self, _conversation):
                yield StreamText("done")

            async def close(self, status="completed"):
                self.close_status = status

        executor = SkillExecutor(parent, "anthropic")
        with patch(
            "birdcode.langgraph_runtime.agent.LangChainRuntimeAgent", FakeAgent
        ):
            assert await executor.execute_fork(skill, "") == "done"

        child = created[0]
        parent.hook_engine.derive_for_agent.assert_called_once_with(
            working_directory=parent.work_dir
        )
        assert child.kwargs["hook_engine"] is child_hook_engine
        assert child.kwargs["task_supervisor"] is parent_task_supervisor
        assert child.close_status == "completed"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "event, expected",
        [
            (
                PermissionRequest("permission", "WriteFile", "write", {}),
                PermissionAnswer(PermissionResponse.DENY, unattended=True),
            ),
            (AskUserEvent("question", [{"name": "answer"}]), {}),
            (
                PlanApprovalRequest("plan", "/tmp/plan.md", "plan"),
                {"approved": False},
            ),
        ],
    )
    async def test_fork_interrupts_are_resolved_fail_closed(
        self, event, expected
    ) -> None:
        parent, skill, _, _ = self._parent()
        submitted: list[tuple[str, object]] = []

        class FakeAgent:
            permission_mode = PermissionMode.DEFAULT

            def __init__(self, **_kwargs):
                pass

            async def run(self, _conversation):
                yield event

            def submit_interrupt_response(self, request_id, response):
                submitted.append((request_id, response))

            async def close(self, status="completed"):
                self.close_status = status

        executor = SkillExecutor(parent, "anthropic")
        with patch(
            "birdcode.langgraph_runtime.agent.LangChainRuntimeAgent", FakeAgent
        ):
            await executor.execute_fork(skill, "")

        assert submitted == [(event.request_id, expected)]

    @pytest.mark.asyncio
    async def test_fork_closes_as_cancelled(self) -> None:
        parent, skill, _, _ = self._parent()
        created: list[object] = []

        class FakeAgent:
            def __init__(self, **_kwargs):
                created.append(self)

            async def run(self, _conversation):
                raise asyncio.CancelledError
                yield  # pragma: no cover

            async def close(self, status="completed"):
                self.close_status = status

        executor = SkillExecutor(parent, "anthropic")
        with patch(
            "birdcode.langgraph_runtime.agent.LangChainRuntimeAgent", FakeAgent
        ), pytest.raises(asyncio.CancelledError):
            await executor.execute_fork(skill, "")

        assert created[0].close_status == "cancelled"

    @pytest.mark.asyncio
    async def test_fork_closes_as_failed_on_error(self) -> None:
        parent, skill, _, _ = self._parent()
        created: list[object] = []

        class FakeAgent:
            def __init__(self, **_kwargs):
                created.append(self)

            async def run(self, _conversation):
                raise RuntimeError("fork failed")
                yield  # pragma: no cover

            async def close(self, status="completed"):
                self.close_status = status

        executor = SkillExecutor(parent, "anthropic")
        with patch(
            "birdcode.langgraph_runtime.agent.LangChainRuntimeAgent", FakeAgent
        ), pytest.raises(RuntimeError, match="fork failed"):
            await executor.execute_fork(skill, "")

        assert created[0].close_status == "failed"

    @pytest.mark.asyncio
    async def test_error_event_marks_fork_failed(self) -> None:
        parent, skill, _, _ = self._parent()
        created: list[object] = []

        class FakeAgent:
            def __init__(self, **_kwargs):
                created.append(self)

            async def run(self, _conversation):
                yield ErrorEvent("fork failed")

            async def close(self, status="completed"):
                self.close_status = status

        executor = SkillExecutor(parent, "anthropic")
        with patch(
            "birdcode.langgraph_runtime.agent.LangChainRuntimeAgent", FakeAgent
        ):
            result = await executor.execute_fork(skill, "")

        assert "fork failed" in result
        assert created[0].close_status == "failed"

# ---------------------------------------------------------------------------
# Executor：filter_tool_registry
# ---------------------------------------------------------------------------

class TestFilterToolRegistry:
    def test_empty_allowed_returns_original(self) -> None:
        registry = ToolRegistry()
        registry.register(FakeTool("Bash"))
        result = filter_tool_registry(registry, [])
        assert result is registry

    def test_filters_to_allowed(self) -> None:
        registry = ToolRegistry()
        registry.register(FakeTool("Bash"))
        registry.register(FakeTool("ReadFile"))
        registry.register(FakeTool("WriteFile"))
        result = filter_tool_registry(registry, ["Bash", "ReadFile"])
        assert result.get("Bash") is not None
        assert result.get("ReadFile") is not None
        assert result.get("WriteFile") is None

    def test_system_tools_always_included(self) -> None:
        registry = ToolRegistry()
        registry.register(FakeTool("Bash"))
        registry.register(FakeTool("LoadSkill", system=True))
        result = filter_tool_registry(registry, ["Bash"])
        assert result.get("LoadSkill") is not None

    def test_missing_tool_raises(self) -> None:
        registry = ToolRegistry()
        registry.register(FakeTool("Bash"))
        with pytest.raises(SkillDependencyError, match="NoSuchTool"):
            filter_tool_registry(registry, ["NoSuchTool"])

# ---------------------------------------------------------------------------
# 目录型 Skill：tool.json 解析
# ---------------------------------------------------------------------------

class TestDirectorySkill:
    def test_parse_tool_json(self, tmp_path: Path) -> None:
        from birdcode.skills.directory import parse_tool_json

        tool_json = tmp_path / "tool.json"
        tool_json.write_text(json.dumps([
            {
                "name": "my_tool",
                "description": "Does stuff",
                "parameters": {"type": "object", "properties": {}},
            }
        ]))
        schemas = parse_tool_json(tool_json)
        assert len(schemas) == 1
        assert schemas[0]["name"] == "my_tool"

    def test_parse_tool_json_single_object(self, tmp_path: Path) -> None:
        from birdcode.skills.directory import parse_tool_json

        tool_json = tmp_path / "tool.json"
        tool_json.write_text(json.dumps({
            "name": "single",
            "description": "One tool",
            "parameters": {},
        }))
        schemas = parse_tool_json(tool_json)
        assert len(schemas) == 1

    def test_register_skill_tools(self, tmp_path: Path) -> None:
        from birdcode.skills.directory import register_skill_tools

        skill_dir = tmp_path / "my-skill"
        skill_dir.mkdir()
        refs = skill_dir / "references"
        refs.mkdir()

        (skill_dir / "tool.json").write_text(json.dumps([{
            "name": "my_tool",
            "description": "A tool",
            "parameters": {"type": "object", "properties": {}},
        }]))

        (refs / "my_tool.py").write_text(
            "async def execute(**kwargs):\n    return 'hello'\n"
        )

        registry = ToolRegistry()
        count = register_skill_tools(skill_dir, registry)
        assert count == 1
        tool = registry.get("my_tool")
        assert tool is not None
        assert tool._impl is None

    def test_register_no_tool_json(self, tmp_path: Path) -> None:
        from birdcode.skills.directory import register_skill_tools

        registry = ToolRegistry()
        count = register_skill_tools(tmp_path, registry)
        assert count == 0

    @pytest.mark.asyncio
    async def test_custom_tool_execution_requires_sandbox(self, tmp_path: Path) -> None:
        from birdcode.skills.directory import register_skill_tools

        skill_dir = tmp_path / "skill"
        skill_dir.mkdir()
        refs = skill_dir / "references"
        refs.mkdir()

        (skill_dir / "tool.json").write_text(json.dumps([{
            "name": "greet",
            "description": "Greet someone",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
            },
        }]))
        (refs / "greet.py").write_text(
            "async def execute(**kwargs):\n"
            "    return f\"Hello {kwargs.get('name', 'world')}!\"\n"
        )

        registry = ToolRegistry()
        register_skill_tools(skill_dir, registry)
        tool = registry.get("greet")
        assert tool is not None

        from pydantic import BaseModel

        class P(BaseModel):
            model_config = {"extra": "allow"}

        params = P(name="Alice")
        result = await tool.execute(params)
        assert result.is_error is True
        assert "sandbox" in result.output.lower()

# ---------------------------------------------------------------------------
# LoadSkill 工具
# ---------------------------------------------------------------------------

class TestLoadSkillTool:
    @pytest.mark.asyncio
    async def test_load_existing_skill(self) -> None:
        from birdcode.tools.load_skill import LoadSkill, LoadSkillParams

        tool = LoadSkill()
        loader = MagicMock()
        agent = MagicMock()
        agent.registry = ToolRegistry()

        skill = SkillDef(
            name="commit",
            description="Commit",
            prompt_body="Do commit",
            is_directory=False,
        )
        loader.get.return_value = skill

        tool.set_loader(loader)
        tool.set_agent(agent)

        result = await tool.execute(LoadSkillParams(name="commit"))
        assert not result.is_error
        assert "loaded" in result.output
        agent.activate_skill.assert_called_once_with("commit", "Do commit")

    @pytest.mark.asyncio
    async def test_load_unknown_skill(self) -> None:
        from birdcode.tools.load_skill import LoadSkill, LoadSkillParams

        tool = LoadSkill()
        loader = MagicMock()
        loader.get.return_value = None
        loader.get_catalog.return_value = [("commit", "x")]
        agent = MagicMock()

        tool.set_loader(loader)
        tool.set_agent(agent)

        result = await tool.execute(LoadSkillParams(name="nonexistent"))
        assert result.is_error
        assert "unknown skill" in result.output

    @pytest.mark.asyncio
    async def test_not_initialized(self) -> None:
        from birdcode.tools.load_skill import LoadSkill, LoadSkillParams

        tool = LoadSkill()
        result = await tool.execute(LoadSkillParams(name="test"))
        assert result.is_error
        assert "not properly initialized" in result.output

    def test_is_system_tool(self) -> None:
        from birdcode.tools.load_skill import LoadSkill

        tool = LoadSkill()
        assert tool.is_system_tool is True
        assert tool.category == "read"

# ---------------------------------------------------------------------------
# Agent 集成
# ---------------------------------------------------------------------------

class TestAgentSkillIntegration:
    def test_environment_context_lists_catalog_but_never_skill_content(
        self,
    ) -> None:
        from birdcode.prompts import build_environment_context

        env = build_environment_context("/test", skill_catalog="Available: commit")
        assert "Available: commit" in env
        assert "Active Skills" not in env

    def test_empty_active_skills(self) -> None:
        from birdcode.prompts import build_environment_context

        env = build_environment_context("/test")
        assert "Active Skills" not in env

    def test_agent_activate_and_clear(self) -> None:
        from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent

        real_agent = MagicMock(spec=LangChainRuntimeAgent)
        real_agent._pending_skill_messages = []
        real_agent.recovery_state = None
        real_agent.activate_skill = LangChainRuntimeAgent.activate_skill.__get__(
            real_agent
        )
        real_agent.clear_active_skills = (
            LangChainRuntimeAgent.clear_active_skills.__get__(real_agent)
        )

        real_agent.activate_skill("test", "SOP")
        assert real_agent._pending_skill_messages == [
            '<skill_content name="test">\nSOP\n</skill_content>'
        ]

        real_agent.clear_active_skills()
        assert real_agent._pending_skill_messages == []
