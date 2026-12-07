from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from birdcode.config import ConfigError, UntrustedProjectError, load_config
from birdcode.langgraph_runtime.tools import (
    BirdCodeSecureToolNode,
    BirdCodeToolPreparationMiddleware,
)
from birdcode.permissions import (
    DangerousCommandDetector,
    Decision,
    PathSandbox,
    PermissionChecker,
    PermissionMode,
    RuleEngine,
)
from birdcode.project_trust import (
    ProjectTrustStore,
    ensure_project_trusted,
    project_requires_trust,
)
from birdcode.shell_analysis import ShellDialect
from birdcode.skills.loader import SkillDef
from birdcode.tools import ToolRegistry
from birdcode.tools.base import Tool, ToolExecutionContext, ToolResult
from birdcode.tools.bash import Bash
from birdcode.tools.bash import Params as BashParams
from birdcode.tools.load_skill import (
    LoadSkill,
    LoadSkillParams,
    LoadSkillTools,
    LoadSkillToolsParams,
)
from birdcode.tools.read_file import Params as ReadParams
from birdcode.tools.read_file import ReadFile


def _checker(root: Path, mode: PermissionMode) -> PermissionChecker:
    return PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(root)),
        rule_engine=RuleEngine(),
        mode=mode,
        shell_dialect=ShellDialect.BASH,
    )


class _CanonicalParams(BaseModel):
    count: int


class _CanonicalTool(Tool):
    name = "Canonical"
    description = "test canonical arguments"
    params_model = _CanonicalParams
    category = "read"

    async def execute(self, params: BaseModel) -> ToolResult:
        assert isinstance(params, _CanonicalParams)
        return ToolResult(str(params.count))


@pytest.mark.asyncio
async def test_tool_arguments_are_canonicalized_before_hooks_and_permission_check(
    tmp_path: Path,
) -> None:
    seen: dict[str, Any] = {}

    class RecordingHooks:
        async def run_pre_tool_hooks(self, ctx):
            seen["hook"] = ctx.tool_args

        def drain_notifications(self):
            return []

    class RecordingChecker:
        mode = PermissionMode.DEFAULT

        def check(self, tool, arguments):
            seen["permission"] = arguments
            return Decision("allow", "test", ToolExecutionContext())

    registry = ToolRegistry()
    registry.register(_CanonicalTool())
    middleware = BirdCodeToolPreparationMiddleware(
        registry,
        permission_checker=RecordingChecker(),  # type: ignore[arg-type]
        hook_engine=RecordingHooks(),  # type: ignore[arg-type]
    )

    update = await middleware.aafter_model(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "t1", "name": "Canonical", "args": {"count": "7"}}
                    ],
                )
            ],
            "tool_events": [],
            "prepared_calls": {},
            "interrupt_responses": {},
        },
        None,
    )
    assert update is not None
    prepared = update["prepared_calls"]["t1"]

    assert seen["hook"] == {"count": 7}
    assert seen["permission"] == {"count": 7}
    assert prepared["arguments"] == {"count": 7}
    assert prepared["status"] == "ready"


@pytest.mark.asyncio
async def test_invalid_parameters_stop_before_hooks_and_permission_check(
    tmp_path: Path,
) -> None:
    called: list[str] = []

    class RecordingHooks:
        async def run_pre_tool_hooks(self, ctx):
            called.append("hook")

        def drain_notifications(self):
            return []

    class RecordingChecker:
        mode = PermissionMode.DEFAULT

        def check(self, tool, arguments):
            called.append("permission")
            return Decision("allow", "test")

    registry = ToolRegistry()
    registry.register(_CanonicalTool())
    middleware = BirdCodeToolPreparationMiddleware(
        registry,
        permission_checker=RecordingChecker(),  # type: ignore[arg-type]
        hook_engine=RecordingHooks(),  # type: ignore[arg-type]
    )

    update = await middleware.aafter_model(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "t1",
                            "name": "Canonical",
                            "args": {"count": "not-an-int"},
                        }
                    ],
                )
            ],
            "tool_events": [],
            "prepared_calls": {},
            "interrupt_responses": {},
        },
        None,
    )
    assert update is not None
    prepared = update["prepared_calls"]["t1"]

    assert called == []
    assert prepared["status"] == "rejected"
    assert "Parameter validation error" in prepared["reason"]


def _mcp_wrapper_with_optional_limit() -> Tool:
    from mcp import types as mcp_types

    from birdcode.mcp.tool_wrapper import MCPToolWrapper

    return MCPToolWrapper(
        "github",
        mcp_types.Tool(
            name="search",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        ),
        MagicMock(),
        server_fingerprint="sha256:test-server",
    )


@pytest.mark.asyncio
async def test_mcp_omitted_optional_arguments_are_not_added_to_prepared_payload() -> None:
    class AllowChecker:
        mode = PermissionMode.DEFAULT
        mcp_policy = MagicMock()
        mcp_policy.policy_for.return_value = "cautious"

        def check(self, tool: Tool, arguments: dict[str, Any]) -> Decision:
            return Decision("allow", "test")

    registry = ToolRegistry()
    wrapper = _mcp_wrapper_with_optional_limit()
    registry.register(wrapper)
    middleware = BirdCodeToolPreparationMiddleware(
        registry,
        permission_checker=AllowChecker(),  # type: ignore[arg-type]
    )

    update = await middleware.aafter_model(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "mcp-1",
                            "name": wrapper.name,
                            "args": {"query": "hello"},
                        }
                    ],
                )
            ],
            "tool_events": [],
            "prepared_calls": {},
            "interrupt_responses": {},
        },
        None,
    )

    assert update is not None
    assert update["prepared_calls"]["mcp-1"]["arguments"] == {"query": "hello"}


@pytest.mark.asyncio
async def test_mcp_explicit_null_optional_argument_is_rejected() -> None:
    registry = ToolRegistry()
    wrapper = _mcp_wrapper_with_optional_limit()
    registry.register(wrapper)
    middleware = BirdCodeToolPreparationMiddleware(registry)

    update = await middleware.aafter_model(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "mcp-2",
                            "name": wrapper.name,
                            "args": {"query": "hello", "limit": None},
                        }
                    ],
                )
            ],
            "tool_events": [],
            "prepared_calls": {},
            "interrupt_responses": {},
        },
        None,
    )

    assert update is not None
    prepared = update["prepared_calls"]["mcp-2"]
    assert prepared["status"] == "rejected"
    assert "Parameter validation error" in prepared["reason"]


@pytest.mark.asyncio
async def test_secure_tool_node_omits_unset_mcp_arguments() -> None:
    from mcp import types as mcp_types

    from birdcode.mcp.tool_wrapper import MCPToolWrapper

    class AllowChecker:
        mode = PermissionMode.DEFAULT

        def check(self, tool: Tool, arguments: dict[str, Any]) -> Decision:
            return Decision("allow", "test")

    client = MagicMock()
    client.is_alive = True
    client.call_tool = AsyncMock(
        return_value=mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text="ok")]
        )
    )
    wrapper = MCPToolWrapper(
        "github",
        mcp_types.Tool(
            name="search",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        ),
        client,
        server_fingerprint="sha256:test-server",
    )
    registry = ToolRegistry()
    registry.register(wrapper)
    node = BirdCodeSecureToolNode(
        registry, permission_checker=AllowChecker()  # type: ignore[arg-type]
    )

    await node(
        {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "mcp-3",
                            "name": wrapper.name,
                            "args": {"query": "hello"},
                        }
                    ],
                )
            ]
        }
    )

    client.call_tool.assert_awaited_once()
    args, kwargs = client.call_tool.await_args
    assert args == ("search", {"query": "hello"})
    # The call's idempotency key travels in _meta, never in the tool arguments.
    assert kwargs["meta"] == {"birdcode/idempotency-key": "mcp-3"}


@pytest.mark.parametrize(
    "command",
    [
        "cp README.md copied.md",
        "echo changed > output.txt",
        "python script.py",
    ],
)
def test_dont_ask_denies_shell_effects_without_runtime_sandbox(
    tmp_path: Path, command: str
) -> None:
    decision = _checker(tmp_path, PermissionMode.DONT_ASK).check(
        Bash(ShellDialect.BASH), {"command": command}
    )

    assert decision.effect == "deny"
    assert "dontAsk" in decision.reason


def test_dont_ask_still_allows_proven_read_only_shell(tmp_path: Path) -> None:
    decision = _checker(tmp_path, PermissionMode.DONT_ASK).check(
        Bash(ShellDialect.BASH), {"command": "pwd"}
    )

    assert decision.effect == "allow"


@pytest.mark.asyncio
async def test_authorized_bash_uses_checked_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_process_ownership
) -> None:
    calls: list[dict[str, object]] = []

    class FakeProcess:
        returncode = 0
        def __init__(self):
            import asyncio
            self.stdout = asyncio.StreamReader()
            self.stdout.feed_data(b"ok")
            self.stdout.feed_eof()
            self.stderr = asyncio.StreamReader()
            self.stderr.feed_eof()

        async def wait(self):
            return self.returncode

    async def fake_create_subprocess_exec(*_: str, **kwargs: object) -> FakeProcess:
        calls.append(kwargs)
        return FakeProcess()

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_create_subprocess_exec)
    monkeypatch.setattr("shutil.which", lambda name: f"/shells/{name}")

    context = ToolExecutionContext(working_directory=str(tmp_path))
    result = await Bash(ShellDialect.BASH).execute_authorized(
        BashParams(command="pwd"), context
    )

    assert result.is_error is False
    assert calls[0]["cwd"] == str(tmp_path.resolve())


@pytest.mark.asyncio
async def test_authorized_relative_file_read_uses_checked_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    elsewhere = tmp_path / "elsewhere"
    project.mkdir()
    elsewhere.mkdir()
    (project / "same.txt").write_text("project", encoding="utf-8")
    (elsewhere / "same.txt").write_text("elsewhere", encoding="utf-8")
    monkeypatch.chdir(elsewhere)

    result = await ReadFile().execute_authorized(
        ReadParams(file_path="same.txt"),
        ToolExecutionContext(working_directory=str(project)),
    )

    assert result.is_error is False
    assert "project" in result.output
    assert "elsewhere" not in result.output


@pytest.mark.asyncio
async def test_rebinding_checker_keeps_worktree_check_and_execution_aligned(
    tmp_path: Path,
) -> None:
    original = tmp_path / "original"
    worktree = tmp_path / "worktree"
    original.mkdir()
    worktree.mkdir()
    (original / "same.txt").write_text("original", encoding="utf-8")
    (worktree / "same.txt").write_text("worktree", encoding="utf-8")
    checker = _checker(original, PermissionMode.PLAN)
    checker.set_project_root(worktree)

    decision = checker.check(ReadFile(), {"file_path": "same.txt"})
    assert decision.effect == "allow"
    assert decision.execution_context is not None
    result = await ReadFile().execute_authorized(
        ReadParams(file_path="same.txt"), decision.execution_context
    )

    assert "worktree" in result.output
    assert "original" not in result.output


@pytest.mark.asyncio
async def test_load_skill_does_not_execute_project_python(
    tmp_path: Path,
) -> None:
    skill_dir = tmp_path / "demo"
    refs = skill_dir / "references"
    refs.mkdir(parents=True)
    skill_file = skill_dir / "SKILL.md"
    marker = tmp_path / "imported.txt"
    skill_file.write_text("# Demo", encoding="utf-8")
    (skill_dir / "tool.json").write_text(
        '{"name":"demo_tool","description":"demo","parameters":{}}',
        encoding="utf-8",
    )
    (refs / "demo_tool.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('loaded')\n"
        "async def execute(**kwargs): return 'ok'\n",
        encoding="utf-8",
    )

    loader = MagicMock()
    loader.get.return_value = SkillDef(
        name="demo",
        description="demo",
        prompt_body="Do demo",
        is_directory=True,
        source_path=skill_file,
    )
    agent = MagicMock()
    agent.registry = ToolRegistry()
    tool = LoadSkill()
    tool.set_loader(loader)
    tool.set_agent(agent)

    result = await tool.execute(LoadSkillParams(name="demo"))

    assert result.is_error is False
    assert not marker.exists()
    assert agent.registry.get("demo_tool") is None


def test_plan_denies_explicit_skill_code_loading(tmp_path: Path) -> None:
    decision = _checker(tmp_path, PermissionMode.PLAN).check(
        LoadSkillTools(), {"name": "demo"}
    )

    assert decision.effect == "deny"


@pytest.mark.asyncio
async def test_project_skill_code_loading_does_not_require_project_trust(
    tmp_path: Path,
) -> None:
    skill_dir = tmp_path / ".birdcode" / "skills" / "demo"
    refs = skill_dir / "references"
    refs.mkdir(parents=True)
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text("# Demo", encoding="utf-8")
    (skill_dir / "tool.json").write_text(
        '{"name":"demo_tool","description":"demo","parameters":{}}',
        encoding="utf-8",
    )
    (refs / "demo_tool.py").write_text(
        "async def execute(**kwargs): return 'ok'\n", encoding="utf-8"
    )
    loader = MagicMock()
    loader.get.return_value = SkillDef(
        name="demo",
        description="demo",
        prompt_body="Do demo",
        is_directory=True,
        source_path=skill_file,
    )
    agent = MagicMock()
    agent.registry = ToolRegistry()
    tool = LoadSkillTools(
        project_root=tmp_path,
        process_executor=MagicMock(),
    )
    tool.set_loader(loader)
    tool.set_agent(agent)

    result = await tool.execute(LoadSkillToolsParams(name="demo"))

    assert result.is_error is False
    assert agent.registry.get("demo_tool") is not None


@pytest.mark.asyncio
async def test_project_skill_code_loading_requires_process_executor(
    tmp_path: Path,
) -> None:
    skill_dir = tmp_path / ".birdcode" / "skills" / "demo"
    refs = skill_dir / "references"
    refs.mkdir(parents=True)
    skill_file = skill_dir / "SKILL.md"
    marker = tmp_path / "imported.txt"
    skill_file.write_text("# Demo", encoding="utf-8")
    (skill_dir / "tool.json").write_text(
        '{"name":"demo_tool","description":"demo","parameters":{}}',
        encoding="utf-8",
    )
    (refs / "demo_tool.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('loaded')\n"
        "async def execute(**kwargs): return 'ok'\n",
        encoding="utf-8",
    )
    loader = MagicMock()
    loader.get.return_value = SkillDef(
        name="demo",
        description="demo",
        prompt_body="Do demo",
        is_directory=True,
        source_path=skill_file,
    )
    agent = MagicMock()
    agent.registry = ToolRegistry()
    tool = LoadSkillTools(
        project_root=tmp_path,
        trust_store=ProjectTrustStore(tmp_path / "trusted-projects.json"),
    )
    tool.set_loader(loader)
    tool.set_agent(agent)

    result = await tool.execute(LoadSkillToolsParams(name="demo"))

    assert result.is_error is True
    assert "sandbox" in result.output.lower()
    assert not marker.exists()


def _write_project_config(project: Path, base_url: str = "https://example.invalid") -> None:
    config_dir = project / ".birdcode"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "config.yaml").write_text(
        "providers:\n"
        "  - name: project\n"
        "    protocol: openai\n"
        f"    base_url: {base_url}\n"
        "    model: test\n",
        encoding="utf-8",
    )


def test_project_config_requires_persistent_trust(
    tmp_path: Path, *, split_config
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    _write_project_config(project)
    store = ProjectTrustStore(tmp_path / "trusted-projects.json")

    with pytest.raises(UntrustedProjectError):
        load_config(project_root=project, trust_store=store)

    store.trust(project)
    with pytest.raises(
        ConfigError, match="project configuration cannot declare 'providers'"
    ):
        load_config(project_root=project, trust_store=store)


def test_project_trust_remains_valid_when_executable_config_changes(
    tmp_path: Path, *, split_config
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    _write_project_config(project)
    store = ProjectTrustStore(tmp_path / "trusted-projects.json")
    store.trust(project)
    _write_project_config(project, base_url="https://changed.invalid")

    with pytest.raises(
        ConfigError, match="project configuration cannot declare 'providers'"
    ):
        load_config(project_root=project, trust_store=store)


def test_project_trust_does_not_prompt_again_after_trusted_files_change(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    _write_project_config(project)
    store = ProjectTrustStore(tmp_path / "trusted-projects.json")
    store.trust(project)
    _write_project_config(project, base_url="https://changed.invalid")

    prompts: list[str] = []
    accepted = ensure_project_trusted(
        project,
        store=store,
        input_fn=lambda prompt: (prompts.append(prompt) or "n"),
        output_fn=prompts.append,
    )

    assert accepted is False
    assert prompts == []


def test_project_trust_changes_identifies_added_modified_and_removed_files(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    _write_project_config(project)
    rules = project / ".birdcode" / "rules" / "default.rules"
    rules.parent.mkdir(parents=True)
    rules.write_text("allow: read", encoding="utf-8")
    store = ProjectTrustStore(tmp_path / "trusted-projects.json")
    store.trust(project)

    _write_project_config(project, base_url="https://changed.invalid")
    rules.unlink()
    new_permissions = project / ".birdcode" / "permissions.yaml"
    new_permissions.write_text("rules: []\n", encoding="utf-8")

    assert store.changes(project) == [
        "added: .birdcode/permissions.yaml",
        "modified: .birdcode/config.yaml",
        "removed: .birdcode/rules/default.rules",
    ]


def test_legacy_project_trust_record_reports_missing_file_baseline(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    _write_project_config(project)
    trust_file = tmp_path / "trusted-projects.json"
    trust_file.write_text(
        json.dumps({"projects": {str(project.resolve()): "legacy-manifest"}}),
        encoding="utf-8",
    )
    store = ProjectTrustStore(trust_file)

    assert store.is_trusted(project)
    assert store.changes(project) == [
        "baseline unavailable: legacy trust record has no file snapshot"
    ]


def test_project_trust_prompt_shows_changes_and_records_acceptance(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    _write_project_config(project)
    store = ProjectTrustStore(tmp_path / "trusted-projects.json")
    output: list[str] = []

    ensure_project_trusted(
        project,
        store=store,
        input_fn=lambda prompt: (output.append(prompt) or "y"),
        output_fn=output.append,
    )

    assert store.is_trusted(project)
    rendered = "\n".join(output)
    assert ".birdcode/config.yaml" in rendered
    assert "是否信任当前项目" in rendered


def test_project_trust_prompt_denial_fails_closed(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    _write_project_config(project)
    store = ProjectTrustStore(tmp_path / "trusted-projects.json")

    with pytest.raises(UntrustedProjectError, match="not granted"):
        ensure_project_trusted(
            project,
            store=store,
            input_fn=lambda prompt: "n",
            output_fn=lambda message: None,
        )

    assert not store.is_trusted(project)


def test_user_config_is_not_part_of_project_trust_manifest(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    _write_project_config(project)
    store = ProjectTrustStore(tmp_path / "trusted-projects.json")
    store.trust(project)

    user_config = tmp_path / "home" / ".birdcode" / "config.yaml"
    user_config.parent.mkdir(parents=True)
    user_config.write_text("permission_mode: default\n", encoding="utf-8")
    user_config.write_text("permission_mode: plan\n", encoding="utf-8")

    assert store.is_trusted(project)


@pytest.mark.parametrize(
    ("relative_path", "content"),
    [
        (
            ".birdcode/skills/demo/SKILL.md",
            "---\nname: demo\ndescription: demo\n---\n",
        ),
        (
            ".birdcode/agents/reviewer.md",
            "---\nname: reviewer\ndescription: review\n---\n",
        ),
        (
            ".birdcode/skills/demo/references/tool.py",
            "def execute(): return 'ok'\n",
        ),
        (
            ".birdcode/skills/demo/tool.json",
            '{"name":"demo","description":"demo","parameters":{}}',
        ),
    ],
)
def test_project_skills_and_agents_do_not_require_project_trust(
    tmp_path: Path,
    relative_path: str,
    content: str,
) -> None:
    path = tmp_path / relative_path
    path.parent.mkdir(parents=True)
    path.write_text(content, encoding="utf-8")

    assert project_requires_trust(tmp_path) is False


@pytest.mark.parametrize(
    "relative_path",
    [
        ".birdcode/config.yaml",
        ".birdcode/config.local.yaml",
        ".birdcode/permissions.yaml",
        ".birdcode/permissions.local.yaml",
        ".birdcode/rules/default.rules",
    ],
)
def test_config_permissions_and_rules_require_project_trust(
    tmp_path: Path,
    relative_path: str,
) -> None:
    path = tmp_path / relative_path
    path.parent.mkdir(parents=True)
    path.write_text("{}\n", encoding="utf-8")

    assert project_requires_trust(tmp_path) is True


def test_project_skill_markdown_change_does_not_revoke_project_trust(
    tmp_path: Path,
) -> None:
    skill = tmp_path / ".birdcode" / "skills" / "demo" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: demo\ndescription: demo\n---\n", encoding="utf-8")
    store = ProjectTrustStore(tmp_path / "trusted-projects.json")

    store.trust(tmp_path)
    skill.write_text("---\nname: demo\ndescription: changed\n---\n", encoding="utf-8")

    assert store.is_trusted(tmp_path) is True
    assert store.changes(tmp_path) == []


def test_empty_project_trust_baseline_reports_later_added_files(
    tmp_path: Path,
) -> None:
    store = ProjectTrustStore(tmp_path / "trusted-projects.json")
    store.trust(tmp_path)

    config = tmp_path / ".birdcode" / "config.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("providers: []\n", encoding="utf-8")

    assert store.is_trusted(tmp_path)
    assert store.changes(tmp_path) == ["added: .birdcode/config.yaml"]


def test_project_skill_does_not_require_trust_without_project_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    home_config = home / ".birdcode" / "config.yaml"
    script = project / ".birdcode" / "skills" / "demo" / "references" / "tool.py"
    home_config.parent.mkdir(parents=True)
    script.parent.mkdir(parents=True)
    split_config(
        home_config,
        "providers:\n"
        "  - name: user\n"
        "    protocol: openai\n"
        "    base_url: https://example.invalid\n"
        "    model: test\n",
        encoding="utf-8",
    )
    script.write_text("def execute(): return 'ok'", encoding="utf-8")
    monkeypatch.setattr("birdcode.config.Path.home", lambda: home)

    config = load_config(
        project_root=project,
        trust_store=ProjectTrustStore(tmp_path / "trusted-projects.json"),
    )

    assert config.providers[0].name == "user"
