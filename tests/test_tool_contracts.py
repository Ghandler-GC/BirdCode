"""Tool layer contracts: every tool the model sees, and the errors it gets back.

The first part checks the schemas of every tool the interactive entry point
registers, so a new tool cannot ship without a description or with a broken
schema. The second part triggers common mistakes through the real tools and
the runtime and checks that the error tells the model what went wrong.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from test_runtime_assembly import _launch

from birdcode.conversation import ConversationManager
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.tools import create_default_registry

# Names the model APIs accept.
TOOL_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
MIN_DESCRIPTION = 20
MAX_DESCRIPTION = 4_000
# Tools that change files, run commands or start work must never be read-only:
# the permission checker lets read-only tools through without asking.
NOT_READ_ONLY = {
    "WriteFile",
    "EditFile",
    "Bash",
    "ProcessStop",
    "MemoryNote",
    "Agent",
    "TeamCreate",
    "TeamDelete",
}


@pytest.fixture
def tools(monkeypatch, tmp_path, split_config) -> list[Any]:
    agent = _launch(monkeypatch, tmp_path, split_config, prompt=None)["agent"]
    return list(agent.registry.list_tools())


def test_tool_names_are_unique_and_valid(tools) -> None:
    names = [tool.name for tool in tools]
    assert len(names) == len(set(names))
    assert [n for n in names if not TOOL_NAME.match(n)] == []
    # The entry point registers the full set, not just the file tools.
    assert {"ReadFile", "Bash", "Agent", "TodoWrite"} <= set(names)


def test_every_tool_has_a_useful_description(tools) -> None:
    bad = {
        tool.name: len(tool.description.strip())
        for tool in tools
        if not MIN_DESCRIPTION <= len(tool.description.strip()) <= MAX_DESCRIPTION
    }
    assert bad == {}


def test_every_schema_is_valid_and_documents_its_parameters(tools) -> None:
    problems: list[str] = []
    for tool in tools:
        schema = tool.get_schema()["input_schema"]
        try:
            jsonschema.Draft202012Validator.check_schema(schema)
        except jsonschema.SchemaError as error:
            problems.append(f"{tool.name}: invalid schema: {error.message}")
            continue
        if schema.get("type") != "object":
            problems.append(f"{tool.name}: top level is not an object")
        properties = schema.get("properties", {})
        problems += [
            f"{tool.name}.{name}: no description"
            for name, spec in properties.items()
            if not (isinstance(spec, dict) and str(spec.get("description", "")).strip())
        ]
        problems += [
            f"{tool.name}: required {name} is not a property"
            for name in schema.get("required", [])
            if name not in properties
        ]
    assert problems == []


def test_tools_that_change_things_are_not_read_only(tools) -> None:
    by_name = {tool.name: tool for tool in tools}
    assert NOT_READ_ONLY <= set(by_name)
    assert [name for name in sorted(NOT_READ_ONLY) if by_name[name].is_read_only] == []


# --- error messages through the runtime ------------------------------------------


class _OneCall:
    def __init__(self, name: str, args: dict[str, Any]) -> None:
        self.call = {"id": "c1", "name": name, "args": args}
        self.calls: list[list[Any]] = []

    def bind(self, **kwargs):
        return self

    def bind_tools(self, tools, **kwargs):
        return self

    async def ainvoke(self, messages, **kwargs):
        self.calls.append(list(messages))
        usage = {"input_tokens": 100, "output_tokens": 5, "total_tokens": 105}
        if len(self.calls) == 1:
            return AIMessage(content="", tool_calls=[self.call], usage_metadata=usage)
        return AIMessage(content="ok", usage_metadata=usage)


async def _result(tmp_path: Path, name: str, args: dict[str, Any]) -> str:
    model = _OneCall(name, args)
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=create_default_registry(),
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="tool-errors",
        work_dir=str(tmp_path),
    )
    conversation = ConversationManager()
    conversation.add_user_message("go")
    _ = [event async for event in runtime.run(conversation)]
    await runtime.close()
    return next(str(m.content) for m in model.calls[-1] if isinstance(m, ToolMessage))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "args", "expected"),
    [
        pytest.param("ReadFile", {"file_path": "missing.py"}, "missing.py", id="read-missing"),
        pytest.param(
            "EditFile",
            {"file_path": "a.py", "old_string": "nope", "new_string": "x"},
            "Read it first",
            id="edit-unread",
        ),
        pytest.param("Grep", {"pattern": "([unclosed"}, "regex", id="grep-bad-regex"),
        pytest.param("ReadFile", {}, "file_path", id="missing-argument"),
    ],
)
async def test_errors_name_what_went_wrong(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    args: dict[str, Any],
    expected: str,
) -> None:
    # ``birdcode -C`` changes into the workspace; relative paths resolve there.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.py").write_text("print('a')\n", encoding="utf-8")

    output = await _result(tmp_path, name, args)

    assert expected in output
    assert "Traceback" not in output
