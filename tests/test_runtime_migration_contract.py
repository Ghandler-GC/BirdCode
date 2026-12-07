from __future__ import annotations

import ast
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from runtime_support import ScriptedChatModel

from birdcode.tools.base import StreamEnd

PROJECT_ROOT = Path(__file__).parents[1]


def test_runtime_events_do_not_depend_on_legacy_agent() -> None:
    from birdcode.runtime.events import PermissionRequest, PermissionResponse

    request = PermissionRequest(
        request_id="approval-1",
        tool_name="Bash",
        description="git status",
        arguments={"command": "git status"},
    )

    assert request.request_id == "approval-1"
    assert request.arguments == {"command": "git status"}
    assert not hasattr(request, "future")
    assert PermissionResponse.ALLOW.value == "allow"


def test_production_code_has_no_legacy_agent_imports() -> None:
    offenders: list[str] = []
    package_root = PROJECT_ROOT / "birdcode"
    for path in package_root.rglob("*.py"):
        if path.name == "agent.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            legacy_import = (
                isinstance(node, ast.ImportFrom) and node.module == "birdcode.agent"
            ) or (
                isinstance(node, ast.Import)
                and any(alias.name == "birdcode.agent" for alias in node.names)
            )
            if legacy_import:
                offenders.append(str(path.relative_to(PROJECT_ROOT)))

    assert offenders == []


def test_legacy_agent_module_is_removed() -> None:
    assert not (PROJECT_ROOT / "birdcode" / "agent.py").exists()


@pytest.mark.asyncio
async def test_scripted_chat_model_forwards_messages_system_and_tools() -> None:
    class _Client:
        def __init__(self) -> None:
            self.received = None

        async def stream(self, conversation, system="", tools=None):
            self.received = (conversation, system, tools)
            yield StreamEnd("end_turn")

    client = _Client()
    model = ScriptedChatModel(client).bind_tools(
        [
            {
                "name": "ReadFile",
                "description": "read a file",
                "input_schema": {"type": "object", "properties": {}},
            }
        ]
    )

    await model.ainvoke([SystemMessage("system rules"), HumanMessage("hello")])

    assert client.received is not None
    conversation, system, tools = client.received
    assert [message.content for message in conversation.history] == ["hello"]
    assert system == "system rules"
    assert tools and tools[0]["name"] == "ReadFile"
