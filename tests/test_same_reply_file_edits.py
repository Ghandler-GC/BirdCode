"""Several file tool calls in one reply may target the same file.

All calls of a reply are authorized before the first one runs, and each
authorization binds the file's identity (device, inode). BirdCode writes by
replacing the file, which gives it a new inode, so the second edit used to be
refused "after revalidation" as if the file had been swapped (13 times in 10
of 35 SWE-bench tasks). A change made by BirdCode's own write is now followed;
any other change to the file is still refused.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from birdcode.conversation import ConversationManager
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.langgraph_runtime.tools import BirdCodeSecureToolNode
from birdcode.permissions import PermissionMode
from birdcode.permissions.checker import PermissionChecker
from birdcode.permissions.dangerous import DangerousCommandDetector
from birdcode.permissions.rules import RuleEngine
from birdcode.permissions.sandbox import PathSandbox
from birdcode.runtime.events import PermissionRequest, PermissionResponse
from birdcode.tools import create_default_registry


def _checker(root: Path, mode: PermissionMode = PermissionMode.ACCEPT_EDITS) -> PermissionChecker:
    return PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(root)),
        rule_engine=RuleEngine(),
        mode=mode,
    )


def _calls(*calls: tuple[str, dict[str, Any]]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"id": f"c{index}", "name": name, "args": args}
            for index, (name, args) in enumerate(calls)
        ],
    )


class _Script:
    def __init__(self, *replies: AIMessage) -> None:
        self.replies = list(replies)
        self.seen: list[list[Any]] = []

    def bind(self, **kwargs):
        return self

    def bind_tools(self, tools, **kwargs):
        return self

    async def ainvoke(self, messages, **kwargs):
        self.seen.append(list(messages))
        reply = self.replies[min(len(self.seen) - 1, len(self.replies) - 1)]
        return reply.model_copy(
            update={"usage_metadata": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}
        )


async def _run_agent(root: Path, *replies: AIMessage, mode=PermissionMode.ACCEPT_EDITS):
    registry = create_default_registry(shell_dialect="bash")
    model = _Script(*replies, AIMessage(content="done"))
    agent = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        work_dir=str(root),
        permission_checker=_checker(root, mode),
        completion_check="off",
    )
    conversation = ConversationManager()
    conversation.add_user_message("edit it")
    try:
        async for event in agent.run(conversation):
            if isinstance(event, PermissionRequest):
                agent.submit_interrupt_response(event.request_id, PermissionResponse.ALLOW)
    finally:
        await agent.close()
        await registry.get("Bash").process_task_manager.shutdown()
    return [
        message
        for messages in model.seen
        for message in messages
        if isinstance(message, ToolMessage)
    ]


def _outputs(results: list[ToolMessage]) -> dict[str, str]:
    return {message.tool_call_id: str(message.content) for message in results}


@pytest.mark.asyncio
async def test_two_edits_of_the_same_file_in_one_reply_both_apply(tmp_path: Path) -> None:
    target = tmp_path / "a.py"
    target.write_text("one = 1\ntwo = 2\n", encoding="utf-8")

    results = await _run_agent(
        tmp_path,
        _calls(("ReadFile", {"file_path": str(target)})),
        _calls(
            ("EditFile", {"file_path": str(target), "old_string": "one = 1", "new_string": "one = 10"}),
            ("EditFile", {"file_path": str(target), "old_string": "two = 2", "new_string": "two = 20"}),
            ("ReadFile", {"file_path": str(target)}),
        ),
    )

    outputs = _outputs(results)
    assert all("revalidation" not in text for text in outputs.values()), outputs
    assert "two = 20" in outputs["c2"]
    assert target.read_text(encoding="utf-8") == "one = 10\ntwo = 20\n"


@pytest.mark.asyncio
async def test_approved_edits_of_the_same_file_in_one_reply_both_apply(tmp_path: Path) -> None:
    # Default mode asks before each edit; the reply resumes after approval.
    target = tmp_path / "a.py"
    target.write_text("one = 1\ntwo = 2\n", encoding="utf-8")

    results = await _run_agent(
        tmp_path,
        _calls(("ReadFile", {"file_path": str(target)})),
        _calls(
            ("EditFile", {"file_path": str(target), "old_string": "one = 1", "new_string": "one = 10"}),
            ("EditFile", {"file_path": str(target), "old_string": "two = 2", "new_string": "two = 20"}),
        ),
        mode=PermissionMode.DEFAULT,
    )

    outputs = _outputs(results)
    assert all("revalidation" not in text for text in outputs.values()), outputs
    assert target.read_text(encoding="utf-8") == "one = 10\ntwo = 20\n"


@pytest.mark.asyncio
async def test_a_file_created_in_a_reply_can_be_edited_in_the_same_reply(tmp_path: Path) -> None:
    target = tmp_path / "new.py"

    results = await _run_agent(
        tmp_path,
        _calls(
            ("WriteFile", {"file_path": str(target), "content": "value = 1\n"}),
            ("EditFile", {"file_path": str(target), "old_string": "value = 1", "new_string": "value = 2"}),
        ),
    )

    outputs = _outputs(results)
    assert all("revalidation" not in text for text in outputs.values()), outputs
    assert target.read_text(encoding="utf-8") == "value = 2\n"


@pytest.mark.asyncio
async def test_a_file_replaced_by_something_else_is_still_refused(tmp_path: Path) -> None:
    target = tmp_path / "a.py"
    target.write_text("one = 1\n", encoding="utf-8")
    other = tmp_path / "other.py"
    other.write_text("one = 1\n", encoding="utf-8")

    results = await _run_agent(
        tmp_path,
        _calls(("ReadFile", {"file_path": str(target)})),
        _calls(
            # Not BirdCode's own write: the identity change must not be followed.
            ("Bash", {"command": f"cp {other} {target}.new && mv {target}.new {target}"}),
            ("EditFile", {"file_path": str(target), "old_string": "one = 1", "new_string": "one = 10"}),
        ),
        mode=PermissionMode.BYPASS,
    )

    outputs = _outputs(results)
    assert "revalidation" in outputs["c1"]
    assert target.read_text(encoding="utf-8") == "one = 1\n"


@pytest.mark.asyncio
async def test_a_replacement_after_birdcodes_own_write_is_still_refused(tmp_path: Path) -> None:
    target = tmp_path / "a.py"
    target.write_text("one = 1\ntwo = 2\n", encoding="utf-8")

    results = await _run_agent(
        tmp_path,
        _calls(("ReadFile", {"file_path": str(target)})),
        _calls(
            ("EditFile", {"file_path": str(target), "old_string": "one = 1", "new_string": "one = 10"}),
            ("Bash", {"command": f"cp {target} {target}.new && mv {target}.new {target}"}),
            ("EditFile", {"file_path": str(target), "old_string": "two = 2", "new_string": "two = 20"}),
        ),
        mode=PermissionMode.BYPASS,
    )

    outputs = _outputs(results)
    assert outputs["c0"].startswith("Successfully edited")
    assert "revalidation" in outputs["c2"]
    assert target.read_text(encoding="utf-8") == "one = 10\ntwo = 2\n"


@pytest.mark.asyncio
async def test_the_tool_node_still_applies_both_edits(tmp_path: Path) -> None:
    # The tool node authorizes each write right before running it, so its
    # bindings never predate an earlier write; both paths accept the same calls.
    target = tmp_path / "a.py"
    target.write_text("one = 1\ntwo = 2\n", encoding="utf-8")
    registry = create_default_registry(shell_dialect="bash")
    node = BirdCodeSecureToolNode(registry, permission_checker=_checker(tmp_path))
    try:
        await node({"messages": [_calls(("ReadFile", {"file_path": str(target)}))]})
        update = await node({
            "messages": [
                _calls(
                    ("EditFile", {"file_path": str(target), "old_string": "one = 1", "new_string": "one = 10"}),
                    ("EditFile", {"file_path": str(target), "old_string": "two = 2", "new_string": "two = 20"}),
                )
            ]
        })
    finally:
        await registry.get("Bash").process_task_manager.shutdown()

    outputs = [str(message.content) for message in update["messages"]]
    assert all("revalidation" not in text for text in outputs), outputs
    assert target.read_text(encoding="utf-8") == "one = 10\ntwo = 20\n"
