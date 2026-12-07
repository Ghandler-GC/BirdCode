"""AGENTS.md files below the working directory join when work reaches them."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from birdcode.conversation import ConversationManager
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.memory.instructions import (
    NESTED_INSTRUCTIONS_KEY,
    nested_agents_directories,
    read_nested_agents,
)
from birdcode.tools import ToolRegistry
from birdcode.tools.read_file import ReadFile


class _Script:
    def __init__(self, *replies: AIMessage) -> None:
        self.replies = list(replies)
        self.calls: list[list[Any]] = []

    def bind(self, **kwargs):
        return self

    def bind_tools(self, tools, **kwargs):
        return self

    async def ainvoke(self, messages, **kwargs):
        self.calls.append(list(messages))
        reply = self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        return reply.model_copy(
            update={"usage_metadata": {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11}}
        )


def _read(path: str, call_id: str) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"id": call_id, "name": "ReadFile", "args": {"file_path": path}}]
    )


def _nested(messages: list[Any]) -> list[str]:
    return [
        str(m.additional_kwargs[NESTED_INSTRUCTIONS_KEY])
        for m in messages
        if isinstance(m, HumanMessage) and NESTED_INSTRUCTIONS_KEY in m.additional_kwargs
    ]


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "AGENTS.md").write_text("root rules\n", encoding="utf-8")
    (tmp_path / "pkg" / "api").mkdir(parents=True)
    (tmp_path / "pkg" / "AGENTS.md").write_text("pkg rules\n", encoding="utf-8")
    (tmp_path / "pkg" / "api" / "AGENTS.md").write_text("api rules\n", encoding="utf-8")
    (tmp_path / "pkg" / "api" / "AGENTS.override.md").write_text("api override\n", encoding="utf-8")
    (tmp_path / "pkg" / "api" / "handlers.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "pkg" / "api" / "models.py").write_text("y = 2\n", encoding="utf-8")
    (tmp_path / "top.py").write_text("z = 3\n", encoding="utf-8")
    return tmp_path


def test_directories_below_the_start_down_to_the_file(project: Path) -> None:
    assert nested_agents_directories("pkg/api/handlers.py", project) == [
        project / "pkg",
        project / "pkg" / "api",
    ]
    assert nested_agents_directories(project / "top.py", project) == []
    assert nested_agents_directories("../elsewhere/x.py", project) == []
    assert nested_agents_directories("/etc/hostname", project) == []


def test_override_wins_and_links_are_refused(project: Path, tmp_path: Path) -> None:
    assert read_nested_agents(project / "pkg" / "api", project) == (
        project / "pkg" / "api" / "AGENTS.override.md",
        "api override\n",
    )
    linked = project / "linked"
    linked.mkdir()
    outside = tmp_path.parent / f"{tmp_path.name}-outside.md"
    outside.write_text("outside rules\n", encoding="utf-8")
    os.symlink(outside, linked / "AGENTS.md")
    assert read_nested_agents(linked, project) is None


def test_long_files_are_cut(project: Path) -> None:
    big = project / "big"
    big.mkdir()
    (big / "AGENTS.md").write_text("b" * 40_000, encoding="utf-8")

    _path, text = read_nested_agents(big, project)

    assert len(text.encode("utf-8")) < 33_000
    assert "truncated" in text


@pytest.mark.asyncio
async def test_reading_a_file_attaches_the_instructions_of_its_directories_once(
    project: Path,
) -> None:
    # Absolute paths: without a permission checker ReadFile has no execution
    # context, so a relative path would resolve against the process directory.
    model = _Script(
        _read(str(project / "pkg" / "api" / "handlers.py"), "r1"),
        _read(str(project / "pkg" / "api" / "models.py"), "r2"),
        AIMessage(content="done"),
    )
    registry = ToolRegistry()
    registry.register(ReadFile())
    agent = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="nested",
        work_dir=str(project),
        completion_check="off",
    )
    conversation = ConversationManager()
    conversation.add_user_message("look at the api")

    async for _event in agent.run(conversation):
        pass

    first, second, third = model.calls
    assert _nested(first) == []
    assert _nested(second) == [str(project / "pkg"), str(project / "pkg" / "api")]
    texts = [str(m.content) for m in second if isinstance(m, HumanMessage)]
    assert any("pkg rules" in text for text in texts)
    assert any("api override" in text for text in texts)
    assert not any("api rules" in text for text in texts)
    assert not any("root rules" in str(m.content) for m in second if NESTED_INSTRUCTIONS_KEY in getattr(m, "additional_kwargs", {}))
    # Already in the history: the second read in the same directory adds nothing.
    assert _nested(third) == _nested(second)
    await agent.close()


@pytest.mark.asyncio
async def test_a_failed_read_attaches_nothing(project: Path) -> None:
    model = _Script(_read(str(project / "pkg" / "api" / "missing.py"), "r1"), AIMessage(content="done"))
    registry = ToolRegistry()
    registry.register(ReadFile())
    agent = LangChainRuntimeAgent(
        model=model,
        registry=registry,
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        session_id="nested-missing",
        work_dir=str(project),
        completion_check="off",
    )
    conversation = ConversationManager()
    conversation.add_user_message("look")

    async for _event in agent.run(conversation):
        pass

    assert _nested(model.calls[-1]) == []
    await agent.close()


def test_instructions_summarized_away_are_attached_again(project: Path) -> None:
    from langchain_core.messages import ToolMessage

    agent = LangChainRuntimeAgent(
        model=_Script(AIMessage(content="done")),
        registry=ToolRegistry(),
        protocol="anthropic",
        checkpointer=InMemorySaver(),
        work_dir=str(project),
        completion_check="off",
    )
    target = str(project / "pkg" / "handlers.py")
    read = [
        _read(target, "r1"),
        ToolMessage(content="1\tx = 1", tool_call_id="r1", name="ReadFile"),
    ]

    attached = agent._nested_instruction_messages(read)
    assert _nested(attached) == [str(project / "pkg")]
    # Still in the history: nothing new.
    assert agent._nested_instruction_messages([*read, *attached]) == []
    # A compaction kept the read but summarized the instructions away.
    summary = HumanMessage("Summary of the earlier conversation.")
    assert _nested(agent._nested_instruction_messages([summary, *read])) == [str(project / "pkg")]
