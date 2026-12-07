"""Skills added or removed during a session reach the model without changing the prefix.

The system prompt lists the Skills found at startup and stays fixed for the
session, since changing it would invalidate the provider's cache for the whole
history. A later change is appended to the conversation as one complete
replacement list before the next model call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

from birdcode.conversation import ConversationManager
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.skills.loader import SkillLoader
from birdcode.tools import ToolRegistry


class _AnsweringModel:
    """Answers every call without tools; records each request."""

    def __init__(self) -> None:
        self.requests: list[list[BaseMessage]] = []

    def bind(self, **kwargs: Any) -> _AnsweringModel:
        del kwargs
        return self

    def bind_tools(self, tools: Any, **kwargs: Any) -> _AnsweringModel:
        del tools, kwargs
        return self

    async def ainvoke(self, messages: Any, **kwargs: Any) -> AIMessage:
        del kwargs
        self.requests.append(list(messages))
        return AIMessage(content="done")


def _write_skill(project: Path, name: str, description: str | None = None) -> None:
    directory = project / ".birdcode" / "skills" / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description or name + ' skill'}\n---\n"
        f"Do {name} things.\n",
        encoding="utf-8",
    )


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    project = tmp_path / "project"
    project.mkdir()
    _write_skill(project, "alpha")
    return project


def _runtime(project: Path, model: Any = None) -> LangChainRuntimeAgent:
    """A runtime whose Skills are wired the way the runtime assembly wires them."""

    loader = SkillLoader(str(project))
    loader.load_all()
    runtime = LangChainRuntimeAgent(
        model=model or _AnsweringModel(),
        registry=ToolRegistry(),
        protocol="openai",
        work_dir=str(project),
        checkpointer=InMemorySaver(),
        session_id="skill-catalog",
    )
    runtime.set_skill_catalog_source(loader.get_catalog)
    return runtime


def _system(request: list[BaseMessage]) -> str:
    return "".join(str(m.content) for m in request if isinstance(m, SystemMessage))


def _catalog_notices(request: list[BaseMessage]) -> list[str]:
    return [
        str(m.content)
        for m in request
        if isinstance(m, HumanMessage) and "The available Skills changed" in str(m.content)
    ]


async def _turn(runtime: LangChainRuntimeAgent, conversation: ConversationManager, text: str) -> None:
    conversation.add_user_message(text)
    [event async for event in runtime.run(conversation)]


@pytest.mark.asyncio
async def test_skill_added_mid_session_is_announced_once_and_keeps_the_prefix(
    project: Path,
) -> None:
    model = _AnsweringModel()
    runtime = _runtime(project, model)
    conversation = ConversationManager()

    await _turn(runtime, conversation, "first")
    _write_skill(project, "beta")
    await _turn(runtime, conversation, "second")
    await _turn(runtime, conversation, "third")

    first, second, third = model.requests
    assert "- alpha: alpha skill" in _system(first)
    assert "beta" not in _system(first)
    # The system prompt and everything already sent stay byte for byte the same.
    assert _system(second) == _system(third) == _system(first)
    assert [m.content for m in second[: len(first)]] == [m.content for m in first]
    notices = _catalog_notices(second)
    assert len(notices) == 1
    assert "- alpha: alpha skill" in notices[0] and "- beta: beta skill" in notices[0]
    assert second[-1].content == notices[0]
    # Announced once: the next turn only carries the earlier notice along.
    assert _catalog_notices(third) == notices


def _notice_texts(messages: list[BaseMessage]) -> list[str]:
    return _catalog_notices(messages)


def test_unchanged_skills_announce_nothing(project: Path) -> None:
    runtime = _runtime(project)

    assert runtime._drain_model_notifications([]) == []


def test_body_only_edit_is_not_a_catalog_change(project: Path) -> None:
    runtime = _runtime(project)
    skill = project / ".birdcode" / "skills" / "alpha" / "SKILL.md"
    skill.write_text(skill.read_text(encoding="utf-8") + "More steps.\n", encoding="utf-8")

    assert runtime._drain_model_notifications([]) == []


def test_changed_description_and_removal_are_announced(project: Path) -> None:
    runtime = _runtime(project)

    _write_skill(project, "alpha", "renamed purpose")
    [changed] = runtime._drain_model_notifications([])
    assert "- alpha: renamed purpose" in str(changed.content)
    assert runtime._drain_model_notifications([changed]) == []

    (project / ".birdcode" / "skills" / "alpha" / "SKILL.md").unlink()
    [removed] = runtime._drain_model_notifications([changed])
    assert "alpha" not in str(removed.content)
    assert "- review:" in str(removed.content)  # built-in Skills remain
    assert runtime._drain_model_notifications([changed, removed]) == []


def test_removing_every_skill_says_none_are_available(project: Path) -> None:
    runtime = _runtime(project)
    runtime._skill_catalog_source = lambda: []

    [none] = runtime._drain_model_notifications([])

    assert "No Skills are available now" in str(none.content)
    assert runtime._drain_model_notifications([none]) == []


def test_resumed_history_is_compared_with_its_latest_notice(project: Path) -> None:
    # The session announced only "alpha"; this process started after "beta"
    # was added, so its system prompt already lists both.
    from birdcode.langgraph_runtime.skill_catalog import skill_catalog_notice

    stale = skill_catalog_notice("- alpha: alpha skill")
    _write_skill(project, "beta")
    runtime = _runtime(project)
    assert "- beta: beta skill" in runtime._skill_catalog

    [current] = runtime._drain_model_notifications([HumanMessage("hi"), stale])

    assert "- beta: beta skill" in str(current.content)


def test_notice_without_metadata_is_announced_again(project: Path) -> None:
    # Rebuilding messages from the saved conversation keeps the text only.
    from birdcode.langgraph_runtime.skill_catalog import skill_catalog_notice

    runtime = _runtime(project)
    rebuilt = HumanMessage(str(skill_catalog_notice("- old: gone").content))

    [current] = runtime._drain_model_notifications([rebuilt])

    assert "- alpha: alpha skill" in str(current.content)
    assert runtime._drain_model_notifications([rebuilt, current]) == []


def test_compaction_restates_a_list_the_summary_absorbed(project: Path) -> None:
    runtime = _runtime(project)
    _write_skill(project, "beta")
    [notice] = runtime._drain_model_notifications([])

    kept = runtime._after_compaction([HumanMessage("summary"), notice])
    absorbed = runtime._after_compaction([HumanMessage("summary")])

    assert _notice_texts(kept) == [str(notice.content)]
    assert _notice_texts(absorbed) == [str(notice.content)]


def test_unreadable_skill_list_does_not_stop_the_model_call(project: Path) -> None:
    runtime = _runtime(project)

    def broken() -> list[tuple[str, str]]:
        raise RuntimeError("disk error")

    runtime._skill_catalog_source = broken

    assert runtime._drain_model_notifications([]) == []
