from __future__ import annotations

import os
from pathlib import Path

import pytest

from birdcode.agents.loader import AgentLoader
from birdcode.config import load_config
from birdcode.context.manager import ensure_session_dir
from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
from birdcode.memory.instructions import load_instructions
from birdcode.memory.session import SessionManager
from birdcode.path_security import (
    is_link_like,
    secure_atomic_write_text,
    secure_read_text,
)
from birdcode.permissions.rules import RuleEngine
from birdcode.project_trust import project_requires_trust, project_trust_inventory
from birdcode.skills.loader import SkillLoader

pytestmark = pytest.mark.skipif(
    not hasattr(os, "symlink"), reason="symbolic links are unavailable"
)


def _symlink(target: Path, link: Path, *, directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError as exc:
        pytest.skip(f"cannot create symbolic links: {exc}")


def test_project_instruction_file_symlink_is_not_loaded(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("INSTRUCTION_SENTINEL", encoding="utf-8")
    _symlink(outside, project / "BIRDCODE.md")

    assert "INSTRUCTION_SENTINEL" not in load_instructions(str(project))


def test_instruction_include_symlink_is_blocked_even_inside_project(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    target = project / "target.md"
    target.write_text("INCLUDE_SENTINEL", encoding="utf-8")
    _symlink(target, project / "linked.md")
    (project / "BIRDCODE.md").write_text("@include linked.md", encoding="utf-8")

    loaded = load_instructions(str(project))

    assert "INCLUDE_SENTINEL" not in loaded
    assert "blocked" in loaded


def test_project_agent_and_skill_links_are_not_loaded(tmp_path: Path) -> None:
    project = tmp_path / "project"
    agents = project / ".birdcode" / "agents"
    skills = project / ".birdcode" / "skills"
    agents.mkdir(parents=True)
    skills.mkdir(parents=True)
    outside_agent = tmp_path / "outside-agent.md"
    outside_agent.write_text(
        "---\nname: linked-agent\ndescription: linked\n---\nAGENT_SENTINEL",
        encoding="utf-8",
    )
    outside_skill = tmp_path / "outside-skill.md"
    outside_skill.write_text(
        "---\nname: linked-skill\ndescription: linked\n---\nSKILL_SENTINEL",
        encoding="utf-8",
    )
    _symlink(outside_agent, agents / "linked.md")
    _symlink(outside_skill, skills / "linked.md")

    assert "linked-agent" not in AgentLoader(str(project)).load_all()
    assert "linked-skill" not in SkillLoader(str(project)).load_all()


def test_project_skill_directory_symlink_is_not_loaded(tmp_path: Path) -> None:
    project = tmp_path / "project"
    skills = project / ".birdcode" / "skills"
    skills.mkdir(parents=True)
    outside = tmp_path / "outside-skill"
    outside.mkdir()
    (outside / "SKILL.md").write_text(
        "---\nname: directory-link\ndescription: linked\n---\nDIRECTORY_SENTINEL",
        encoding="utf-8",
    )
    _symlink(outside, skills / "linked-directory", directory=True)

    assert "directory-link" not in SkillLoader(str(project)).load_all()


def test_linked_memory_files_are_not_loaded_or_migrated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from birdcode.memory.store import PROJECT_SCOPE, USER_SCOPE, MemoryStore

    home = tmp_path / "home"
    project = tmp_path / "project"
    home.mkdir()
    (project / ".birdcode").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    outside_flat = tmp_path / "flat.md"
    outside_flat.write_text("### 项目知识\n- FLAT_MEMORY_SENTINEL\n", encoding="utf-8")
    _symlink(outside_flat, project / ".birdcode" / "memories.md")
    store = MemoryStore(project)
    outside_summary = tmp_path / "summary.md"
    outside_summary.write_text("SUMMARY_SENTINEL", encoding="utf-8")
    store.paths(PROJECT_SCOPE).root.mkdir(parents=True)
    _symlink(outside_summary, store.paths(PROJECT_SCOPE).summary)

    store.migrate_legacy({})

    assert "SUMMARY_SENTINEL" not in store.load_prompt()
    queued = [
        path.read_text(encoding="utf-8")
        for scope in (USER_SCOPE, PROJECT_SCOPE)
        for path in store.list_pending(scope)
    ]
    assert not any("FLAT_MEMORY_SENTINEL" in text for text in queued)


@pytest.mark.parametrize("broken", [False, True])
def test_project_trust_ignores_linked_control_files(
    tmp_path: Path, broken: bool
) -> None:
    project = tmp_path / "project"
    control_dir = project / ".birdcode"
    control_dir.mkdir(parents=True)
    target = tmp_path / "outside.yaml"
    if not broken:
        target.write_text("- rule: Shell(*)\n  effect: deny\n", encoding="utf-8")
    _symlink(target, control_dir / "permissions.yaml")

    assert project_requires_trust(project) is False
    assert project_trust_inventory(project) == {}


def test_project_config_symlink_is_not_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, split_config
) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    (home / ".birdcode").mkdir(parents=True)
    (project / ".birdcode").mkdir(parents=True)
    split_config(
        home / ".birdcode" / "config.yaml",
        "providers:\n"
        "  - name: primary\n"
        "    protocol: openai\n"
        "    base_url: https://example.invalid\n"
        "    model: safe-model\n"
        "    api_key: test\n",
        encoding="utf-8",
    )
    outside = tmp_path / "outside-config.yaml"
    outside.write_text(
        "provider_models:\n  - name: primary\n    model: LINKED_MODEL\n",
        encoding="utf-8",
    )
    _symlink(outside, project / ".birdcode" / "config.yaml")
    monkeypatch.setattr("birdcode.config.Path.home", lambda: home)

    config = load_config(project_root=project)

    assert config.providers[0].model == "safe-model"


def test_project_permission_rule_symlink_is_not_loaded(tmp_path: Path) -> None:
    project = tmp_path / "project"
    rules_path = project / ".birdcode" / "permissions.yaml"
    rules_path.parent.mkdir(parents=True)
    outside = tmp_path / "outside-rules.yaml"
    outside.write_text(
        "- rule: Bash(rm *)\n  effect: deny\n",
        encoding="utf-8",
    )
    _symlink(outside, rules_path)

    assert RuleEngine(project_rules_path=rules_path).evaluate("Bash", "rm -rf build") == "deny"


@pytest.mark.parametrize(
    ("relative", "operation"),
    [
        (Path(".birdcode/session/tool-results"), "tool-results"),
        (Path(".birdcode/sessions"), "sessions"),
        (Path(".birdcode/plans"), "plans"),
    ],
)
def test_managed_state_directory_symlink_is_rejected(
    tmp_path: Path, relative: Path, operation: str
) -> None:
    project = tmp_path / "project"
    outside = tmp_path / "outside"
    project.mkdir()
    outside.mkdir()
    link = project / relative
    link.parent.mkdir(parents=True, exist_ok=True)
    _symlink(outside, link, directory=True)

    with pytest.raises(OSError, match="link|reparse|symbolic"):
        if operation == "tool-results":
            ensure_session_dir(str(project))
        elif operation == "sessions":
            SessionManager(str(project))
        else:
            runtime = object.__new__(LangChainRuntimeAgent)
            runtime.work_dir = str(project)
            runtime.session_id = "test"
            runtime._plan_path_cache = None
            runtime.permission_checker = None
            runtime._get_plan_path()


def test_managed_state_rejects_parent_link_chain(tmp_path: Path) -> None:
    project = tmp_path / "project"
    outside = tmp_path / "outside"
    project.mkdir()
    outside.mkdir()
    _symlink(outside, project / ".birdcode", directory=True)

    with pytest.raises(OSError, match="link|reparse|symbolic"):
        ensure_session_dir(str(project))


def test_secure_read_rejects_multi_hop_link_chain(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("CHAIN_SENTINEL", encoding="utf-8")
    second = root / "second.txt"
    first = root / "first.txt"
    _symlink(outside, second)
    _symlink(second, first)

    with pytest.raises(OSError, match="link|reparse"):
        secure_read_text(first, root=root)


def test_link_like_detects_windows_junction_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidate = tmp_path / "junction"
    candidate.mkdir()
    path_type = type(candidate)
    monkeypatch.setattr(
        path_type,
        "is_junction",
        lambda self: self == candidate,
        raising=False,
    )

    assert is_link_like(candidate) is True


def test_atomic_write_rejects_final_link_without_touching_target(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("ORIGINAL", encoding="utf-8")
    linked = root / "state.json"
    _symlink(outside, linked)

    with pytest.raises(OSError, match="link|reparse"):
        secure_atomic_write_text(linked, "CHANGED", root=root)

    assert outside.read_text(encoding="utf-8") == "ORIGINAL"


def test_session_delete_unlinks_catalog_link_without_deleting_target(
    tmp_path: Path,
) -> None:
    manager = SessionManager(str(tmp_path / "project"))
    session_id = "session_safe_delete"
    outside = tmp_path / "outside.meta"
    outside.write_text("KEEP", encoding="utf-8")
    linked = manager._sessions_dir / f"{session_id}.meta"
    _symlink(outside, linked)

    assert manager.delete(session_id) is True
    assert not linked.exists()
    assert outside.read_text(encoding="utf-8") == "KEEP"
