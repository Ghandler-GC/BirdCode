"""Files inside a skill's directory are read through LoadSkill(file=...)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from birdcode.permissions import PermissionMode
from birdcode.permissions.checker import PermissionChecker
from birdcode.permissions.dangerous import DangerousCommandDetector
from birdcode.permissions.rules import RuleEngine
from birdcode.permissions.sandbox import PathSandbox
from birdcode.skills.loader import SkillLoader
from birdcode.tools.load_skill import LoadSkill, LoadSkillParams


class _Agent:
    def __init__(self) -> None:
        self.activated: list[tuple[str, str]] = []

    def activate_skill(self, name: str, body: str) -> None:
        self.activated.append((name, body))


def _user_skill(home_skills: Path) -> Path:
    skill = home_skills / "deploy"
    (skill / "references").mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: deploy\ndescription: Deploy\n---\nRead references/steps.md first.\n",
        encoding="utf-8",
    )
    (skill / "references" / "steps.md").write_text(
        "".join(f"step {i}\n" for i in range(1, 6)), encoding="utf-8"
    )
    (skill / "template.yaml").write_text("kind: deploy\n", encoding="utf-8")
    return skill


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    project = tmp_path / "project"
    project.mkdir()
    home_skills = tmp_path / "home" / "skills"
    skill_dir = _user_skill(home_skills)
    # User skill directories must lie under the home directory.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr("birdcode.skills.loader.USER_SKILLS_DIR", str(home_skills))
    monkeypatch.setattr("birdcode.skills.loader.AGENTS_USER_SKILLS_DIR", str(tmp_path / "none"))
    loader = SkillLoader(str(project))
    loader.load_all()
    tool = LoadSkill()
    tool.set_loader(loader)
    agent = _Agent()
    tool.set_agent(agent)  # type: ignore[arg-type]
    return project, skill_dir, tool, agent


def _checker(project: Path, mode: PermissionMode = PermissionMode.DEFAULT) -> PermissionChecker:
    return PermissionChecker(
        detector=DangerousCommandDetector(),
        sandbox=PathSandbox(str(project)),
        rule_engine=RuleEngine(),
        mode=mode,
    )


@pytest.mark.asyncio
async def test_loading_a_directory_skill_lists_its_files(setup) -> None:
    _project, _skill_dir, tool, agent = setup

    result = await tool.execute(LoadSkillParams(name="deploy"))

    assert not result.is_error
    assert agent.activated[0][0] == "deploy"
    assert "references/steps.md" in result.output and "template.yaml" in result.output
    assert "SKILL.md" not in result.output.split("Files in this skill", 1)[1]
    assert 'file="references/steps.md"' in result.output or "file=" in result.output


@pytest.mark.asyncio
async def test_reading_a_file_of_a_user_level_skill(setup) -> None:
    project, _skill_dir, tool, agent = setup
    arguments = {"name": "deploy", "file": "references/steps.md"}

    decision = _checker(project).check(tool, arguments)
    result = await tool.execute(LoadSkillParams(**arguments))

    assert decision.effect == "allow", decision.reason
    assert result.output.splitlines()[:2] == ["1\tstep 1", "2\tstep 2"]
    assert not agent.activated


@pytest.mark.asyncio
async def test_reading_a_skill_file_continues_from_an_offset(setup) -> None:
    _project, _skill_dir, tool, _agent = setup

    result = await tool.execute(
        LoadSkillParams(name="deploy", file="references/steps.md", offset=3)
    )

    assert result.output.splitlines()[0] == "4\tstep 4"


@pytest.mark.parametrize(
    "file", ["../../project/secret.txt", "/etc/hostname", "references/../../../outside.txt"]
)
@pytest.mark.asyncio
async def test_paths_leaving_the_skill_directory_are_refused(setup, file: str) -> None:
    project, skill_dir, tool, _agent = setup
    (skill_dir.parent.parent / "outside.txt").write_text("secret", encoding="utf-8")
    arguments = {"name": "deploy", "file": file}

    decision = _checker(project).check(tool, arguments)
    result = await tool.execute(LoadSkillParams(**arguments))

    assert decision.effect == "deny"
    assert result.is_error and "secret" not in result.output


@pytest.mark.asyncio
async def test_a_symlink_inside_the_skill_is_refused(setup, tmp_path: Path) -> None:
    project, skill_dir, tool, _agent = setup
    target = tmp_path / "private.txt"
    target.write_text("private", encoding="utf-8")
    os.symlink(target, skill_dir / "references" / "link.md")
    arguments = {"name": "deploy", "file": "references/link.md"}

    decision = _checker(project).check(tool, arguments)
    result = await tool.execute(LoadSkillParams(**arguments))

    assert decision.effect == "deny"
    assert result.is_error and "private" not in result.output


@pytest.mark.asyncio
async def test_a_sensitive_file_inside_the_skill_needs_approval(setup) -> None:
    project, skill_dir, tool, _agent = setup
    (skill_dir / ".env").write_text("TOKEN=1\n", encoding="utf-8")
    arguments = {"name": "deploy", "file": ".env"}

    assert _checker(project).check(tool, arguments).effect == "ask"
    assert _checker(project, PermissionMode.PLAN).check(tool, arguments).effect == "deny"


@pytest.mark.asyncio
async def test_binary_files_are_refused(setup) -> None:
    _project, skill_dir, tool, _agent = setup
    (skill_dir / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\xff\xfe")

    result = await tool.execute(LoadSkillParams(name="deploy", file="logo.png"))

    assert result.is_error and "text" in result.output


@pytest.mark.asyncio
async def test_single_file_skills_have_no_files(setup, tmp_path: Path) -> None:
    project, _skill_dir, tool, _agent = setup
    skills = project / ".birdcode" / "skills"
    skills.mkdir(parents=True)
    (skills / "flat.md").write_text("---\nname: flat\ndescription: Flat\n---\nbody\n", encoding="utf-8")

    result = await tool.execute(LoadSkillParams(name="flat", file="anything.md"))

    assert result.is_error and "no directory" in result.output


def test_other_tools_still_cannot_read_skill_directories(setup) -> None:
    from birdcode.tools.read_file import ReadFile

    project, skill_dir, _tool, _agent = setup
    target = str(skill_dir / "references" / "steps.md")

    assert _checker(project).check(ReadFile(), {"file_path": target}).effect == "deny"
