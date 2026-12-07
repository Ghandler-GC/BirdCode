from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from birdcode.path_security import ensure_no_link_components, is_link_like, secure_read_bytes
from birdcode.tools.base import Tool, ToolResult
from birdcode.tools.read_file import format_lines

if TYPE_CHECKING:
    from birdcode.runtime.agent_protocol import RuntimeAgent
    from birdcode.skills.loader import SkillLoader


MAX_SKILL_FILE_BYTES = 2 * 1024 * 1024
MAX_LISTED_FILES = 50
_SKIPPED_DIRS = {"__pycache__", ".git"}


class LoadSkillParams(BaseModel):
    name: str = Field(description="The name of the skill to load")
    file: str = Field(
        default="",
        description=(
            "Optional: a file inside the skill's directory, as a relative path from "
            "the list shown when the skill loads (e.g. 'references/api.md'). Returns "
            "the file's text instead of loading the skill."
        ),
    )
    offset: int = Field(
        default=0, ge=0, description="With file: line offset to start reading from (0-based)"
    )


def _skill_directory(skill: Any) -> Path | None:
    source = getattr(skill, "source_path", None)
    if not getattr(skill, "is_directory", False) or source is None:
        return None
    return Path(os.path.abspath(Path(source).parent))


def _target(directory: Path, file: str) -> Path:
    # Lexical: ".." and absolute paths are kept visible, links are not followed.
    return Path(os.path.normpath(os.path.join(directory, file)))


def _inside(directory: Path, target: Path) -> bool:
    """Whether ``target`` is a file path below ``directory`` with no link on the way."""
    if target == directory or not target.is_relative_to(directory):
        return False
    try:
        ensure_no_link_components(target, root=directory, allow_missing=False)
    except OSError:
        return False
    return True


class LoadSkill(Tool[LoadSkillParams]):
    name = "LoadSkill"
    description = (
        "Load and activate a skill's text SOP by name. Loading a directory skill "
        "lists its other files; pass file= to read one of them. "
        "This action never imports Python or registers executable tools."
    )
    params_model = LoadSkillParams
    category = "read"
    is_concurrency_safe = False
    is_system_tool = True


    def __init__(self) -> None:
        self._loader: SkillLoader | None = None
        self._agent: RuntimeAgent | None = None


    def set_loader(self, loader: SkillLoader) -> None:
        self._loader = loader

    def set_agent(self, agent: RuntimeAgent) -> None:
        self._agent = agent


    async def execute(self, params: BaseModel) -> ToolResult:
        assert isinstance(params, LoadSkillParams)

        if self._loader is None or self._agent is None:
            return ToolResult(
                output="Error: LoadSkill not properly initialized",
                is_error=True,
            )

        skill = self._loader.get(params.name)
        if skill is None:
            available = ", ".join(n for n, _ in self._loader.get_catalog())
            return ToolResult(
                output=f"Error: unknown skill '{params.name}'. Available skills: {available}",
                is_error=True,
            )

        if params.file.strip():
            return self._read_file(skill, params)

        self._agent.activate_skill(skill.name, skill.prompt_body)

        output = (
            f"Skill '{skill.name}' loaded. Its instructions follow in the "
            "next message."
        )
        files = self._list_files(skill)
        if files:
            output += (
                f"\nFiles in this skill (read one with LoadSkill(name=\"{skill.name}\", "
                'file="<path>")):\n' + "\n".join(files)
            )
        return ToolResult(output=output)

    def read_resources(self, arguments: dict[str, Any]) -> list[tuple[str, bool]]:
        """The file a call reads, and whether it lies inside the skill's
        directory without links; the permission checker authorizes it."""
        file = arguments.get("file")
        if not isinstance(file, str) or not file.strip() or self._loader is None:
            return []
        skill = self._loader.get(str(arguments.get("name", "")))
        directory = _skill_directory(skill) if skill is not None else None
        if directory is None:
            return []
        target = _target(directory, file)
        return [(str(target), _inside(directory, target))]

    def _read_file(self, skill: Any, params: LoadSkillParams) -> ToolResult:
        directory = _skill_directory(skill)
        if directory is None:
            return ToolResult(
                output=f"Error: skill '{skill.name}' has no directory of files",
                is_error=True,
            )
        target = _target(directory, params.file)
        if not _inside(directory, target):
            return ToolResult(
                output=(
                    "Error: file must be a path inside the skill's directory, "
                    "without symbolic links"
                ),
                is_error=True,
            )
        try:
            data = secure_read_bytes(target, root=directory, max_bytes=MAX_SKILL_FILE_BYTES)
        except FileNotFoundError:
            return ToolResult(output=f"Error: file not found: {params.file}", is_error=True)
        except OSError as error:
            return ToolResult(output=f"Error reading file: {error}", is_error=True)
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = None
        if text is None or "\x00" in text:
            return ToolResult(
                output=f"Error: {params.file} is not a UTF-8 text file", is_error=True
            )
        return ToolResult(output=format_lines(text.splitlines(), params.offset, 2000))

    @staticmethod
    def _list_files(skill: Any) -> list[str]:
        directory = _skill_directory(skill)
        if directory is None:
            return []
        files: list[str] = []
        for root, dirs, names in os.walk(directory, followlinks=False):
            dirs[:] = sorted(
                d for d in dirs
                if d not in _SKIPPED_DIRS and not is_link_like(Path(root) / d)
            )
            for name in sorted(names):
                path = Path(root) / name
                if is_link_like(path):
                    continue
                relative = path.relative_to(directory).as_posix()
                if relative != "SKILL.md":
                    files.append(relative)
        if len(files) > MAX_LISTED_FILES:
            extra = len(files) - MAX_LISTED_FILES
            files = [*files[:MAX_LISTED_FILES], f"... and {extra} more"]
        return files


class LoadSkillToolsParams(BaseModel):
    name: str = Field(description="The directory skill whose Python tools to load")


class LoadSkillTools(Tool[LoadSkillToolsParams]):
    """Explicit code-loading boundary, separate from reading a skill SOP."""

    name = "LoadSkillTools"
    description = (
        "Import and register Python tools provided by a trusted directory skill. "
        "This executes project code and therefore requires command permission."
    )
    params_model = LoadSkillToolsParams
    category = "command"
    is_concurrency_safe = False
    is_system_tool = True

    def __init__(
        self,
        *,
        project_root: str | Path | None = None,
        trust_store: Any = None,
        process_executor: Any = None,
    ) -> None:
        self._loader: SkillLoader | None = None
        self._agent: RuntimeAgent | None = None
        self._project_root = (
            Path(project_root).expanduser().resolve() if project_root is not None else None
        )
        self._trust_store = trust_store
        self._process_executor = process_executor

    def set_loader(self, loader: SkillLoader) -> None:
        self._loader = loader

    def set_agent(self, agent: RuntimeAgent) -> None:
        self._agent = agent

    async def execute(self, params: BaseModel) -> ToolResult:
        assert isinstance(params, LoadSkillToolsParams)
        if self._loader is None or self._agent is None:
            return ToolResult(
                output="Error: LoadSkillTools not properly initialized",
                is_error=True,
            )

        skill = self._loader.get(params.name)
        if skill is None:
            return ToolResult(output=f"Error: unknown skill '{params.name}'", is_error=True)
        if not skill.is_directory or skill.source_path is None:
            return ToolResult(
                output=f"Skill '{skill.name}' does not provide executable tools.",
                is_error=True,
            )

        is_project_skill = False
        if self._project_root is not None:
            from birdcode.skills.loader import project_skill_directories

            source = skill.source_path.resolve()
            is_project_skill = any(
                source.is_relative_to(directory.resolve())
                for directory in project_skill_directories(self._project_root)
            )

        from birdcode.skills.directory import register_skill_tools

        if is_project_skill and self._process_executor is None:
            return ToolResult(
                output=(
                    "Permission denied: project skill Python cannot be loaded because "
                    "the authorized OS sandbox execution boundary is unavailable"
                ),
                is_error=True,
            )

        count = register_skill_tools(
            skill.source_path.parent,
            self._agent.registry,
            process_executor=self._process_executor,
        )
        return ToolResult(
            output=f"{count} specialized tool(s) registered for skill '{skill.name}'."
        )
