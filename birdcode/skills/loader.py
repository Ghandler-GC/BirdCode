from __future__ import annotations

import hashlib
import importlib.resources
import logging
from pathlib import Path

from birdcode.path_security import (
    UnsafePathError,
    absolute_path,
    ensure_no_link_components,
    is_link_like,
    secure_read_bytes,
)
from birdcode.skills.parser import (
    SkillDef,
    SkillParseError,
    parse_frontmatter,
    parse_skill_file,
)

log = logging.getLogger(__name__)

PROJECT_SKILLS_DIR = ".birdcode/skills"
USER_SKILLS_DIR = "~/.birdcode/skills"
# Directories searched in order; the first skill with a given name wins.
# ``.agents/skills`` is the location other agents (Codex, pi) also read.
PROJECT_SKILLS_DIRS = (PROJECT_SKILLS_DIR, ".agents/skills")
AGENTS_USER_SKILLS_DIR = "~/.agents/skills"


def _present_at_start(directories: tuple[Path, ...]) -> tuple[Path, ...]:
    """Drop a project ``.agents/skills`` that does not exist yet.

    ``.birdcode/`` is read-only inside the sandbox even before it exists, but
    ``.agents/skills`` is protected only once it exists when a command starts:
    a single command could create it and write a skill. One that appears
    during the session is therefore read from the next session on.
    """
    return tuple(
        directory
        for directory in directories
        if directory.parent.name != ".agents" or directory.is_dir()
    )


def project_skill_directories(project_root: str | Path) -> tuple[Path, ...]:
    """Every directory whose skills belong to the project at ``project_root``."""
    root = Path(project_root)
    return tuple(root / relative for relative in PROJECT_SKILLS_DIRS)


class SkillLoader:
    def __init__(
        self, work_dir: str, fallback_project_root: str | None = None
    ) -> None:
        self._work_dir = work_dir
        self._project_dirs = _present_at_start(project_skill_directories(work_dir))
        self._fallback_project_dirs = (
            _present_at_start(project_skill_directories(fallback_project_root))
            if fallback_project_root is not None
            and Path(fallback_project_root).resolve()
            != Path(work_dir).resolve()
            else ()
        )
        self._user_dirs = tuple(
            Path(relative).expanduser()
            for relative in (USER_SKILLS_DIR, AGENTS_USER_SKILLS_DIR)
        )
        self._skills: dict[str, SkillDef] = {}
        self._cache: dict[str, SkillDef] = {}
        self._path_cache: dict[Path, SkillDef] = {}
        self._source_versions: frozenset[tuple[Path, str]] = frozenset()

    @staticmethod
    def _version(path: Path, root: Path) -> tuple[Path, str]:
        normalized = absolute_path(path)
        try:
            digest = hashlib.sha256(secure_read_bytes(path, root=root)).hexdigest()
        except OSError:
            digest = "unreadable"
        return normalized, digest

    def _security_root(self, path: Path) -> Path:
        normalized = absolute_path(path)
        for directory in (*self._project_dirs, *self._fallback_project_dirs):
            root = absolute_path(directory.parent.parent)
            if normalized.is_relative_to(root):
                return root
        return absolute_path(Path.home())

    def _source_snapshot(self) -> frozenset[tuple[Path, str]]:
        paths: set[Path] = set()
        directories = [
            *self._project_dirs,
            *self._fallback_project_dirs,
            *self._user_dirs,
        ]
        for directory in directories:
            root = self._security_root(directory)
            try:
                ensure_no_link_components(directory, root=root, allow_missing=False)
            except OSError:
                continue
            try:
                entries = list(directory.iterdir())
            except OSError:
                continue
            for entry in entries:
                if is_link_like(entry):
                    continue
                if entry.suffix == ".md":
                    paths.add(absolute_path(entry))
                elif entry.is_dir():
                    skill_md = entry / "SKILL.md"
                    if skill_md.exists() and not is_link_like(skill_md):
                        paths.add(absolute_path(skill_md))
        return frozenset(self._version(path, self._security_root(path)) for path in paths)

    def _refresh_if_sources_changed(self) -> None:
        if self._source_snapshot() != self._source_versions:
            self.load_all()

    def load_all(self) -> dict[str, SkillDef]:
        seen: dict[str, SkillDef] = {}
        for directory in (*self._project_dirs, *self._fallback_project_dirs):
            for skill in self._scan_directory(directory, "project"):
                seen.setdefault(skill.name, skill)
        for directory in self._user_dirs:
            for skill in self._scan_directory(directory, "user"):
                seen.setdefault(skill.name, skill)
        for skill in self._load_builtins():
            seen.setdefault(skill.name, skill)
        self._skills = seen
        self._cache.update(seen)
        self._source_versions = self._source_snapshot()
        return seen

    def _scan_directory(self, path: Path, source: str) -> list[SkillDef]:
        results: list[SkillDef] = []
        root = self._security_root(path)
        try:
            ensure_no_link_components(path, root=root, allow_missing=False)
        except OSError:
            return results
        try:
            entries = sorted(path.iterdir())
        except OSError:
            return results
        for entry in entries:
            try:
                if is_link_like(entry):
                    continue
                if entry.suffix == ".md":
                    skill = parse_skill_file(entry, security_root=root)
                    skill.source_path = entry
                    self._path_cache[absolute_path(entry)] = skill
                    results.append(skill)
                elif entry.is_dir():
                    skill_md = entry / "SKILL.md"
                    if skill_md.exists() and not is_link_like(skill_md):
                        skill = parse_skill_file(skill_md, security_root=root)
                        skill.source_path = skill_md
                        skill.is_directory = True
                        self._path_cache[absolute_path(skill_md)] = skill
                        results.append(skill)
            except (SkillParseError, UnsafePathError) as error:
                log.warning("Skipping %s skill '%s': %s", source, entry.name, error)
                source_path = entry if entry.is_file() else entry / "SKILL.md"
                cached = self._path_cache.get(absolute_path(source_path))
                if cached is not None:
                    results.append(cached)
        return results

    def _load_builtins(self) -> list[SkillDef]:
        results: list[SkillDef] = []
        builtins_pkg = importlib.resources.files("birdcode.skills.builtins")
        for resource in builtins_pkg.iterdir():
            skill_md = resource / "SKILL.md" if resource.is_dir() else None
            if skill_md is None or not skill_md.is_file():
                continue
            try:
                raw = skill_md.read_text(encoding="utf-8")
                meta, body = parse_frontmatter(raw)
                from birdcode.skills.parser import _validate_meta

                _validate_meta(meta, f"builtin:{resource.name}")
                try:
                    source = Path(str(skill_md))
                except Exception:
                    source = None
                results.append(
                    SkillDef(
                        name=meta["name"],
                        description=meta["description"],
                        prompt_body=body,
                        allowed_tools=meta.get("allowedTools", []),
                        mode=meta.get("mode", "inline"),
                        model=meta.get("model"),
                        context=meta.get("context", "full"),
                        source_path=source,
                        is_directory=True,
                    )
                )
            except Exception as error:
                log.warning("Skipping builtin skill '%s': %s", resource.name, error)
        return results

    def get(self, name: str) -> SkillDef | None:
        self._refresh_if_sources_changed()
        skill = self._skills.get(name)
        if skill is None:
            self.load_all()
            skill = self._skills.get(name)
            if skill is None:
                return None

        if skill.source_path is None:
            return skill
        try:
            fresh = parse_skill_file(
                skill.source_path,
                security_root=self._security_root(skill.source_path),
            )
            fresh.is_directory = skill.is_directory
            fresh.source_path = skill.source_path
        except (SkillParseError, UnsafePathError) as error:
            log.warning(
                "Hot-reload failed for skill '%s', using cached version: %s",
                name,
                error,
            )
            return self._cache.get(name, skill)
        if fresh.name != name:
            self.load_all()
            return self._skills.get(name)
        self._skills[name] = fresh
        self._cache[name] = fresh
        self._path_cache[absolute_path(skill.source_path)] = fresh
        return fresh

    def get_catalog(self) -> list[tuple[str, str]]:
        self._refresh_if_sources_changed()
        return [(skill.name, skill.description) for skill in self._skills.values()]

    def reload(self) -> dict[str, SkillDef]:
        return self.load_all()

    def get_source_label(self, name: str) -> str:
        skill = self._skills.get(name)
        if skill is None:
            return "unknown"
        if skill.source_path is None:
            return "builtin"
        source_path = absolute_path(skill.source_path)
        for directory in (*self._project_dirs, *self._fallback_project_dirs):
            if source_path.is_relative_to(absolute_path(directory)):
                return "project"
        for directory in self._user_dirs:
            if source_path.is_relative_to(absolute_path(directory)):
                return "user"
        return "builtin"
