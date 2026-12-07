from __future__ import annotations

import hashlib
import importlib.resources
import logging
from pathlib import Path

from birdcode.agents.parser import AgentDef, AgentParseError, parse_agent_file
from birdcode.path_security import (
    UnsafePathError,
    absolute_path,
    ensure_no_link_components,
    is_link_like,
    secure_read_bytes,
)

log = logging.getLogger(__name__)

PROJECT_AGENTS_DIR = ".birdcode/agents"
USER_AGENTS_DIR = "~/.birdcode/agents"


class AgentLoader:
    def __init__(
        self,
        work_dir: str,
        enable_verification: bool = False,
        fallback_project_root: str | None = None,
    ) -> None:
        self._work_dir = work_dir
        self._enable_verification = enable_verification
        self._project_dir = Path(work_dir) / PROJECT_AGENTS_DIR
        self._fallback_project_dir = (
            Path(fallback_project_root) / PROJECT_AGENTS_DIR
            if fallback_project_root is not None
            and Path(fallback_project_root).resolve()
            != Path(work_dir).resolve()
            else None
        )
        self._user_dir = Path(USER_AGENTS_DIR).expanduser()
        self._agents: dict[str, AgentDef] = {}
        self._cache: dict[str, AgentDef] = {}
        self._path_cache: dict[Path, AgentDef] = {}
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
        for directory in (self._project_dir, self._fallback_project_dir):
            if directory is None:
                continue
            root = absolute_path(directory.parent.parent)
            if normalized.is_relative_to(root):
                return root
        return absolute_path(Path.home())

    def _source_snapshot(self) -> frozenset[tuple[Path, str]]:
        paths: set[Path] = set()
        directories = [self._project_dir]
        if self._fallback_project_dir is not None:
            directories.append(self._fallback_project_dir)
        directories.append(self._user_dir)
        for directory in directories:
            root = self._security_root(directory)
            try:
                ensure_no_link_components(directory, root=root, allow_missing=False)
            except OSError:
                continue
            try:
                paths.update(
                    absolute_path(entry)
                    for entry in directory.iterdir()
                    if entry.suffix == ".md" and not is_link_like(entry)
                )
            except OSError:
                continue
        return frozenset(self._version(path, self._security_root(path)) for path in paths)

    def _refresh_if_sources_changed(self) -> None:
        if self._source_snapshot() != self._source_versions:
            self.load_all()

    def _scan_directory(self, path: Path, source: str) -> list[AgentDef]:
        results: list[AgentDef] = []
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
            if entry.suffix != ".md" or is_link_like(entry):
                continue
            try:
                agent = parse_agent_file(entry, security_root=root)
                agent.source = source
                agent.file_path = entry
                self._path_cache[absolute_path(entry)] = agent
                results.append(agent)
            except (AgentParseError, UnsafePathError) as error:
                log.warning("Skipping agent file %s: %s", entry, error)
                cached = self._path_cache.get(absolute_path(entry))
                if cached is not None:
                    results.append(cached)
        return results

    def _load_builtins(self) -> list[AgentDef]:
        results: list[AgentDef] = []
        try:
            builtins_pkg = importlib.resources.files("birdcode.agents.builtins")
        except (ModuleNotFoundError, TypeError):
            log.warning("Could not load built-in agents package")
            return results
        for item in builtins_pkg.iterdir():
            if not item.name.endswith(".md"):
                continue
            try:
                raw = item.read_text(encoding="utf-8")
                from birdcode.agents.parser import (
                    _validate_agent_meta,
                    parse_frontmatter,
                )

                meta, body = parse_frontmatter(raw)
                _validate_agent_meta(meta, item.name)
                agent = AgentDef(
                    agent_type=meta["name"],
                    when_to_use=meta["description"],
                    system_prompt=body,
                    tools=meta.get("tools", []),
                    disallowed_tools=meta.get("disallowedTools", []),
                    model=str(meta.get("model", "inherit")),
                    max_turns=meta.get("maxTurns"),
                    permission_mode=str(meta.get("permissionMode", "default")),
                    background=bool(meta.get("background", False)),
                    file_path=None,
                    source="builtin",
                )
                if agent.agent_type == "Verification" and not self._enable_verification:
                    continue
                results.append(agent)
            except Exception as error:
                log.warning("Skipping built-in agent %s: %s", item.name, error)
        return results

    def load_all(self) -> dict[str, AgentDef]:
        seen: dict[str, AgentDef] = {}
        for agent in self._scan_directory(self._project_dir, "project"):
            seen.setdefault(agent.agent_type, agent)
        if self._fallback_project_dir is not None:
            for agent in self._scan_directory(
                self._fallback_project_dir, "project"
            ):
                seen.setdefault(agent.agent_type, agent)
        for agent in self._scan_directory(self._user_dir, "user"):
            seen.setdefault(agent.agent_type, agent)
        for agent in self._load_builtins():
            seen.setdefault(agent.agent_type, agent)
        self._agents = seen
        self._cache.update(seen)
        self._source_versions = self._source_snapshot()
        return seen

    def get(self, agent_type: str) -> AgentDef | None:
        self._refresh_if_sources_changed()
        cached = self._agents.get(agent_type)
        if cached is None:
            self.load_all()
            cached = self._agents.get(agent_type)
            if cached is None:
                return None
        if cached.file_path is None:
            return cached
        try:
            reloaded = parse_agent_file(
                cached.file_path,
                security_root=self._security_root(cached.file_path),
            )
            reloaded.source = cached.source
            reloaded.file_path = cached.file_path
        except (AgentParseError, UnsafePathError) as error:
            log.warning("Hot reload failed for %s, using cached: %s", agent_type, error)
            return self._cache.get(agent_type, cached)
        if reloaded.agent_type != agent_type:
            self.load_all()
            return self._agents.get(agent_type)
        self._agents[agent_type] = reloaded
        self._cache[agent_type] = reloaded
        self._path_cache[absolute_path(cached.file_path)] = reloaded
        return reloaded

    def list_agents(self) -> list[tuple[str, str]]:
        self._refresh_if_sources_changed()
        return [(agent.agent_type, agent.when_to_use) for agent in self._agents.values()]

    def register_plugin_source(self, path: Path) -> None:
        pass
