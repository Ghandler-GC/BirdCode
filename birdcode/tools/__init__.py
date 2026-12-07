from __future__ import annotations

from typing import TYPE_CHECKING, Any

from birdcode.tools.base import Tool

if TYPE_CHECKING:
    from birdcode.cache import FileCache
    from birdcode.file_worker import FileWorkerClient
    from birdcode.runtime.process_tasks import ProcessTaskManager
    from birdcode.sandbox import ProcessExecutor
    from birdcode.shell_analysis import ShellDialect


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._disabled: set[str] = set()
        self._discovered: set[str] = set()

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)


    def is_enabled(self, name: str) -> bool:
        return name in self._tools and name not in self._disabled

    def enable(self, name: str) -> None:
        self._disabled.discard(name)


    def disable(self, name: str) -> None:
        if name in self._tools:
            self._disabled.add(name)

    def enable_all(self) -> None:
        self._disabled.clear()


    def mark_discovered(self, name: str) -> None:
        self._discovered.add(name)

    def is_discovered(self, name: str) -> bool:
        return name in self._discovered


    def get_deferred_tool_names(self) -> list[str]:
        return [
            name
            for name, tool in self._tools.items()
            if getattr(tool, "should_defer", False)
            and name not in self._discovered
            and name not in self._disabled
        ]

    def all_deferred_tool_names(self) -> list[str]:
        """Deferred tool names, including ones already discovered."""
        return [
            name
            for name, tool in self._tools.items()
            if getattr(tool, "should_defer", False) and name not in self._disabled
        ]

    def search_deferred(
        self, query: str, max_results: int, protocol: str = "anthropic"
    ) -> list[dict[str, Any]]:
        query_lower = query.lower()
        scored: list[tuple[int, str, Tool]] = []
        for name, tool in self._tools.items():
            if not getattr(tool, "should_defer", False):
                continue
            if name in self._disabled:
                continue
            score = 0
            name_lower = name.lower()
            desc_lower = (tool.description or "").lower()
            if query_lower in name_lower:
                score += 10
            if query_lower in desc_lower:
                score += 5
            for word in query_lower.split():
                if word in name_lower:
                    score += 3
                if word in desc_lower:
                    score += 1
            if score > 0:
                scored.append((score, name, tool))
        scored.sort(key=lambda x: x[0], reverse=True)
        results: list[dict[str, Any]] = []
        for _, _name, tool in scored[:max_results]:
            base = tool.get_schema()
            if protocol in ("openai", "openai-compat"):
                results.append({
                    "type": "function",
                    "name": base["name"],
                    "description": base["description"],
                    "parameters": base["input_schema"],
                })
            else:
                results.append(base)
        return results

    def find_deferred_by_names(
        self, names: list[str], protocol: str = "anthropic"
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for name in names:
            tool = self._tools.get(name)
            if tool is None:
                continue
            if not getattr(tool, "should_defer", False):
                continue
            base = tool.get_schema()
            if protocol in ("openai", "openai-compat"):
                results.append({
                    "type": "function",
                    "name": base["name"],
                    "description": base["description"],
                    "parameters": base["input_schema"],
                })
            else:
                results.append(base)
        return results

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())


    def get_all_schemas(self, protocol: str = "anthropic") -> list[dict[str, Any]]:
        schemas: list[dict[str, Any]] = []
        for name, tool in self._tools.items():
            if name in self._disabled:
                continue
            if getattr(tool, "should_defer", False) and name not in self._discovered:
                continue
            base = tool.get_schema()
            if protocol in ("openai", "openai-compat"):
                schemas.append({
                    "type": "function",
                    "name": base["name"],
                    "description": base["description"],
                    "parameters": base["input_schema"],
                })
            else:
                schemas.append(base)
        return schemas


def create_default_registry(
    file_cache: FileCache | None = None,
    file_history: Any = None,
    shell_dialect: ShellDialect | str | None = None,
    process_executor: ProcessExecutor | None = None,
    file_worker: FileWorkerClient | None = None,
    process_task_manager: ProcessTaskManager | None = None,
) -> ToolRegistry:
    from birdcode.tools.bash import Bash
    from birdcode.tools.edit_file import EditFile
    from birdcode.tools.file_state_cache import FileStateCache
    from birdcode.tools.glob import Glob
    from birdcode.tools.grep import Grep
    from birdcode.tools.read_file import ReadFile
    from birdcode.tools.write_file import WriteFile
    from birdcode.tools.process import ProcessList, ProcessOutput, ProcessStop

    file_state_cache = FileStateCache()

    registry = ToolRegistry()
    registry.register(ReadFile(file_cache=file_cache, file_state_cache=file_state_cache, file_worker=file_worker))
    registry.register(WriteFile(file_cache=file_cache, file_history=file_history, file_state_cache=file_state_cache, file_worker=file_worker))
    registry.register(EditFile(file_cache=file_cache, file_history=file_history, file_state_cache=file_state_cache, file_worker=file_worker))
    bash = Bash(
        shell_dialect,
        process_executor=process_executor,
        process_task_manager=process_task_manager,
    )
    registry.register(bash)
    registry.register(ProcessList(bash.process_task_manager))
    registry.register(ProcessOutput(bash.process_task_manager))
    registry.register(ProcessStop(bash.process_task_manager))
    registry.register(Glob(file_worker=file_worker))
    registry.register(Grep(file_worker=file_worker))
    return registry
