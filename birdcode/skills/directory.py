from __future__ import annotations

import importlib.util
import json
import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from pydantic import BaseModel

from birdcode.path_security import (
    ensure_no_link_components,
    is_link_like,
    secure_read_text,
)
from birdcode.tools import ToolRegistry
from birdcode.tools.base import Tool, ToolResult

if TYPE_CHECKING:
    from birdcode.sandbox import ProcessExecutor
    from birdcode.tools.base import ToolExecutionContext

log = logging.getLogger(__name__)


def parse_tool_json(path: Path) -> list[dict[str, Any]]:
    try:
        root = path.parent.parent if path.parent != path.parent.parent else path.parent
        raw = json.loads(secure_read_text(path, root=root))
    except (OSError, json.JSONDecodeError) as e:
        log.warning("Failed to parse tool.json at %s: %s", path, e)
        return []

    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        log.warning("tool.json at %s must be a JSON array or object", path)
        return []

    return raw


def load_tool_implementation(
    references_dir: Path, tool_name: str
) -> Callable[..., Any] | None:
    script = references_dir / f"{tool_name}.py"
    try:
        ensure_no_link_components(
            script, root=references_dir.parent, allow_missing=False
        )
    except OSError:
        return None

    module_name = f"birdcode_skill_tool_{tool_name}"
    spec = importlib.util.spec_from_file_location(module_name, script)
    if spec is None or spec.loader is None:
        log.warning("Cannot create module spec for %s", script)
        return None

    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as e:
        log.warning("Failed to load tool implementation %s: %s", script, e)
        return None

    execute_fn = getattr(module, "execute", None)
    if execute_fn is None:
        log.warning("Tool implementation %s has no 'execute' function", script)
        return None

    return execute_fn


class _DynamicParams(BaseModel):
    model_config = {"extra": "allow"}


class SkillCustomTool(Tool):


    def __init__(
        self,
        tool_name: str,
        description: str,
        schema: dict[str, Any],
        impl: Callable[..., Any] | None,
        script: Path | None = None,
        process_executor: ProcessExecutor | None = None,
    ) -> None:
        self.name = tool_name
        self.description = description
        self.params_model = _DynamicParams
        self.category = "command"
        self.is_concurrency_safe = False
        self._schema = schema
        self._impl = impl
        self._script = script
        self._process_executor = process_executor


    def get_schema(self) -> dict[str, Any]:
        input_schema = self._schema.get("parameters", self._schema.get("input_schema", {}))
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": input_schema,
        }


    async def execute(self, params: BaseModel) -> ToolResult:
        if self._script is not None:
            return ToolResult(
                output="Permission denied: skill Python requires an authorized sandbox context",
                is_error=True,
            )
        if self._impl is None:
            return ToolResult(
                output=f"Error: no implementation found for tool '{self.name}'",
                is_error=True,
            )
        try:
            kwargs = params.model_dump()
            import asyncio
            if asyncio.iscoroutinefunction(self._impl):
                result = await self._impl(**kwargs)
            else:
                result = self._impl(**kwargs)
            return ToolResult(output=str(result))
        except Exception as e:
            return ToolResult(output=f"Tool execution error: {e}", is_error=True)

    async def execute_authorized(
        self, params: BaseModel, context: ToolExecutionContext | None = None
    ) -> ToolResult:
        if self._script is None:
            return await self.execute(params)
        if self._process_executor is None or context is None or context.sandbox_policy is None:
            return ToolResult(
                output=(
                    "Permission denied: skill Python requires the authorized OS sandbox "
                    "execution boundary"
                ),
                is_error=True,
            )
        import json as json_module

        worker_path = Path(__file__).with_name("worker.py").resolve(strict=True)
        completed = await self._process_executor.run(
            (
                sys.executable,
                "-I",
                str(worker_path),
                str(self._script),
                json_module.dumps(params.model_dump(), ensure_ascii=False),
            ),
            policy=context.sandbox_policy,
            cwd=context.resolve_path("."),
            env=context.environment_dict(),
            timeout=600,
        )
        if completed.returncode != 0:
            detail = completed.stderr.decode(errors="replace").strip()
            return ToolResult(
                output=f"Tool execution error: {detail or 'sandbox worker failed'}",
                is_error=True,
            )
        try:
            payload = json_module.loads(completed.stdout.decode())
        except (UnicodeDecodeError, json_module.JSONDecodeError) as exc:
            return ToolResult(
                output=f"Tool execution error: invalid sandbox worker response: {exc}",
                is_error=True,
            )
        if not isinstance(payload, dict) or "output" not in payload:
            return ToolResult(output="Tool execution error: invalid sandbox worker response", is_error=True)
        return ToolResult(output=str(payload["output"]), is_error=bool(payload.get("is_error", False)))


def register_skill_tools(
    skill_dir: Path,
    registry: ToolRegistry,
    *,
    process_executor: ProcessExecutor | None = None,
) -> int:
    tool_json_path = skill_dir / "tool.json"
    try:
        ensure_no_link_components(
            tool_json_path, root=skill_dir.parent, allow_missing=False
        )
    except OSError:
        return 0

    schemas = parse_tool_json(tool_json_path)
    references_dir = skill_dir / "references"
    count = 0

    for schema in schemas:
        tool_name = schema.get("name", "")
        if not tool_name:
            log.warning("Skipping tool with no name in %s", tool_json_path)
            continue

        if registry.get(tool_name) is not None:
            log.debug("Tool '%s' already registered, skipping", tool_name)
            continue

        description = schema.get("description", "")
        script = references_dir / f"{tool_name}.py" if references_dir.is_dir() else None
        # Python skill code is always a child-process payload. Registration
        # must never import untrusted code into the Agent process.
        impl = None
        if not (
            references_dir.is_dir()
            and not is_link_like(references_dir)
            and script
            and script.is_file()
            and not is_link_like(script)
        ):
            log.warning("No implementation for tool '%s' in %s", tool_name, references_dir)

        tool = SkillCustomTool(
            tool_name,
            description,
            schema,
            impl,
            script=script if script and script.is_file() else None,
            process_executor=process_executor,
        )
        registry.register(tool)
        count += 1

    return count
