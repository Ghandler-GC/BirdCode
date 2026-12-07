from __future__ import annotations

import importlib
import inspect
import pkgutil
from collections.abc import Iterator
from typing import Any

import birdcode.tools as tools_package
from birdcode.tools.base import Tool


def _iter_schema_properties(
    node: Any, path: str = ""
) -> Iterator[tuple[str, dict[str, Any]]]:
    if isinstance(node, dict):
        properties = node.get("properties")
        if isinstance(properties, dict):
            for field_name, field_schema in properties.items():
                field_path = f"{path}.{field_name}" if path else field_name
                yield field_path, field_schema
                yield from _iter_schema_properties(field_schema, field_path)

        for key, value in node.items():
            if key != "properties":
                child_path = f"{path}.{key}" if path else key
                yield from _iter_schema_properties(value, child_path)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _iter_schema_properties(value, f"{path}[{index}]")


def test_schema_property_walker_includes_inline_nested_objects():
    schema = {
        "type": "object",
        "properties": {
            "outer": {
                "type": "object",
                "description": "Outer object",
                "properties": {"inner": {"type": "string"}},
            }
        },
    }

    paths = [path for path, _ in _iter_schema_properties(schema)]

    assert paths == ["outer", "outer.inner"]


def test_all_builtin_tool_schema_properties_have_descriptions():
    missing: list[str] = []
    tool_count = 0

    for module_info in pkgutil.walk_packages(
        tools_package.__path__, tools_package.__name__ + "."
    ):
        module = importlib.import_module(module_info.name)
        for _, tool_class in inspect.getmembers(module, inspect.isclass):
            if tool_class.__module__ != module.__name__:
                continue
            if tool_class is Tool or not issubclass(tool_class, Tool):
                continue

            tool_count += 1
            schema = tool_class.params_model.model_json_schema()
            for field_path, field_schema in _iter_schema_properties(schema):
                if not str(field_schema.get("description", "")).strip():
                    missing.append(
                        f"{module.__name__}.{tool_class.__name__}.{field_path}"
                    )

    assert tool_count > 0
    assert missing == [], "Missing tool schema descriptions:\n" + "\n".join(missing)
