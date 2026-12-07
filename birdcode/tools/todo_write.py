"""TodoWrite: the checklist the model keeps while executing multi-step work.

Each call replaces the whole list. The list belongs to the current session and
lives in the conversation history as the tool call; the terminal shows the
rendered checklist after every update. Planning happens in plan mode; this
tool tracks execution, so it is refused while plan mode is active.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field

from birdcode.tools.base import Tool, ToolResult

MAX_TODOS = 30
_MARKS = {"pending": "☐", "in_progress": "◐", "completed": "☑"}


class TodoItem(BaseModel):
    content: str = Field(min_length=1, max_length=200, description="What this step does, in a few words.")
    status: Literal["pending", "in_progress", "completed"] = Field(
        description="pending: not started; in_progress: being worked on now; completed: done."
    )


class TodoWriteParams(BaseModel):
    todos: list[TodoItem] = Field(
        max_length=MAX_TODOS,
        description="The complete, updated list. It replaces the previous one.",
    )


class TodoWriteTool(Tool[TodoWriteParams]):
    name = "TodoWrite"
    description = (
        "Create or update the checklist for the current task. Send the whole list "
        "each time. Keep exactly one step in_progress while working, mark a step "
        "completed as soon as it is done, and add or split steps as you learn more. "
        "Use it for work with three or more distinct steps; skip it for simple "
        "tasks. Not available in plan mode."
    )
    params_model = TodoWriteParams
    # Only updates the displayed checklist; it never touches the workspace.
    category = "read"

    def __init__(self, is_plan_mode: Callable[[], bool] | None = None) -> None:
        self._is_plan_mode = is_plan_mode
        self.todos: list[TodoItem] = []

    async def execute(self, params: TodoWriteParams) -> ToolResult:
        if self._is_plan_mode is not None and self._is_plan_mode():
            return ToolResult(
                output=(
                    "TodoWrite is for tracking execution and is not available in plan "
                    "mode. Write the steps into the plan file instead."
                ),
                is_error=True,
            )
        self.todos = list(params.todos)
        done = sum(1 for item in self.todos if item.status == "completed")
        lines = [f"Todo list updated ({done}/{len(self.todos)} done):"]
        lines.extend(f"{_MARKS[item.status]} {item.content}" for item in self.todos)
        return ToolResult(output="\n".join(lines))


__all__ = ["TodoItem", "TodoWriteParams", "TodoWriteTool"]
