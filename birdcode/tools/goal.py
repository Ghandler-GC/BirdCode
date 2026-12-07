from __future__ import annotations

from typing import Callable, Literal
from pydantic import BaseModel, Field

from birdcode.runtime.goal import GoalStore
from birdcode.runtime.turn_evidence import current_turn_evidence
from birdcode.tools.base import Tool, ToolResult


class GoalGetParams(BaseModel):
    pass


class GoalUpdateParams(BaseModel):
    status: Literal["progress", "blocked", "completed"] = Field(
        description="Report concrete progress, report the same blocker for this round, or request evidence-checked completion.")
    detail: str = Field(min_length=1, description="Concrete progress, blocker, or completion checks.")


class GoalGetTool(Tool[GoalGetParams]):
    name = "GoalGet"
    description = "Read the user's persistent session goal and its status."
    params_model = GoalGetParams
    category = "read"
    is_concurrency_safe = True

    def __init__(self, store: GoalStore | Callable[[], GoalStore]):
        self._store = store

    @property
    def store(self) -> GoalStore:
        return self._store() if callable(self._store) else self._store

    async def execute(self, params: BaseModel) -> ToolResult:
        return ToolResult(self.store.describe())


class GoalUpdateTool(Tool[GoalUpdateParams]):
    name = "GoalUpdate"
    description = ("Report this round's concrete progress or blocker, or request completion. "
                   "Completion needs runtime evidence and is rechecked at turn end. "
                   "The same blocker must persist for three consecutive rounds to stop. "
                   "Only the user may create, pause, resume or clear a goal.")
    params_model = GoalUpdateParams
    category = "command"
    is_concurrency_safe = False

    def __init__(self, store: GoalStore | Callable[[], GoalStore]):
        self._store = store

    @property
    def store(self) -> GoalStore:
        return self._store() if callable(self._store) else self._store

    async def execute(self, params: GoalUpdateParams) -> ToolResult:
        if not self.store.should_continue:
            return ToolResult("目标不在进行中，请等待用户设置或恢复。", is_error=True)
        try:
            if params.status == "completed":
                recorder = current_turn_evidence.get()
                self.store.request_complete(await recorder.current() if recorder else None)
                return ToolResult("完成请求已记录；本轮结束时将再次核对证据。")
            if params.status == "blocked":
                self.store.report_blocker(params.detail)
            else:
                self.store.report_progress(params.detail)
            return ToolResult("本轮报告已记录；状态将在本轮结束时更新。")
        except ValueError as error:
            return ToolResult(str(error), is_error=True)
