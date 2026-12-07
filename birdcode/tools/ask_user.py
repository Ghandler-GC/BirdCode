from __future__ import annotations

from pydantic import BaseModel, Field

from birdcode.tools.base import Tool, ToolCategory, ToolResult


class QuestionItem(BaseModel):
    type: str = Field(description="Question type: text, radio, select, checkbox")
    name: str = Field(description="Question identifier")
    message: str = Field(description="Question text to display")
    options: list[str] = Field(
        default_factory=list,
        description="Options for radio/select/checkbox types",
    )


class AskUserParams(BaseModel):
    questions: list[QuestionItem] = Field(
        description="List of questions to ask the user"
    )


class AskUserTool(Tool[AskUserParams]):
    name = "AskUserQuestion"
    description = (
        "Ask the user one or more questions when you need a decision or "
        "information that cannot be determined from code or context. Prefer "
        "radio (single select) or checkbox (multi select) questions with 2-4 "
        "mutually exclusive options, the recommended one first and marked "
        "\"(Recommended)\"; the user can still type their own answer. Use text "
        "only when no reasonable options exist."
    )
    params_model = AskUserParams
    category: ToolCategory = "read"
    is_system_tool = True
    # Always listed: plan mode relies on asking without a ToolSearch round trip.
    should_defer = False


    async def execute(self, params: AskUserParams) -> ToolResult:
        del params
        return ToolResult(
            output=(
                "AskUserQuestion must be executed inside the LangGraph runtime "
                "so the request can be checkpointed and resumed."
            ),
            is_error=True,
        )
