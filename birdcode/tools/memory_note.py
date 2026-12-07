from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from birdcode.memory.store import (
    ITEM_MAX_CHARS,
    USER_ITEM_TYPES,
    MemoryStore,
    redact_secrets,
    utc_now,
)
from birdcode.tools.base import Tool, ToolResult


class MemoryNoteParams(BaseModel):
    scope: Literal["user", "project"] = Field(
        description=(
            "user: the user's own preferences or corrections that apply to every "
            "project; project: facts or rules for this repository only."
        )
    )
    type: Literal["preference", "feedback", "knowledge", "reference", "forget"] = Field(
        description=(
            "preference: a lasting user preference; feedback: a correction or "
            "confirmed way of working (say why); knowledge: a project fact that the "
            "code does not show; reference: where an external resource lives; "
            "forget: the user asked to forget something already remembered (say what)."
        )
    )
    content: str = Field(
        min_length=1,
        max_length=ITEM_MAX_CHARS,
        description="One self-contained sentence to remember.",
    )

    @model_validator(mode="after")
    def _user_scope_types(self) -> MemoryNoteParams:
        if self.scope == "user" and self.type not in USER_ITEM_TYPES:
            raise ValueError("user scope accepts only preference, feedback or forget")
        return self


class MemoryNote(Tool[MemoryNoteParams]):
    name = "MemoryNote"
    description = (
        "Save something to BirdCode's long-term memory. Use it only when the user "
        "explicitly asks you to remember or forget something, or corrects how you "
        "work in a way that should apply to future sessions. Do not save task progress, "
        "things readable from the code, or secrets. The note is merged into memory "
        "after this session ends and takes effect in later sessions."
    )
    params_model = MemoryNoteParams
    # Not a workspace edit: a note changes every later session, so it needs
    # confirmation in default and acceptEdits modes and is denied in Plan mode.
    category = "command"

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    async def execute(self, params: MemoryNoteParams) -> ToolResult:
        self._store.add_pending(
            params.scope,
            {
                "source": {"kind": "note"},
                "created_at": utc_now().isoformat(),
                "items": [
                    {"type": params.type, "content": redact_secrets(params.content.strip())}
                ],
            },
        )
        return ToolResult(
            output="已记录。会在本会话结束后整理进长期记忆，从之后的会话开始生效。"
        )


__all__ = ["MemoryNote", "MemoryNoteParams"]
