from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from birdcode.conversation import (
    ConversationManager,
    Message,
    ToolResultBlock,
    ToolUseBlock,
)
from birdcode.path_security import secure_atomic_write_text, secure_read_text


def _serialize_conversation(conv: ConversationManager) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for msg in conv.history:
        entry: dict[str, Any] = {"role": msg.role, "content": msg.content}
        if msg.tool_uses:
            entry["tool_uses"] = [
                {
                    "tool_use_id": tu.tool_use_id,
                    "tool_name": tu.tool_name,
                    "arguments": tu.arguments,
                }
                for tu in msg.tool_uses
            ]
        if msg.tool_results:
            entry["tool_results"] = [
                {
                    "tool_use_id": tr.tool_use_id,
                    "content": tr.content,
                    "is_error": tr.is_error,
                }
                for tr in msg.tool_results
            ]
        messages.append(entry)
    return messages


def _deserialize_conversation(data: list[dict[str, Any]]) -> ConversationManager:
    conv = ConversationManager()
    for entry in data:
        tool_uses = [
            ToolUseBlock(
                tool_use_id=tu["tool_use_id"],
                tool_name=tu["tool_name"],
                arguments=tu["arguments"],
            )
            for tu in entry.get("tool_uses", [])
        ]
        tool_results = [
            ToolResultBlock(
                tool_use_id=tr["tool_use_id"],
                content=tr["content"],
                is_error=tr.get("is_error", False),
            )
            for tr in entry.get("tool_results", [])
        ]
        msg = Message(
            role=entry["role"],
            content=entry.get("content", ""),
            tool_uses=tool_uses,
            tool_results=tool_results,
        )
        conv.history.append(msg)
    conv.env_injected = True
    conv.ltm_injected = True
    return conv


def save_transcript(
    team_name: str,
    agent_id: str,
    conversation: ConversationManager,
) -> Path:
    from birdcode.teams.models import resolve_team_dir

    transcript_dir = resolve_team_dir(team_name) / "transcripts"
    path = transcript_dir / f"{agent_id}.json"
    data = _serialize_conversation(conversation)
    secure_atomic_write_text(
        path,
        json.dumps(data, ensure_ascii=False, indent=2),
        root=Path.home(),
    )
    return path


def load_transcript(
    team_name: str,
    agent_id: str,
) -> ConversationManager | None:
    from birdcode.teams.models import resolve_team_dir

    path = resolve_team_dir(team_name) / "transcripts" / f"{agent_id}.json"
    try:
        data = json.loads(secure_read_text(path, root=Path.home()))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return _deserialize_conversation(data)
