"""压缩摘要被截断时，压缩必须保留原历史；摘要请求走真实的 LangChain 模型。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from test_text_call import (
    _response,
    chat_stream,
    mock_openai_model,
    responses_stream,
)

from birdcode.context.manager import CompactEvent, auto_compact
from birdcode.conversation import ConversationManager, Message

_SUMMARY = "<analysis>草稿</analysis>\n<summary>1. 主要请求：重构登录"
_COMPLETE_SUMMARY = _SUMMARY + "\n2. 当前工作：写测试</summary>"


def _long_conversation() -> ConversationManager:
    conversation = ConversationManager()
    for index in range(40):
        conversation.add_user_message(f"请求 {index} " + "x" * 3000)
        conversation.history.append(
            Message(role="assistant", content=f"回答 {index} " + "y" * 3000)
        )
    return conversation


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("events", "responses_api"),
    [
        pytest.param(chat_stream(_SUMMARY, "length"), False, id="compat"),
        pytest.param(
            responses_stream(
                _SUMMARY,
                "response.incomplete",
                _response("incomplete", _SUMMARY, "max_output_tokens"),
            ),
            True,
            id="responses",
        ),
    ],
)
async def test_truncated_summary_keeps_the_original_history(
    tmp_path: Path, events: list[dict[str, Any]], responses_api: bool
) -> None:
    conversation = _long_conversation()
    original = list(conversation.history)

    result = await auto_compact(
        conversation,
        mock_openai_model(events, responses_api=responses_api),
        200_000,
        tmp_path,
        protocol="openai",
        manual=True,
    )

    assert result == "摘要生成失败：输出被截断，原历史已保留"
    assert conversation.history == original


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("events", "responses_api"),
    [
        pytest.param(chat_stream(_COMPLETE_SUMMARY, "stop"), False, id="compat"),
        pytest.param(
            responses_stream(
                _COMPLETE_SUMMARY,
                "response.completed",
                _response("completed", _COMPLETE_SUMMARY),
            ),
            True,
            id="responses",
        ),
    ],
)
async def test_complete_summary_compacts(
    tmp_path: Path, events: list[dict[str, Any]], responses_api: bool
) -> None:
    conversation = _long_conversation()

    result = await auto_compact(
        conversation,
        mock_openai_model(events, responses_api=responses_api),
        200_000,
        tmp_path,
        protocol="openai",
        manual=True,
    )

    assert isinstance(result, CompactEvent)
    assert "当前工作：写测试" in conversation.history[0].content
    assert "<analysis>" not in conversation.history[0].content
