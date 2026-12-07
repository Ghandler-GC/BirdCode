"""Side tasks share the agent's LangChain model; one adapter layer remains."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI

from birdcode.conversation import Message, ToolResultBlock, ToolUseBlock
from birdcode.langgraph_runtime.text_call import complete_text

PRODUCT_ROOT = Path(__file__).resolve().parents[1] / "birdcode"


class RecordingModel:
    def __init__(self, response: AIMessage) -> None:
        self.response = response
        self.requests: list[list[Any]] = []

    async def ainvoke(self, messages: Any, **kwargs: Any) -> AIMessage:
        del kwargs
        self.requests.append(list(messages))
        return self.response


def test_product_code_has_a_single_model_adapter_layer() -> None:
    assert not (PRODUCT_ROOT / "client.py").exists()
    assert not (PRODUCT_ROOT / "serialization.py").exists()
    offenders = []
    for path in PRODUCT_ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module in {
                "birdcode.client",
                "birdcode.serialization",
            }:
                offenders.append(f"{path.relative_to(PRODUCT_ROOT)}:{node.lineno}")
            elif isinstance(node, ast.Name) and node.id in {"LLMClient", "create_client"}:
                offenders.append(f"{path.relative_to(PRODUCT_ROOT)}:{node.lineno}")
    assert offenders == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata", "complete", "truncated"),
    [
        pytest.param({"stop_reason": "end_turn"}, True, False, id="anthropic-end"),
        pytest.param({"stop_reason": "max_tokens"}, False, True, id="anthropic-max"),
        pytest.param({"finish_reason": "stop"}, True, False, id="chat-stop"),
        pytest.param({"finish_reason": "length"}, False, True, id="chat-length"),
        pytest.param({"status": "completed"}, True, False, id="responses-completed"),
        pytest.param(
            {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}},
            False,
            True,
            id="responses-incomplete",
        ),
        pytest.param({}, False, False, id="missing-is-not-complete"),
    ],
)
async def test_stop_reason_is_normalized_from_provider_metadata(
    metadata: dict[str, Any], complete: bool, truncated: bool
) -> None:
    model = RecordingModel(AIMessage(content="摘要", response_metadata=metadata))

    result = await complete_text(model, [Message(role="user", content="hi")])

    assert result.text == "摘要"
    assert (result.complete, result.truncated) == (complete, truncated)


@pytest.mark.asyncio
async def test_reasoning_blocks_are_not_part_of_the_text() -> None:
    model = RecordingModel(
        AIMessage(
            content=[
                {"type": "thinking", "thinking": "内部推理", "signature": "s"},
                {"type": "text", "text": "最终"},
                {"type": "text", "text": "答案"},
            ],
            response_metadata={"stop_reason": "end_turn"},
        )
    )

    result = await complete_text(model, [Message(role="user", content="hi")])

    assert result.text == "最终答案"


@pytest.mark.asyncio
async def test_system_prompt_and_tool_history_are_forwarded() -> None:
    model = RecordingModel(AIMessage(content="ok", response_metadata={"stop_reason": "end_turn"}))
    history = [
        Message(role="user", content="读文件"),
        Message(
            role="assistant",
            content="",
            tool_uses=[ToolUseBlock(tool_use_id="t1", tool_name="ReadFile", arguments={"p": "a"})],
        ),
        Message(
            role="user",
            content="",
            tool_results=[ToolResultBlock(tool_use_id="t1", content="内容")],
        ),
    ]

    await complete_text(model, history, system="总结")

    request = model.requests[0]
    assert isinstance(request[0], SystemMessage) and request[0].content == "总结"
    assert isinstance(request[-1], ToolMessage) and request[-1].tool_call_id == "t1"


# Real OpenAI SDK parsing through LangChain, served from a mock transport.


def _sse(events: list[dict[str, Any]]) -> str:
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


def _chat_chunk(**choice: Any) -> dict[str, Any]:
    return {
        "id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
        "choices": [{"index": 0, **choice}],
    }


def chat_stream(text: str, finish_reason: str) -> list[dict[str, Any]]:
    return [
        _chat_chunk(delta={"role": "assistant", "content": text}, finish_reason=None),
        _chat_chunk(delta={}, finish_reason=finish_reason),
    ]


def _response(status: str, text: str, reason: str | None = None) -> dict[str, Any]:
    return {
        "id": "r", "object": "response", "created_at": 0, "model": "m", "status": status,
        "output": [
            {
                "type": "message", "id": "i", "status": status, "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "parallel_tool_calls": False, "tool_choice": "auto", "tools": [],
        "incomplete_details": {"reason": reason} if reason else None,
        "usage": {
            "input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


def responses_stream(text: str, final_type: str, final: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"type": "response.output_text.delta", "item_id": "i", "output_index": 0,
         "content_index": 0, "delta": text, "sequence_number": 1, "logprobs": []},
        {"type": final_type, "response": final, "sequence_number": 2},
    ]


def mock_openai_model(events: list[dict[str, Any]], *, responses_api: bool) -> ChatOpenAI:
    """The production ``create_langchain_chat_model`` settings over a fake server."""

    def serve(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200, text=_sse(events), headers={"content-type": "text/event-stream"}
        )

    return ChatOpenAI(
        model="m",
        api_key="k",  # type: ignore[arg-type]
        base_url="http://test/v1",
        streaming=True,
        stream_usage=True,
        use_responses_api=responses_api,
        http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(serve)),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("events", "responses_api", "complete", "truncated"),
    [
        pytest.param(chat_stream("摘要", "stop"), False, True, False, id="chat-stop"),
        pytest.param(chat_stream("摘要", "length"), False, False, True, id="chat-length"),
        pytest.param(
            responses_stream("摘要", "response.completed", _response("completed", "摘要")),
            True, True, False, id="responses-completed",
        ),
        pytest.param(
            responses_stream(
                "摘要", "response.incomplete",
                _response("incomplete", "摘要", "max_output_tokens"),
            ),
            True, False, True, id="responses-incomplete",
        ),
    ],
)
async def test_real_sdk_responses_report_completion(
    events: list[dict[str, Any]], responses_api: bool, complete: bool, truncated: bool
) -> None:
    model = mock_openai_model(events, responses_api=responses_api)

    result = await complete_text(model, [Message(role="user", content="hi")])

    assert result.text == "摘要"
    assert (result.complete, result.truncated) == (complete, truncated)


@pytest.mark.asyncio
async def test_runtime_compaction_uses_the_agent_model(tmp_path: Path) -> None:
    """A sub-agent on model B compacts with model B, not a separate client."""
    from langgraph.checkpoint.memory import InMemorySaver

    from birdcode.conversation import ConversationManager
    from birdcode.langgraph_runtime.agent import LangChainRuntimeAgent
    from birdcode.runtime.events import CompactNotification
    from birdcode.tools import ToolRegistry

    model = RecordingModel(
        AIMessage(
            content="<summary>压缩后的要点</summary>",
            response_metadata={"stop_reason": "end_turn"},
        )
    )
    runtime = LangChainRuntimeAgent(
        model=model,
        registry=ToolRegistry(),
        protocol="anthropic",
        work_dir=str(tmp_path),
        checkpointer=InMemorySaver(),
    )
    conversation = ConversationManager()
    for index in range(10):
        conversation.add_user_message(f"请求 {index} " + "x" * 3000)
        conversation.history.append(
            Message(role="assistant", content=f"回答 {index} " + "y" * 3000)
        )

    result = await runtime.manual_compact(conversation)

    assert isinstance(result, CompactNotification)
    assert len(model.requests) == 1
    assert "压缩后的要点" in conversation.history[0].content
    assert not hasattr(runtime, "client")
