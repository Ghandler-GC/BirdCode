from __future__ import annotations

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

from birdcode.config import ProviderConfig
from birdcode.langgraph_runtime import build_birdcode_graph
from birdcode.langgraph_runtime.models import (
    ModelConfigurationError,
    create_langchain_chat_model,
)
from birdcode.tools import ToolRegistry


def _provider(
    protocol: str,
    *,
    model: str = "test-model",
    base_url: str = "https://provider.example/v1",
    api_key: str = "secret-test-key",
    thinking: bool = False,
    max_output_tokens: int = 4096,
) -> ProviderConfig:
    return ProviderConfig(
        name="test",
        protocol=protocol,
        base_url=base_url,
        model=model,
        api_key=api_key,
        thinking=thinking,
        max_output_tokens=max_output_tokens,
    )


def test_official_openai_uses_responses_api() -> None:
    chat_model = create_langchain_chat_model(_provider("openai", model="gpt-5"))

    assert isinstance(chat_model, ChatOpenAI)
    assert chat_model.model_name == "gpt-5"
    assert chat_model.openai_api_base == "https://provider.example/v1"
    assert chat_model.max_tokens == 4096
    assert chat_model.streaming is True
    assert chat_model.stream_usage is True
    assert chat_model.use_responses_api is True


def test_openai_compatible_endpoint_disables_responses_api() -> None:
    chat_model = create_langchain_chat_model(
        _provider("openai-compat", model="vendor-chat")
    )

    assert isinstance(chat_model, ChatOpenAI)
    assert chat_model.model_name == "vendor-chat"
    assert chat_model.use_responses_api is False


def test_anthropic_maps_provider_fields() -> None:
    chat_model = create_langchain_chat_model(
        _provider("anthropic", model="claude-sonnet-4-5-20250929")
    )

    assert isinstance(chat_model, ChatAnthropic)
    assert chat_model.model == "claude-sonnet-4-5-20250929"
    assert chat_model.anthropic_api_url == "https://provider.example/v1"
    assert chat_model.max_tokens == 4096
    assert chat_model.streaming is True
    assert chat_model.stream_usage is True
    assert chat_model.thinking is None


def test_anthropic_opus_46_uses_adaptive_thinking() -> None:
    chat_model = create_langchain_chat_model(
        _provider(
            "anthropic",
            model="claude-opus-4-6",
            thinking=True,
            max_output_tokens=8192,
        )
    )

    assert isinstance(chat_model, ChatAnthropic)
    assert chat_model.thinking == {"type": "adaptive"}


def test_anthropic_sonnet_46_uses_adaptive_thinking() -> None:
    chat_model = create_langchain_chat_model(
        _provider(
            "anthropic",
            model="claude-sonnet-4-6",
            thinking=True,
            max_output_tokens=8192,
        )
    )

    assert isinstance(chat_model, ChatAnthropic)
    assert chat_model.thinking == {"type": "adaptive"}


def test_older_anthropic_models_use_bounded_thinking_budget() -> None:
    chat_model = create_langchain_chat_model(
        _provider(
            "anthropic",
            model="claude-sonnet-4-5-20250929",
            thinking=True,
            max_output_tokens=4096,
        )
    )

    assert isinstance(chat_model, ChatAnthropic)
    assert chat_model.thinking == {"type": "enabled", "budget_tokens": 4095}


def test_anthropic_thinking_rejects_too_small_output_budget() -> None:
    with pytest.raises(ModelConfigurationError, match="greater than 1024"):
        create_langchain_chat_model(
            _provider(
                "anthropic",
                model="claude-sonnet-4-5-20250929",
                thinking=True,
                max_output_tokens=1024,
            )
        )


@pytest.mark.parametrize(
    ("protocol", "environment_name"),
    [
        ("openai", "OPENAI_API_KEY"),
        ("openai-compat", "OPENAI_API_KEY"),
        ("anthropic", "ANTHROPIC_API_KEY"),
    ],
)
def test_api_key_can_be_resolved_from_environment(
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
    environment_name: str,
) -> None:
    monkeypatch.setenv(environment_name, "environment-secret")

    chat_model = create_langchain_chat_model(_provider(protocol, api_key=""))

    secret = (
        chat_model.anthropic_api_key
        if isinstance(chat_model, ChatAnthropic)
        else chat_model.openai_api_key
    )
    assert secret.get_secret_value() == "environment-secret"
    assert "environment-secret" not in repr(chat_model)


@pytest.mark.parametrize(
    ("protocol", "environment_name"),
    [
        ("openai", "OPENAI_API_KEY"),
        ("openai-compat", "OPENAI_API_KEY"),
        ("anthropic", "ANTHROPIC_API_KEY"),
    ],
)
def test_missing_api_key_fails_before_client_creation(
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
    environment_name: str,
) -> None:
    monkeypatch.delenv(environment_name, raising=False)

    with pytest.raises(ModelConfigurationError, match="API key not found"):
        create_langchain_chat_model(_provider(protocol, api_key=""))


def test_unknown_protocol_is_rejected() -> None:
    with pytest.raises(ModelConfigurationError, match="Unsupported protocol"):
        create_langchain_chat_model(_provider("unknown", api_key=""))


def test_factory_model_can_compile_the_birdcode_graph() -> None:
    registry = ToolRegistry()
    graph = build_birdcode_graph(
        create_langchain_chat_model(_provider("openai")),
        registry,
    )

    assert {"__end__", "__start__", "model", "tools"}.issubset(
        graph.get_graph().nodes
    )


def _anthropic_text_stream(text: str) -> bytes:
    import json

    events = [
        {"type": "message_start", "message": {"id": "msg_local", "type": "message", "role": "assistant", "model": "claude-sonnet-4-6", "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 3, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 2}},
        {"type": "message_stop"},
    ]
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
    ).encode()


@pytest.fixture
def local_anthropic_server():
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["content-length"]))
            requests.append(self.path)
            payload = _anthropic_text_stream("hello from local")
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_anthropic_model_streams_a_real_request(local_anthropic_server) -> None:
    base_url, requests = local_anthropic_server
    chat_model = create_langchain_chat_model(
        _provider("anthropic", model="claude-sonnet-4-6", base_url=base_url)
    )

    reply = await chat_model.ainvoke("hi")

    assert reply.content == "hello from local"
    assert requests == ["/v1/messages"]


def test_anthropic_clients_keep_per_phase_stream_timeouts() -> None:
    import anthropic

    chat_model = create_langchain_chat_model(
        _provider("anthropic", model="claude-sonnet-4-6")
    )
    assert isinstance(chat_model, ChatAnthropic)

    for client in (chat_model._client, chat_model._async_client):
        timeout = client.timeout
        assert isinstance(timeout, anthropic.Timeout)
        # read bounds the silence between two reads (stream_idle_timeout,
        # 600 s by default), not the length of the stream.
        assert (timeout.connect, timeout.read, timeout.write, timeout.pool) == (
            10.0,
            600.0,
            30.0,
            30.0,
        )


@pytest.mark.asyncio
async def test_side_task_text_call_reads_anthropic_stop_reason(
    local_anthropic_server,
) -> None:
    """Compaction and memory calls use the same Anthropic chat model."""
    from birdcode.conversation import Message
    from birdcode.langgraph_runtime.text_call import complete_text

    base_url, requests = local_anthropic_server
    chat_model = create_langchain_chat_model(
        _provider("anthropic", model="claude-sonnet-4-6", base_url=base_url)
    )

    result = await complete_text(
        chat_model, [Message(role="user", content="hi")], system="总结"
    )

    assert result.text == "hello from local"
    assert result.complete is True
    assert requests == ["/v1/messages"]
