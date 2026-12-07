"""LangChain chat-model construction from BirdCode provider configuration."""

from __future__ import annotations

from functools import cached_property
from typing import Any, cast

import anthropic
import httpx
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, AIMessageChunk

from birdcode.config import ProviderConfig
from birdcode.model_capabilities import (
    AnthropicThinkingConfigurationError,
    anthropic_thinking_config,
)


class ModelConfigurationError(ValueError):
    """Raised when a provider cannot be represented by a LangChain model."""


class _CompatibleChatOpenAI(ChatOpenAI):
    """Keep Chat Completions reasoning across streaming, tools and restores."""

    compat_thinking: bool = False

    def _convert_chunk_to_generation_chunk(self, chunk, default_chunk_class, base_generation_info):
        result = super()._convert_chunk_to_generation_chunk(chunk, default_chunk_class, base_generation_info)
        choices = chunk.get("choices", [])
        reasoning = (choices[0].get("delta") or {}).get("reasoning_content") if choices else None
        if result is not None and isinstance(result.message, AIMessageChunk) and isinstance(reasoning, str):
            message = result.message
            message.additional_kwargs["reasoning_content"] = reasoning
            # Use the same standard blocks as the other provider adapters.
            blocks = ([{"type": "text", "text": message.content, "index": 1}]
                      if isinstance(message.content, str) and message.content else
                      list(message.content) if isinstance(message.content, list) else [])
            message.content = [{"type": "reasoning", "reasoning": reasoning, "index": 0}, *blocks]
            message.response_metadata["output_version"] = "v1"
        elif result is not None and isinstance(result.message.content, str) and result.message.content:
            result.message.content = [{"type": "text", "text": result.message.content, "index": 1}]
            result.message.response_metadata["output_version"] = "v1"
        return result

    def _create_chat_result(self, response, generation_info=None):
        result = super()._create_chat_result(response, generation_info)
        raw = response if isinstance(response, dict) else response.model_dump()
        for generation, choice in zip(result.generations, raw.get("choices", [])):
            reasoning = choice.get("message", {}).get("reasoning_content")
            if isinstance(reasoning, str):
                generation.message.additional_kwargs["reasoning_content"] = reasoning
                blocks = list(generation.message.content_blocks)
                generation.message.content = cast(Any, [{"type": "reasoning", "reasoning": reasoning}, *blocks])
                generation.message.response_metadata["output_version"] = "v1"
        return result

    def _get_request_payload(self, input_, *, stop=None, **kwargs):
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        originals = self._convert_input(input_).to_messages()
        for message, wire in zip(originals, payload.get("messages", [])):
            if not isinstance(message, AIMessage):
                continue
            reasoning = message.additional_kwargs.get("reasoning_content")
            if not isinstance(reasoning, str):
                parts = [b.get("reasoning", "") for b in message.content_blocks if b.get("type") == "reasoning"]
                reasoning = "".join(p for p in parts if isinstance(p, str)) if parts else None
            if reasoning is not None or self.compat_thinking:
                wire["reasoning_content"] = reasoning or ""
            if isinstance(wire.get("content"), list):
                wire["content"] = [b for b in wire["content"] if not isinstance(b, dict) or b.get("type") != "reasoning"]
                if not wire["content"]:
                    wire["content"] = None
        return payload


class _HashableTimeout(anthropic.Timeout):
    """The Anthropic SDK's own timeout type, usable as an ``lru_cache`` key.

    The Anthropic SDK is built on ``httpx2`` and does not convert the legacy
    ``httpx.Timeout`` (the OpenAI SDK does), so passing one breaks every
    request. langchain-anthropic also builds its HTTP clients through
    ``functools.lru_cache`` factories, which require a hashable ``timeout``;
    the SDK ``Timeout`` defines ``__eq__`` without ``__hash__``.
    """

    def __hash__(self) -> int:
        return hash((self.connect, self.read, self.write, self.pool))


class _InteractiveChatAnthropic(ChatAnthropic):
    """Use per-phase HTTP deadlines without a total streaming deadline."""

    # Seconds a stream may stay silent between two reads; None means no limit.
    stream_idle_timeout: float | None = None

    @cached_property
    def _client_params(self) -> dict[str, Any]:
        params = dict(super()._client_params)
        params["timeout"] = _HashableTimeout(
            connect=CONNECT_TIMEOUT,
            read=self.stream_idle_timeout,
            write=30.0,
            pool=30.0,
        )
        return params


# Connecting must be quick; a slow connection means the service is not there.
CONNECT_TIMEOUT = 10.0


def _read_timeout(config: ProviderConfig) -> float | None:
    """The longest silence between two reads of a response; None means no limit.

    This is not a total deadline: a long answer or a long thinking phase whose
    stream keeps sending data is never cut off. It only ends a call whose
    service stopped sending anything, which otherwise waits forever.
    """
    return float(config.stream_idle_timeout) if config.stream_idle_timeout > 0 else None


def _anthropic_thinking(config: ProviderConfig) -> dict[str, Any] | None:
    try:
        return anthropic_thinking_config(
            config.model,
            enabled=config.thinking,
            max_output_tokens=config.get_max_output_tokens(),
        )
    except AnthropicThinkingConfigurationError as error:
        raise ModelConfigurationError(str(error)) from error


def create_langchain_chat_model(config: ProviderConfig) -> BaseChatModel:
    """Build the official LangChain integration for a BirdCode provider.

    Official OpenAI providers keep the Responses API used by BirdCode's current
    client. OpenAI-compatible endpoints are pinned to Chat Completions because
    they do not necessarily implement the OpenAI Responses API.
    """

    if config.protocol not in {"anthropic", "openai", "openai-compat"}:
        raise ModelConfigurationError(f"Unsupported protocol: {config.protocol}")

    api_key = config.resolve_api_key()
    if not api_key:
        raise ModelConfigurationError(
            f"{config.protocol} API key not found. Set it in "
            "~/.birdcode/providers.yaml or the provider environment variable."
        )

    common: dict[str, Any] = {
        "model": config.model,
        "api_key": api_key,
        "base_url": config.base_url or None,
        "max_tokens": config.get_max_output_tokens(),
        "streaming": True,
        "stream_usage": True,
    }
    read = _read_timeout(config)
    if config.protocol in ("openai", "openai-compat"):
        model_class = _CompatibleChatOpenAI if config.protocol == "openai-compat" else ChatOpenAI
        options: dict[str, Any] = {}
        if config.reasoning_effort and config.protocol == "openai":
            options["reasoning_effort"] = config.reasoning_effort
        if config.protocol == "openai-compat":
            options["compat_thinking"] = config.thinking
            body: dict[str, Any] = {}
            if config.reasoning_effort:
                body["reasoning_effort"] = config.reasoning_effort
            if config.thinking:
                body["thinking"] = {"type": "enabled"}
            if body:
                options["extra_body"] = body
        return model_class(
            **common,
            **options,
            timeout=httpx.Timeout(
                connect=CONNECT_TIMEOUT, read=read, write=30.0, pool=30.0
            ),
            use_responses_api=config.protocol == "openai",
        )
    if config.protocol == "anthropic":
        return _InteractiveChatAnthropic(
            **common,
            thinking=_anthropic_thinking(config),
            stream_idle_timeout=read,
        )
    raise AssertionError("validated provider protocol was not handled")


__all__ = ["ModelConfigurationError", "create_langchain_chat_model"]
