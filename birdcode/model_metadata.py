"""Best-effort lookup of a provider model's context window.

This is metadata only: chat requests go through the LangChain model built by
``birdcode.langgraph_runtime.models``.  The lookup never raises, disables SDK
retries, and is bounded by ``MODEL_FETCH_TIMEOUT`` so a slow ``/models``
endpoint cannot delay startup.
"""

from __future__ import annotations

import asyncio
from typing import Any

from anthropic import AsyncAnthropic
from openai import APIStatusError, AsyncOpenAI

from birdcode.config import ProviderConfig

# 超时后降级为 None（即"未知"），由下一层 context window 解析逻辑接管。
MODEL_FETCH_TIMEOUT = 3.0


def _metadata_context_window(info: Any) -> int | None:
    """只读取明确的上下文容量字段，不把输出 token 上限当成上下文容量。"""
    if not isinstance(info, dict):
        return None
    for field in ("context_window", "context_length", "max_input_tokens"):
        window = info.get(field)
        if type(window) is int and window > 0:
            return window
    return None


async def _fetch_openai_context_window(client: AsyncOpenAI, model: str) -> int | None:
    """查询详情；详情不可用或不含容量时，在模型列表中精确匹配 ID。"""
    metadata_client = client.with_options(max_retries=0, timeout=MODEL_FETCH_TIMEOUT)
    try:
        response = await metadata_client.models.with_raw_response.retrieve(model)
        # 原始 JSON 保留字段类型，避免 SDK 将 true 或字符串强制转成整数。
        info = response.http_response.json()
        if isinstance(info, dict) and info.get("id") == model:
            window = _metadata_context_window(info)
            if window is not None:
                return window
    except APIStatusError as exc:
        if exc.status_code not in (404, 405, 501):
            return None
    except Exception:
        return None

    try:
        response = await metadata_client.models.with_raw_response.list()
        listing = response.http_response.json()
        data = listing.get("data") if isinstance(listing, dict) else None
        if isinstance(data, list):
            for info in data:
                if isinstance(info, dict) and info.get("id") == model:
                    return _metadata_context_window(info)
    except Exception:
        return None
    return None


async def _fetch_anthropic_context_window(
    client: AsyncAnthropic, model: str
) -> int | None:
    """查询 max_input_tokens；禁用重试，缺失或失败时回退。"""
    try:
        metadata_client = client.with_options(
            max_retries=0, timeout=MODEL_FETCH_TIMEOUT
        )
        response = await metadata_client.models.with_raw_response.retrieve(model)
        info = response.http_response.json()
        if not isinstance(info, dict) or info.get("id") != model:
            return None
        window = info.get("max_input_tokens")
        if type(window) is int and window > 0:
            return window
        return None
    except Exception:
        return None


async def fetch_context_window(config: ProviderConfig) -> int | None:
    """Query the provider once; the temporary SDK client is always closed."""
    api_key = config.resolve_api_key()
    if not api_key:
        return None
    base_url = config.base_url or None
    client: Any
    if config.protocol == "anthropic":
        client = AsyncAnthropic(api_key=api_key, base_url=base_url)
        fetch = _fetch_anthropic_context_window
    elif config.protocol in {"openai", "openai-compat"}:
        client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        fetch = _fetch_openai_context_window
    else:
        return None
    try:
        return await fetch(client, config.model)
    finally:
        try:
            await client.close()
        except Exception:
            pass


async def resolve_context_window(config: ProviderConfig) -> None:
    """三种协议均尝试查询服务端容量，成功后缓存到当前 provider。

    查询整体限时 MODEL_FETCH_TIMEOUT，失败时回退到内置映射 / 默认值。
    手动配置优先，查询用的临时客户端总会关闭；任务取消仍正常传播。
    """
    # 配置中显式指定的 window 在 get_context_window() 中优先级最高，
    # 上次调用已缓存的值也不需要重新拉取——直接跳过网络请求。
    if config.context_window > 0 or config._fetched_context_window > 0:
        return
    try:
        window = await asyncio.wait_for(
            fetch_context_window(config), timeout=MODEL_FETCH_TIMEOUT
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        return
    if window is not None:
        config.set_fetched_context_window(window)


__all__ = ["MODEL_FETCH_TIMEOUT", "fetch_context_window", "resolve_context_window"]
