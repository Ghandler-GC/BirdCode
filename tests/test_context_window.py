"""针对四层 context window 解析逻辑的测试。

各层级（优先级从高到低）：
  1. 配置中显式提供的 context_window（> 0）——显式覆盖。
  2. 从 provider 的 /v1/models 端点自动获取的值（三种协议）。
  3. 内置的「模型名 -> window」映射表（子串匹配）。
  4. 未知模型默认值（256K tokens，即 262144）。
"""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from birdcode.model_metadata import resolve_context_window
from birdcode.config import ProviderConfig
from birdcode.validator import (
    ConfigError,
    lookup_model_context_window,
    validate_providers,
)


def _provider(**overrides) -> ProviderConfig:
    base = dict(
        name="p",
        protocol="anthropic",
        base_url="https://example.test",
        model="claude-sonnet-4-6",
        api_key="k",
    )
    base.update(overrides)
    return ProviderConfig(**base)


# ---------------------------------------------------------------------------
# 第 1 层 —— 配置中提供的值优先级最高
# ---------------------------------------------------------------------------

class TestConfigPriority:
    def test_explicit_config_wins_over_mapping_table(self):
        # claude 默认映射到 200000，但显式配置的 window 必须覆盖它。
        p = _provider(model="claude-sonnet-4-6", context_window=4096)
        assert p.get_context_window() == 4096

    def test_explicit_config_wins_over_fetched_value(self):
        p = _provider(context_window=4096)
        # 即便是缓存的自动获取值，也不能压过显式配置。
        p.set_fetched_context_window(999_000)
        assert p.get_context_window() == 4096

    def test_explicit_config_wins_over_default(self):
        # "mystery-model" 没有映射表项 → 本会默认到 262144。
        p = _provider(model="mystery-model", context_window=321_000)
        assert p.get_context_window() == 321_000


# ---------------------------------------------------------------------------
# 第 3 层 —— 内置映射表，对每类模型做子串匹配
# ---------------------------------------------------------------------------

class TestMappingTable:
    @pytest.mark.parametrize(
        "model, expected",
        [
            # 含 "1m" 子串（以及 "-1m" 后缀）-> 1,000,000
            ("claude-sonnet-4-6-1m", 1_000_000),
            ("some-model-1m", 1_000_000),
            ("gpt-4.1", 1_000_000),
            ("gpt-4.1-mini", 1_000_000),
            ("gpt-4o", 128_000),
            ("gpt-4o-mini", 128_000),
            ("gpt-4-turbo", 128_000),
            ("o1", 200_000),
            ("o1-preview", 200_000),
            ("o3-mini", 200_000),
            ("o4-mini", 200_000),
            ("gpt-3.5-turbo", 16_385),
            ("claude-opus-4-6", 200_000),
            ("CLAUDE-OPUS-4-6", 200_000),  # 大小写不敏感
        ],
    )
    def test_mapping_hits(self, model, expected):
        assert lookup_model_context_window(model) == expected
        # 在无配置、无自动获取的情况下，get_context_window 也必须返回相同结果。
        assert _provider(model=model).get_context_window() == expected

    def test_specificity_order_gpt_4_1_before_generic(self):
        # 即便没有更具体的匹配项，"gpt-4.1" 也必须胜出。
        assert lookup_model_context_window("gpt-4.1-nano") == 1_000_000

    def test_no_match_returns_zero(self):
        assert lookup_model_context_window("totally-unknown-model") == 0


# ---------------------------------------------------------------------------
# 第 4 层 —— 未知模型默认值
# ---------------------------------------------------------------------------

class TestDefaults:
    def test_claude_default(self):
        # 没有其它线索的 claude 名称会命中 "claude" 映射表项。
        assert _provider(model="claude-future-99").get_context_window() == 200_000

    def test_unknown_model_default(self):
        assert _provider(model="some-llm-v2").get_context_window() == 262_144


# ---------------------------------------------------------------------------
# 第 2 层 —— 自动获取 + 缓存 + 优雅降级
# ---------------------------------------------------------------------------

class TestAutoFetch:
    FETCH = "birdcode.model_metadata.fetch_context_window"

    @pytest.mark.asyncio
    async def test_fetch_success_is_cached_and_used(self):
        p = _provider(model="claude-sonnet-4-6")
        with patch(self.FETCH, AsyncMock(return_value=555_000)) as fetch:
            await resolve_context_window(p)
            # 此时第 2 层的值优先级高于映射表（200000）。
            assert p.get_context_window() == 555_000
            # 第二次解析绝不能再次发起网络请求（已缓存）。
            await resolve_context_window(p)
            fetch.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_fetch_raises_degrades_to_mapping_table(self):
        p = _provider(model="claude-sonnet-4-6")
        with patch(self.FETCH, AsyncMock(side_effect=RuntimeError("boom"))):
            # 不应抛出异常。
            await resolve_context_window(p)
        # 对 claude 回退到映射表。
        assert p.get_context_window() == 200_000

    @pytest.mark.asyncio
    async def test_fetch_returns_none_degrades_to_default(self):
        p = _provider(model="totally-unknown-model")
        with patch(self.FETCH, AsyncMock(return_value=None)):
            await resolve_context_window(p)
        # 既没获取到、也没匹配到 → 使用未知模型默认值。
        assert p.get_context_window() == 262_144

    @pytest.mark.asyncio
    async def test_missing_api_key_degrades_without_request(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        p = _provider(model="claude-sonnet-4-6")
        p.api_key = ""
        with patch("birdcode.model_metadata.AsyncAnthropic") as sdk:
            await resolve_context_window(p)
            sdk.assert_not_called()
        assert p.get_context_window() == 200_000

    @pytest.mark.asyncio
    @pytest.mark.parametrize("protocol", ["openai", "openai-compat"])
    async def test_openai_provider_is_fetched(self, protocol):
        p = _provider(protocol=protocol, model="gpt-4o")
        with patch(self.FETCH, AsyncMock(return_value=555_000)) as fetch:
            await resolve_context_window(p)
            fetch.assert_awaited_once()
        assert p.get_context_window() == 555_000

    @pytest.mark.asyncio
    @pytest.mark.parametrize("protocol", ["anthropic", "openai", "openai-compat"])
    async def test_explicit_config_skips_fetch(self, protocol):
        p = _provider(protocol=protocol, model="claude-sonnet-4-6", context_window=4096)
        with patch(self.FETCH, AsyncMock()) as fetch:
            await resolve_context_window(p)
            fetch.assert_not_called()
        assert p.get_context_window() == 4096

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad", [0, -1, True, "262144", 3.5])
    async def test_zero_or_negative_fetch_is_ignored(self, bad):
        p = _provider(model="claude-sonnet-4-6")
        with patch(self.FETCH, AsyncMock(return_value=bad)):
            await resolve_context_window(p)
        # 无效容量不能被缓存；仍然走映射表。
        assert p._fetched_context_window == 0
        assert p.get_context_window() == 200_000


# ---------------------------------------------------------------------------
# Validator —— 未设置的 context_window 保持为 0（表示「未设置」），并校验取值
# ---------------------------------------------------------------------------

class TestValidator:
    def test_unset_context_window_defaults_to_zero(self):
        cleaned = validate_providers(
            [
                {
                    "name": "p",
                    "protocol": "anthropic",
                    "base_url": "u",
                    "model": "claude-sonnet-4-6",
                }
            ]
        )
        # 0 表示「未设置」；实际解析发生在调用 get_context_window() 时。
        assert cleaned[0]["context_window"] == 0

    def test_explicit_context_window_preserved(self):
        cleaned = validate_providers(
            [
                {
                    "name": "p",
                    "protocol": "anthropic",
                    "base_url": "u",
                    "model": "claude-sonnet-4-6",
                    "context_window": 50_000,
                }
            ]
        )
        assert cleaned[0]["context_window"] == 50_000

    @pytest.mark.parametrize("bad", [-1, "200000", True, 3.5])
    def test_invalid_context_window_rejected(self, bad):
        with pytest.raises(ConfigError):
            validate_providers(
                [
                    {
                        "name": "p",
                        "protocol": "anthropic",
                        "base_url": "u",
                        "model": "claude-sonnet-4-6",
                        "context_window": bad,
                    }
                ]
            )


class TestAutoCompactRatioConfig:
    @staticmethod
    def _entry(**extra):
        return {
            "name": "p",
            "protocol": "anthropic",
            "base_url": "u",
            "model": "claude-sonnet-4-6",
            **extra,
        }

    def test_unset_ratio_defaults_to_zero(self):
        cleaned = validate_providers([self._entry()])
        assert cleaned[0]["auto_compact_ratio"] == 0.0

    @pytest.mark.parametrize("value", [0.5, 0.75, 0.95, 0.8])
    def test_valid_ratio_preserved(self, value):
        cleaned = validate_providers([self._entry(auto_compact_ratio=value)])
        assert cleaned[0]["auto_compact_ratio"] == value

    @pytest.mark.parametrize("bad", [0.0, 0.2, 0.99, 1, 1.5, -0.5, "0.7", True, None])
    def test_invalid_ratio_rejected(self, bad):
        with pytest.raises(ConfigError, match="auto_compact_ratio"):
            validate_providers([self._entry(auto_compact_ratio=bad)])

    def test_provider_config_carries_ratio(self):
        cleaned = validate_providers([self._entry(auto_compact_ratio=0.7)])
        assert ProviderConfig(**cleaned[0]).auto_compact_ratio == 0.7
