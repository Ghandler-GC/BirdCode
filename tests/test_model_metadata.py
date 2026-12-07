"""Exercise metadata discovery through the SDK HTTP transport, without live API calls."""

from __future__ import annotations

import asyncio

import httpx
from anthropic import AsyncAnthropic
import anthropic._base_client as anthropic_base
from openai import AsyncOpenAI
import pytest

from birdcode.model_metadata import resolve_context_window
from birdcode.config import ProviderConfig


def _model(model="vendor/model", **metadata):
    return {
        "id": model,
        "created": 0,
        "object": "model",
        "owned_by": "vendor",
        **metadata,
    }


@pytest.fixture(params=["openai", "openai-compat"])
def openai_provider(request):
    return ProviderConfig(
        name="test",
        protocol=request.param,
        base_url="https://gateway.test/v1",
        model="vendor/model",
        api_key="test-secret",
    )


async def _resolve(monkeypatch, provider, handler):
    requests = []
    # New Anthropic SDK versions use httpx2; older versions use httpx.
    http_module = (
        getattr(anthropic_base, "httpx2", httpx)
        if provider.protocol == "anthropic"
        else httpx
    )

    async def checked_handler(request):
        requests.append(request)
        assert request.method == "GET"
        assert request.url.host == "gateway.test"
        assert request.url.path.startswith("/v1/models")
        if provider.protocol == "anthropic":
            assert request.headers["x-api-key"] == "test-secret"
        else:
            assert request.headers["authorization"] == "Bearer test-secret"
        response = await handler(request)
        return http_module.Response(response.status_code, json=response.json())

    http = http_module.AsyncClient(transport=http_module.MockTransport(checked_handler))
    sdk_class = AsyncAnthropic if provider.protocol == "anthropic" else AsyncOpenAI
    sdk = sdk_class(
        api_key=provider.api_key, base_url=provider.base_url, http_client=http
    )
    monkeypatch.setattr(f"birdcode.model_metadata.{sdk_class.__name__}", lambda **kwargs: sdk)
    try:
        await resolve_context_window(provider)
        assert http.is_closed
        # A successful result must be cached, with no second client/request.
        if provider._fetched_context_window:
            count = len(requests)
            await resolve_context_window(provider)
            assert len(requests) == count
        return requests
    finally:
        await http.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field", ["context_window", "context_length", "max_input_tokens"]
)
async def test_detail_extension_fields(monkeypatch, openai_provider, field):
    async def handler(request):
        return httpx.Response(200, json=_model(**{field: 345_678}))

    requests = await _resolve(monkeypatch, openai_provider, handler)
    assert openai_provider.get_context_window() == 345_678
    assert len(requests) == 1
    assert requests[0].url.path == "/v1/models/vendor/model"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [200, 404, 405, 501])
async def test_list_fallback_matches_exact_id(monkeypatch, openai_provider, status):
    async def handler(request):
        if request.url.path != "/v1/models":
            return httpx.Response(status, json=_model())
        return httpx.Response(
            200,
            json={
                "data": [
                    _model("vendor/model-extra", context_length=999_999),
                    _model(context_length=456_789),
                ],
                "object": "list",
            },
        )

    requests = await _resolve(monkeypatch, openai_provider, handler)
    assert openai_provider.get_context_window() == 456_789
    assert len(requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [0, -5, True, "262144", 3.5, None])
async def test_invalid_capacity_ignored(monkeypatch, openai_provider, bad):
    async def handler(request):
        metadata = _model(
            context_length=bad, max_output_tokens=888_888, max_tokens=777_777
        )
        return httpx.Response(
            200,
            json={"data": [metadata]} if request.url.path == "/v1/models" else metadata,
        )

    await _resolve(monkeypatch, openai_provider, handler)
    assert openai_provider._fetched_context_window == 0
    assert openai_provider.get_context_window() == 262_144


@pytest.mark.asyncio
async def test_other_model_is_never_used(monkeypatch, openai_provider):
    async def handler(request):
        wrong = _model("vendor/model-extra", context_length=999_999)
        return httpx.Response(
            200, json={"data": [wrong]} if request.url.path == "/v1/models" else wrong
        )

    await _resolve(monkeypatch, openai_provider, handler)
    assert openai_provider._fetched_context_window == 0


@pytest.mark.asyncio
async def test_official_shape_preserves_mapping(monkeypatch, openai_provider):
    openai_provider.model = "gpt-4o"

    async def handler(request):
        metadata = _model("gpt-4o")
        return httpx.Response(
            200,
            json={"data": [metadata]} if request.url.path == "/v1/models" else metadata,
        )

    await _resolve(monkeypatch, openai_provider, handler)
    assert openai_provider.get_context_window() == 128_000


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 429, 500])
async def test_errors_do_not_retry(monkeypatch, openai_provider, status):
    async def handler(request):
        return httpx.Response(status, json={"error": {"message": "failed"}})

    requests = await _resolve(monkeypatch, openai_provider, handler)
    assert len(requests) == 1
    assert openai_provider._fetched_context_window == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload", [{"data": None}, {"data": [None]}, {"data": "invalid"}]
)
async def test_malformed_listing_falls_back(monkeypatch, openai_provider, payload):
    async def handler(request):
        return httpx.Response(
            200, json=payload if request.url.path == "/v1/models" else _model()
        )

    await _resolve(monkeypatch, openai_provider, handler)
    assert openai_provider.get_context_window() == 262_144


@pytest.mark.asyncio
async def test_total_discovery_timeout_and_cleanup(monkeypatch, openai_provider):
    monkeypatch.setattr("birdcode.model_metadata.MODEL_FETCH_TIMEOUT", 0.03)

    async def handler(request):
        if request.url.path != "/v1/models":
            return httpx.Response(404, json={})
        await asyncio.sleep(60)
        return httpx.Response(200, json={})

    await asyncio.wait_for(_resolve(monkeypatch, openai_provider, handler), timeout=1)
    assert openai_provider._fetched_context_window == 0


@pytest.mark.asyncio
async def test_connection_failure_falls_back(monkeypatch, openai_provider):
    async def handler(request):
        raise httpx.ConnectError("unreachable", request=request)

    requests = await _resolve(monkeypatch, openai_provider, handler)
    assert len(requests) == 1
    assert openai_provider.get_context_window() == 262_144


@pytest.mark.asyncio
async def test_cancellation_propagates_and_closes_client(monkeypatch, openai_provider):
    from unittest.mock import AsyncMock

    client = AsyncMock()
    monkeypatch.setattr("birdcode.model_metadata.AsyncOpenAI", lambda **kwargs: client)
    monkeypatch.setattr(
        "birdcode.model_metadata._fetch_openai_context_window",
        AsyncMock(side_effect=asyncio.CancelledError),
    )
    with pytest.raises(asyncio.CancelledError):
        await resolve_context_window(openai_provider)
    client.close.assert_awaited_once()
    assert openai_provider._fetched_context_window == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [333_333, True, "333333", 0, -5, 3.5])
async def test_anthropic_metadata_and_cleanup(monkeypatch, value):
    provider = ProviderConfig(
        name="test",
        protocol="anthropic",
        base_url="https://gateway.test",
        model="claude-test",
        api_key="test-secret",
    )

    async def handler(request):
        return httpx.Response(
            200, json={"id": "claude-test", "max_input_tokens": value}
        )

    requests = await _resolve(monkeypatch, provider, handler)
    assert len(requests) == 1
    assert provider.get_context_window() == (
        333_333 if type(value) is int and value > 0 else 200_000
    )
