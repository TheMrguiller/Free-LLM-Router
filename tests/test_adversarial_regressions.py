from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from free_llm_router.cli import _jsonable  # noqa: E402
from free_llm_router.config import (  # noqa: E402
    ProviderConfig,
    ProviderCredential,
    RouterConfig,
)
from free_llm_router.keys import KeyPool  # noqa: E402
from free_llm_router.providers import _build_provider  # noqa: E402
from free_llm_router.registry import get_provider_spec  # noqa: E402
from free_llm_router.types import ChatRequest, FreeStatus  # noqa: E402

Handler = Callable[[httpx.Request], httpx.Response]


def _request(model: str) -> ChatRequest:
    return ChatRequest(
        model=model,
        messages=({"role": "user", "content": "hello"},),
    )


def _make_adapter(
    name: str,
    handler: Handler,
    *,
    keys: tuple[str, ...] = ("key-one",),
    credentials: tuple[ProviderCredential, ...] = (),
    options: dict[str, Any] | None = None,
    quota_group: str | None = None,
) -> tuple[httpx.AsyncClient, Any, KeyPool]:
    spec = get_provider_spec(name)
    resolved_options = {
        option: True
        for option in spec.required_options
        if option.endswith("_confirmed")
    }
    if options:
        resolved_options.update(options)
    config = ProviderConfig(
        name=name,
        api_keys=keys,
        credentials=credentials,
        quota_group=quota_group,
        options=resolved_options,
    )
    pool = KeyPool.from_provider(
        config,
        default_cooldown=0,
        max_cooldown=3_600,
    )
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = _build_provider(
        spec,
        config,
        http,
        pool,
        router=RouterConfig(
            max_attempts_per_provider=4,
            default_cooldown_seconds=0,
            max_cooldown_seconds=3_600,
            base_backoff_seconds=0,
            max_backoff_seconds=0,
            jitter_ratio=0,
        ),
        _client_managed=True,
    )
    return http, adapter, pool


@pytest.mark.asyncio
async def test_empty_successful_stream_rotates_instead_of_recording_success() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        authorization = request.headers["authorization"]
        seen.append(authorization)
        if authorization == "Bearer empty":
            return httpx.Response(
                200,
                content=b"data: [DONE]\n\n",
                request=request,
            )
        return httpx.Response(
            200,
            content=(
                b'data: {"choices":[{"delta":{"content":"fallback"}}]}\n\n'
                b"data: [DONE]\n\n"
            ),
            request=request,
        )

    http, adapter, pool = _make_adapter(
        "groq",
        handler,
        keys=("empty", "working"),
    )
    try:
        chunks = [
            chunk
            async for chunk in adapter.stream_chat(
                _request("llama-3.1-8b-instant")
            )
        ]
    finally:
        await http.aclose()

    assert [chunk.delta for chunk in chunks] == ["fallback"]
    assert seen == ["Bearer empty", "Bearer working"]
    snapshot = pool.snapshot()
    assert snapshot.keys[0].successes == 0
    assert snapshot.keys[0].failures == 1
    assert snapshot.in_flight == 0


@pytest.mark.asyncio
async def test_ambiguous_quota_wording_remains_a_temporary_rate_limit() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        authorization = request.headers["authorization"]
        seen.append(authorization)
        if authorization == "Bearer throttled":
            return httpx.Response(
                429,
                headers={"Retry-After": "60"},
                json={
                    "error": {
                        "code": "Throttling.RateQuota",
                        "message": "You exceeded your current quota",
                    }
                },
                request=request,
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "recovered"}}]},
            request=request,
        )

    http, adapter, pool = _make_adapter(
        "dashscope",
        handler,
        keys=("throttled", "spare"),
    )
    try:
        response = await adapter.chat(_request("qwen-flash"))
    finally:
        await http.aclose()

    assert response.text == "recovered"
    assert seen == ["Bearer throttled", "Bearer spare"]
    first = pool.snapshot().keys[0]
    assert not first.disabled
    assert first.rate_limits == 1
    assert first.cooldown_remaining > 59


@pytest.mark.asyncio
async def test_stream_403_invalid_key_with_retry_after_does_not_arm_provider_breaker() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        authorization = request.headers["authorization"]
        seen.append(authorization)
        if authorization == "Bearer invalid":
            return httpx.Response(
                403,
                headers={"Retry-After": "120"},
                json={
                    "error": {
                        "code": "invalid_api_key",
                        "message": "invalid api key",
                    }
                },
                request=request,
            )
        return httpx.Response(
            200,
            content=(
                b'data: {"choices":[{"delta":{"content":"rotated"}}]}\n\n'
                b"data: [DONE]\n\n"
            ),
            request=request,
        )

    http, adapter, pool = _make_adapter(
        "groq",
        handler,
        keys=("invalid", "valid"),
    )
    try:
        chunks = [
            chunk
            async for chunk in adapter.stream_chat(
                _request("llama-3.1-8b-instant")
            )
        ]
    finally:
        await http.aclose()

    assert [chunk.delta for chunk in chunks] == ["rotated"]
    assert seen == ["Bearer invalid", "Bearer valid"]
    assert pool.snapshot().keys[0].disabled


@pytest.mark.asyncio
async def test_cloudflare_catalog_keeps_every_page_on_one_account() -> None:
    seen: list[tuple[str, int, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        segments = request.url.path.split("/")
        account_id = segments[segments.index("accounts") + 1]
        page = int(request.url.params["page"])
        authorization = request.headers["authorization"]
        seen.append((account_id, page, authorization))
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": [
                    {
                        "name": f"@cf/meta/chat-page-{page}",
                        "task": {"name": "Text Generation"},
                    }
                ],
                "result_info": {"total_pages": 2},
            },
            request=request,
        )

    credentials = (
        ProviderCredential(
            "account-a-key",
            "account-a",
            {"account_id": "account-a"},
        ),
        ProviderCredential(
            "account-b-key",
            "account-b",
            {"account_id": "account-b"},
        ),
    )
    http, adapter, _ = _make_adapter(
        "cloudflare",
        handler,
        keys=(),
        credentials=credentials,
        options={"no_paid_overage_confirmed": True},
    )
    try:
        models = await adapter.list_free_models()
    finally:
        await http.aclose()

    assert [model.id for model in models] == [
        "@cf/meta/chat-page-1",
        "@cf/meta/chat-page-2",
    ]
    assert seen == [
        ("account-a", 1, "Bearer account-a-key"),
        ("account-a", 2, "Bearer account-a-key"),
    ]


@pytest.mark.asyncio
async def test_cloudflare_discards_partial_catalog_before_account_failover() -> None:
    seen: list[tuple[str, int]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        segments = request.url.path.split("/")
        account_id = segments[segments.index("accounts") + 1]
        page = int(request.url.params["page"])
        seen.append((account_id, page))
        if account_id == "account-a" and page == 2:
            return httpx.Response(
                401,
                json={"error": {"code": "invalid_api_key", "message": "invalid"}},
                request=request,
            )
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": [
                    {
                        "name": f"@cf/{account_id}/chat-page-{page}",
                        "task": {"name": "Text Generation"},
                    }
                ],
                "result_info": {"total_pages": 2},
            },
            request=request,
        )

    credentials = (
        ProviderCredential("account-a-key", "account-a", {"account_id": "account-a"}),
        ProviderCredential("account-b-key", "account-b", {"account_id": "account-b"}),
    )
    http, adapter, pool = _make_adapter(
        "cloudflare",
        handler,
        keys=(),
        credentials=credentials,
        options={"no_paid_overage_confirmed": True},
    )
    try:
        models = await adapter.list_free_models()
    finally:
        await http.aclose()

    assert [model.id for model in models] == [
        "@cf/account-b/chat-page-1",
        "@cf/account-b/chat-page-2",
    ]
    assert seen == [
        ("account-a", 1),
        ("account-a", 2),
        ("account-b", 1),
        ("account-b", 2),
    ]
    assert pool.snapshot().keys[0].disabled


@pytest.mark.asyncio
async def test_gemini_catalog_stops_repeated_page_tokens() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        model = "gemini-2.5-flash" if calls == 1 else "gemini-2.5-flash-lite"
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": f"models/{model}",
                        "supportedGenerationMethods": ["generateContent"],
                    }
                ],
                "nextPageToken": "repeated-token",
            },
            request=request,
        )

    http, adapter, _ = _make_adapter("gemini", handler)
    try:
        records = await adapter._load_live_models()
    finally:
        await http.aclose()

    assert calls == 2
    assert [record["id"] for record in records] == [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
    ]


@pytest.mark.asyncio
async def test_remote_ollama_catalog_does_not_require_inference_confirmation() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"model": "qwen3:4b-cloud"}]},
                request=request,
            )
        assert request.url.path == "/api/show"
        return httpx.Response(
            200,
            json={
                "capabilities": ["completion", "tools"],
                "model_info": {"qwen3.context_length": 40_960},
            },
            request=request,
        )

    config = ProviderConfig(name="ollama", api_keys=("ollama-key",))
    pool = KeyPool.from_provider(config)
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = _build_provider(
        get_provider_spec("ollama"),
        config,
        http,
        pool,
        _client_managed=True,
    )
    try:
        models = await adapter.list_free_models()
    finally:
        await http.aclose()

    assert [model.id for model in models] == ["qwen3:4b-cloud"]
    assert models[0].free_tier.status is FreeStatus.UNKNOWN
    assert models[0].context_window == 40_960


@pytest.mark.asyncio
async def test_openai_tool_calls_survive_nonstream_stream_and_cli_serialization() -> None:
    call = {
        "id": "call_weather",
        "type": "function",
        "function": {"name": "weather", "arguments": '{"city":"Madrid"}'},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if payload["stream"]:
            return httpx.Response(
                200,
                content=(
                    "data: "
                    + json.dumps(
                        {
                            "model": "llama-test",
                            "choices": [{"delta": {"tool_calls": [call]}}],
                        }
                    )
                    + "\n\ndata: [DONE]\n\n"
                ).encode(),
                request=request,
            )
        return httpx.Response(
            200,
            json={
                "model": "llama-test",
                "choices": [
                    {
                        "message": {"content": None, "tool_calls": [call]},
                        "finish_reason": "tool_calls",
                    }
                ],
            },
            request=request,
        )

    http, adapter, _ = _make_adapter("groq", handler)
    try:
        response = await adapter.chat(_request("llama-test"))
        chunks = [
            chunk
            async for chunk in adapter.stream_chat(_request("llama-test"))
        ]
    finally:
        await http.aclose()

    assert response.text == ""
    assert response.tool_calls[0]["id"] == "call_weather"
    assert chunks[0].delta == ""
    assert chunks[0].tool_calls[0]["function"]["name"] == "weather"
    assert _jsonable(response)["tool_calls"][0]["id"] == "call_weather"
    with pytest.raises(TypeError):
        response.tool_calls[0]["function"]["name"] = "mutated"


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["gemini", "cloudflare", "ollama"])
async def test_native_provider_tool_only_responses_are_not_dropped(provider: str) -> None:
    if provider == "gemini":
        call = {"name": "weather", "args": {"city": "Madrid"}}

        def handler(request: httpx.Request) -> httpx.Response:
            body = {
                "candidates": [
                    {
                        "content": {"parts": [{"functionCall": call}]},
                        "finishReason": "STOP",
                    }
                ]
            }
            if "streamGenerateContent" not in request.url.path:
                return httpx.Response(200, json=body, request=request)
            return httpx.Response(
                200,
                content=("data: " + json.dumps(body) + "\n\n").encode(),
                request=request,
            )

        model = "gemini-2.5-flash"
        options: dict[str, Any] = {}
    elif provider == "cloudflare":
        call = {
            "id": "call_weather",
            "type": "function",
            "function": {"name": "weather", "arguments": "{}"},
        }

        def handler(request: httpx.Request) -> httpx.Response:
            result = {
                "choices": [
                    {
                        "message": {"tool_calls": [call]},
                        "delta": {"tool_calls": [call]},
                        "finish_reason": "tool_calls",
                    }
                ]
            }
            if not json.loads(request.content)["stream"]:
                return httpx.Response(
                    200,
                    json={"success": True, "result": result},
                    request=request,
                )
            return httpx.Response(
                200,
                content=(
                    "data: "
                    + json.dumps(
                        {
                            "success": True,
                            "result": result,
                        }
                    )
                    + "\n\ndata: [DONE]\n\n"
                ).encode(),
                request=request,
            )

        model = "@cf/meta/test"
        options = {
            "account_id": "account-id",
            "no_paid_overage_confirmed": True,
        }
    else:
        call = {
            "id": "call_weather",
            "type": "function",
            "function": {"name": "weather", "arguments": {}},
        }

        def handler(request: httpx.Request) -> httpx.Response:
            body = {
                "model": "qwen3:4b-cloud",
                "message": {"tool_calls": [call]},
                "done": False,
            }
            if not json.loads(request.content)["stream"]:
                return httpx.Response(200, json=body, request=request)
            return httpx.Response(
                200,
                content=(json.dumps(body) + "\n").encode(),
                request=request,
            )

        model = "qwen3:4b-cloud"
        options = {"no_extra_usage_confirmed": True}

    http, adapter, _ = _make_adapter(
        provider,
        handler,
        options=options,
    )
    try:
        response = await adapter.chat(_request(model))
        chunks = [chunk async for chunk in adapter.stream_chat(_request(model))]
    finally:
        await http.aclose()

    assert response.text == ""
    assert response.tool_calls
    assert len(chunks) == 1
    assert chunks[0].delta == ""
    assert chunks[0].tool_calls[0]["name" if provider == "gemini" else "id"] == (
        "weather" if provider == "gemini" else "call_weather"
    )
