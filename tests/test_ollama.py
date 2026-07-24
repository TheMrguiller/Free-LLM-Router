from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from free_llm_router.config import ProviderConfig, RouterConfig  # noqa: E402
from free_llm_router.keys import KeyPool  # noqa: E402
from free_llm_router.providers import _build_provider  # noqa: E402
from free_llm_router.providers.ollama import _bounded_positive_int  # noqa: E402
from free_llm_router.registry import get_provider_spec  # noqa: E402
from free_llm_router.types import ChatRequest, FreeTierKind  # noqa: E402

Handler = Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]]


def _make_local_adapter(
    handler: Handler,
    *,
    options: dict[str, Any] | None = None,
):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    resolved_options: dict[str, Any] = {"local": True}
    if options:
        resolved_options.update(options)
    config = ProviderConfig(
        name="ollama",
        base_url="http://localhost:11434",
        options=resolved_options,
    )
    adapter = _build_provider(
        get_provider_spec("ollama"),
        config,
        client,
        KeyPool.from_provider(config),
        router=RouterConfig(
            default_cooldown_seconds=0,
            max_cooldown_seconds=0,
            base_backoff_seconds=0,
            max_backoff_seconds=0,
            jitter_ratio=0,
        ),
        _client_managed=True,
    )
    return adapter, client


@pytest.mark.asyncio
async def test_local_catalog_keeps_completion_models_and_chat_is_anonymous() -> None:
    show_calls: list[str] = []
    chat_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_calls
        assert "authorization" not in request.headers
        if request.method == "GET" and request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"model": "qwen3:4b"},
                        {"model": "nomic-embed-text:latest"},
                        {"model": "llava:7b"},
                        {"model": "unknown-capabilities:latest"},
                        {"model": "removed:latest"},
                        {"model": "qwen3:4b"},
                    ]
                },
                request=request,
            )
        if request.method == "POST" and request.url.path == "/api/show":
            model = json.loads(request.content)["model"]
            show_calls.append(model)
            if model == "removed:latest":
                return httpx.Response(404, json={"error": "not found"}, request=request)
            details = {
                "qwen3:4b": {
                    "capabilities": ["completion", "tools"],
                    "model_info": {"qwen3.context_length": 40960},
                },
                "nomic-embed-text:latest": {
                    "capabilities": ["embedding"],
                    "model_info": {"nomic-bert.context_length": 8192},
                },
                "llava:7b": {
                    "capabilities": ["completion", "vision"],
                    "model_info": {"llama.context_length": "32768"},
                },
                "unknown-capabilities:latest": {
                    "model_info": {"llama.context_length": 2048}
                },
            }
            return httpx.Response(200, json=details[model], request=request)
        if request.method == "POST" and request.url.path == "/api/chat":
            chat_calls += 1
            return httpx.Response(
                200,
                json={
                    "model": "qwen3:4b",
                    "message": {"content": "local response"},
                    "done": True,
                },
                request=request,
            )
        raise AssertionError(f"unexpected Ollama request: {request.method} {request.url.path}")

    adapter, client = _make_local_adapter(handler)
    try:
        models = await adapter.list_free_models()
        response = await adapter.chat(
            ChatRequest(
                model="qwen3:4b",
                messages=({"role": "user", "content": "hello"},),
            )
        )
    finally:
        await client.aclose()

    assert [model.id for model in models] == ["qwen3:4b", "llava:7b"]
    assert models[0].context_window == 40960
    assert models[1].context_window == 32768
    assert models[0].capabilities == frozenset({"completion", "tools"})
    assert models[1].capabilities == frozenset({"completion", "vision"})
    assert all(model.free_tier.kind is FreeTierKind.LOCAL for model in models)
    assert show_calls == [
        "qwen3:4b",
        "nomic-embed-text:latest",
        "llava:7b",
        "unknown-capabilities:latest",
        "removed:latest",
    ]
    assert chat_calls == 1
    assert response.text == "local response"
    assert response.credential_id == "anonymous"


@pytest.mark.asyncio
async def test_model_detail_concurrency_is_capped_without_losing_models() -> None:
    model_count = 70
    active = 0
    peak = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal active, peak
        assert "authorization" not in request.headers
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"model": f"chat-model-{index}"} for index in range(model_count)
                    ]
                },
                request=request,
            )
        assert request.url.path == "/api/show"
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0.001)
        finally:
            active -= 1
        return httpx.Response(
            200,
            json={"capabilities": ["completion"]},
            request=request,
        )

    adapter, client = _make_local_adapter(
        handler,
        options={"model_detail_concurrency": 10_000},
    )
    try:
        models = await adapter.list_free_models()
    finally:
        await client.aclose()

    assert len(models) == model_count
    assert peak == 32
    assert active == 0


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, 8),
        (0, 8),
        (-1, 8),
        (True, 8),
        ("16", 8),
        (1, 1),
        (12, 12),
        (10_000, 32),
    ],
)
def test_model_detail_concurrency_option_is_bounded(value: Any, expected: int) -> None:
    assert _bounded_positive_int(value, default=8, maximum=32) == expected
