from __future__ import annotations

from types import MappingProxyType

import httpx
import pytest

from free_llm_router.config import ProviderConfig
from free_llm_router.keys import KeyPool
from free_llm_router.providers import _build_provider
from free_llm_router.registry import get_provider_spec, load_registry
from free_llm_router.types import FreeStatus, FreeTierKind


def test_registry_contains_the_verified_provider_scope() -> None:
    registry = load_registry()

    assert registry.verified_at == "2026-07-23"
    assert set(registry.providers) == {
        "ai21",
        "cerebras",
        "cloudflare",
        "cohere",
        "dashscope",
        "deepseek",
        "fireworks",
        "gemini",
        "groq",
        "huggingface",
        "ibm",
        "llm7",
        "mistral",
        "modelscope",
        "nvidia",
        "ollama",
        "openrouter",
        "sambanova",
        "scaleway",
        "siliconflow",
        "vercel",
        "zai",
    }

    assert get_provider_spec("sambanova").free_kind is FreeTierKind.NONE
    assert get_provider_spec("deepseek").free_status is FreeStatus.PAID
    for name in ("ai21", "dashscope", "fireworks", "scaleway"):
        spec = get_provider_spec(name)
        assert spec.free_kind is FreeTierKind.TRIAL_CREDIT
        assert spec.free_status is FreeStatus.TRIAL_ONLY
        assert not spec.automatic
        assert spec.required_options
    assert get_provider_spec("ibm").free_kind is FreeTierKind.RECURRING_QUOTA
    assert get_provider_spec("ibm").required_options == (
        "project_id",
        "lite_plan_confirmed",
    )
    assert get_provider_spec("llm7").free_kind is FreeTierKind.RECURRING_QUOTA
    assert get_provider_spec("llm7").required_options == ("free_token_confirmed",)
    assert get_provider_spec("scaleway").requires_allow_paid
    assert get_provider_spec("scaleway").discovery.value == "static_intersection"
    assert get_provider_spec("cerebras").static_free_models == (
        "gpt-oss-120b",
        "zai-glm-4.7",
    )


def test_registry_free_tier_evidence_is_still_current() -> None:
    """Fail CI when dated free-tier evidence expires and needs a manual refresh.

    This does not call vendor APIs. It only asserts that built-in evidence has
    not passed ``evidence_expires_at``. Re-verify official docs and bump the
    registry when this fails.
    """

    expired = [
        f"{spec.name} (expired {spec.evidence_expires_at})"
        for spec in load_registry().providers.values()
        if not spec.evidence_is_current
    ]
    assert not expired, "refresh providers.json evidence: " + ", ".join(expired)


@pytest.mark.asyncio
async def test_every_registry_adapter_can_be_built() -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(500, request=request))
    ) as http:
        for spec in load_registry().providers.values():
            options: dict[str, object] = {
                option: True for option in spec.required_options if option.endswith("_confirmed")
            }
            for option in spec.required_options:
                if option not in options:
                    options[option] = "test-value"
            config = ProviderConfig(
                name=spec.name,
                options=MappingProxyType(options),
            )
            adapter = _build_provider(
                spec,
                config,
                http,
                KeyPool(()),
                _client_managed=True,
            )
            assert adapter.name == spec.name
            adapter.cancel_model_discovery()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "catalog_payload", "expected_model"),
    [
        (
            "fireworks",
            {
                "models": [
                    {
                        "name": "accounts/fireworks/models/test-chat",
                        "supports_serverless": True,
                        "useHfApplyChatTemplate": True,
                    }
                ]
            },
            "accounts/fireworks/models/test-chat",
        ),
        (
            "scaleway",
            {
                "data": [
                    {"id": "glm-5.2", "owned_by": "test"},
                    {"id": "qwen3-embedding-8b", "owned_by": "test"},
                ]
            },
            "glm-5.2",
        ),
    ],
)
async def test_trial_catalogs_require_economic_confirmations(
    provider: str,
    catalog_payload: object,
    expected_model: str,
) -> None:
    spec = get_provider_spec(provider)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=catalog_payload, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        unconfirmed = _build_provider(
            spec,
            ProviderConfig(name=provider, api_keys=("trial-key",)),
            http,
            KeyPool(("trial-key",)),
            _client_managed=True,
        )
        unknown = await unconfirmed.list_free_models()
        assert [model.id for model in unknown] == [expected_model]
        assert all(model.free_tier.status is FreeStatus.UNKNOWN for model in unknown)

    options = {option: True for option in spec.required_options if option.endswith("_confirmed")}
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        confirmed = _build_provider(
            spec,
            ProviderConfig(
                name=provider,
                api_keys=("trial-key",),
                options=options,
            ),
            http,
            KeyPool(("trial-key",)),
            _client_managed=True,
        )
        trial = await confirmed.list_free_models()
        assert [model.id for model in trial] == [expected_model]
        assert all(model.free_tier.status is FreeStatus.TRIAL_ONLY for model in trial)


@pytest.mark.asyncio
async def test_fireworks_catalog_paginates_with_a_bounded_page_count() -> None:
    spec = get_provider_spec("fireworks")
    page_tokens: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer trial-key"
        assert request.url.params["filter"] == "supports_serverless=true"
        assert request.url.params["pageSize"] == "2"
        token = request.url.params.get("pageToken")
        page_tokens.append(token)
        if token is None:
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "accounts/fireworks/models/first",
                            "conversationConfig": {"style": "chat"},
                        }
                    ],
                    "nextPageToken": "next/token",
                },
                request=request,
            )
        assert token == "next/token"
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "accounts/fireworks/models/second",
                        "supportsTools": True,
                    }
                ],
                # The configured hard request bound must stop this third page.
                "nextPageToken": "must-not-be-requested",
            },
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = _build_provider(
            spec,
            ProviderConfig(
                name="fireworks",
                api_keys=("trial-key",),
                options={
                    "trial_credit_remaining_confirmed": True,
                    "no_payment_method_confirmed": True,
                    "models_page_size": 2,
                    "model_catalog_max_pages": 2,
                },
            ),
            http,
            KeyPool(("trial-key",)),
            _client_managed=True,
        )
        models = await adapter.list_free_models()

    assert [model.id for model in models] == [
        "accounts/fireworks/models/first",
        "accounts/fireworks/models/second",
    ]
    assert page_tokens == [None, "next/token"]


@pytest.mark.asyncio
async def test_fireworks_catalog_requires_affirmative_chat_metadata() -> None:
    spec = get_provider_spec("fireworks")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "accounts/fireworks/models/chat-template",
                        "useHfApplyChatTemplate": True,
                    },
                    {
                        "name": "accounts/fireworks/models/chat-conversation",
                        "conversationConfig": {"template": "chat"},
                    },
                    {
                        "name": "accounts/fireworks/models/chat-tools",
                        "supportsTools": True,
                    },
                    {
                        "name": "accounts/fireworks/models/embedding",
                        "kind": "EMBEDDING_MODEL",
                        "useHfApplyChatTemplate": True,
                    },
                    {
                        "name": "accounts/fireworks/models/reranker",
                        "baseModelDetails": {"modelType": "RERANKER"},
                        "supportsTools": True,
                    },
                    {"name": "accounts/fireworks/models/unknown"},
                ]
            },
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = _build_provider(
            spec,
            ProviderConfig(name="fireworks", api_keys=("trial-key",)),
            http,
            KeyPool(("trial-key",)),
            _client_managed=True,
        )
        models = await adapter.list_free_models()

    assert [model.id for model in models] == [
        "accounts/fireworks/models/chat-template",
        "accounts/fireworks/models/chat-conversation",
        "accounts/fireworks/models/chat-tools",
    ]


@pytest.mark.asyncio
async def test_nvidia_catalog_excludes_non_chat_models() -> None:
    spec = get_provider_spec("nvidia")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "meta/llama-3.3-70b-instruct"},
                    {"id": "nvidia/nemotron-3-super", "task": "chat"},
                    {"id": "nvidia/nv-embedqa-e5-v5"},
                    {"id": "nvidia/llama-nemotron-rerank-1b-v2"},
                    {"id": "nvidia/parakeet-ctc-1.1b"},
                    {"id": "baai/bge-m3"},
                    {"id": "google/diffusiongemma-26b-a4b-it"},
                    {"id": "nvidia/nemotron-parse"},
                    {"id": "nvidia/nemotron-4-340b-reward"},
                    {"id": "vendor/opaque-minimal-shape"},
                    {"id": "vendor/opaque", "model_type": "embedding"},
                    {
                        "id": "vendor/capability-chat",
                        "capabilities": ["/v1/chat/completions"],
                    },
                    {
                        "id": "vendor/capability-embedding",
                        "capabilities": ["/v1/embeddings"],
                    },
                ]
            },
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = _build_provider(
            spec,
            ProviderConfig(name="nvidia", api_keys=("developer-key",)),
            http,
            KeyPool(("developer-key",)),
            _client_managed=True,
        )
        models = await adapter.list_free_models()

    assert [model.id for model in models] == [
        "meta/llama-3.3-70b-instruct",
        "nvidia/nemotron-3-super",
        "vendor/capability-chat",
    ]


@pytest.mark.asyncio
async def test_scaleway_intersects_live_catalog_with_official_serverless_chat_snapshot() -> None:
    spec = get_provider_spec("scaleway")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "glm-5.2"},
                    {"id": "qwen3.6-35b-a3b"},
                    {"id": "whisper-large-v3"},
                    {"id": "qwen3-embedding-8b"},
                    {"id": "unreviewed-chat-model"},
                ]
            },
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = _build_provider(
            spec,
            ProviderConfig(name="scaleway", api_keys=("trial-key",)),
            http,
            KeyPool(("trial-key",)),
            _client_managed=True,
        )
        models = await adapter.list_free_models()

    assert [model.id for model in models] == ["glm-5.2", "qwen3.6-35b-a3b"]


def test_dashscope_snapshot_contains_only_reviewed_current_chat_ids() -> None:
    models = set(get_provider_spec("dashscope").static_free_models)

    assert {
        "qwen3.7-plus",
        "qwen3.7-plus-2026-05-26",
        "qwen3.6-plus",
        "qwen3.6-plus-2026-04-02",
        "qwen3.6-35b-a3b",
        "qwen3.5-397b-a17b",
        "qwen3-coder-next",
        "deepseek-v4-pro",
        "deepseek-v3.2",
    } <= models
    assert all(
        marker not in model
        for model in models
        for marker in ("embed", "rerank", "whisper", "tts")
    )


@pytest.mark.asyncio
async def test_siliconflow_never_assumes_every_non_pro_model_is_free() -> None:
    spec = get_provider_spec("siliconflow")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["type"] == "text"
        assert request.url.params["sub_type"] == "chat"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "Qwen/Qwen2.5-7B-Instruct"},
                    {"id": "Vendor/Paid-Without-Pro-Prefix"},
                    {"id": "Pro/Qwen/Qwen2.5-7B-Instruct"},
                ]
            },
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = _build_provider(
            spec,
            ProviderConfig(
                name="siliconflow",
                api_keys=("free-key",),
                options={"identity_verified_confirmed": True},
            ),
            http,
            KeyPool(("free-key",)),
            _client_managed=True,
        )
        models = await adapter.list_free_models()

    assert [model.id for model in models] == ["Qwen/Qwen2.5-7B-Instruct"]
    assert models[0].free_tier.status is FreeStatus.VERIFIED_FREE


@pytest.mark.asyncio
async def test_llm7_catalog_only_admits_explicit_free_chat_records() -> None:
    spec = get_provider_spec("llm7")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://api.llm7.io/v1/models"
        assert "authorization" not in request.headers
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {
                        "id": "free-chat",
                        "model_type": "chat",
                        "tier": "turbo",
                        "usage_based_only": False,
                        "context_window": {"tokens": 128_000, "chars": None},
                        "stream": True,
                        "tools_calling": True,
                    },
                    {
                        "id": "paid-chat",
                        "model_type": "chat",
                        "tier": "pro",
                        "usage_based_only": True,
                    },
                    {
                        "id": "paid-balance-chat",
                        "model_type": "chat",
                        "tier": "turbo",
                        "usage_based_only": True,
                    },
                    {
                        "id": "unknown-tier-chat",
                        "model_type": "chat",
                        "usage_based_only": False,
                    },
                    {
                        "id": "free-image",
                        "model_type": "image",
                        "tier": "turbo",
                        "usage_based_only": False,
                    },
                ],
            },
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = _build_provider(
            spec,
            ProviderConfig(
                name="llm7",
                api_keys=("free-token",),
                options={"free_token_confirmed": True},
            ),
            http,
            KeyPool(("free-token",)),
            _client_managed=True,
        )
        models = await adapter.list_free_models()

    assert [model.id for model in models] == ["free-chat", "default", "fast"]
    assert models[0].context_window == 128_000
    assert models[0].capabilities == frozenset({"streaming", "tools"})
    assert all(model.free_tier.status is FreeStatus.PLAN_INCLUDED for model in models)


@pytest.mark.asyncio
async def test_ai21_static_trial_catalog_requires_both_safety_confirmations() -> None:
    spec = get_provider_spec("ai21")

    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: None)) as http:
        unconfirmed = _build_provider(
            spec,
            ProviderConfig(name="ai21", api_keys=("trial-key",)),
            http,
            KeyPool(("trial-key",)),
            _client_managed=True,
        )
        unknown = await unconfirmed.list_free_models()

        confirmed = _build_provider(
            spec,
            ProviderConfig(
                name="ai21",
                api_keys=("trial-key",),
                options={
                    "trial_credit_remaining_confirmed": True,
                    "no_billing_information_confirmed": True,
                },
            ),
            http,
            KeyPool(("trial-key",)),
            _client_managed=True,
        )
        trial = await confirmed.list_free_models()

    assert [model.id for model in unknown] == ["jamba-large", "jamba-mini"]
    assert all(model.free_tier.status is FreeStatus.UNKNOWN for model in unknown)
    assert [model.id for model in trial] == ["jamba-large", "jamba-mini"]
    assert all(model.free_tier.status is FreeStatus.TRIAL_ONLY for model in trial)
