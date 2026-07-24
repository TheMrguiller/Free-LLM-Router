from __future__ import annotations

import asyncio
import math
import sys
import threading
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import free_llm_router.client as client_module  # noqa: E402
from free_llm_router.client import AsyncLLMClient, LLMClient  # noqa: E402
from free_llm_router.config import FreeLLMConfig, ProviderConfig, TransportConfig  # noqa: E402
from free_llm_router.errors import (  # noqa: E402
    ClientClosedError,
    ConfigurationError,
    NoFreeModelsError,
    ProviderError,
    StreamInterruptedError,
)
from free_llm_router.registry import ProviderSpec, get_provider_spec  # noqa: E402
from free_llm_router.types import (  # noqa: E402
    ChatRequest,
    ChatResponse,
    DiscoverySource,
    FreeTierInfo,
    ModelInfo,
    ProviderHealth,
    RouteTarget,
    StreamChunk,
    Usage,
)


@dataclass(slots=True)
class AdapterBehavior:
    chat_result: ChatResponse | BaseException | None = None
    stream_events: tuple[StreamChunk | BaseException, ...] = ()
    models_result: tuple[ModelInfo, ...] | BaseException = ()
    chat_requests: list[ChatRequest] = field(default_factory=list)
    stream_requests: list[ChatRequest] = field(default_factory=list)
    model_refreshes: list[bool] = field(default_factory=list)
    loop_ids: list[int] = field(default_factory=list)
    thread_ids: list[int] = field(default_factory=list)


class FakeAdapter:
    """Small duck-typed adapter used to keep all client tests offline."""

    def __init__(self, spec: ProviderSpec, behavior: AdapterBehavior) -> None:
        self.spec = spec
        self.behavior = behavior

    async def list_free_models(self, refresh: bool = False) -> tuple[ModelInfo, ...]:
        self.behavior.model_refreshes.append(refresh)
        result = self.behavior.models_result
        if isinstance(result, BaseException):
            raise result
        if not result and self.spec.default_model is not None:
            return (model_info(self.spec, self.spec.default_model),)
        return result

    async def chat(self, request: ChatRequest) -> ChatResponse:
        self.behavior.chat_requests.append(request)
        self.behavior.loop_ids.append(id(asyncio.get_running_loop()))
        self.behavior.thread_ids.append(threading.get_ident())
        result = self.behavior.chat_result
        if isinstance(result, BaseException):
            raise result
        if result is None:
            raise AssertionError(f"No chat result configured for {self.spec.name}")
        return result

    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        self.behavior.stream_requests.append(request)
        for event in self.behavior.stream_events:
            if isinstance(event, BaseException):
                raise event
            yield event

    def validate_inference_configuration(self) -> None:
        return None

    def health(self) -> ProviderHealth:
        return ProviderHealth(
            name=self.spec.name,
            configured_keys=1,
            ready_keys=1,
            cooling_keys=0,
            disabled_keys=0,
            in_flight=0,
        )

    def clear_model_cache(self) -> None:
        return None


class CountingHTTPClient:
    def __init__(self) -> None:
        self.close_calls = 0

    async def aclose(self) -> None:
        self.close_calls += 1


def make_config(*providers: str) -> FreeLLMConfig:
    return FreeLLMConfig(
        providers=MappingProxyType(
            {
                name: ProviderConfig(name=name, api_keys=(f"synthetic-{name}-key",))
                for name in providers
            }
        )
    )


def response(provider: str, model: str, text: str = "ok") -> ChatResponse:
    return ChatResponse(
        provider=provider,
        model=model,
        text=text,
        finish_reason="stop",
        usage=Usage(input_tokens=1, output_tokens=1, total_tokens=2),
        latency_seconds=0.001,
        credential_id="credential-test-id",
        raw=MappingProxyType({}),
    )


def chunk(provider: str, model: str, delta: str) -> StreamChunk:
    return StreamChunk(provider=provider, model=model, delta=delta)


def model_info(spec: ProviderSpec, model_id: str) -> ModelInfo:
    return ModelInfo(
        provider=spec.name,
        id=model_id,
        name=model_id,
        free_tier=FreeTierInfo(
            status=spec.free_status,
            kind=spec.free_kind,
            source=DiscoverySource.PROVIDER_API,
            evidence_url=spec.evidence_url,
            verified_at=spec.verified_at,
        ),
    )


def install_fake_factory(
    monkeypatch: pytest.MonkeyPatch,
    behaviors: Mapping[str, AdapterBehavior],
) -> dict[str, FakeAdapter]:
    adapters: dict[str, FakeAdapter] = {}

    def factory(spec: ProviderSpec, *_: Any, **__: Any) -> FakeAdapter:
        adapter = FakeAdapter(spec, behaviors.setdefault(spec.name, AdapterBehavior()))
        adapters[spec.name] = adapter
        return adapter

    monkeypatch.setattr(client_module, "_build_provider", factory)
    return adapters


@pytest.mark.asyncio
async def test_auto_uses_registry_priority_and_fails_over(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    behaviors = {
        "gemini": AdapterBehavior(chat_result=ProviderError("gemini", "temporary", retryable=True)),
        "openrouter": AdapterBehavior(
            chat_result=response("openrouter", "openrouter/free", "fallback")
        ),
    }
    install_fake_factory(monkeypatch, behaviors)
    client = AsyncLLMClient(
        # Deliberately reverse priority order in configuration.
        make_config("openrouter", "gemini"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )

    original_gemini_chat = client._adapters["gemini"].chat
    original_openrouter_chat = client._adapters["openrouter"].chat

    async def gemini_chat(request: ChatRequest) -> ChatResponse:
        calls.append("gemini")
        return await original_gemini_chat(request)

    async def openrouter_chat(request: ChatRequest) -> ChatResponse:
        calls.append("openrouter")
        return await original_openrouter_chat(request)

    monkeypatch.setattr(client._adapters["gemini"], "chat", gemini_chat)
    monkeypatch.setattr(client._adapters["openrouter"], "chat", openrouter_chat)

    result = await client.chat("auto", [{"role": "user", "content": "hello"}])

    assert calls == ["gemini", "openrouter"]
    assert result.provider == "openrouter"
    assert result.text == "fallback"
    assert result.attempts == (
        "gemini:gemini-3.5-flash-lite",
        "openrouter:openrouter/free",
    )


@pytest.mark.asyncio
async def test_undocumented_auto_profiles_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_factory(monkeypatch, {})
    client = AsyncLLMClient(
        make_config("openrouter"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )

    with pytest.raises(ValueError, match="supported automatic route is 'auto'"):
        await client.chat("auto:fast", [{"role": "user", "content": "hello"}])


@pytest.mark.asyncio
async def test_auto_accepts_a_configured_default_when_registry_has_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = get_provider_spec("ibm")
    behaviors = {
        "ibm": AdapterBehavior(
            chat_result=response("ibm", "configured-model"),
            models_result=(model_info(spec, "configured-model"),),
        )
    }
    install_fake_factory(monkeypatch, behaviors)
    config = FreeLLMConfig(
        providers=MappingProxyType(
            {
                "ibm": ProviderConfig(
                    name="ibm",
                    api_keys=("synthetic-ibm-key",),
                    default_model="configured-model",
                    options=MappingProxyType({"automatic": True}),
                )
            }
        )
    )
    client = AsyncLLMClient(
        config,
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )

    result = await client.chat("auto", [{"role": "user", "content": "hello"}])

    assert result.provider == "ibm"
    assert result.model == "configured-model"
    assert [request.model for request in behaviors["ibm"].chat_requests] == ["configured-model"]


@pytest.mark.asyncio
async def test_explicit_trial_requires_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = get_provider_spec("cohere")
    behaviors = {
        "cohere": AdapterBehavior(
            chat_result=response("cohere", "command-test"),
            models_result=(model_info(spec, "command-test"),),
        )
    }
    install_fake_factory(monkeypatch, behaviors)
    client = AsyncLLMClient(
        make_config("cohere"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )
    messages = [{"role": "user", "content": "hello"}]

    with pytest.raises(NoFreeModelsError, match="include_trials=True"):
        await client.chat("cohere:command-test", messages)

    result = await client.chat(
        "cohere:command-test",
        messages,
        include_trials=True,
    )
    assert result.provider == "cohere"
    assert len(behaviors["cohere"].chat_requests) == 1


@pytest.mark.asyncio
async def test_trial_with_automatic_paid_overage_requires_both_opt_ins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = get_provider_spec("scaleway")
    behaviors = {
        "scaleway": AdapterBehavior(
            chat_result=response("scaleway", "test-chat"),
            models_result=(model_info(spec, "test-chat"),),
        )
    }
    install_fake_factory(monkeypatch, behaviors)
    client = AsyncLLMClient(
        make_config("scaleway"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )
    messages = [{"role": "user", "content": "hello"}]

    with pytest.raises(NoFreeModelsError, match="include_trials=True"):
        await client.chat("scaleway:test-chat", messages)
    with pytest.raises(NoFreeModelsError, match="automatically incur charges"):
        await client.chat("scaleway:test-chat", messages, include_trials=True)
    assert behaviors["scaleway"].chat_requests == []

    result = await client.chat(
        "scaleway:test-chat",
        messages,
        include_trials=True,
        allow_paid=True,
    )
    assert result.provider == "scaleway"
    assert len(behaviors["scaleway"].chat_requests) == 1

    # Model discovery itself is read-only and remains available when trials are
    # requested; ``allow_paid`` is an inference authorization, not a catalog flag.
    models = await client.list_free_models("scaleway", include_trials=True)
    assert [model.id for model in models] == ["test-chat"]


@pytest.mark.asyncio
async def test_explicit_paid_provider_requires_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    behaviors = {"deepseek": AdapterBehavior(chat_result=response("deepseek", "deepseek-chat"))}
    install_fake_factory(monkeypatch, behaviors)
    client = AsyncLLMClient(
        make_config("deepseek"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )
    messages = [{"role": "user", "content": "hello"}]

    with pytest.raises(NoFreeModelsError, match="allow_paid=True"):
        await client.chat("deepseek:deepseek-chat", messages)

    result = await client.chat(
        "deepseek:deepseek-chat",
        messages,
        allow_paid=True,
    )
    assert result.provider == "deepseek"
    assert len(behaviors["deepseek"].chat_requests) == 1


@pytest.mark.asyncio
async def test_economic_opt_ins_require_actual_booleans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_factory(
        monkeypatch,
        {"deepseek": AdapterBehavior(chat_result=response("deepseek", "deepseek-chat"))},
    )
    client = AsyncLLMClient(
        make_config("deepseek"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )
    messages = [{"role": "user", "content": "hello"}]

    with pytest.raises(TypeError, match="allow_paid must be a boolean"):
        await client.chat(
            "deepseek:deepseek-chat",
            messages,
            allow_paid="false",  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="include_trials must be a boolean"):
        await client.list_free_models(include_trials=1)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="providers must be a sequence"):
        await client.chat("auto", messages, providers="deepseek")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="contain only strings"):
        await client.chat("auto", messages, providers=[1])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="empty names"):
        await client.chat("auto", messages, providers=[" "])


@pytest.mark.asyncio
async def test_paid_model_on_free_provider_is_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = get_provider_spec("openrouter")
    behaviors = {
        "openrouter": AdapterBehavior(
            chat_result=response("openrouter", "vendor/paid-model"),
            models_result=(model_info(spec, "vendor/free-model:free"),),
        )
    }
    install_fake_factory(monkeypatch, behaviors)
    client = AsyncLLMClient(
        make_config("openrouter"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )
    messages = [{"role": "user", "content": "hello"}]

    with pytest.raises(NoFreeModelsError, match="not verified"):
        await client.chat("openrouter:vendor/paid-model", messages)
    assert behaviors["openrouter"].chat_requests == []

    result = await client.chat(
        "openrouter:vendor/paid-model",
        messages,
        allow_paid=True,
    )
    assert result.model == "vendor/paid-model"


@pytest.mark.asyncio
async def test_custom_base_url_needs_confirmation_and_never_inherits_free_evidence() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.method)
        if request.method == "GET":
            return httpx.Response(
                200,
                json={"data": [{"id": "llama-3.1-8b-instant"}]},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "custom"}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        unconfirmed = FreeLLMConfig(
            providers=MappingProxyType(
                {
                    "groq": ProviderConfig(
                        name="groq",
                        api_keys=("synthetic-key",),
                        base_url="https://paid-compatible.example/v1",
                        options={"free_plan_confirmed": True},
                    )
                }
            )
        )
        unconfirmed_client = AsyncLLMClient(unconfirmed, http_client=http)
        with pytest.raises(ConfigurationError, match="custom_base_url_confirmed"):
            await unconfirmed_client.chat(
                "groq:llama-3.1-8b-instant",
                [{"role": "user", "content": "hello"}],
                allow_paid=True,
            )
        assert calls == []

        confirmed = FreeLLMConfig(
            providers=MappingProxyType(
                {
                    "groq": ProviderConfig(
                        name="groq",
                        api_keys=("synthetic-key",),
                        base_url="https://paid-compatible.example/v1",
                        options={
                            "free_plan_confirmed": True,
                            "custom_base_url_confirmed": True,
                        },
                    )
                }
            )
        )
        client = AsyncLLMClient(confirmed, http_client=http)
        models = await client.list_free_models("groq")
        assert models[0].free_tier.status.value == "unknown"
        with pytest.raises(NoFreeModelsError, match="not verified"):
            await client.chat(
                "groq:llama-3.1-8b-instant",
                [{"role": "user", "content": "hello"}],
            )
        assert calls == ["GET"]

        result = await client.chat(
            "groq:llama-3.1-8b-instant",
            [{"role": "user", "content": "hello"}],
            allow_paid=True,
        )
        assert result.text == "custom"
        assert calls == ["GET", "POST"]


@pytest.mark.asyncio
async def test_billable_provider_options_require_paid_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = get_provider_spec("openrouter")
    behavior = AdapterBehavior(
        chat_result=response("openrouter", "openrouter/free"),
        models_result=(model_info(spec, "openrouter/free"),),
    )
    install_fake_factory(monkeypatch, {"openrouter": behavior})
    client = AsyncLLMClient(
        make_config("openrouter"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )
    messages = [{"role": "user", "content": "hello"}]

    with pytest.raises(NoFreeModelsError, match="billable"):
        await client.chat(
            "openrouter:openrouter/free",
            messages,
            provider_options={"plugins": [{"id": "web"}]},
        )
    assert behavior.chat_requests == []

    with pytest.raises(NoFreeModelsError, match="hosted tool"):
        await client.chat(
            "openrouter:openrouter/free",
            messages,
            tools=({"type": "web_search"},),
        )

    await client.chat(
        "openrouter:openrouter/free",
        messages,
        provider_options={"plugins": [{"id": "web"}]},
        allow_paid=True,
    )
    assert len(behavior.chat_requests) == 1


@pytest.mark.asyncio
async def test_every_nonempty_provider_options_mapping_requires_paid_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = get_provider_spec("openrouter")
    behavior = AdapterBehavior(
        chat_result=response("openrouter", "openrouter/free"),
        models_result=(model_info(spec, "openrouter/free"),),
    )
    install_fake_factory(monkeypatch, {"openrouter": behavior})
    client = AsyncLLMClient(
        make_config("openrouter"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )
    for options in (
        {"safe_extension": True},
        {"service_tier": "auto"},
        {"enable_search": True},
    ):
        with pytest.raises(NoFreeModelsError, match="advanced provider controls"):
            await client.chat(
                "openrouter:openrouter/free",
                [{"role": "user", "content": "hello"}],
                provider_options=options,
            )
    assert behavior.chat_requests == []


@pytest.mark.asyncio
async def test_huggingface_bill_to_header_requires_paid_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = get_provider_spec("huggingface")
    behavior = AdapterBehavior(
        chat_result=response("huggingface", "test-chat"),
        models_result=(model_info(spec, "test-chat"),),
    )
    install_fake_factory(monkeypatch, {"huggingface": behavior})
    config = FreeLLMConfig(
        providers=MappingProxyType(
            {
                "huggingface": ProviderConfig(
                    name="huggingface",
                    api_keys=("synthetic-hf-key",),
                    headers=MappingProxyType({"X-HF-Bill-To": "example-org"}),
                )
            }
        )
    )
    client = AsyncLLMClient(
        config,
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )

    with pytest.raises(NoFreeModelsError, match="X-HF-Bill-To"):
        await client.chat(
            "huggingface:test-chat",
            [{"role": "user", "content": "hello"}],
        )
    assert behavior.chat_requests == []

    result = await client.chat(
        "huggingface:test-chat",
        [{"role": "user", "content": "hello"}],
        allow_paid=True,
    )
    assert result.provider == "huggingface"


@pytest.mark.asyncio
async def test_expired_cached_model_cannot_authorize_free_inference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = get_provider_spec("zai")
    expired = replace(
        model_info(spec, "glm-4.5-flash"),
        free_tier=replace(
            model_info(spec, "glm-4.5-flash").free_tier,
            expires_at="2000-01-01",
        ),
    )
    behavior = AdapterBehavior(
        chat_result=response("zai", "glm-4.5-flash"),
        models_result=(expired,),
    )
    install_fake_factory(monkeypatch, {"zai": behavior})
    client = AsyncLLMClient(
        make_config("zai"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )

    with pytest.raises(NoFreeModelsError, match="not verified"):
        await client.chat(
            "zai:glm-4.5-flash",
            [{"role": "user", "content": "hello"}],
        )
    assert behavior.chat_requests == []


@pytest.mark.asyncio
async def test_local_ollama_auto_ignores_cloud_evidence_expiry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = get_provider_spec("ollama")
    behavior = AdapterBehavior(
        chat_result=response("ollama", "local-chat"),
        models_result=(model_info(spec, "local-chat"),),
    )
    install_fake_factory(monkeypatch, {"ollama": behavior})
    config = FreeLLMConfig(
        providers=MappingProxyType(
            {
                "ollama": ProviderConfig(
                    name="ollama",
                    base_url="http://127.0.0.1:11434",
                    default_model="local-chat",
                    options=MappingProxyType({"local": True}),
                )
            }
        )
    )
    client = AsyncLLMClient(
        config,
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )
    client._adapters["ollama"].spec = replace(
        client._adapters["ollama"].spec,
        evidence_expires_at="2000-01-01",
    )

    result = await client.chat("auto", [{"role": "user", "content": "hello"}])

    assert result.provider == "ollama"


@pytest.mark.asyncio
async def test_auto_validates_registry_default_against_free_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = get_provider_spec("openrouter")
    behavior = AdapterBehavior(
        chat_result=response("openrouter", "openrouter/free"),
        models_result=(model_info(spec, "vendor/other-free:free"),),
    )
    install_fake_factory(monkeypatch, {"openrouter": behavior})
    config = FreeLLMConfig(
        providers=MappingProxyType(
            {
                "openrouter": ProviderConfig(
                    name="openrouter",
                    api_keys=("synthetic-key",),
                    default_model="vendor/paid-default",
                )
            }
        )
    )
    client = AsyncLLMClient(
        config,
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )

    with pytest.raises(NoFreeModelsError):
        await client.chat("auto", [{"role": "user", "content": "hello"}])
    assert behavior.chat_requests == []


@pytest.mark.asyncio
async def test_local_ollama_remains_automatic_while_cloud_default_is_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    behavior = AdapterBehavior(chat_result=response("ollama", "gpt-oss:20b"))
    install_fake_factory(monkeypatch, {"ollama": behavior})
    local = FreeLLMConfig(
        providers=MappingProxyType(
            {
                "ollama": ProviderConfig(
                    name="ollama",
                    base_url="http://localhost:11434",
                )
            }
        )
    )
    client = AsyncLLMClient(
        local,
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )

    result = await client.chat("auto", [{"role": "user", "content": "hello"}])
    assert result.provider == "ollama"


@pytest.mark.asyncio
async def test_stream_fails_over_only_before_first_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    behaviors = {
        "gemini": AdapterBehavior(stream_events=(RuntimeError("prelude failed"),)),
        "openrouter": AdapterBehavior(
            stream_events=(
                chunk("openrouter", "openrouter/free", "fall"),
                chunk("openrouter", "openrouter/free", "back"),
            )
        ),
    }
    install_fake_factory(monkeypatch, behaviors)
    client = AsyncLLMClient(
        make_config("openrouter", "gemini"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )

    chunks = [
        item async for item in client.stream_chat("auto", [{"role": "user", "content": "hello"}])
    ]

    assert [item.delta for item in chunks] == ["fall", "back"]
    assert len(behaviors["gemini"].stream_requests) == 1
    assert len(behaviors["openrouter"].stream_requests) == 1


@pytest.mark.asyncio
async def test_stream_never_fails_over_after_first_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    behaviors = {
        "gemini": AdapterBehavior(
            stream_events=(
                chunk("gemini", "gemini-3.5-flash-lite", "already delivered"),
                RuntimeError("connection lost"),
            )
        ),
        "openrouter": AdapterBehavior(
            stream_events=(chunk("openrouter", "openrouter/free", "duplicate"),)
        ),
    }
    install_fake_factory(monkeypatch, behaviors)
    client = AsyncLLMClient(
        make_config("openrouter", "gemini"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )
    delivered: list[StreamChunk] = []

    with pytest.raises(StreamInterruptedError) as caught:
        async for item in client.stream_chat("auto", [{"role": "user", "content": "hello"}]):
            delivered.append(item)

    assert [item.delta for item in delivered] == ["already delivered"]
    assert caught.value.provider == "gemini"
    assert caught.value.chunks_delivered == 1
    assert behaviors["openrouter"].stream_requests == []


@pytest.mark.asyncio
async def test_aggregate_catalog_isolates_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    behaviors = {
        "gemini": AdapterBehavior(),
        "openrouter": AdapterBehavior(models_result=RuntimeError("catalog unavailable")),
    }
    adapters = install_fake_factory(monkeypatch, behaviors)
    client = AsyncLLMClient(
        make_config("openrouter", "gemini"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )
    gemini_spec = adapters["gemini"].spec
    behaviors["gemini"].models_result = (model_info(gemini_spec, "gemini-test-free"),)

    models = await client.list_free_models(refresh=True)

    assert [item.ref for item in models] == ["gemini:gemini-test-free"]
    assert client.catalog_errors == {"openrouter": "RuntimeError: catalog unavailable"}
    assert behaviors["gemini"].model_refreshes == [True]
    assert behaviors["openrouter"].model_refreshes == [True]


@pytest.mark.asyncio
async def test_async_close_is_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    transport = CountingHTTPClient()
    install_fake_factory(monkeypatch, {"gemini": AdapterBehavior()})
    monkeypatch.setattr(
        AsyncLLMClient,
        "_build_http_client",
        staticmethod(lambda _: transport),
    )
    client = AsyncLLMClient(make_config("gemini"))

    await client.aclose()
    await client.aclose()

    assert transport.close_calls == 1
    with pytest.raises(ClientClosedError):
        await client.list_free_models()


@pytest.mark.asyncio
async def test_close_prevents_inference_after_blocked_catalog_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog_started = asyncio.Event()
    cancellation_seen = asyncio.Event()
    release_catalog = asyncio.Event()
    behavior = AdapterBehavior(chat_result=response("openrouter", "openrouter/free"))
    adapters = install_fake_factory(monkeypatch, {"openrouter": behavior})
    client = AsyncLLMClient(
        make_config("openrouter"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )
    spec = adapters["openrouter"].spec

    async def stubborn_catalog(refresh: bool = False) -> tuple[ModelInfo, ...]:
        del refresh
        catalog_started.set()
        try:
            await release_catalog.wait()
        except asyncio.CancelledError:
            # Model a transport that completes its read despite cancellation.
            cancellation_seen.set()
            await release_catalog.wait()
        return (model_info(spec, "openrouter/free"),)

    monkeypatch.setattr(adapters["openrouter"], "list_free_models", stubborn_catalog)
    chat_task = asyncio.create_task(client.chat("auto", [{"role": "user", "content": "hello"}]))
    await catalog_started.wait()
    close_task = asyncio.create_task(client.aclose())
    await cancellation_seen.wait()
    release_catalog.set()
    await close_task

    with pytest.raises((ClientClosedError, asyncio.CancelledError)):
        await chat_task
    assert behavior.chat_requests == []


@pytest.mark.asyncio
async def test_async_close_releases_suspended_provider_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    behavior = AdapterBehavior()
    install_fake_factory(monkeypatch, {"openrouter": behavior})
    client = AsyncLLMClient(
        make_config("openrouter"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )
    released = asyncio.Event()

    async def tracked(_: ChatRequest) -> AsyncIterator[StreamChunk]:
        try:
            yield chunk("openrouter", "openrouter/free", "first")
            await asyncio.Event().wait()
        finally:
            released.set()

    monkeypatch.setattr(client._adapters["openrouter"], "stream_chat", tracked)
    stream = client.stream_chat("auto", [{"role": "user", "content": "hello"}])
    assert (await anext(stream)).delta == "first"

    await client.aclose()
    assert released.is_set()


@pytest.mark.asyncio
async def test_async_close_cancels_provider_stream_waiting_in_another_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    behavior = AdapterBehavior()
    install_fake_factory(monkeypatch, {"openrouter": behavior})
    client = AsyncLLMClient(
        make_config("openrouter"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )
    waiting = asyncio.Event()
    released = asyncio.Event()

    async def tracked(_: ChatRequest) -> AsyncIterator[StreamChunk]:
        try:
            yield chunk("openrouter", "openrouter/free", "first")
            waiting.set()
            await asyncio.Event().wait()
        finally:
            released.set()

    monkeypatch.setattr(client._adapters["openrouter"], "stream_chat", tracked)
    stream = client.stream_chat("auto", [{"role": "user", "content": "hello"}])
    assert (await anext(stream)).delta == "first"
    pending = asyncio.create_task(anext(stream))
    await waiting.wait()

    await client.aclose()

    assert released.is_set()
    assert pending.cancelled()
    assert client._active_streams == {}


@pytest.mark.asyncio
async def test_stream_cannot_resume_while_client_close_owns_iterator_finalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    behavior = AdapterBehavior()
    install_fake_factory(monkeypatch, {"openrouter": behavior})
    client = AsyncLLMClient(
        make_config("openrouter"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )
    close_entered = asyncio.Event()
    allow_close = asyncio.Event()
    yielded_after_close = False

    async def tracked(_: ChatRequest) -> AsyncIterator[StreamChunk]:
        nonlocal yielded_after_close
        try:
            yield chunk("openrouter", "openrouter/free", "first")
            yielded_after_close = True
            yield chunk("openrouter", "openrouter/free", "after-close")
        finally:
            close_entered.set()
            await allow_close.wait()

    monkeypatch.setattr(client._adapters["openrouter"], "stream_chat", tracked)
    stream = client.stream_chat("auto", [{"role": "user", "content": "hello"}])
    assert (await anext(stream)).delta == "first"

    close_task = asyncio.create_task(client.aclose())
    await close_entered.wait()
    second_close = asyncio.create_task(client.aclose())
    await asyncio.sleep(0)
    assert not second_close.done()
    with pytest.raises(ClientClosedError):
        await anext(stream)
    assert not yielded_after_close

    allow_close.set()
    await asyncio.gather(close_task, second_close)


@pytest.mark.asyncio
async def test_close_drops_chunk_from_stream_that_suppresses_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(client_module, "_LOOP_SHUTDOWN_TIMEOUT", 0.01)
    behavior = AdapterBehavior()
    install_fake_factory(monkeypatch, {"openrouter": behavior})
    client = AsyncLLMClient(
        make_config("openrouter"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )
    entered = asyncio.Event()
    cancellation_seen = asyncio.Event()
    release = asyncio.Event()
    finalized = asyncio.Event()

    async def tracked(_: ChatRequest) -> AsyncIterator[StreamChunk]:
        try:
            yield chunk("openrouter", "openrouter/free", "first")
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancellation_seen.set()
                await release.wait()
            yield chunk("openrouter", "openrouter/free", "after-close")
        finally:
            finalized.set()

    monkeypatch.setattr(client._adapters["openrouter"], "stream_chat", tracked)
    stream = client.stream_chat("auto", [{"role": "user", "content": "hello"}])
    assert (await anext(stream)).delta == "first"
    pending = asyncio.create_task(anext(stream))
    await entered.wait()

    await client.aclose()
    await cancellation_seen.wait()
    assert not pending.done()

    release.set()
    with pytest.raises(ClientClosedError):
        await pending
    assert finalized.is_set()
    assert client._active_streams == {}


@pytest.mark.asyncio
async def test_close_cancels_shielded_catalog_loader_and_releases_key() -> None:
    entered = asyncio.Event()
    cancelled = asyncio.Event()
    calls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.headers["authorization"])
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
        return httpx.Response(200, json={"data": []})  # pragma: no cover

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = AsyncLLMClient(make_config("groq"), http_client=http)
    request = asyncio.create_task(client.list_free_models("groq"))
    await entered.wait()
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request

    adapter = client._adapters["groq"]
    assert adapter._model_cache._inflight
    await client.aclose()

    assert cancelled.is_set()
    assert calls == ["Bearer synthetic-groq-key"]
    assert adapter.key_pool.snapshot().in_flight == 0
    assert adapter._model_cache._inflight == {}
    await http.aclose()


@pytest.mark.asyncio
async def test_closed_adapter_cannot_retry_stubborn_catalog_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(client_module, "_LOOP_SHUTDOWN_TIMEOUT", 0.01)
    entered = asyncio.Event()
    cancellation_seen = asyncio.Event()
    release = asyncio.Event()
    calls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        authorization = request.headers["authorization"]
        calls.append(authorization)
        if authorization != "Bearer synthetic-groq-key":
            return httpx.Response(200, json={"data": []})
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancellation_seen.set()
            await release.wait()
        return httpx.Response(401, json={"error": {"message": "expired"}})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = AsyncLLMClient(make_config("groq"), http_client=http)
    request = asyncio.create_task(client.list_free_models("groq"))
    await entered.wait()
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request

    adapter = client._adapters["groq"]
    loader = next(iter(adapter._model_cache._inflight.values()))
    await client.aclose()
    await cancellation_seen.wait()
    release.set()
    with pytest.raises((ClientClosedError, asyncio.CancelledError)):
        await loader

    assert calls == ["Bearer synthetic-groq-key"]
    assert adapter.key_pool.snapshot().in_flight == 0
    assert adapter._model_cache._inflight == {}
    await http.aclose()


@pytest.mark.asyncio
async def test_close_discards_stubborn_inflight_chat_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(client_module, "_LOOP_SHUTDOWN_TIMEOUT", 0.01)
    behavior = AdapterBehavior()
    adapters = install_fake_factory(monkeypatch, {"openrouter": behavior})
    client = AsyncLLMClient(
        make_config("openrouter"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )
    entered = asyncio.Event()
    release = asyncio.Event()

    async def stubborn(_: ChatRequest) -> ChatResponse:
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            await release.wait()
        return response("openrouter", "openrouter/free", "too late")

    monkeypatch.setattr(adapters["openrouter"], "chat", stubborn)
    request = asyncio.create_task(client.chat("auto", [{"role": "user", "content": "hello"}]))
    await entered.wait()
    await client.aclose()
    release.set()

    with pytest.raises(ClientClosedError):
        await request


def test_sync_stream_context_closes_on_early_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    behavior = AdapterBehavior()
    install_fake_factory(monkeypatch, {"openrouter": behavior})
    client = LLMClient(
        make_config("openrouter"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )
    released = threading.Event()

    async def tracked(_: ChatRequest) -> AsyncIterator[StreamChunk]:
        try:
            yield chunk("openrouter", "openrouter/free", "first")
            await asyncio.Event().wait()
        finally:
            released.set()

    monkeypatch.setattr(client._async._adapters["openrouter"], "stream_chat", tracked)
    try:
        with client.stream_chat("auto", [{"role": "user", "content": "hello"}]) as stream:
            assert next(stream).delta == "first"
        assert released.wait(timeout=1)
    finally:
        client.close()


def test_sync_stream_close_cancels_a_concurrent_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    behavior = AdapterBehavior()
    install_fake_factory(monkeypatch, {"openrouter": behavior})
    client = LLMClient(
        make_config("openrouter"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )
    waiting = threading.Event()
    finalized = threading.Event()
    consumer_finished = threading.Event()
    unexpected_chunks: list[StreamChunk] = []

    async def tracked(_: ChatRequest) -> AsyncIterator[StreamChunk]:
        try:
            yield chunk("openrouter", "openrouter/free", "first")
            waiting.set()
            await asyncio.Event().wait()
        finally:
            finalized.set()

    monkeypatch.setattr(client._async._adapters["openrouter"], "stream_chat", tracked)
    stream = client.stream_chat("auto", [{"role": "user", "content": "hello"}])
    assert next(stream).delta == "first"

    def consume_next() -> None:
        try:
            unexpected_chunks.append(next(stream))
        except BaseException:
            pass
        finally:
            consumer_finished.set()

    consumer = threading.Thread(target=consume_next)
    consumer.start()
    try:
        assert waiting.wait(timeout=1)
        stream.close()
        assert consumer_finished.wait(timeout=1)
        consumer.join(timeout=1)
        assert not consumer.is_alive()
        assert finalized.wait(timeout=1)
        assert unexpected_chunks == []
        assert stream._closed
    finally:
        client.close()
        consumer.join(timeout=1)


def test_sync_stream_creation_is_atomic_with_client_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    behavior = AdapterBehavior()
    install_fake_factory(monkeypatch, {"openrouter": behavior})
    client = LLMClient(
        make_config("openrouter"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )
    creator_count = 24
    barrier = threading.Barrier(creator_count + 1)
    created: list[client_module.SyncStream] = []
    rejected: list[ClientClosedError] = []
    unexpected: list[BaseException] = []

    def create_stream() -> None:
        barrier.wait()
        try:
            created.append(client.stream_chat("auto", [{"role": "user", "content": "hello"}]))
        except ClientClosedError as error:
            rejected.append(error)
        except BaseException as error:  # pragma: no cover - diagnostic for thread failures
            unexpected.append(error)

    creators = [threading.Thread(target=create_stream) for _ in range(creator_count)]
    for thread in creators:
        thread.start()
    barrier.wait()
    client.close()
    for thread in creators:
        thread.join(timeout=2)

    assert all(not thread.is_alive() for thread in creators)
    assert unexpected == []
    assert len(created) + len(rejected) == creator_count
    assert all(stream._closed for stream in created)
    assert client._streams == set()
    with pytest.raises(ClientClosedError):
        client.stream_chat("auto", [{"role": "user", "content": "after close"}])


def test_sync_close_is_a_barrier_and_rejects_operations_during_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    behavior = AdapterBehavior(chat_result=response("openrouter", "openrouter/free"))
    install_fake_factory(monkeypatch, {"openrouter": behavior})
    client = LLMClient(
        make_config("openrouter"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )
    stream = client.stream_chat("auto", [{"role": "user", "content": "hello"}])
    close_entered = threading.Event()
    release_close = threading.Event()
    second_waiting = threading.Event()
    close_complete = threading.Event()
    original_close = stream.close

    class ObservedCloseEvent:
        def wait(self) -> bool:
            second_waiting.set()
            return close_complete.wait()

        def set(self) -> None:
            close_complete.set()

    client._close_complete = ObservedCloseEvent()  # type: ignore[assignment]

    def blocking_close() -> None:
        close_entered.set()
        release_close.wait()
        original_close()

    monkeypatch.setattr(stream, "close", blocking_close)
    first = threading.Thread(target=client.close)
    second = threading.Thread(target=client.close)
    first.start()
    assert close_entered.wait(timeout=1)
    second.start()
    try:
        assert second_waiting.wait(timeout=1)
        assert second.is_alive()
        with pytest.raises(ClientClosedError):
            client.chat("auto", [{"role": "user", "content": "during close"}])
    finally:
        release_close.set()
        first.join(timeout=2)
        second.join(timeout=2)

    assert not first.is_alive()
    assert not second.is_alive()


def test_sync_facade_reuses_one_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    behavior = AdapterBehavior(chat_result=response("gemini", "gemini-3.5-flash-lite"))
    install_fake_factory(monkeypatch, {"gemini": behavior})
    client = LLMClient(
        make_config("gemini"),
        http_client=CountingHTTPClient(),  # type: ignore[arg-type]
    )

    try:
        first = client.chat("auto", [{"role": "user", "content": "one"}])
        second = client.chat("auto", [{"role": "user", "content": "two"}])
    finally:
        client.close()
        client.close()

    assert first.text == second.text == "ok"
    assert len(behavior.loop_ids) == 2
    assert len(set(behavior.loop_ids)) == 1
    assert len(set(behavior.thread_ids)) == 1
    assert behavior.thread_ids[0] != threading.get_ident()


@pytest.mark.asyncio
async def test_request_validation_happens_before_model_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    behavior = AdapterBehavior(chat_result=response("openrouter", "openrouter/free"))
    install_fake_factory(monkeypatch, {"openrouter": behavior})
    client = AsyncLLMClient(make_config("openrouter"), http_client=CountingHTTPClient())  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="messages must not be empty"):
        await client.chat("openrouter:openrouter/free", [])

    assert behavior.model_refreshes == []
    assert behavior.chat_requests == []
    await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "messages", "kwargs"),
    [
        (
            "openrouter:openrouter/free",
            [{"role": "user", "content": "hello"}],
            {"max_tokens": 2**64},
        ),
        (
            "openrouter:openrouter/free",
            [{"role": "user", "content": "bad\ud800"}],
            {},
        ),
        (
            "openrouter:openrouter/free",
            [{"role": "user", "content": "hello", "\ud800": "bad-key"}],
            {},
        ),
        (
            "openrouter:openrouter/free",
            [{"role": "user", "content": "hello"}],
            {"stop": "bad\ud800"},
        ),
        (
            "openrouter:openrouter/free",
            [{"role": "user", "content": "hello"}],
            {"tool_choice": "bad\ud800"},
        ),
        (
            "openrouter:bad\ud800",
            [{"role": "user", "content": "hello"}],
            {},
        ),
        (
            "openrouter:openrouter/free",
            [{"role": "user", "content": "hello"}],
            {"provider_options": {"nested": {"\ud800": "bad-key"}}},
        ),
    ],
    ids=(
        "max-tokens-over-uint64",
        "message-string-surrogate",
        "message-key-surrogate",
        "stop-surrogate",
        "tool-choice-surrogate",
        "model-surrogate",
        "nested-key-surrogate",
    ),
)
async def test_non_serializable_inputs_fail_before_model_discovery(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    messages: list[dict[str, Any]],
    kwargs: dict[str, Any],
) -> None:
    behavior = AdapterBehavior(chat_result=response("openrouter", "openrouter/free"))
    install_fake_factory(monkeypatch, {"openrouter": behavior})
    client = AsyncLLMClient(make_config("openrouter"), http_client=CountingHTTPClient())  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        await client.chat(model, messages, **kwargs)

    assert behavior.model_refreshes == []
    assert behavior.chat_requests == []
    await client.aclose()


@pytest.mark.parametrize(
    ("argument", "value", "error"),
    [
        ("temperature", True, TypeError),
        ("temperature", math.nan, ValueError),
        ("temperature", math.inf, ValueError),
        ("top_p", -0.1, ValueError),
        ("top_p", math.inf, ValueError),
        ("max_tokens", True, TypeError),
        ("max_tokens", 0, ValueError),
        ("max_tokens", -1, ValueError),
        ("stop", b"END", TypeError),
        ("stop", ["END", 3], TypeError),
        ("response_format", 7, TypeError),
        ("tool_choice", 7, TypeError),
        ("provider_options", "not-an-object", TypeError),
    ],
)
def test_request_validation_rejects_ambiguous_or_non_json_inputs(
    argument: str,
    value: object,
    error: type[Exception],
) -> None:
    kwargs: dict[str, Any] = {
        "temperature": None,
        "max_tokens": None,
        "top_p": None,
        "stop": None,
        "tools": (),
        "tool_choice": None,
        "response_format": None,
        "provider_options": None,
        "allow_paid": True,
    }
    kwargs[argument] = value
    with pytest.raises(error):
        AsyncLLMClient._request(
            RouteTarget("openrouter", "model"),
            [{"role": "user", "content": "hello"}],
            **kwargs,
        )


def test_request_takes_a_deep_snapshot_of_caller_inputs() -> None:
    nested_content = {"text": "before"}
    schema = {"type": "object"}
    messages = [{"role": "user", "content": [nested_content]}]
    stop = ["END"]
    tools = [{"type": "function", "function": {"name": "f", "parameters": schema}}]
    response_format = {"type": "json_schema", "json_schema": {"schema": schema}}
    provider_options = {"safe_extension": {"value": 1}}

    request = AsyncLLMClient._request(
        RouteTarget("openrouter", "model"),
        messages,
        temperature=0,
        max_tokens=1,
        top_p=1,
        stop=stop,
        tools=tools,
        tool_choice={"type": "function", "function": {"name": "f"}},
        response_format=response_format,
        provider_options=provider_options,
        allow_paid=True,
    )
    nested_content["text"] = "after"
    schema["mutated"] = True
    stop.append("MUTATED")
    provider_options["safe_extension"]["value"] = 2

    assert request.messages[0]["content"] == [{"text": "before"}]
    assert request.stop == ("END",)
    assert request.tools[0]["function"]["parameters"] == {"type": "object"}
    assert request.response_format == {
        "type": "json_schema",
        "json_schema": {"schema": {"type": "object"}},
    }
    assert request.provider_options == {"safe_extension": {"value": 1}}


def test_local_ollama_detection_requires_an_exact_loopback_host() -> None:
    assert AsyncLLMClient._is_local_ollama(
        ProviderConfig(name="ollama", base_url="http://localhost:11434")
    )
    assert not AsyncLLMClient._is_local_ollama(
        ProviderConfig(name="ollama", base_url="http://localhost.evil.example")
    )


def test_invalid_proxy_error_does_not_echo_proxy_credentials() -> None:
    secret = "SUPERSECRET"
    config = FreeLLMConfig(
        providers={},
        transport=TransportConfig(proxy=f"not a url {secret}"),
    )
    with pytest.raises(ConfigurationError) as caught:
        AsyncLLMClient(config)
    assert secret not in str(caught.value)
