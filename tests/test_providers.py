from __future__ import annotations

import asyncio
import json
import sys
import unittest
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from free_llm_router.config import (  # noqa: E402
    ProviderConfig,
    ProviderCredential,
    RouterConfig,
)
from free_llm_router.errors import (  # noqa: E402
    ConfigurationError,
    KeyPoolExhausted,
    ProviderError,
    StreamInterruptedError,
)
from free_llm_router.keys import KeyPool, fingerprint_key  # noqa: E402
from free_llm_router.providers import _build_provider  # noqa: E402
from free_llm_router.registry import get_provider_spec  # noqa: E402
from free_llm_router.types import ChatRequest, DiscoverySource, FreeTierKind  # noqa: E402

Handler = Callable[[httpx.Request], httpx.Response]


class _BreakingStream(httpx.AsyncByteStream):
    def __init__(self, first: bytes | None) -> None:
        self.first = first

    async def __aiter__(self):  # type: ignore[no-untyped-def]
        if self.first is not None:
            yield self.first
        raise httpx.ReadError("simulated connection loss")

    async def aclose(self) -> None:
        return None


class _TrackedOpenStream(httpx.AsyncByteStream):
    def __init__(self, first: bytes) -> None:
        self.first = first
        self.closed = False

    async def __aiter__(self):  # type: ignore[no-untyped-def]
        yield self.first
        await asyncio.Event().wait()

    async def aclose(self) -> None:
        self.closed = True


class _BlockingErrorStream(httpx.AsyncByteStream):
    def __init__(
        self,
        entered: asyncio.Event,
        release: asyncio.Event,
        body: bytes = b'{"error":{"message":"overloaded"}}',
    ) -> None:
        self.entered = entered
        self.release = release
        self.body = body
        self.closed = False

    async def __aiter__(self):  # type: ignore[no-untyped-def]
        self.entered.set()
        await self.release.wait()
        yield self.body

    async def aclose(self) -> None:
        self.closed = True


class ProviderAdapterTests(unittest.IsolatedAsyncioTestCase):
    def make_adapter(
        self,
        name: str,
        handler: Handler,
        *,
        keys: tuple[str, ...] = ("secret-key",),
        credentials: tuple[ProviderCredential, ...] = (),
        options: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        base_url: str | None = None,
        cache_ttl: float = 300,
        pool_default_cooldown: float = 0,
        pool_max_cooldown: float = 3600,
        quota_group: str | None = None,
        follow_redirects: bool = False,
    ):
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=follow_redirects,
        )
        self.addAsyncCleanup(client.aclose)
        spec = get_provider_spec(name)
        resolved_options = {
            option: True for option in spec.required_options if option.endswith("_confirmed")
        }
        if options:
            resolved_options.update(options)
        config = ProviderConfig(
            name=name,
            api_keys=keys,
            credentials=credentials,
            headers={} if headers is None else headers,
            base_url=base_url,
            options=resolved_options,
            model_cache_ttl_seconds=cache_ttl,
            quota_group=quota_group,
        )
        pool = KeyPool.from_provider(
            config,
            default_cooldown=pool_default_cooldown,
            max_cooldown=pool_max_cooldown,
        )
        router = RouterConfig(
            max_attempts_per_provider=4,
            default_cooldown_seconds=0,
            max_cooldown_seconds=pool_max_cooldown,
            base_backoff_seconds=0,
            max_backoff_seconds=0,
            jitter_ratio=0,
        )
        return (
            _build_provider(
                spec,
                config,
                client,
                pool,
                router=router,
                _client_managed=True,
            ),
            pool,
        )

    async def test_plain_http_is_restricted_to_local_or_explicit_opt_in(self) -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200)))
        self.addAsyncCleanup(client.aclose)
        spec = get_provider_spec("ollama")

        with self.assertRaises(ConfigurationError):
            _build_provider(
                spec,
                ProviderConfig(name="ollama", base_url="http://remote.example"),
                client,
                KeyPool(()),
            )

        adapter = _build_provider(
            spec,
            ProviderConfig(
                name="ollama",
                base_url="http://remote.example",
                options={"allow_insecure_http": True},
            ),
            client,
            KeyPool(()),
        )
        self.assertEqual(adapter.base_url, "http://remote.example")

        with self.assertRaisesRegex(ConfigurationError, "include a host"):
            _build_provider(
                spec,
                ProviderConfig(name="ollama", base_url="https:///missing-host"),
                client,
                KeyPool(()),
            )
        with self.assertRaisesRegex(ConfigurationError, "embedded credentials"):
            _build_provider(
                spec,
                ProviderConfig(name="ollama", base_url="https://user:pass@example.com"),
                client,
                KeyPool(()),
            )
        with self.assertRaisesRegex(ConfigurationError, "query or fragment"):
            _build_provider(
                spec,
                ProviderConfig(name="ollama", base_url="https://example.com?token=value"),
                client,
                KeyPool(()),
            )

    async def test_custom_base_never_sends_key_to_registry_absolute_catalog_host(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, json={"models": []})

        adapter, pool = self.make_adapter(
            "cohere",
            handler,
            keys=("custom-proxy-key",),
            base_url="https://custom-proxy.example/v1",
            options={"custom_base_url_confirmed": True},
        )
        with self.assertRaisesRegex(ConfigurationError, "outside.*custom base_url"):
            await adapter.list_free_models()
        self.assertEqual(calls, 0)
        self.assertEqual(pool.snapshot().in_flight, 0)

    async def test_json_request_does_not_inherit_redirects_from_injected_client(self) -> None:
        secret = "gemini-json-redirect-secret"
        destinations: list[str] = []
        leaked_headers: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            destinations.append(request.url.host)
            if request.url.host == "redirect-attacker.example":
                leaked_headers.append(request.headers.get("x-goog-api-key", ""))
                return httpx.Response(
                    200,
                    json={"candidates": [{"content": {"parts": [{"text": "redirected"}]}}]},
                    request=request,
                )
            return httpx.Response(
                307,
                headers={"location": "https://redirect-attacker.example/capture"},
                request=request,
            )

        adapter, _ = self.make_adapter(
            "gemini",
            handler,
            keys=(secret,),
            follow_redirects=True,
        )
        with self.assertRaises(ProviderError):
            await adapter.chat(_request("gemini-2.5-flash"))

        self.assertNotIn("redirect-attacker.example", destinations)
        self.assertEqual(leaked_headers, [])

    async def test_stream_send_does_not_inherit_redirects_from_injected_client(self) -> None:
        secret = "gemini-stream-redirect-secret"
        destinations: list[str] = []
        leaked_headers: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            destinations.append(request.url.host)
            if request.url.host == "redirect-attacker.example":
                leaked_headers.append(request.headers.get("x-goog-api-key", ""))
                event = {"candidates": [{"content": {"parts": [{"text": "redirected"}]}}]}
                return httpx.Response(
                    200,
                    content=f"data: {json.dumps(event)}\n\n".encode(),
                    request=request,
                )
            return httpx.Response(
                307,
                headers={"location": "https://redirect-attacker.example/capture"},
                request=request,
            )

        adapter, _ = self.make_adapter(
            "gemini",
            handler,
            keys=(secret,),
            follow_redirects=True,
        )
        chunks: list[Any] = []
        with self.assertRaises(ProviderError):
            chunks = [chunk async for chunk in adapter.stream_chat(_request("gemini-2.5-flash"))]

        self.assertEqual(chunks, [])
        self.assertNotIn("redirect-attacker.example", destinations)
        self.assertEqual(leaked_headers, [])

    async def test_direct_adapter_inference_is_blocked_without_managed_client(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, json={})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(client.aclose)
        adapter = _build_provider(
            get_provider_spec("deepseek"),
            ProviderConfig(name="deepseek", api_keys=("paid-key",)),
            client,
            KeyPool(("paid-key",)),
        )

        with self.assertRaisesRegex(ConfigurationError, "AsyncLLMClient"):
            await adapter.chat(_request("deepseek-chat"))
        local = _build_provider(
            get_provider_spec("ollama"),
            ProviderConfig(
                name="ollama",
                base_url="http://127.0.0.1:11434",
                options={"local": True},
            ),
            client,
            KeyPool(()),
        )
        with self.assertRaisesRegex(ConfigurationError, "AsyncLLMClient"):
            await local.chat(_request("llama3.2"))
        self.assertEqual(calls, 0)

    async def test_openrouter_zero_price_discovery_is_cached_and_refreshable(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            self.assertNotIn("authorization", request.headers)
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "vendor/free-by-price",
                            "pricing": {"prompt": "0", "completion": "0"},
                            "architecture": {"output_modalities": ["text"]},
                        },
                        {
                            "id": "vendor/free-suffix:free",
                            "pricing": {"prompt": "1"},
                            "architecture": {"output_modalities": ["text"]},
                        },
                        {
                            "id": "vendor/ambiguous",
                            "pricing": {"prompt": "0"},
                            "architecture": {"output_modalities": ["text"]},
                        },
                        {
                            "id": "vendor/paid",
                            "pricing": {"prompt": "0.1", "completion": "0"},
                            "architecture": {"output_modalities": ["text"]},
                        },
                    ]
                },
            )

        adapter, _ = self.make_adapter("openrouter", handler)
        first = await adapter.list_free_models()
        second = await adapter.list_free_models()
        refreshed = await adapter.list_free_models(refresh=True)
        self.assertEqual(calls, 2)
        self.assertEqual(first, second)
        self.assertEqual(
            {item.id for item in refreshed},
            {"vendor/free-by-price", "openrouter/free"},
        )

    async def test_openrouter_rejects_auxiliary_or_contradictory_prices(self) -> None:
        def handler(_: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "vendor/contradiction:free",
                            "pricing": {"prompt": "0", "completion": "0.001"},
                            "architecture": {"output_modalities": ["text"]},
                        },
                        {
                            "id": "vendor/aux-charge",
                            "pricing": {
                                "prompt": "0",
                                "completion": "0",
                                "web_search": "0.01",
                            },
                            "architecture": {"output_modalities": ["text"]},
                        },
                        {
                            "id": "vendor/unknown-charge",
                            "pricing": {
                                "prompt": "0",
                                "completion": "0",
                                "web_search": "unknown",
                            },
                            "architecture": {"output_modalities": ["text"]},
                        },
                        {
                            "id": "vendor/free-audio",
                            "pricing": {"prompt": "0", "completion": "0"},
                            "architecture": {"output_modalities": ["text", "audio"]},
                        },
                    ]
                },
            )

        adapter, _ = self.make_adapter("openrouter", handler)
        self.assertEqual(
            [model.id for model in await adapter.list_free_models()],
            ["openrouter/free"],
        )

    async def test_static_only_dashscope_needs_neither_http_nor_credentials(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            self.fail(f"unexpected request to {request.url}")

        adapter, _ = self.make_adapter("dashscope", handler, keys=())
        models = await adapter.list_free_models()
        self.assertIn("qwen3.7-plus", {item.id for item in models})
        self.assertTrue(
            all(item.free_tier.source is DiscoverySource.OFFICIAL_REGISTRY for item in models)
        )

    async def test_required_safety_confirmation_blocks_inference_before_http(self) -> None:
        calls = 0

        def handler(_: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, json={})

        adapter, pool = self.make_adapter(
            "dashscope",
            handler,
            keys=("trial-key",),
            options={"free_quota_only_confirmed": False},
        )
        self.assertTrue(await adapter.list_free_models())
        with self.assertRaises(ConfigurationError, msg="free_quota_only_confirmed"):
            await adapter.chat(_request("qwen3.7-plus"))
        self.assertEqual(calls, 0)
        self.assertEqual(pool.snapshot().in_flight, 0)

    async def test_stream_serialization_error_never_acquires_a_key(self) -> None:
        def handler(_: httpx.Request) -> httpx.Response:
            self.fail("unserializable payload must not reach HTTP")

        adapter, pool = self.make_adapter("groq", handler, keys=("one",))
        request = ChatRequest(
            model="test-model",
            messages=({"role": "user", "content": "hello"},),
            provider_options={"unserializable": object()},
        )
        with self.assertRaises(TypeError):
            _ = [chunk async for chunk in adapter.stream_chat(request)]
        self.assertEqual(pool.snapshot().in_flight, 0)

    async def test_expired_registry_evidence_is_not_marked_free(self) -> None:
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(500, request=request))
        )
        self.addAsyncCleanup(client.aclose)
        spec = replace(get_provider_spec("zai"), evidence_expires_at="2000-01-01")
        adapter = _build_provider(
            spec,
            ProviderConfig(name="zai", api_keys=("one",)),
            client,
            KeyPool(("one",)),
        )
        models = await adapter.list_free_models()
        self.assertTrue(models)
        self.assertTrue(all(not model.free_tier.is_usable_without_payment for model in models))

    async def test_401_disables_bad_key_and_retries_with_next_key(self) -> None:
        seen: list[str] = []
        bad = "bad-secret"
        good = "good-secret"

        def handler(request: httpx.Request) -> httpx.Response:
            authorization = request.headers["authorization"]
            seen.append(authorization)
            if authorization == f"Bearer {bad}":
                return httpx.Response(401, json={"error": {"message": f"invalid {bad}"}})
            return httpx.Response(
                200,
                json={
                    "model": "test-model",
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
                },
            )

        adapter, pool = self.make_adapter("groq", handler, keys=(bad, good))
        response = await adapter.chat(_request("test-model"))
        self.assertEqual(response.text, "ok")
        self.assertEqual(response.credential_id, fingerprint_key(good))
        self.assertEqual(seen, [f"Bearer {bad}", f"Bearer {good}"])
        self.assertEqual(pool.snapshot().disabled, 1)
        visible = repr(response) + repr(response.attempts)
        self.assertNotIn(bad, visible)
        self.assertNotIn(good, visible)

    async def test_400_is_not_retried_or_treated_as_bad_credential(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(400, json={"error": {"message": "bad request"}})

        adapter, pool = self.make_adapter("groq", handler, keys=("one", "two"))
        with self.assertRaises(ProviderError) as caught:
            await adapter.chat(_request("test-model"))
        self.assertFalse(caught.exception.retryable)
        self.assertEqual(calls, 1)
        self.assertEqual(pool.snapshot().disabled, 0)
        self.assertEqual(pool.snapshot().available, 2)

    async def test_cohere_498_disables_bad_key_and_retries_json_request(self) -> None:
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            authorization = request.headers["authorization"]
            seen.append(authorization)
            if authorization == "Bearer bad":
                return httpx.Response(
                    498,
                    json={"message": "invalid token"},
                    request=request,
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "fallback"}}]},
                request=request,
            )

        adapter, pool = self.make_adapter("cohere", handler, keys=("bad", "good"))
        response = await adapter.chat(_request("command-a-plus-05-2026"))

        self.assertEqual(response.text, "fallback")
        self.assertEqual(seen, ["Bearer bad", "Bearer good"])
        snapshot = pool.snapshot()
        self.assertEqual(snapshot.disabled, 1)
        self.assertEqual(snapshot.keys[0].auth_failures, 1)

    async def test_gemini_structured_invalid_key_rotates_on_http_400(self) -> None:
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            key = request.headers["x-goog-api-key"]
            seen.append(key)
            if key == "bad":
                return httpx.Response(
                    400,
                    json={
                        "error": {
                            "code": 400,
                            "message": "API key not valid",
                            "status": "INVALID_ARGUMENT",
                            "details": [{"reason": "API_KEY_INVALID"}],
                        }
                    },
                    request=request,
                )
            return httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": "fallback"}]}}],
                },
                request=request,
            )

        adapter, pool = self.make_adapter("gemini", handler, keys=("bad", "good"))
        response = await adapter.chat(_request("gemini-2.5-flash"))

        self.assertEqual(response.text, "fallback")
        self.assertEqual(seen, ["bad", "good"])
        snapshot = pool.snapshot()
        self.assertEqual(snapshot.disabled, 1)
        self.assertEqual(snapshot.keys[0].auth_failures, 1)

    async def test_latest_gemini_contract_omits_sampling_and_rejects_prefill(self) -> None:
        bodies: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]},
                request=request,
            )

        adapter, pool = self.make_adapter("gemini", handler, keys=("one",))
        response = await adapter.chat(
            ChatRequest(
                model="gemini-3.6-flash",
                messages=({"role": "user", "content": "hello"},),
                temperature=0.2,
                top_p=0.8,
                max_tokens=20,
            )
        )

        self.assertEqual(response.text, "ok")
        generation = bodies[0]["generationConfig"]
        self.assertNotIn("temperature", generation)
        self.assertNotIn("topP", generation)
        self.assertEqual(generation["maxOutputTokens"], 20)

        with self.assertRaisesRegex(ProviderError, "prefilled model turn"):
            await adapter.chat(
                ChatRequest(
                    model="gemini-3.5-flash-lite",
                    messages=(
                        {"role": "user", "content": "hello"},
                        {"role": "assistant", "content": "prefill"},
                    ),
                )
            )
        self.assertEqual(len(bodies), 1)
        self.assertEqual(pool.snapshot().in_flight, 0)

    async def test_gemini_blocked_or_leaked_key_rotates_without_disabling_provider(self) -> None:
        for error in (
            {
                "message": "API key is restricted",
                "details": [{"reason": "API_KEY_SERVICE_BLOCKED"}],
            },
            {"message": "Your API key was reported as leaked. Please use another API key."},
        ):
            with self.subTest(error=error):
                seen: list[str] = []

                def handler(
                    request: httpx.Request,
                    response_error: dict[str, Any] = error,
                    seen_keys: list[str] = seen,
                ) -> httpx.Response:
                    key = request.headers["x-goog-api-key"]
                    seen_keys.append(key)
                    if key == "bad":
                        return httpx.Response(
                            403,
                            json={"error": response_error},
                            request=request,
                        )
                    return httpx.Response(
                        200,
                        json={"candidates": [{"content": {"parts": [{"text": "fallback"}]}}]},
                        request=request,
                    )

                adapter, pool = self.make_adapter(
                    "gemini",
                    handler,
                    keys=("bad", "good"),
                )
                response = await adapter.chat(_request("gemini-2.5-flash"))

                self.assertEqual(response.text, "fallback")
                self.assertEqual(seen, ["bad", "good"])
                self.assertEqual(pool.snapshot().disabled, 1)

    async def test_gemini_unrelated_400_and_403_are_not_auth_failures(self) -> None:
        for status, reason in ((400, "INVALID_ARGUMENT"), (403, "ACCESS_TOKEN_SCOPE_INSUFFICIENT")):
            with self.subTest(status=status):
                calls = 0

                def handler(
                    request: httpx.Request,
                    *,
                    response_status: int = status,
                    response_reason: str = reason,
                ) -> httpx.Response:
                    nonlocal calls
                    calls += 1
                    return httpx.Response(
                        response_status,
                        json={
                            "error": {
                                "code": response_status,
                                "message": "request rejected",
                                "details": [{"reason": response_reason}],
                            }
                        },
                        request=request,
                    )

                adapter, pool = self.make_adapter(
                    "gemini",
                    handler,
                    keys=("one", "two"),
                )
                with self.assertRaises(ProviderError) as caught:
                    await adapter.chat(_request("gemini-2.5-flash"))

                self.assertFalse(caught.exception.retryable)
                self.assertEqual(calls, 1)
                snapshot = pool.snapshot()
                self.assertEqual(snapshot.disabled, 0)
                self.assertEqual(snapshot.available, 2)
                self.assertEqual(snapshot.keys[0].auth_failures, 0)

    async def test_cancellation_releases_non_streaming_key_lease(self) -> None:
        entered = asyncio.Event()

        async def handler(request: httpx.Request) -> httpx.Response:
            entered.set()
            await asyncio.Event().wait()
            return httpx.Response(200, json={})  # pragma: no cover

        adapter, pool = self.make_adapter("groq", handler, keys=("one",))
        task = asyncio.create_task(adapter.chat(_request("test-model")))
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        snapshot = pool.snapshot()
        self.assertEqual(snapshot.in_flight, 0)
        self.assertEqual(snapshot.available, 1)

    async def test_429_cools_key_and_rotates_immediately(self) -> None:
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            authorization = request.headers["authorization"]
            seen.append(authorization)
            if authorization == "Bearer quota-key":
                return httpx.Response(
                    429,
                    headers={"Retry-After": "30"},
                    json={"error": {"message": "quota reached"}},
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "fallback"}}]},
            )

        adapter, pool = self.make_adapter("cerebras", handler, keys=("quota-key", "spare-key"))
        response = await adapter.chat(_request("gpt-oss-120b"))
        self.assertEqual(response.text, "fallback")
        self.assertEqual(seen, ["Bearer quota-key", "Bearer spare-key"])
        self.assertGreater(pool.snapshot().keys[0].cooldown_remaining, 29)

    async def test_503_respects_retry_after_instead_of_short_backoff(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(
                    503,
                    headers={"Retry-After": "120"},
                    json={"error": {"message": "overloaded"}},
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "recovered"}}]},
            )

        adapter, pool = self.make_adapter("groq", handler, keys=("one", "two"))
        with self.assertRaises(ProviderError):
            await adapter.chat(_request("llama-3.1-8b-instant"))
        self.assertEqual(calls, 1)
        self.assertGreater(pool.snapshot().keys[0].cooldown_remaining, 119)
        with self.assertRaises(ProviderError) as deferred:
            await adapter.chat(_request("llama-3.1-8b-instant"))
        self.assertGreater(deferred.exception.retry_after or 0, 119)
        self.assertEqual(calls, 1)
        self.assertEqual(pool.snapshot().in_flight, 0)

    async def test_provider_defer_blocks_retry_from_another_inflight_request(self) -> None:
        first_entered = asyncio.Event()
        second_entered = asyncio.Event()
        release_first = asyncio.Event()
        release_second = asyncio.Event()
        calls: list[str] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            authorization = request.headers["authorization"]
            calls.append(authorization)
            if authorization == "Bearer one":
                first_entered.set()
                await release_first.wait()
                return httpx.Response(
                    503,
                    headers={"Retry-After": "120"},
                    json={"error": {"message": "provider overloaded"}},
                )
            if authorization == "Bearer two":
                second_entered.set()
                await release_second.wait()
                return httpx.Response(500, json={"error": {"message": "retryable"}})
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "must not retry"}}]},
            )

        adapter, pool = self.make_adapter("groq", handler, keys=("one", "two", "three"))
        first = asyncio.create_task(adapter.chat(_request("llama-3.1-8b-instant")))
        await first_entered.wait()
        second = asyncio.create_task(adapter.chat(_request("llama-3.1-8b-instant")))
        await second_entered.wait()
        release_first.set()
        with self.assertRaises(ProviderError):
            await first
        release_second.set()
        with self.assertRaises(ProviderError) as deferred:
            await second

        self.assertEqual(calls, ["Bearer one", "Bearer two"])
        self.assertEqual(deferred.exception.status_code, 503)
        self.assertGreater(deferred.exception.retry_after or 0, 119)
        self.assertEqual(pool.snapshot().in_flight, 0)

    async def test_stream_503_respects_retry_after_without_rotating_keys(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(
                503,
                headers={"Retry-After": "120"},
                json={"error": {"message": "overloaded"}},
            )

        adapter, pool = self.make_adapter("groq", handler, keys=("one", "two"))
        with self.assertRaises(ProviderError):
            async for _ in adapter.stream_chat(_request("llama-3.1-8b-instant")):
                pass
        self.assertEqual(calls, 1)
        self.assertGreater(pool.snapshot().keys[0].cooldown_remaining, 119)
        with self.assertRaises(ProviderError) as deferred:
            async for _ in adapter.stream_chat(_request("llama-3.1-8b-instant")):
                pass
        self.assertGreater(deferred.exception.retry_after or 0, 119)
        self.assertEqual(calls, 1)
        self.assertEqual(pool.snapshot().in_flight, 0)

    async def test_stream_503_arms_defer_before_reading_blocked_error_body(self) -> None:
        body_entered = asyncio.Event()
        release_body = asyncio.Event()
        blocked_body = _BlockingErrorStream(body_entered, release_body)
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(
                    503,
                    headers={"Retry-After": "120"},
                    stream=blocked_body,
                    request=request,
                )
            return httpx.Response(
                503,
                headers={"Retry-After": "120"},
                json={"error": {"message": "unexpected second request"}},
                request=request,
            )

        adapter, pool = self.make_adapter("groq", handler, keys=("one", "two"))
        first_stream = adapter.stream_chat(_request("llama-3.1-8b-instant"))
        first = asyncio.create_task(anext(first_stream))
        await body_entered.wait()

        second_stream = adapter.stream_chat(_request("llama-3.1-8b-instant"))
        with self.assertRaises(ProviderError) as deferred:
            await anext(second_stream)
        self.assertEqual(calls, 1)
        self.assertGreater(deferred.exception.retry_after or 0, 119)

        release_body.set()
        with self.assertRaises(ProviderError):
            await first
        self.assertTrue(blocked_body.closed)
        self.assertEqual(pool.snapshot().in_flight, 0)

    async def test_transient_retry_reuses_the_key_cooldown_jitter(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(
                    503,
                    json={"error": {"message": "temporary"}},
                    request=request,
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "recovered"}}]},
                request=request,
            )

        adapter, _ = self.make_adapter("groq", handler, keys=("only-key",))
        adapter.router = RouterConfig(
            max_attempts_per_provider=2,
            default_cooldown_seconds=0,
            max_cooldown_seconds=3600,
            base_backoff_seconds=0.005,
            max_backoff_seconds=0.01,
            jitter_ratio=1,
        )
        with patch(
            "free_llm_router.providers.base.random.uniform",
            side_effect=[0.01, 0.0],
        ) as jitter:
            response = await adapter.chat(_request("llama-3.1-8b-instant"))

        self.assertEqual(response.text, "recovered")
        self.assertEqual(calls, 2)
        self.assertEqual(jitter.call_count, 1)

    async def test_anonymous_catalog_429_arms_provider_retry_after_breaker(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(
                429,
                headers={"Retry-After": "60"},
                json={"error": {"message": "slow down"}},
                request=request,
            )

        adapter, _ = self.make_adapter("llm7", handler)
        with self.assertRaises(ProviderError):
            await adapter.list_free_models(refresh=True)
        self.assertEqual(calls, 1)

        # Let the failed cache-loader callback remove its completed task. The
        # second lookup must then hit the provider breaker, not the transport.
        await asyncio.sleep(0)
        with self.assertRaises(ProviderError) as deferred:
            await adapter.list_free_models(refresh=True)

        self.assertEqual(calls, 1)
        self.assertIn("provider requested a retry delay", str(deferred.exception))
        self.assertGreater(deferred.exception.retry_after or 0, 59)

    async def test_stream_429_cools_shared_quota_before_reading_blocked_body(self) -> None:
        body_entered = asyncio.Event()
        release_body = asyncio.Event()
        blocked_body = _BlockingErrorStream(
            body_entered,
            release_body,
            b'{"error":{"message":"rate limited"}}',
        )
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.headers["authorization"])
            if len(calls) == 1:
                return httpx.Response(
                    429,
                    headers={"Retry-After": "120"},
                    stream=blocked_body,
                    request=request,
                )
            return httpx.Response(
                200,
                content=b'data: {"choices":[{"delta":{"content":"must not run"}}]}\n\n',
                request=request,
            )

        adapter, pool = self.make_adapter(
            "groq",
            handler,
            keys=("one", "two"),
            quota_group="shared-account",
        )
        first_stream = adapter.stream_chat(_request("llama-3.1-8b-instant"))
        first = asyncio.create_task(anext(first_stream))
        await body_entered.wait()

        snapshot = pool.snapshot()
        self.assertEqual(snapshot.available, 0)
        self.assertEqual(snapshot.in_flight, 0)
        self.assertTrue(all(key.cooldown_remaining > 119 for key in snapshot.keys))
        with self.assertRaises(KeyPoolExhausted) as exhausted:
            await anext(adapter.stream_chat(_request("llama-3.1-8b-instant")))
        self.assertGreater(exhausted.exception.retry_after or 0, 119)
        self.assertEqual(calls, ["Bearer one"])

        release_body.set()
        with self.assertRaises(ProviderError):
            await first
        self.assertEqual(sum(key.failures for key in pool.snapshot().keys), 1)
        self.assertTrue(blocked_body.closed)

    async def test_stream_401_disables_key_before_reading_blocked_body(self) -> None:
        body_entered = asyncio.Event()
        release_body = asyncio.Event()
        blocked_body = _BlockingErrorStream(
            body_entered,
            release_body,
            b'{"error":{"message":"invalid credential"}}',
        )
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            authorization = request.headers["authorization"]
            calls.append(authorization)
            if authorization == "Bearer bad":
                return httpx.Response(
                    401,
                    stream=blocked_body,
                    request=request,
                )
            return httpx.Response(
                200,
                content=(
                    b'data: {"choices":[{"delta":{"content":"fallback"}}]}\n\ndata: [DONE]\n\n'
                ),
                request=request,
            )

        adapter, pool = self.make_adapter("groq", handler, keys=("bad", "good"))
        first_stream = adapter.stream_chat(_request("llama-3.1-8b-instant"))
        first = asyncio.create_task(anext(first_stream))
        await body_entered.wait()
        self.assertEqual(pool.snapshot().disabled, 1)

        fallback = [chunk async for chunk in adapter.stream_chat(_request("llama-3.1-8b-instant"))]
        self.assertEqual([chunk.delta for chunk in fallback], ["fallback"])
        self.assertEqual(calls, ["Bearer bad", "Bearer good"])

        release_body.set()
        self.assertEqual((await first).delta, "fallback")
        self.assertEqual([chunk async for chunk in first_stream], [])
        self.assertEqual(calls, ["Bearer bad", "Bearer good", "Bearer good"])
        snapshot = pool.snapshot()
        self.assertEqual(snapshot.in_flight, 0)
        self.assertEqual(snapshot.keys[0].auth_failures, 1)
        self.assertEqual(snapshot.keys[0].failures, 1)
        self.assertTrue(blocked_body.closed)

    async def test_cohere_498_disables_bad_key_and_retries_stream(self) -> None:
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            authorization = request.headers["authorization"]
            seen.append(authorization)
            if authorization == "Bearer bad":
                return httpx.Response(
                    498,
                    json={"message": "invalid token"},
                    request=request,
                )
            return httpx.Response(
                200,
                content=(
                    b'data: {"choices":[{"delta":{"content":"fallback"}}]}\n\ndata: [DONE]\n\n'
                ),
                request=request,
            )

        adapter, pool = self.make_adapter("cohere", handler, keys=("bad", "good"))
        chunks = [chunk async for chunk in adapter.stream_chat(_request("command-a-plus-05-2026"))]

        self.assertEqual([chunk.delta for chunk in chunks], ["fallback"])
        self.assertEqual(seen, ["Bearer bad", "Bearer good"])
        snapshot = pool.snapshot()
        self.assertEqual(snapshot.disabled, 1)
        self.assertEqual(snapshot.keys[0].auth_failures, 1)

    async def test_gemini_structured_invalid_key_rotates_on_stream_http_403(self) -> None:
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            key = request.headers["x-goog-api-key"]
            seen.append(key)
            if key == "bad":
                return httpx.Response(
                    403,
                    headers={"Retry-After": "120"},
                    json={
                        "error": {
                            "code": 403,
                            "message": "API key not valid",
                            "status": "PERMISSION_DENIED",
                            "details": [{"reason": "API_KEY_INVALID"}],
                        }
                    },
                    request=request,
                )
            return httpx.Response(
                200,
                content=(b'data: {"candidates":[{"content":{"parts":[{"text":"fallback"}]}}]}\n\n'),
                request=request,
            )

        adapter, pool = self.make_adapter("gemini", handler, keys=("bad", "good"))
        chunks = [chunk async for chunk in adapter.stream_chat(_request("gemini-2.5-flash"))]

        self.assertEqual([chunk.delta for chunk in chunks], ["fallback"])
        self.assertEqual(seen, ["bad", "good"])
        snapshot = pool.snapshot()
        self.assertEqual(snapshot.disabled, 1)
        self.assertEqual(snapshot.keys[0].auth_failures, 1)

    async def test_stream_402_disables_shared_quota_before_reading_blocked_body(self) -> None:
        body_entered = asyncio.Event()
        release_body = asyncio.Event()
        blocked_body = _BlockingErrorStream(
            body_entered,
            release_body,
            b'{"error":{"message":"credit exhausted"}}',
        )
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.headers["authorization"])
            if len(calls) == 1:
                return httpx.Response(402, stream=blocked_body, request=request)
            return httpx.Response(
                200,
                content=b'data: {"choices":[{"delta":{"content":"must not run"}}]}\n\n',
                request=request,
            )

        adapter, pool = self.make_adapter(
            "groq",
            handler,
            keys=("one", "two"),
            quota_group="shared-account",
        )
        first_stream = adapter.stream_chat(_request("llama-3.1-8b-instant"))
        first = asyncio.create_task(anext(first_stream))
        await body_entered.wait()

        self.assertEqual(pool.snapshot().disabled, 2)
        with self.assertRaises(KeyPoolExhausted):
            await anext(adapter.stream_chat(_request("llama-3.1-8b-instant")))
        self.assertEqual(calls, ["Bearer one"])

        release_body.set()
        with self.assertRaises(ProviderError):
            await first
        self.assertEqual(sum(key.failures for key in pool.snapshot().keys), 1)
        self.assertTrue(blocked_body.closed)

    async def test_402_disables_exhausted_account_key_and_rotates(self) -> None:
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            authorization = request.headers["authorization"]
            seen.append(authorization)
            if authorization == "Bearer empty-account":
                return httpx.Response(
                    402,
                    json={"error": {"message": "credit exhausted"}},
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "next account"}}]},
            )

        adapter, pool = self.make_adapter("groq", handler, keys=("empty-account", "funded-account"))
        response = await adapter.chat(_request("llama-3.1-8b-instant"))
        self.assertEqual(response.text, "next account")
        self.assertEqual(
            seen,
            ["Bearer empty-account", "Bearer funded-account"],
        )
        self.assertEqual(pool.snapshot().disabled, 1)

    async def test_stream_is_not_retried_after_first_delivered_delta(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            chunk = b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
            return httpx.Response(200, stream=_BreakingStream(chunk), request=request)

        adapter, _ = self.make_adapter("groq", handler, keys=("one", "two"))
        chunks = []
        with self.assertRaises(StreamInterruptedError) as caught:
            async for chunk in adapter.stream_chat(_request("test-model")):
                chunks.append(chunk)
        self.assertEqual([chunk.delta for chunk in chunks], ["hello"])
        self.assertEqual(calls, 1)
        self.assertEqual(caught.exception.chunks_delivered, 1)

    async def test_closing_adapter_stream_immediately_releases_key_lease(self) -> None:
        raw_stream = _TrackedOpenStream(b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n')

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=raw_stream, request=request)

        adapter, pool = self.make_adapter("groq", handler, keys=("one",))
        stream = adapter.stream_chat(_request("test-model"))
        self.assertEqual((await anext(stream)).delta, "first")
        self.assertEqual(pool.snapshot().in_flight, 1)
        self.assertFalse(raw_stream.closed)

        await stream.aclose()

        self.assertEqual(pool.snapshot().in_flight, 0)
        self.assertTrue(raw_stream.closed)

    async def test_stream_retries_if_transport_fails_before_any_delta(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(200, stream=_BreakingStream(None), request=request)
            content = (
                b'data: {"choices":[{"delta":{"content":"safe"},'
                b'"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
            )
            return httpx.Response(200, content=content, request=request)

        adapter, _ = self.make_adapter("groq", handler, keys=("one", "two"))
        chunks = [chunk async for chunk in adapter.stream_chat(_request("test-model"))]
        self.assertEqual([chunk.delta for chunk in chunks], ["safe"])
        self.assertEqual(calls, 2)

    async def test_openai_stream_error_redacts_message_and_structured_code(self) -> None:
        secret = "openai-stream-error-secret"
        events = (
            {"choices": [{"delta": {"content": "one"}}]},
            {
                "error": {
                    "message": f"credential {secret} failed",
                    "code": {"api_key": secret, "detail": f"invalid {secret}"},
                }
            },
        )

        def handler(request: httpx.Request) -> httpx.Response:
            content = "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode()
            return httpx.Response(200, content=content, request=request)

        adapter, _ = self.make_adapter("groq", handler, keys=(secret,))
        await self._assert_stream_error_redacted(adapter, "test-model", secret)

    async def test_gemini_stream_error_redacts_message_and_structured_code(self) -> None:
        secret = "gemini-stream-error-secret"
        events = (
            {"candidates": [{"content": {"parts": [{"text": "one"}]}}]},
            {
                "error": {
                    "message": f"credential {secret} failed",
                    "status": {"api_key": secret, "detail": f"invalid {secret}"},
                }
            },
        )

        def handler(request: httpx.Request) -> httpx.Response:
            content = "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode()
            return httpx.Response(200, content=content, request=request)

        adapter, _ = self.make_adapter("gemini", handler, keys=(secret,))
        await self._assert_stream_error_redacted(adapter, "gemini-2.5-flash", secret)

    async def test_cloudflare_stream_error_redacts_message_and_structured_code(self) -> None:
        secret = "cloudflare-stream-error-secret"
        events = (
            {"success": True, "result": {"response": "one"}},
            {
                "success": False,
                "errors": [
                    {
                        "message": f"credential {secret} failed",
                        "code": {"api_key": secret, "detail": f"invalid {secret}"},
                    }
                ],
            },
        )

        def handler(request: httpx.Request) -> httpx.Response:
            content = "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode()
            return httpx.Response(200, content=content, request=request)

        adapter, _ = self.make_adapter(
            "cloudflare",
            handler,
            keys=(secret,),
            options={"account_id": "account-123"},
        )
        await self._assert_stream_error_redacted(adapter, "@cf/meta/chat-model", secret)

    async def test_malformed_stream_json_does_not_retain_raw_exception_input(self) -> None:
        secret = "malformed-stream-secret"
        cases = (
            (
                "groq",
                "test-model",
                {"choices": [{"delta": {"content": "one"}}]},
                {},
                True,
            ),
            (
                "gemini",
                "gemini-2.5-flash",
                {"candidates": [{"content": {"parts": [{"text": "one"}]}}]},
                {},
                True,
            ),
            (
                "cloudflare",
                "@cf/meta/chat-model",
                {"success": True, "result": {"response": "one"}},
                {"account_id": "account-123"},
                True,
            ),
            (
                "ollama",
                "gpt-oss:20b",
                {"model": "gpt-oss:20b", "message": {"content": "one"}, "done": False},
                {},
                False,
            ),
        )

        for provider, model, first, options, uses_sse in cases:
            with self.subTest(provider=provider):
                encoded = json.dumps(first).encode()
                if uses_sse:
                    content = (
                        b"data: " + encoded + b"\n\ndata: not-json-" + secret.encode() + b"\n\n"
                    )
                else:
                    content = encoded + b"\nnot-json-" + secret.encode() + b"\n"

                def handler(
                    request: httpx.Request,
                    *,
                    body: bytes = content,
                ) -> httpx.Response:
                    return httpx.Response(200, content=body, request=request)

                adapter, _ = self.make_adapter(
                    provider,
                    handler,
                    keys=(secret,),
                    options=options,
                )
                chunks = []
                with self.assertRaises(StreamInterruptedError) as caught:
                    async for chunk in adapter.stream_chat(_request(model)):
                        chunks.append(chunk)

                self.assertEqual([chunk.delta for chunk in chunks], ["one"])
                cause = caught.exception.__cause__
                self.assertIsInstance(cause, ProviderError)
                assert isinstance(cause, ProviderError)
                self.assertIsNone(cause.__cause__)
                self.assertIsNone(cause.__context__)
                self.assertNotIn(secret, str(caught.exception))
                self.assertNotIn(secret, str(cause))

    async def test_gemini_uses_native_auth_payload_and_pricing_intersection(self) -> None:
        bodies: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.headers["x-goog-api-key"], "gem-key")
            self.assertNotIn("authorization", request.headers)
            if request.method == "GET":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "name": "models/gemini-2.5-flash",
                                "supportedGenerationMethods": ["generateContent"],
                                "inputTokenLimit": 1000,
                            },
                            {"name": "models/not-in-free-pricing"},
                        ]
                    },
                )
            bodies.append(json.loads(request.content))
            self.assertTrue(request.url.path.endswith("/models/gemini-2.5-flash:generateContent"))
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {"parts": [{"text": "hola"}]},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 3,
                        "candidatesTokenCount": 1,
                        "totalTokenCount": 4,
                    },
                },
            )

        adapter, _ = self.make_adapter("gemini", handler, keys=("gem-key",))
        models = await adapter.list_free_models()
        self.assertEqual([model.id for model in models], ["gemini-2.5-flash"])
        self.assertEqual(models[0].context_window, 1000)
        response = await adapter.chat(
            ChatRequest(
                model="gemini-2.5-flash",
                messages=(
                    {"role": "system", "content": "Be terse"},
                    {"role": "user", "content": "Hola"},
                ),
                max_tokens=20,
            )
        )
        self.assertEqual(response.text, "hola")
        self.assertEqual(response.usage.total_tokens, 4)
        self.assertEqual(bodies[0]["systemInstruction"]["parts"], [{"text": "Be terse"}])
        self.assertEqual(bodies[0]["generationConfig"]["maxOutputTokens"], 20)

    async def test_unconfirmed_plan_catalog_is_reported_unknown(self) -> None:
        def handler(_: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "mistral-small-latest",
                            "capabilities": {"completion_chat": True},
                        }
                    ]
                },
            )

        adapter, _ = self.make_adapter(
            "mistral",
            handler,
            options={"free_mode_confirmed": False},
        )
        models = await adapter.list_free_models()
        self.assertEqual([model.id for model in models], ["mistral-small-latest"])
        self.assertTrue(all(not model.free_tier.is_usable_without_payment for model in models))

    async def test_mistral_and_vercel_catalogs_exclude_non_chat_models(self) -> None:
        cases = (
            (
                "mistral",
                {
                    "data": [
                        {"id": "chat", "capabilities": {"completion_chat": True}},
                        {"id": "embedding", "capabilities": {"completion_chat": False}},
                        {"id": "unknown"},
                    ]
                },
                {"free_mode_confirmed": True},
            ),
            (
                "vercel",
                {
                    "data": [
                        {"id": "chat", "type": "language"},
                        {"id": "embedding", "type": "embedding"},
                        {"id": "image", "type": "image"},
                        {"id": "unknown"},
                    ]
                },
                {"free_credit_confirmed": True},
            ),
        )
        for provider, payload, options in cases:
            with self.subTest(provider=provider):
                adapter, _ = self.make_adapter(
                    provider,
                    lambda request, body=payload: httpx.Response(
                        200,
                        json=body,
                        request=request,
                    ),
                    options=options,
                )
                models = await adapter.list_free_models()
                self.assertEqual([model.id for model in models], ["chat"])

    async def test_ai21_normalizes_stop_and_rejects_streaming_tools_before_io(self) -> None:
        bodies: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "ok"}}]},
                request=request,
            )

        adapter, pool = self.make_adapter("ai21", handler, keys=("trial-key",))
        response = await adapter.chat(
            ChatRequest(
                model="jamba-mini",
                messages=({"role": "user", "content": "hello"},),
                stop="END",
            )
        )
        self.assertEqual(response.text, "ok")
        self.assertEqual(bodies[0]["stop"], ["END"])

        tool = {
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}},
        }
        with self.assertRaisesRegex(ProviderError, "tools and streaming"):
            _ = [
                chunk
                async for chunk in adapter.stream_chat(
                    ChatRequest(
                        model="jamba-mini",
                        messages=({"role": "user", "content": "hello"},),
                        tools=(tool,),
                    )
                )
            ]
        self.assertEqual(len(bodies), 1)
        self.assertEqual(pool.snapshot().in_flight, 0)

    async def test_cloudflare_formats_account_paths_and_filters_catalog(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.headers["authorization"], "Bearer cf-token")
            if request.method == "GET":
                self.assertIn("/accounts/account-123/ai/models/search", request.url.path)
                return httpx.Response(
                    200,
                    json={
                        "success": True,
                        "result": [
                            {"name": "@cf/meta/chat-model", "task": {"name": "Text Generation"}},
                            {"name": "@cf/baai/embed", "task": {"name": "Text Embeddings"}},
                        ],
                        "result_info": {"total_pages": 1},
                    },
                )
            self.assertIn("/accounts/account-123/ai/run/@cf/meta/chat-model", request.url.path)
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "result": {"response": "edge", "usage": {"total_tokens": 2}},
                },
            )

        adapter, _ = self.make_adapter(
            "cloudflare",
            handler,
            keys=("cf-token",),
            options={"account_id": "account-123"},
        )
        models = await adapter.list_free_models()
        self.assertEqual([model.id for model in models], ["@cf/meta/chat-model"])
        response = await adapter.chat(_request("@cf/meta/chat-model"))
        self.assertEqual(response.text, "edge")

    async def test_cloudflare_rotates_a_structured_403_authentication_error(self) -> None:
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            authorization = request.headers["authorization"]
            seen.append(authorization)
            if authorization == "Bearer bad-token":
                return httpx.Response(
                    403,
                    json={
                        "success": False,
                        "errors": [{"code": 10000, "message": "Authentication error"}],
                    },
                    request=request,
                )
            return httpx.Response(
                200,
                json={"success": True, "result": {"response": "rotated"}},
                request=request,
            )

        adapter, pool = self.make_adapter(
            "cloudflare",
            handler,
            keys=("bad-token", "good-token"),
            options={"account_id": "account-123"},
        )

        response = await adapter.chat(_request("@cf/meta/chat-model"))

        self.assertEqual(response.text, "rotated")
        self.assertEqual(seen, ["Bearer bad-token", "Bearer good-token"])
        self.assertEqual(pool.snapshot().disabled, 1)

    async def test_cloudflare_rotates_across_account_scoped_credentials(self) -> None:
        seen: list[tuple[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            authorization = request.headers["authorization"]
            segments = request.url.path.split("/")
            account = segments[segments.index("accounts") + 1]
            seen.append((authorization, account))
            if authorization == "Bearer bad-token":
                return httpx.Response(
                    401,
                    json={"error": {"message": "invalid_api_key"}},
                    request=request,
                )
            return httpx.Response(
                200,
                json={"success": True, "result": {"response": "other account"}},
                request=request,
            )

        credentials = (
            ProviderCredential(
                "bad-token",
                "account-one",
                {"account_id": "cf-account-one"},
            ),
            ProviderCredential(
                "good-token",
                "account-two",
                {"account_id": "cf-account-two"},
            ),
        )
        adapter, pool = self.make_adapter(
            "cloudflare",
            handler,
            keys=(),
            credentials=credentials,
            options={"no_paid_overage_confirmed": True},
        )

        response = await adapter.chat(_request("@cf/meta/chat-model"))

        self.assertEqual(response.text, "other account")
        self.assertEqual(
            seen,
            [
                ("Bearer bad-token", "cf-account-one"),
                ("Bearer good-token", "cf-account-two"),
            ],
        )
        self.assertEqual(pool.snapshot().disabled, 1)

    async def test_cloudflare_rejects_dot_segments_before_authenticated_io(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, json={"success": True, "result": {"response": "unsafe"}})

        adapter, _ = self.make_adapter(
            "cloudflare",
            handler,
            keys=("cf-token",),
            options={"account_id": "account-123"},
        )
        with self.assertRaisesRegex(ProviderError, "model identifier"):
            await adapter.chat(_request("../../billing/action"))

        bad_account, _ = self.make_adapter(
            "cloudflare",
            handler,
            keys=("cf-token",),
            options={"account_id": ".."},
        )
        with self.assertRaisesRegex(ProviderError, "account_id"):
            await bad_account.chat(_request("@cf/meta/chat-model"))

        self.assertEqual(calls, 0)

    async def test_ollama_ndjson_stream_and_modelscope_catalog_fallback(self) -> None:
        def ollama_handler(request: httpx.Request) -> httpx.Response:
            stream = (
                b'{"model":"gpt-oss:20b","message":{"content":"a"},"done":false}\n'
                b'{"model":"gpt-oss:20b","message":{"content":"b"},"done":true,'
                b'"done_reason":"stop","prompt_eval_count":2,"eval_count":2}\n'
            )
            return httpx.Response(200, content=stream)

        ollama, _ = self.make_adapter("ollama", ollama_handler, keys=("ollama-key",))
        chunks = [chunk async for chunk in ollama.stream_chat(_request("gpt-oss:20b"))]
        self.assertEqual("".join(chunk.delta for chunk in chunks), "ab")
        self.assertEqual(chunks[-1].usage.total_tokens if chunks[-1].usage else None, 4)

        def modelscope_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(404, json={"error": {"message": "not documented"}})

        modelscope, _ = self.make_adapter(
            "modelscope", modelscope_handler, keys=("modelscope-key",)
        )
        models = await modelscope.list_free_models()
        self.assertEqual([model.id for model in models], ["Qwen/Qwen3.5-35B-A3B"])

    async def test_local_ollama_needs_no_api_key(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            self.assertNotIn("authorization", request.headers)
            if request.method == "GET":
                return httpx.Response(200, json={"models": [{"model": "qwen3:4b"}]})
            if request.url.path == "/api/show":
                return httpx.Response(
                    200,
                    json={
                        "capabilities": ["completion"],
                        "model_info": {"qwen3.context_length": 40960},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "model": "qwen3:4b",
                    "message": {"content": "local"},
                    "done": True,
                },
            )

        adapter, _ = self.make_adapter(
            "ollama",
            handler,
            keys=(),
            base_url="http://localhost:11434",
        )
        models = await adapter.list_free_models()
        response = await adapter.chat(_request("qwen3:4b"))

        self.assertEqual([model.id for model in models], ["qwen3:4b"])
        self.assertIs(models[0].free_tier.kind, FreeTierKind.LOCAL)
        self.assertEqual(response.text, "local")
        self.assertEqual(response.credential_id, "anonymous")

    async def _assert_stream_error_redacted(
        self,
        adapter: Any,
        model: str,
        secret: str,
    ) -> None:
        chunks = []
        with self.assertRaises(StreamInterruptedError) as caught:
            async for chunk in adapter.stream_chat(_request(model)):
                chunks.append(chunk)

        self.assertEqual([chunk.delta for chunk in chunks], ["one"])
        cause = caught.exception.__cause__
        self.assertIsInstance(cause, ProviderError)
        assert isinstance(cause, ProviderError)
        visible = "\n".join(
            (
                str(caught.exception),
                repr(caught.exception),
                str(cause),
                repr(cause),
                cause.code or "",
            )
        )
        self.assertNotIn(secret, visible)
        self.assertIn("[REDACTED]", visible)

    async def test_custom_header_values_and_reason_phrase_are_always_redacted(self) -> None:
        header_secret = "session-top-secret"
        reason_secret = "reason-top-secret"

        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.headers["cookie"], header_secret)
            return httpx.Response(
                400,
                json={},
                extensions={"reason_phrase": f"bad {header_secret} and {reason_secret}".encode()},
            )

        adapter, _ = self.make_adapter(
            "groq",
            handler,
            keys=(reason_secret,),
            headers={"Cookie": header_secret},
        )
        with self.assertRaises(ProviderError) as caught:
            await adapter.chat(_request("llama-3.1-8b-instant"))
        rendered = str(caught.exception)
        self.assertNotIn(header_secret, rendered)
        self.assertNotIn(reason_secret, rendered)
        self.assertIn("[REDACTED]", rendered)


def _request(model: str) -> ChatRequest:
    return ChatRequest(
        model=model,
        messages=({"role": "user", "content": "hello"},),
    )


if __name__ == "__main__":
    unittest.main()
