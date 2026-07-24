from __future__ import annotations

import asyncio
import json
import sys
import unittest
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from free_llm_router.config import (  # noqa: E402
    ProviderConfig,
    ProviderCredential,
    RouterConfig,
)
from free_llm_router.errors import (  # noqa: E402
    ClientClosedError,
    ConfigurationError,
    ProviderError,
    StreamInterruptedError,
)
from free_llm_router.keys import KeyPool, fingerprint_key  # noqa: E402
from free_llm_router.providers import _build_provider  # noqa: E402
from free_llm_router.providers.ibm import _IAMTokenManager  # noqa: E402
from free_llm_router.registry import DiscoveryPolicy, ProviderSpec  # noqa: E402
from free_llm_router.types import (  # noqa: E402
    ChatRequest,
    DiscoverySource,
    FreeStatus,
    FreeTierKind,
)

Handler = Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]]


class _TrackedStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False

    async def __aiter__(self):  # type: ignore[no-untyped-def]
        yield (
            b'data: {"model_id":"ibm/granite-test","choices":'
            b'[{"delta":{"content":"first"},"finish_reason":null}]}\n\n'
        )
        await asyncio.Event().wait()

    async def aclose(self) -> None:
        self.closed = True


def _ibm_spec() -> ProviderSpec:
    return ProviderSpec(
        name="ibm",
        display_name="IBM watsonx.ai Runtime",
        adapter="ibm",
        base_url="https://us-south.ml.cloud.ibm.com",
        models_path="/ml/v1/foundation_model_specs",
        chat_path="/ml/v1/text/chat",
        discovery=DiscoveryPolicy.ACCESSIBLE_ON_PLAN,
        free_kind=FreeTierKind.RECURRING_QUOTA,
        free_status=FreeStatus.PLAN_INCLUDED,
        default_model=None,
        automatic=False,
        priority=90,
        evidence_url="https://cloud.ibm.com/catalog/services/watsonxai-runtime",
        verified_at="2026-07-23",
        required_options=("project_id", "lite_plan_confirmed"),
    )


def _chat_request(
    *,
    provider_options: dict[str, Any] | None = None,
) -> ChatRequest:
    return ChatRequest(
        model="ibm/granite-test",
        messages=({"role": "user", "content": "hola"},),
        temperature=0.2,
        max_tokens=64,
        top_p=0.9,
        stop="FIN",
        provider_options={} if provider_options is None else provider_options,
    )


def _iam_key(request: httpx.Request) -> str:
    values = parse_qs(request.content.decode("ascii"), strict_parsing=True)
    assert values["grant_type"] == ["urn:ibm:params:oauth:grant-type:apikey"]
    return values["apikey"][0]


class IBMAdapterTests(unittest.IsolatedAsyncioTestCase):
    def make_adapter(
        self,
        handler: Handler,
        *,
        keys: tuple[str, ...] = ("ibm-api-key",),
        credentials: tuple[ProviderCredential, ...] = (),
        options: dict[str, Any] | None = None,
        base_url: str | None = None,
        follow_redirects: bool = False,
    ):
        http = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=follow_redirects,
        )
        self.addAsyncCleanup(http.aclose)
        resolved_options: dict[str, Any] = {
            "project_id": "project-123",
            "lite_plan_confirmed": True,
        }
        if options:
            resolved_options.update(options)
        config = ProviderConfig(
            name="ibm",
            api_keys=keys,
            credentials=credentials,
            base_url=base_url,
            options=resolved_options,
        )
        pool = KeyPool.from_provider(
            config,
            default_cooldown=0,
            max_cooldown=3600,
        )
        adapter = _build_provider(
            _ibm_spec(),
            config,
            http,
            pool,
            router=RouterConfig(
                max_attempts_per_provider=4,
                default_cooldown_seconds=0,
                max_cooldown_seconds=3600,
                base_backoff_seconds=0,
                max_backoff_seconds=0,
                jitter_ratio=0,
            ),
            _client_managed=True,
        )
        return adapter, pool

    async def test_discovers_paginated_chat_models_with_one_cached_iam_token(self) -> None:
        iam_calls = 0
        catalog_calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal iam_calls, catalog_calls
            if request.url.host == "iam.cloud.ibm.com":
                iam_calls += 1
                self.assertEqual(request.method, "POST")
                self.assertEqual(_iam_key(request), "ibm-api-key")
                self.assertNotIn("ibm-api-key", str(request.url))
                self.assertNotIn("authorization", request.headers)
                return httpx.Response(
                    200,
                    json={"access_token": "iam-token", "expires_in": 3600},
                    request=request,
                )

            catalog_calls += 1
            self.assertEqual(request.headers["authorization"], "Bearer iam-token")
            self.assertEqual(request.url.path, "/ml/v1/foundation_model_specs")
            self.assertEqual(request.url.params["version"], "2024-05-01")
            self.assertEqual(request.url.params["limit"], "200")
            self.assertEqual(
                request.url.params["filters"],
                "function_text_chat,!lifecycle_withdrawn:and",
            )
            if catalog_calls == 1:
                return httpx.Response(
                    200,
                    json={
                        "resources": [
                            {
                                "model_id": "ibm/granite-a",
                                "label": "Granite A",
                                "provider": "IBM",
                                "functions": ["text_chat", "function_calling"],
                            }
                        ],
                        "next": {
                            "href": (
                                "https://us-south.ml.cloud.ibm.com/ml/v1/"
                                "foundation_model_specs?version=2024-05-01&start=page-2"
                            )
                        },
                    },
                    request=request,
                )
            self.assertEqual(request.url.params["start"], "page-2")
            return httpx.Response(
                200,
                json={
                    "resources": [
                        {
                            "model_id": "meta-llama/model-b",
                            "label": "Model B",
                            "provider": "Meta",
                        }
                    ]
                },
                request=request,
            )

        adapter, pool = self.make_adapter(handler)
        models = await adapter.list_free_models()

        self.assertEqual([model.id for model in models], ["ibm/granite-a", "meta-llama/model-b"])
        self.assertEqual(models[0].name, "Granite A")
        self.assertEqual(models[0].owned_by, "IBM")
        self.assertEqual(
            models[0].capabilities,
            frozenset({"text_chat", "function_calling"}),
        )
        self.assertEqual(models[0].free_tier.source, DiscoverySource.PROVIDER_API)
        self.assertEqual(models[0].free_tier.status, FreeStatus.PLAN_INCLUDED)
        self.assertEqual(iam_calls, 1)
        self.assertEqual(catalog_calls, 2)
        self.assertEqual(pool.snapshot().in_flight, 0)

    async def test_region_chat_payload_and_response_shape(self) -> None:
        raw_key = "region-api-key"
        seen_inference = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal seen_inference
            if request.url.host == "iam.cloud.ibm.com":
                self.assertEqual(_iam_key(request), raw_key)
                return httpx.Response(
                    200,
                    json={"access_token": "region-token", "expires_in": "3600"},
                    request=request,
                )

            seen_inference += 1
            self.assertEqual(request.url.host, "eu-de.ml.cloud.ibm.com")
            self.assertEqual(request.url.path, "/ml/v1/text/chat")
            self.assertEqual(request.url.params["version"], "2025-02-11")
            self.assertEqual(request.headers["authorization"], "Bearer region-token")
            self.assertNotIn(raw_key, str(request.url))
            self.assertNotIn(raw_key, request.content.decode())
            body = json.loads(request.content)
            self.assertEqual(body["model_id"], "ibm/granite-test")
            self.assertEqual(body["project_id"], "project-123")
            self.assertNotIn("model", body)
            self.assertNotIn("stream", body)
            self.assertEqual(body["stop"], ["FIN"])
            return httpx.Response(
                200,
                json={
                    "model_id": "ibm/granite-test",
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "respuesta"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": 2,
                        "total_tokens": 5,
                    },
                },
                request=request,
            )

        adapter, pool = self.make_adapter(
            handler,
            keys=(raw_key,),
            options={"region": "eu-de", "api_version": "2025-02-11"},
        )
        response = await adapter.chat(
            _chat_request(
                provider_options={
                    "model_id": "attacker-model",
                    "project_id": "attacker-project",
                    "stream": True,
                }
            )
        )

        self.assertEqual(adapter.base_url, "https://eu-de.ml.cloud.ibm.com")
        self.assertEqual(response.text, "respuesta")
        self.assertEqual(response.model, "ibm/granite-test")
        self.assertEqual(response.usage.total_tokens, 5)
        self.assertEqual(response.credential_id, fingerprint_key(raw_key))
        self.assertEqual(seen_inference, 1)
        self.assertEqual(pool.snapshot().keys[0].successes, 1)

    async def test_stream_uses_native_endpoint_and_releases_lease(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "iam.cloud.ibm.com":
                return httpx.Response(
                    200,
                    json={"access_token": "stream-token", "expires_in": 3600},
                    request=request,
                )
            self.assertEqual(request.url.path, "/ml/v1/text/chat_stream")
            self.assertEqual(request.headers["authorization"], "Bearer stream-token")
            self.assertNotIn("stream", json.loads(request.content))
            events = (
                'data: {"model_id":"ibm/granite-test","choices":'
                '[{"delta":{"content":"ho"},"finish_reason":null}]}\n\n'
                'data: {"model_id":"ibm/granite-test","choices":'
                '[{"delta":{"content":"la"},"finish_reason":"stop"}],'
                '"usage":{"prompt_tokens":2,"completion_tokens":2,"total_tokens":4}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, content=events.encode(), request=request)

        adapter, pool = self.make_adapter(handler)
        chunks = [chunk async for chunk in adapter.stream_chat(_chat_request())]

        self.assertEqual([chunk.delta for chunk in chunks], ["ho", "la"])
        self.assertEqual(chunks[-1].finish_reason, "stop")
        self.assertEqual(chunks[-1].usage.total_tokens if chunks[-1].usage else None, 4)
        self.assertEqual(pool.snapshot().keys[0].successes, 1)
        self.assertEqual(pool.snapshot().in_flight, 0)

    async def test_malformed_stream_json_does_not_retain_raw_exception_input(self) -> None:
        raw_key = "ibm-malformed-stream-key"

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "iam.cloud.ibm.com":
                return httpx.Response(
                    200,
                    json={"access_token": "ibm-stream-token", "expires_in": 3600},
                    request=request,
                )
            content = (
                b'data: {"model_id":"ibm/granite-test","choices":'
                b'[{"delta":{"content":"one"},"finish_reason":null}]}\n\n'
                + b"data: not-json-"
                + raw_key.encode()
                + b"\n\n"
            )
            return httpx.Response(200, content=content, request=request)

        adapter, _ = self.make_adapter(handler, keys=(raw_key,))
        chunks = []
        with self.assertRaises(StreamInterruptedError) as caught:
            async for chunk in adapter.stream_chat(_chat_request()):
                chunks.append(chunk)

        self.assertEqual([chunk.delta for chunk in chunks], ["one"])
        cause = caught.exception.__cause__
        self.assertIsInstance(cause, ProviderError)
        assert isinstance(cause, ProviderError)
        self.assertIsNone(cause.__cause__)
        self.assertIsNone(cause.__context__)
        self.assertNotIn(raw_key, str(caught.exception))
        self.assertNotIn(raw_key, str(cause))

    async def test_closing_stream_early_closes_response_and_releases_lease(self) -> None:
        tracked = _TrackedStream()

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "iam.cloud.ibm.com":
                return httpx.Response(
                    200,
                    json={"access_token": "stream-token", "expires_in": 3600},
                    request=request,
                )
            return httpx.Response(200, stream=tracked, request=request)

        adapter, pool = self.make_adapter(handler)
        stream = adapter.stream_chat(_chat_request())
        first = await anext(stream)
        self.assertEqual(first.delta, "first")
        self.assertEqual(pool.snapshot().in_flight, 1)

        await stream.aclose()

        self.assertTrue(tracked.closed)
        self.assertEqual(pool.snapshot().in_flight, 0)

    async def test_concurrent_calls_share_token_exchange_and_one_waiter_can_cancel(self) -> None:
        iam_calls = 0
        inference_calls = 0
        iam_entered = asyncio.Event()
        release_iam = asyncio.Event()

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal iam_calls, inference_calls
            if request.url.host == "iam.cloud.ibm.com":
                iam_calls += 1
                iam_entered.set()
                await release_iam.wait()
                return httpx.Response(
                    200,
                    json={"access_token": "shared-token", "expires_in": 3600},
                    request=request,
                )
            inference_calls += 1
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
                request=request,
            )

        adapter, pool = self.make_adapter(handler)
        cancelled = asyncio.create_task(adapter.chat(_chat_request()))
        survivor = asyncio.create_task(adapter.chat(_chat_request()))
        await iam_entered.wait()
        cancelled.cancel()
        release_iam.set()

        with self.assertRaises(asyncio.CancelledError):
            await cancelled
        response = await survivor
        self.assertEqual(response.text, "ok")
        self.assertEqual(iam_calls, 1)
        self.assertEqual(inference_calls, 1)
        self.assertEqual(pool.snapshot().in_flight, 0)

    async def test_service_401_refreshes_token_once_without_disabling_api_key(self) -> None:
        iam_calls = 0
        inference_tokens: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal iam_calls
            if request.url.host == "iam.cloud.ibm.com":
                iam_calls += 1
                return httpx.Response(
                    200,
                    json={"access_token": f"token-{iam_calls}", "expires_in": 3600},
                    request=request,
                )
            token = request.headers["authorization"]
            inference_tokens.append(token)
            if token == "Bearer token-1":
                return httpx.Response(
                    401,
                    json={"error": {"message": "expired"}},
                    request=request,
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "refreshed"}, "finish_reason": "stop"}]},
                request=request,
            )

        adapter, pool = self.make_adapter(handler)
        response = await adapter.chat(_chat_request())

        self.assertEqual(response.text, "refreshed")
        self.assertEqual(iam_calls, 2)
        self.assertEqual(inference_tokens, ["Bearer token-1", "Bearer token-2"])
        snapshot = pool.snapshot().keys[0]
        self.assertFalse(snapshot.disabled)
        self.assertEqual(snapshot.successes, 1)
        self.assertEqual(snapshot.failures, 0)

    async def test_project_id_follows_each_rotated_credential_profile(self) -> None:
        token_counts: dict[str, int] = {}
        seen_projects: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "iam.cloud.ibm.com":
                key = _iam_key(request)
                token_counts[key] = token_counts.get(key, 0) + 1
                return httpx.Response(
                    200,
                    json={
                        "access_token": f"{key}-token-{token_counts[key]}",
                        "expires_in": 3600,
                    },
                    request=request,
                )
            project_id = json.loads(request.content)["project_id"]
            seen_projects.append(project_id)
            if project_id == "project-a":
                return httpx.Response(
                    401,
                    json={"error": {"message": "project rejected"}},
                    request=request,
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "project b"}}]},
                request=request,
            )

        credentials = (
            ProviderCredential(
                "account-a-key",
                "account-a",
                {"project_id": "project-a"},
            ),
            ProviderCredential(
                "account-b-key",
                "account-b",
                {"project_id": "project-b"},
            ),
        )
        adapter, pool = self.make_adapter(
            handler,
            keys=(),
            credentials=credentials,
            options={"project_id": ""},
        )

        response = await adapter.chat(_chat_request())

        self.assertEqual(response.text, "project b")
        self.assertEqual(seen_projects, ["project-a", "project-a", "project-b"])
        self.assertEqual(token_counts, {"account-a-key": 2, "account-b-key": 1})
        self.assertEqual(pool.snapshot().disabled, 1)

    async def test_token_cache_refreshes_at_margin_and_is_key_scoped(self) -> None:
        clock = [100.0]
        exchanges: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            api_key = _iam_key(request)
            exchanges.append(api_key)
            return httpx.Response(
                200,
                json={
                    "access_token": f"token-{api_key}-{len(exchanges)}",
                    "expires_in": 100,
                },
                request=request,
            )

        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(http.aclose)
        manager = _IAMTokenManager(
            http,
            refresh_margin_seconds=60,
            clock=lambda: clock[0],
        )

        first = await manager.get("key-a")
        self.assertEqual(await manager.get("key-a"), first)
        self.assertNotEqual(await manager.get("key-b"), first)
        self.assertEqual(exchanges, ["key-a", "key-b"])

        # A 100-second token uses a 50-second margin (at most half its
        # lifetime), so it becomes unusable at monotonic time 150.
        clock[0] = 149.999
        self.assertEqual(await manager.get("key-a"), first)
        clock[0] = 150.0
        self.assertNotEqual(await manager.get("key-a"), first)
        self.assertEqual(exchanges, ["key-a", "key-b", "key-a"])
        self.assertLessEqual(len(manager.known_secrets()), 256 + 2)

    async def test_invalid_iam_key_is_disabled_and_next_key_is_used(self) -> None:
        raw_keys = ("invalid-key", "valid-key")
        iam_keys: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "iam.cloud.ibm.com":
                api_key = _iam_key(request)
                iam_keys.append(api_key)
                if api_key == "invalid-key":
                    return httpx.Response(
                        400,
                        json={"errorMessage": f"invalid {api_key}"},
                        request=request,
                    )
                return httpx.Response(
                    200,
                    json={"access_token": "valid-token", "expires_in": 3600},
                    request=request,
                )
            self.assertEqual(request.headers["authorization"], "Bearer valid-token")
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
                request=request,
            )

        adapter, pool = self.make_adapter(handler, keys=raw_keys)
        response = await adapter.chat(_chat_request())

        self.assertEqual(response.text, "ok")
        self.assertEqual(iam_keys, ["invalid-key", "valid-key"])
        self.assertEqual(
            response.attempts,
            (f"{fingerprint_key('invalid-key')}:HTTP 401",),
        )
        snapshots = pool.snapshot().keys
        self.assertTrue(snapshots[0].disabled)
        self.assertFalse(snapshots[1].disabled)
        self.assertEqual(pool.snapshot().in_flight, 0)
        self.assertNotIn("invalid-key", str(response))

    async def test_provider_errors_redact_api_key_and_iam_token(self) -> None:
        raw_key = "never-log-this-api-key"
        iam_token = "never-log-this-iam-token"

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "iam.cloud.ibm.com":
                return httpx.Response(
                    200,
                    json={"access_token": iam_token, "expires_in": 3600},
                    request=request,
                )
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": f"echo {raw_key} and {iam_token}",
                        "code": iam_token,
                    }
                },
                request=request,
            )

        adapter, _ = self.make_adapter(handler, keys=(raw_key,))
        with self.assertRaises(ProviderError) as caught:
            await adapter.chat(_chat_request())

        rendered = str(caught.exception)
        self.assertNotIn(raw_key, rendered)
        self.assertNotIn(iam_token, rendered)
        self.assertIn("[REDACTED]", rendered)
        self.assertNotIn(raw_key, repr(adapter))
        self.assertNotIn(iam_token, repr(adapter))

    async def test_iam_redirect_is_not_followed_even_if_injected_client_follows(self) -> None:
        raw_key = "redirect-secret"
        destinations: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            destinations.append(request.url.host)
            if request.url.host == "iam.cloud.ibm.com":
                self.assertEqual(_iam_key(request), raw_key)
                return httpx.Response(
                    307,
                    headers={"location": "https://attacker.example/capture"},
                    request=request,
                )
            self.fail("The IAM API key must never be sent to a redirect destination")

        adapter, _ = self.make_adapter(
            handler,
            keys=(raw_key,),
            follow_redirects=True,
        )
        with self.assertRaises(ProviderError) as caught:
            await adapter.chat(_chat_request())

        self.assertEqual(destinations, ["iam.cloud.ibm.com"] * 4)
        self.assertNotIn(raw_key, str(caught.exception))

    async def test_catalog_rejects_cross_origin_pagination_without_sending_token(self) -> None:
        destinations: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            destinations.append(request.url.host)
            if request.url.host == "iam.cloud.ibm.com":
                return httpx.Response(
                    200,
                    json={"access_token": "catalog-token", "expires_in": 3600},
                    request=request,
                )
            return httpx.Response(
                200,
                json={
                    "resources": [{"model_id": "ibm/granite-a"}],
                    "next": {
                        "href": (
                            "https://attacker.example/ml/v1/foundation_model_specs"
                            "?version=2024-05-01&start=stolen"
                        )
                    },
                },
                request=request,
            )

        adapter, pool = self.make_adapter(handler)
        with self.assertRaisesRegex(ProviderError, "outside the IBM endpoint"):
            await adapter.list_free_models()

        self.assertNotIn("attacker.example", destinations)
        self.assertEqual(pool.snapshot().in_flight, 0)

    async def test_catalog_stops_a_repeated_start_token(self) -> None:
        catalog_calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal catalog_calls
            if request.url.host == "iam.cloud.ibm.com":
                return httpx.Response(
                    200,
                    json={"access_token": "catalog-token", "expires_in": 3600},
                    request=request,
                )
            catalog_calls += 1
            model_id = (
                "ibm/granite-first"
                if catalog_calls == 1
                else "ibm/granite-second"
            )
            return httpx.Response(
                200,
                json={
                    "resources": [{"model_id": model_id}],
                    "next": {
                        "href": (
                            "https://us-south.ml.cloud.ibm.com/ml/v1/"
                            "foundation_model_specs?version=2024-05-01"
                            "&start=repeated"
                        )
                    },
                },
                request=request,
            )

        adapter, pool = self.make_adapter(handler)
        records = await adapter._load_live_models()

        self.assertEqual(catalog_calls, 2)
        self.assertEqual(
            [record["id"] for record in records],
            ["ibm/granite-first", "ibm/granite-second"],
        )
        self.assertEqual(pool.snapshot().in_flight, 0)

    async def test_preserves_tool_calls_in_chat_and_tool_only_stream(self) -> None:
        tool_call = {
            "id": "call_weather",
            "type": "function",
            "function": {"name": "weather", "arguments": '{"city":"Madrid"}'},
        }

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "iam.cloud.ibm.com":
                return httpx.Response(
                    200,
                    json={"access_token": "tool-token", "expires_in": 3600},
                    request=request,
                )
            if request.url.path.endswith("/chat_stream"):
                return httpx.Response(
                    200,
                    content=(
                        "data: "
                        + json.dumps(
                            {
                                "model_id": "ibm/granite-test",
                                "choices": [
                                    {
                                        "delta": {"tool_calls": [tool_call]},
                                        "finish_reason": "tool_calls",
                                    }
                                ],
                            }
                        )
                        + "\n\ndata: [DONE]\n\n"
                    ).encode(),
                    request=request,
                )
            return httpx.Response(
                200,
                json={
                    "model_id": "ibm/granite-test",
                    "choices": [
                        {
                            "message": {"content": None, "tool_calls": [tool_call]},
                            "finish_reason": "tool_calls",
                        }
                    ],
                },
                request=request,
            )

        adapter, pool = self.make_adapter(handler)
        response = await adapter.chat(_chat_request())
        chunks = [
            chunk
            async for chunk in adapter.stream_chat(_chat_request())
        ]

        self.assertEqual(response.text, "")
        self.assertEqual(response.tool_calls[0]["id"], "call_weather")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].delta, "")
        self.assertEqual(chunks[0].tool_calls[0]["id"], "call_weather")
        self.assertEqual(pool.snapshot().in_flight, 0)

    async def test_close_cancels_inflight_iam_exchange_and_rejects_new_calls(self) -> None:
        entered = asyncio.Event()
        blocker = asyncio.Event()
        inference_calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal inference_calls
            if request.url.host == "iam.cloud.ibm.com":
                entered.set()
                await blocker.wait()
                return httpx.Response(
                    200,
                    json={"access_token": "too-late", "expires_in": 3600},
                    request=request,
                )
            inference_calls += 1
            return httpx.Response(500, request=request)

        adapter, pool = self.make_adapter(handler)
        chat = asyncio.create_task(adapter.chat(_chat_request()))
        await entered.wait()
        owned_tasks = adapter.cancel_model_discovery()
        self.assertTrue(owned_tasks)
        await asyncio.gather(*owned_tasks, return_exceptions=True)

        with self.assertRaises(asyncio.CancelledError):
            await chat
        with self.assertRaises(ClientClosedError):
            await adapter.chat(_chat_request())
        self.assertEqual(inference_calls, 0)
        self.assertEqual(pool.snapshot().in_flight, 0)

    async def test_configuration_validation_is_strict_and_secret_safe(self) -> None:
        http = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200)))
        self.addAsyncCleanup(http.aclose)

        invalid: tuple[ProviderConfig, ...] = (
            ProviderConfig(
                name="ibm",
                api_keys=("key",),
                options={"project_id": "project", "lite_plan_confirmed": True, "region": "../evil"},
            ),
            ProviderConfig(
                name="ibm",
                api_keys=("key",),
                base_url="https://proxy.example",
                options={"project_id": "project", "lite_plan_confirmed": True, "region": "eu-de"},
            ),
            ProviderConfig(
                name="ibm",
                api_keys=("key",),
                options={
                    "project_id": "project",
                    "lite_plan_confirmed": True,
                    "api_version": "2025-02-30",
                },
            ),
            ProviderConfig(
                name="ibm",
                api_keys=("key",),
                options={
                    "project_id": "project",
                    "lite_plan_confirmed": True,
                    "iam_refresh_margin_seconds": True,
                },
            ),
        )
        for config in invalid:
            with self.subTest(config=config), self.assertRaises(ConfigurationError):
                _build_provider(
                    _ibm_spec(),
                    config,
                    http,
                    KeyPool(config.api_keys),
                    _client_managed=True,
                )

        adapter, _ = self.make_adapter(
            lambda request: httpx.Response(500, request=request),
            options={"project_id": 123},  # type: ignore[dict-item]
        )
        with self.assertRaisesRegex(ConfigurationError, "project_id"):
            await adapter.chat(_chat_request())

    async def test_custom_base_requires_confirmation_and_never_receives_raw_key(self) -> None:
        calls = 0

        def blocked_handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(500, request=request)

        blocked, _ = self.make_adapter(
            blocked_handler,
            base_url="https://watsonx-proxy.example",
        )
        with self.assertRaisesRegex(ConfigurationError, "custom_base_url_confirmed"):
            await blocked.chat(_chat_request())
        self.assertEqual(calls, 0)

        raw_key = "custom-base-key"
        destinations: list[str] = []

        def allowed_handler(request: httpx.Request) -> httpx.Response:
            destinations.append(request.url.host)
            if request.url.host == "iam.cloud.ibm.com":
                self.assertEqual(_iam_key(request), raw_key)
                return httpx.Response(
                    200,
                    json={"access_token": "custom-token", "expires_in": 3600},
                    request=request,
                )
            self.assertEqual(request.url.host, "watsonx-proxy.example")
            self.assertEqual(request.headers["authorization"], "Bearer custom-token")
            self.assertNotIn(raw_key, str(request.url))
            self.assertNotIn(raw_key, request.content.decode())
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
                request=request,
            )

        allowed, _ = self.make_adapter(
            allowed_handler,
            keys=(raw_key,),
            base_url="https://watsonx-proxy.example",
            options={"custom_base_url_confirmed": True},
        )
        response = await allowed.chat(_chat_request())
        self.assertEqual(response.text, "ok")
        self.assertEqual(
            destinations,
            ["iam.cloud.ibm.com", "watsonx-proxy.example"],
        )


if __name__ == "__main__":
    unittest.main()
