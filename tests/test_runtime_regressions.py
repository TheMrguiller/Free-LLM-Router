from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from types import MappingProxyType

import httpx
import pytest

from free_llm_router.client import AsyncLLMClient
from free_llm_router.config import FreeLLMConfig, ProviderConfig
from free_llm_router.errors import ProviderError


def _config(
    provider: str,
    *,
    keys: tuple[str, ...] = (),
) -> FreeLLMConfig:
    return FreeLLMConfig(
        providers=MappingProxyType(
            {
                provider: ProviderConfig(
                    name=provider,
                    api_keys=keys,
                )
            }
        )
    )


def _openrouter_catalog(model: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "data": [
                {
                    "id": model,
                    "pricing": {
                        "prompt": "0",
                        "completion": "0",
                    },
                    "architecture": {
                        "output_modalities": ["text"],
                    },
                }
            ]
        },
    )


def _visible_exception_tree(error: BaseException) -> str:
    visible: list[str] = []
    pending: list[BaseException] = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        visible.extend((str(current), repr(current)))
        code = getattr(current, "code", None)
        if code is not None:
            visible.append(str(code))
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
    return "\n".join(visible)


class _CloseErrorStream(httpx.AsyncByteStream):
    def __init__(self, secret: str) -> None:
        self._secret = secret

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n'
        await asyncio.Event().wait()

    async def aclose(self) -> None:
        raise RuntimeError(f"transport close exposed {self._secret}")


@pytest.mark.asyncio
async def test_stream_close_never_exposes_secret_in_error_chain() -> None:
    secret = "synthetic-stream-close-secret"
    model = "vendor/free:free"

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return _openrouter_catalog(model)
        return httpx.Response(
            200,
            stream=_CloseErrorStream(secret),
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = AsyncLLMClient(
            _config("openrouter", keys=(secret,)),
            http_client=http,
        )
        stream = client.stream_chat(
            f"openrouter:{model}",
            [{"role": "user", "content": "hello"}],
        )
        try:
            assert (await anext(stream)).delta == "first"
            close_error: BaseException | None = None
            try:
                await stream.aclose()  # type: ignore[attr-defined]
            except BaseException as error:
                close_error = error

            # Either suppressing a close-only transport failure or surfacing a
            # normalized error is acceptable. Retaining the raw exception is not.
            if close_error is not None:
                assert secret not in _visible_exception_tree(close_error)
        finally:
            await client.aclose()


@pytest.mark.asyncio
async def test_http_200_semantic_rate_limit_rotates_without_counting_success() -> None:
    model = "vendor/free:free"
    calls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return _openrouter_catalog(model)
        credential = request.headers["authorization"]
        calls.append(credential)
        if credential == "Bearer key-one":
            return httpx.Response(
                200,
                json={
                    "error": {
                        "message": "free quota exhausted",
                        "code": "rate_limit_exceeded",
                    }
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "rotated"}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = AsyncLLMClient(
            _config("openrouter", keys=("key-one", "key-two")),
            http_client=http,
        )
        try:
            response = await client.chat(
                f"openrouter:{model}",
                [{"role": "user", "content": "hello"}],
            )
            snapshot = client._adapters["openrouter"].key_pool.snapshot()

            assert response.text == "rotated"
            assert calls == ["Bearer key-one", "Bearer key-two"]
            assert snapshot.keys[0].successes == 0
            assert snapshot.keys[0].failures == 1
            assert snapshot.keys[1].successes == 1
        finally:
            await client.aclose()


@pytest.mark.asyncio
async def test_http_429_exhausted_credit_is_not_treated_as_temporary_rate_limit() -> None:
    model = "vendor/free:free"
    calls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return _openrouter_catalog(model)
        credential = request.headers["authorization"]
        calls.append(credential)
        if credential == "Bearer spent-account":
            return httpx.Response(
                429,
                json={
                    "error": {
                        "message": "You exceeded your current quota",
                        "type": "insufficient_quota",
                        "code": "insufficient_quota",
                    }
                },
                request=request,
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "rotated"}}]},
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = AsyncLLMClient(
            _config("openrouter", keys=("spent-account", "fresh-account")),
            http_client=http,
        )
        try:
            response = await client.chat(
                f"openrouter:{model}",
                [{"role": "user", "content": "hello"}],
            )
            snapshot = client._adapters["openrouter"].key_pool.snapshot()

            assert response.text == "rotated"
            assert calls == ["Bearer spent-account", "Bearer fresh-account"]
            assert snapshot.keys[0].disabled
            assert snapshot.keys[0].cooldown_remaining == 0
            assert snapshot.keys[1].successes == 1
        finally:
            await client.aclose()


@pytest.mark.asyncio
async def test_stream_http_429_exhausted_credit_disables_then_rotates() -> None:
    model = "vendor/free:free"
    calls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return _openrouter_catalog(model)
        credential = request.headers["authorization"]
        calls.append(credential)
        if credential == "Bearer spent-account":
            return httpx.Response(
                429,
                json={
                    "error": {
                        "message": "free quota exhausted",
                        "code": "insufficient_quota",
                    }
                },
                request=request,
            )
        return httpx.Response(
            200,
            content=b'data: {"choices":[{"delta":{"content":"rotated"}}]}\n\ndata: [DONE]\n\n',
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = AsyncLLMClient(
            _config("openrouter", keys=("spent-account", "fresh-account")),
            http_client=http,
        )
        try:
            chunks = [
                chunk
                async for chunk in client.stream_chat(
                    f"openrouter:{model}",
                    [{"role": "user", "content": "hello"}],
                )
            ]
            snapshot = client._adapters["openrouter"].key_pool.snapshot()

            assert [chunk.delta for chunk in chunks] == ["rotated"]
            assert calls == ["Bearer spent-account", "Bearer fresh-account"]
            assert snapshot.keys[0].disabled
            assert snapshot.keys[0].in_flight == 0
            assert snapshot.keys[1].successes == 1
        finally:
            await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["invalid_api_key", "rate_limit_exceeded"])
async def test_stream_error_before_first_delta_rotates_credential(code: str) -> None:
    model = "vendor/free:free"
    calls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return _openrouter_catalog(model)
        credential = request.headers["authorization"]
        calls.append(credential)
        if credential == "Bearer key-one":
            content = (
                f'data: {{"error":{{"message":"credential failed","code":"{code}"}}}}\n\n'
            ).encode()
            return httpx.Response(200, content=content, request=request)
        return httpx.Response(
            200,
            content=(b'data: {"choices":[{"delta":{"content":"rotated"}}]}\n\ndata: [DONE]\n\n'),
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = AsyncLLMClient(
            _config("openrouter", keys=("key-one", "key-two")),
            http_client=http,
        )
        try:
            chunks = [
                chunk
                async for chunk in client.stream_chat(
                    f"openrouter:{model}",
                    [{"role": "user", "content": "hello"}],
                )
            ]
            snapshot = client._adapters["openrouter"].key_pool.snapshot()

            assert [chunk.delta for chunk in chunks] == ["rotated"]
            assert calls == ["Bearer key-one", "Bearer key-two"]
            assert snapshot.keys[0].successes == 0
            assert snapshot.keys[0].failures == 1
            assert snapshot.keys[1].successes == 1
        finally:
            await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 402])
async def test_anonymous_catalog_auth_or_payment_error_uses_provider_breaker(
    status: int,
) -> None:
    calls = 0

    async def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            status,
            headers={"Retry-After": "60"},
            json={"error": {"message": "catalog temporarily unavailable"}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = AsyncLLMClient(
            _config("openrouter"),
            http_client=http,
        )
        try:
            # OpenRouter has a registry fallback, so discovery remains usable;
            # the failed anonymous HTTP request must still happen only once.
            assert await client.list_free_models("openrouter", refresh=True)
            assert calls == 1

            adapter = client._adapters["openrouter"]
            with pytest.raises(ProviderError) as deferred:
                adapter._ensure_provider_ready()
            assert deferred.value.status_code == status
            assert (deferred.value.retry_after or 0) > 50

            assert await client.list_free_models("openrouter", refresh=True)
            assert calls == 1
        finally:
            await client.aclose()


@pytest.mark.asyncio
async def test_non_json_error_is_redacted_before_message_truncation() -> None:
    secret = "PARTIAL_SECRET_THAT_MUST_NEVER_BE_VISIBLE"
    exposed_prefix = secret[:12]
    padding = "x" * (400 - len(exposed_prefix))

    async def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            content=(padding + secret).encode(),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = AsyncLLMClient(
            _config("groq", keys=(secret,)),
            http_client=http,
        )
        try:
            with pytest.raises(ProviderError) as caught:
                await client.list_free_models("groq", refresh=True)

            visible = _visible_exception_tree(caught.value)
            assert secret not in visible
            assert exposed_prefix not in visible
        finally:
            await client.aclose()
