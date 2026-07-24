"""Native IBM watsonx.ai Runtime adapter with IBM Cloud IAM authentication."""

from __future__ import annotations

import asyncio
import math
import re
from collections import deque
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from datetime import date
from functools import partial
from time import monotonic
from types import MappingProxyType
from typing import Any, cast
from urllib.parse import urlencode

import httpx

from .._util import json_loads, parse_retry_after
from ..config import ProviderConfig, RouterConfig
from ..errors import ClientClosedError, ConfigurationError, ProviderError
from ..keys import KeyLease, KeyPool, fingerprint_key
from ..registry import ProviderSpec
from ..types import ChatRequest, ChatResponse, StreamChunk
from .base import _decode_stream_json, _message_tool_calls
from .openai import (
    OpenAIAdapter,
    _content_text,
    _optional_string,
    _raise_stream_error,
    _usage,
)

_IAM_URL = "https://iam.cloud.ibm.com/identity/token"
_IAM_GRANT_TYPE = "urn:ibm:params:oauth:grant-type:apikey"
_DEFAULT_API_VERSION = "2024-05-01"
_DEFAULT_REGION = "us-south"
_MAX_IAM_TOKEN_LIFETIME_SECONDS = 3600.0
_REGION_PATTERN = re.compile(r"^[a-z][a-z0-9-]{0,31}$")
_API_VERSION_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True, slots=True, repr=False)
class _IAMToken:
    value: str = field(repr=False)
    usable_until: float = field(repr=False)


class _IAMExchangeError(Exception):
    """Secret-free normalized IAM failure consumed by the HTTP proxy."""

    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        retry_after: float | None = None,
    ) -> None:
        self.status_code = status_code
        self.retry_after = retry_after
        super().__init__(message)


class _IAMTokenManager:
    """Cache IAM tokens per API-key fingerprint with single-flight refreshes."""

    def __init__(
        self,
        http: httpx.AsyncClient,
        *,
        refresh_margin_seconds: float,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self._http = http
        self._refresh_margin_seconds = refresh_margin_seconds
        self._clock = clock
        self._tokens: dict[str, _IAMToken] = {}
        self._tasks: dict[str, asyncio.Task[_IAMToken]] = {}
        self._recent_token_values: deque[str] = deque(maxlen=256)
        self._lock = asyncio.Lock()
        self._closing = False

    def __repr__(self) -> str:
        return (
            f"_IAMTokenManager(cached={len(self._tokens)}, "
            f"in_flight={len(self._tasks)}, closing={self._closing})"
        )

    async def get(
        self,
        api_key: str,
        *,
        rejected_token: str | None = None,
    ) -> str:
        fingerprint = fingerprint_key(api_key)
        now = self._clock()
        cached = self._tokens.get(fingerprint)
        if (
            cached is not None
            and cached.usable_until > now
            and (rejected_token is None or cached.value != rejected_token)
        ):
            return cached.value

        async with self._lock:
            self._ensure_open()
            now = self._clock()
            cached = self._tokens.get(fingerprint)
            if (
                cached is not None
                and cached.usable_until > now
                and (rejected_token is None or cached.value != rejected_token)
            ):
                return cached.value
            if cached is not None and (
                cached.usable_until <= now or cached.value == rejected_token
            ):
                self._tokens.pop(fingerprint, None)

            task = self._tasks.get(fingerprint)
            if task is None:
                task = asyncio.create_task(
                    self._exchange(api_key),
                    name=f"free-llm-router:ibm-iam:{fingerprint}",
                )
                self._tasks[fingerprint] = task
                task.add_done_callback(partial(self._task_done, fingerprint))

        try:
            token = await asyncio.shield(task)
        finally:
            if task.done():
                async with self._lock:
                    if self._tasks.get(fingerprint) is task:
                        self._tasks.pop(fingerprint, None)
        return token.value

    def invalidate(self, api_key: str, rejected_token: str) -> None:
        fingerprint = fingerprint_key(api_key)
        cached = self._tokens.get(fingerprint)
        if cached is not None and cached.value == rejected_token:
            self._tokens.pop(fingerprint, None)

    def known_secrets(self) -> tuple[str, ...]:
        active = (token.value for token in self._tokens.values())
        return tuple(dict.fromkeys((*active, *self._recent_token_values)))

    def cancel(self) -> tuple[asyncio.Task[Any], ...]:
        self._closing = True
        tasks: tuple[asyncio.Task[Any], ...] = tuple(self._tasks.values())
        self._tasks.clear()
        for task in tasks:
            task.cancel()
        self._tokens.clear()
        # Keep the bounded redaction ring: an in-flight transport is allowed to
        # finish cancellation and may still return a body echoing its token.
        return tasks

    def _task_done(self, fingerprint: str, task: asyncio.Task[_IAMToken]) -> None:
        if self._tasks.get(fingerprint) is task:
            self._tasks.pop(fingerprint, None)
        # A caller can be cancelled while the shared exchange continues under
        # shield. Retrieve a later exception so asyncio never logs it (messages
        # are secret-free), without changing what active awaiters receive.
        if not task.cancelled():
            task.exception()

    def _ensure_open(self) -> None:
        if self._closing:
            raise ClientClosedError("IBM IAM token manager belongs to a closed LLM client")

    async def _exchange(self, api_key: str) -> _IAMToken:
        self._ensure_open()
        content = urlencode(
            {
                "grant_type": _IAM_GRANT_TYPE,
                "apikey": api_key,
            }
        ).encode("ascii")
        try:
            response = await self._http.request(
                "POST",
                _IAM_URL,
                headers={
                    "accept": "application/json",
                    "content-type": "application/x-www-form-urlencoded",
                },
                content=content,
                follow_redirects=False,
            )
        except asyncio.CancelledError:
            raise
        except httpx.TransportError:
            raise _IAMExchangeError(503, "IBM IAM token exchange transport error") from None

        try:
            self._ensure_open()
            if not 200 <= response.status_code < 300:
                status = response.status_code
                if status in {400, 401, 403}:
                    status = 401
                elif status == 429 or 500 <= status <= 599:
                    pass
                else:
                    status = 502
                raise _IAMExchangeError(
                    status,
                    "IBM IAM token exchange failed",
                    retry_after=parse_retry_after(response.headers),
                )
            try:
                body = json_loads(response.content)
            except (TypeError, ValueError):
                raise _IAMExchangeError(
                    502,
                    "IBM IAM token exchange returned invalid JSON",
                ) from None
            if not isinstance(body, Mapping):
                raise _IAMExchangeError(
                    502,
                    "IBM IAM token exchange returned an unexpected response",
                )
            value = body.get("access_token")
            expires_in = _positive_duration(body.get("expires_in"))
            if not isinstance(value, str) or not value or expires_in is None:
                raise _IAMExchangeError(
                    502,
                    "IBM IAM token exchange returned an incomplete response",
                )

            lifetime = min(expires_in, _MAX_IAM_TOKEN_LIFETIME_SECONDS)
            margin = min(self._refresh_margin_seconds, lifetime / 2)
            token = _IAMToken(
                value=value,
                usable_until=self._clock() + max(0.001, lifetime - margin),
            )
            self._tokens[fingerprint_key(api_key)] = token
            self._recent_token_values.append(value)
            return token
        finally:
            await response.aclose()


class _IBMHTTPProxy:
    """Replace raw IBM API keys with temporary IAM tokens before network I/O."""

    def __init__(self, http: httpx.AsyncClient, tokens: _IAMTokenManager) -> None:
        self._http = http
        self._tokens = tokens

    def __repr__(self) -> str:
        return f"_IBMHTTPProxy(tokens={self._tokens!r})"

    def build_request(self, *args: Any, **kwargs: Any) -> httpx.Request:
        return self._http.build_request(*args, **kwargs)

    async def request(
        self,
        method: str,
        url: str | httpx.URL,
        **kwargs: Any,
    ) -> httpx.Response:
        follow_redirects = kwargs.pop("follow_redirects", False)
        request = self._http.build_request(method, url, **kwargs)
        return await self.send(request, follow_redirects=follow_redirects)

    async def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        api_key = _bearer_value(request.headers)
        if api_key is None:
            return await self._http.send(request, **kwargs)

        try:
            token = await self._tokens.get(api_key)
        except _IAMExchangeError as error:
            return _iam_failure_response(request, error)

        outbound = await _authorized_copy(request, token)
        response = await self._http.send(outbound, **kwargs)
        if response.status_code != 401:
            return response

        # A cached token can expire or be revoked before its advertised expiry.
        # Refresh it once transparently; a second 401 is returned to the base
        # adapter, which then disables/rotates the corresponding API key.
        await response.aclose()
        try:
            refreshed = await self._tokens.get(api_key, rejected_token=token)
        except _IAMExchangeError as error:
            return _iam_failure_response(request, error)
        retry_request = await _authorized_copy(request, refreshed)
        retry_response = await self._http.send(retry_request, **kwargs)
        if retry_response.status_code == 401:
            self._tokens.invalidate(api_key, refreshed)
        return retry_response


class IBMAdapter(OpenAIAdapter):
    """IBM watsonx.ai Runtime chat, streaming, and model discovery."""

    def __init__(
        self,
        spec: ProviderSpec,
        config: ProviderConfig,
        http: httpx.AsyncClient,
        key_pool: KeyPool,
        *,
        router: RouterConfig | None = None,
        _client_managed: bool = False,
    ) -> None:
        effective_config, official_regional_base = _regional_config(config)
        self._api_version = _api_version(effective_config.options.get("api_version"))
        refresh_margin = _refresh_margin(effective_config.options.get("iam_refresh_margin_seconds"))
        self._iam_tokens = _IAMTokenManager(
            http,
            refresh_margin_seconds=refresh_margin,
        )
        proxy = _IBMHTTPProxy(http, self._iam_tokens)
        super().__init__(
            spec,
            effective_config,
            cast(httpx.AsyncClient, proxy),
            key_pool,
            router=router,
            _client_managed=_client_managed,
        )
        if official_regional_base:
            # Region-derived *.ml.cloud.ibm.com endpoints are official IBM
            # service endpoints, not user-defined proxy overrides.
            self._custom_base_url = False

    def validate_inference_configuration(self) -> None:
        super().validate_inference_configuration()
        self._project_id()

    def cancel_model_discovery(self) -> tuple[asyncio.Task[Any], ...]:
        catalog_tasks = super().cancel_model_discovery()
        return catalog_tasks + self._iam_tokens.cancel()

    def _known_secrets(self) -> tuple[str, ...]:
        return super()._known_secrets() + self._iam_tokens.known_secrets()

    async def _load_live_models(self) -> tuple[Mapping[str, Any], ...]:
        page_size = _positive_integer(self.config.options.get("models_page_size"), 200)
        page_size = min(page_size, 200)
        max_pages = min(
            _positive_integer(self.config.options.get("model_catalog_max_pages"), 20),
            100,
        )
        start: str | None = None
        seen_starts: set[str] = set()
        records: list[Mapping[str, Any]] = []

        for _ in range(max_pages):
            query: dict[str, str | int] = {
                "version": self._api_version,
                "limit": page_size,
                "filters": "function_text_chat,!lifecycle_withdrawn:and",
            }
            if start is not None:
                query["start"] = start
            result = await self._request_json(
                "GET",
                f"/ml/v1/foundation_model_specs?{urlencode(query)}",
                auth_required=True,
            )
            body = result.payload
            if not isinstance(body, Mapping):
                raise ProviderError(self.spec.name, "model catalog has an unexpected shape")
            batch = body.get("resources", ())
            if not isinstance(batch, Sequence) or isinstance(batch, (str, bytes)):
                raise ProviderError(self.spec.name, "model catalog has an unexpected shape")
            for item in batch:
                if not isinstance(item, Mapping):
                    continue
                model_id = item.get("model_id")
                if not isinstance(model_id, str) or not model_id:
                    continue
                copied = dict(item)
                copied["id"] = model_id
                label = item.get("label")
                if isinstance(label, str) and label:
                    copied["display_name"] = label
                provider = item.get("provider")
                if isinstance(provider, str) and provider:
                    copied["owned_by"] = provider
                functions = item.get("functions")
                if isinstance(functions, Sequence) and not isinstance(functions, (str, bytes)):
                    copied["supported_parameters"] = list(functions)
                records.append(copied)

            next_start = self._next_start(body.get("next"))
            if next_start is None or next_start in seen_starts:
                break
            seen_starts.add(next_start)
            start = next_start
        return tuple(records)

    async def chat(self, request: ChatRequest) -> ChatResponse:
        payload = self._chat_payload(request, stream=False)
        result = await self._request_json(
            "POST",
            self._versioned_path("/ml/v1/text/chat"),
            payload=payload,
        )
        body = self._mapping_payload(result.payload, "chat response")
        choices = body.get("choices")
        if not isinstance(choices, Sequence) or not choices:
            raise ProviderError(self.spec.name, "chat response contains no choices")
        choice = choices[0]
        if not isinstance(choice, Mapping):
            raise ProviderError(self.spec.name, "chat choice has an unexpected shape")
        message = choice.get("message", {})
        content = message.get("content", "") if isinstance(message, Mapping) else ""
        tool_calls = _message_tool_calls(message)
        model = body.get("model_id", body.get("model", request.model))
        return ChatResponse(
            provider=self.spec.name,
            model=model if isinstance(model, str) else request.model,
            text=_content_text(content),
            finish_reason=_optional_string(choice.get("finish_reason")),
            usage=_usage(body.get("usage")),
            latency_seconds=result.latency_seconds,
            credential_id=result.credential_id,
            raw=MappingProxyType(dict(body)),
            tool_calls=tool_calls,
            attempts=result.attempts,
        )

    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        payload = self._chat_payload(request, stream=True)

        async def parse(response: httpx.Response) -> AsyncIterator[StreamChunk]:
            async for line in response.aiter_lines():
                line = line.strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if line == "[DONE]":
                    return
                item = _decode_stream_json(self.spec.name, line)
                if not isinstance(item, Mapping):
                    continue
                _raise_stream_error(self.spec.name, item, self._known_secrets())
                choices = item.get("choices", ())
                choice: Mapping[str, Any] = {}
                if isinstance(choices, Sequence) and choices and isinstance(choices[0], Mapping):
                    choice = choices[0]
                delta = choice.get("delta", {})
                content = delta.get("content", "") if isinstance(delta, Mapping) else ""
                finish_reason = _optional_string(choice.get("finish_reason"))
                usage = _usage(item.get("usage")) if item.get("usage") is not None else None
                text = _content_text(content)
                tool_calls = _message_tool_calls(delta)
                if text or finish_reason is not None or usage is not None or tool_calls:
                    model = item.get("model_id", item.get("model", request.model))
                    yield StreamChunk(
                        provider=self.spec.name,
                        model=model if isinstance(model, str) else request.model,
                        delta=text,
                        finish_reason=finish_reason,
                        usage=usage,
                        tool_calls=tool_calls,
                        raw=MappingProxyType(dict(item)),
                    )

        stream = self._stream_request(
            self._versioned_path("/ml/v1/text/chat_stream"),
            payload,
            parse,
            model=request.model,
        )
        async with aclosing(stream):
            async for chunk in stream:
                yield chunk

    def _chat_payload(self, request: ChatRequest, *, stream: bool) -> dict[str, Any]:
        del stream  # IBM selects streaming through a dedicated endpoint.
        payload: dict[str, Any] = {
            "model_id": request.model,
            "project_id": self._project_id(),
            "messages": [dict(message) for message in request.messages],
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.stop is not None:
            payload["stop"] = (
                [request.stop] if isinstance(request.stop, str) else list(request.stop)
            )
        if request.tools:
            payload["tools"] = [dict(tool) for tool in request.tools]
        if request.tool_choice is not None:
            payload["tool_choice"] = request.tool_choice
        if request.response_format is not None:
            payload["response_format"] = dict(request.response_format)
        payload.update(request.provider_options)
        payload["model_id"] = request.model
        payload["project_id"] = self._project_id()
        payload.pop("model", None)
        payload.pop("stream", None)
        return payload

    def _payload_for_lease(
        self,
        payload: Mapping[str, Any] | None,
        lease: KeyLease | None,
    ) -> Mapping[str, Any] | None:
        prepared = super()._payload_for_lease(payload, lease)
        if prepared is None:
            return None
        copied = dict(prepared)
        copied["project_id"] = self._project_id(lease)
        return copied

    def _project_id(self, lease: KeyLease | None = None) -> str:
        value = None if lease is None else lease.options.get("project_id")
        if value is None:
            value = self.config.options.get("project_id")
        if (
            (not isinstance(value, str) or not value.strip())
            and lease is None
            and self.config.credentials
        ):
            value = self.config.credentials[0].options.get("project_id")
        if not isinstance(value, str) or not value.strip():
            raise ConfigurationError(
                "Provider 'ibm' project_id must be a non-empty global or credential option"
            )
        return value.strip()

    def _versioned_path(self, path: str) -> str:
        return f"{path}?{urlencode({'version': self._api_version})}"

    def _next_start(self, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, Mapping):
            raise ProviderError(self.spec.name, "model catalog pagination has an unexpected shape")
        href = value.get("href")
        if not isinstance(href, str):
            raise ProviderError(self.spec.name, "model catalog pagination has an unexpected shape")
        try:
            url = httpx.URL(href)
        except httpx.InvalidURL:
            raise ProviderError(self.spec.name, "model catalog pagination URL is invalid") from None
        if (
            not url.is_absolute_url
            or self._origin(url) != self._base_origin
            or url.path != "/ml/v1/foundation_model_specs"
        ):
            raise ProviderError(
                self.spec.name,
                "model catalog pagination URL is outside the IBM endpoint",
            )
        start = url.params.get("start")
        if not isinstance(start, str) or not start:
            raise ProviderError(self.spec.name, "model catalog pagination token is missing")
        return start


async def _authorized_copy(request: httpx.Request, token: str) -> httpx.Request:
    content = await request.aread()
    headers = request.headers.copy()
    headers["authorization"] = f"Bearer {token}"
    return httpx.Request(
        request.method,
        request.url,
        headers=headers,
        content=content,
        extensions=dict(request.extensions),
    )


def _bearer_value(headers: httpx.Headers) -> str | None:
    raw_value = headers.get("authorization")
    if not isinstance(raw_value, str):
        return None
    scheme, separator, credential = raw_value.partition(" ")
    if not separator or scheme.lower() != "bearer" or not credential:
        return None
    return credential


def _iam_failure_response(
    request: httpx.Request,
    error: _IAMExchangeError,
) -> httpx.Response:
    safe_headers: dict[str, str] = {}
    if error.retry_after is not None:
        safe_headers["retry-after"] = str(max(0.0, error.retry_after))
    safe_request = httpx.Request(
        request.method,
        request.url,
    )
    return httpx.Response(
        error.status_code,
        headers=safe_headers,
        json={
            "error": {
                "message": str(error),
                "code": "ibm_iam_authentication_failed",
            }
        },
        request=safe_request,
    )


def _regional_config(config: ProviderConfig) -> tuple[ProviderConfig, bool]:
    requested = config.options.get("region", _DEFAULT_REGION)
    if config.base_url is not None:
        if "region" in config.options:
            raise ConfigurationError("Provider 'ibm' cannot combine base_url with options.region")
        return config, False
    if not isinstance(requested, str) or not _REGION_PATTERN.fullmatch(requested):
        raise ConfigurationError(
            "Provider 'ibm' options.region must be an IBM Cloud region identifier"
        )
    base_url = f"https://{requested}.ml.cloud.ibm.com"
    return replace(config, base_url=base_url), True


def _api_version(value: Any) -> str:
    if value is None:
        return _DEFAULT_API_VERSION
    if not isinstance(value, str) or not _API_VERSION_PATTERN.fullmatch(value):
        raise ConfigurationError("Provider 'ibm' options.api_version must use YYYY-MM-DD")
    try:
        date.fromisoformat(value)
    except ValueError:
        raise ConfigurationError(
            "Provider 'ibm' options.api_version must be a valid date"
        ) from None
    return value


def _refresh_margin(value: Any) -> float:
    if value is None:
        return 60.0
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(
            "Provider 'ibm' options.iam_refresh_margin_seconds must be a non-negative number"
        )
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ConfigurationError(
            "Provider 'ibm' options.iam_refresh_margin_seconds must be a non-negative number"
        )
    return result


def _positive_duration(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        result = float(value)
    elif isinstance(value, str):
        try:
            result = float(value)
        except ValueError:
            return None
    else:
        return None
    return result if math.isfinite(result) and result > 0 else None


def _positive_integer(value: Any, default: int) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return default


__all__ = ["IBMAdapter"]
