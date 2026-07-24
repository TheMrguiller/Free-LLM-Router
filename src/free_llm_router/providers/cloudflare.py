"""Native Cloudflare Workers AI adapter."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import aclosing
from types import MappingProxyType
from typing import Any
from urllib.parse import quote

import httpx

from .._util import json_loads, redact
from ..errors import KeyPoolExhausted, NoCredentialsError, ProviderError
from ..keys import KeyLease, fingerprint_key
from ..types import ChatRequest, ChatResponse, StreamChunk, Usage
from .base import (
    ProviderAdapter,
    _decode_stream_json,
    _message_tool_calls,
    _semantic_provider_error,
)


class CloudflareAdapter(ProviderAdapter):
    """Workers AI catalog and native ``/ai/run/{model}`` inference."""

    def _payload_error(self, payload: Any) -> ProviderError | None:
        generic = super()._payload_error(payload)
        if generic is not None:
            return generic
        if not isinstance(payload, Mapping):
            return None
        errors = payload.get("errors")
        failed = payload.get("success") is False or (
            isinstance(errors, Sequence) and not isinstance(errors, (str, bytes)) and bool(errors)
        )
        if not failed:
            return None
        message, code = _cloudflare_error_details(payload)
        error = _semantic_provider_error(
            self.spec.name,
            {
                "error": {
                    "message": message or "Cloudflare request failed",
                    "code": code,
                }
            },
            self._known_secrets(),
        )
        if error is None:  # pragma: no cover - the constructed envelope is non-empty
            return ProviderError(self.spec.name, "Cloudflare request failed")
        if str(error.code) == "10000":
            return ProviderError(
                self.spec.name,
                "Cloudflare API token is invalid or unusable for this account",
                status_code=401,
                code=error.code,
                retryable=True,
            )
        return error

    def _provider_error(self, response: httpx.Response) -> ProviderError:
        base_error = super()._provider_error(response)
        try:
            body = json_loads(response.content)
        except (TypeError, ValueError):
            return base_error
        message, code = _cloudflare_error_details(body)
        if message is None and code is None:
            return base_error
        safe_message = redact(
            message or "Cloudflare request failed",
            known_secrets=self._known_secrets(),
        )
        safe_code = redact(code, known_secrets=self._known_secrets())
        credential_error = response.status_code == 403 and str(safe_code) == "10000"
        return ProviderError(
            self.spec.name,
            (
                "Cloudflare API token is invalid or unusable for this account"
                if credential_error
                else str(safe_message)[:400]
            ),
            status_code=response.status_code,
            code=None if safe_code is None else str(safe_code)[:200],
            retryable=base_error.retryable or credential_error,
            retry_after=base_error.retry_after,
        )

    @staticmethod
    def _invalid_credential_error(error: ProviderError) -> bool:
        return error.status_code == 401 or (error.status_code == 403 and error.code == "10000")

    async def _load_live_models(self) -> tuple[Mapping[str, Any], ...]:
        if self.spec.models_path is None:
            return ()
        per_page = _bounded_positive_int(
            self.config.options.get("models_per_page"),
            default=100,
            maximum=1_000,
        )
        max_pages = _bounded_positive_int(
            self.config.options.get("model_catalog_max_pages"),
            default=50,
            maximum=100,
        )
        last_error: ProviderError | KeyPoolExhausted | NoCredentialsError | None = None
        for account_id, fingerprints in self._catalog_account_groups():
            try:
                return await self._load_account_models(
                    account_id,
                    fingerprints,
                    per_page=per_page,
                    max_pages=max_pages,
                )
            except (ProviderError, KeyPoolExhausted, NoCredentialsError) as error:
                # Never combine pages fetched through different accounts. If
                # one account cannot finish its catalog, discard its partial
                # result and retry the complete pagination with another one.
                last_error = error
        if last_error is not None:
            raise last_error
        raise NoCredentialsError("No API keys configured for cloudflare model discovery")

    async def _load_account_models(
        self,
        account_id: str,
        fingerprints: frozenset[str],
        *,
        per_page: int,
        max_pages: int,
    ) -> tuple[Mapping[str, Any], ...]:
        records: list[Mapping[str, Any]] = []
        for page in range(1, max_pages + 1):
            def models_path(current_page: int = page) -> str:
                return self._models_path_for_account(
                    account_id,
                    page=current_page,
                    per_page=per_page,
                )

            result = await self._request_json(
                "GET",
                models_path(),
                auth_required=self.spec.models_auth_required,
                allowed_fingerprints=fingerprints,
            )
            body = self._body(result.payload)
            raw_records = body.get("result", ())
            if not isinstance(raw_records, Sequence) or isinstance(raw_records, (str, bytes)):
                raise ProviderError(self.spec.name, "model catalog has an unexpected shape")
            batch = [item for item in raw_records if isinstance(item, Mapping)]
            records.extend(item for item in batch if _is_text_model(item))
            info = body.get("result_info", {})
            total_pages = info.get("total_pages") if isinstance(info, Mapping) else None
            if isinstance(total_pages, int):
                if page >= total_pages:
                    break
            elif len(batch) < per_page:
                break
        return tuple(records)

    async def chat(self, request: ChatRequest) -> ChatResponse:
        payload = self._chat_payload(request, stream=False)
        result = await self._request_json(
            "POST",
            lambda lease: self._chat_path(request.model, lease),
            payload=payload,
        )
        body = self._body(result.payload)
        provider_result = body.get("result", body)
        text, finish_reason, usage, tool_calls = _cloudflare_content(provider_result)
        return ChatResponse(
            provider=self.spec.name,
            model=request.model,
            text=text,
            finish_reason=finish_reason,
            usage=usage,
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
                value = _decode_stream_json(self.spec.name, line)
                body = self._body(value)
                provider_result = body.get("result", body)
                text, finish_reason, usage, tool_calls = _cloudflare_content(provider_result)
                if text or finish_reason is not None or usage != Usage() or tool_calls:
                    yield StreamChunk(
                        provider=self.spec.name,
                        model=request.model,
                        delta=text,
                        finish_reason=finish_reason,
                        usage=usage if usage != Usage() else None,
                        tool_calls=tool_calls,
                        raw=MappingProxyType(dict(body)),
                    )

        stream = self._stream_request(
            lambda lease: self._chat_path(request.model, lease),
            payload,
            parse,
            model=request.model,
        )
        async with aclosing(stream):
            async for chunk in stream:
                yield chunk

    def _account_id(self, lease: KeyLease | None = None) -> str:
        value = None if lease is None else lease.options.get("account_id")
        if value is None:
            value = self.config.options.get("account_id")
        return self._validated_account_id(value)

    def _validated_account_id(self, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ProviderError(
                self.spec.name,
                "provider option 'account_id' is required",
            )
        account_id = value.strip()
        if _contains_dot_segment(account_id):
            raise ProviderError(
                self.spec.name,
                "provider option 'account_id' contains an invalid path segment",
            )
        return account_id

    def _catalog_account_groups(self) -> tuple[tuple[str, frozenset[str]], ...]:
        grouped: dict[str, set[str]] = {}
        for credential in self.config.credentials:
            value = credential.options.get(
                "account_id",
                self.config.options.get("account_id"),
            )
            account_id = self._validated_account_id(value)
            grouped.setdefault(account_id, set()).add(
                fingerprint_key(credential.api_key)
            )
        return tuple(
            (account_id, frozenset(fingerprints))
            for account_id, fingerprints in grouped.items()
        )

    def _models_path(
        self,
        lease: KeyLease | None,
        *,
        page: int,
        per_page: int,
    ) -> str:
        return self._models_path_for_account(
            self._account_id(lease),
            page=page,
            per_page=per_page,
        )

    def _models_path_for_account(
        self,
        account_id: str,
        *,
        page: int,
        per_page: int,
    ) -> str:
        if self.spec.models_path is None:  # pragma: no cover - registry invariant
            raise ProviderError(self.spec.name, "model catalog endpoint is unavailable")
        path = self.spec.models_path.format(account_id=quote(account_id, safe="-._"))
        separator = "&" if "?" in path else "?"
        return f"{path}{separator}page={page}&per_page={per_page}"

    def _chat_path(self, model: str, lease: KeyLease | None = None) -> str:
        if _contains_dot_segment(model):
            raise ProviderError(
                self.spec.name,
                "model identifier contains an invalid path segment",
            )
        return self.spec.chat_path.format(
            account_id=quote(self._account_id(lease), safe="-._"),
            model=quote(model, safe="@/:-._"),
        )

    def _chat_payload(self, request: ChatRequest, *, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "messages": [dict(message) for message in request.messages],
            "stream": stream,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.stop is not None:
            payload["stop"] = request.stop
        if request.tools:
            payload["tools"] = [dict(tool) for tool in request.tools]
        if request.tool_choice is not None:
            payload["tool_choice"] = request.tool_choice
        if request.response_format is not None:
            payload["response_format"] = dict(request.response_format)
        payload.update(request.provider_options)
        payload["stream"] = stream
        return payload

    def _body(self, value: Any) -> Mapping[str, Any]:
        if not isinstance(value, Mapping):
            raise ProviderError(self.spec.name, "Cloudflare response has an unexpected shape")
        error = self._payload_error(value)
        if error is not None:
            raise error
        return value


def _cloudflare_error_details(value: Any) -> tuple[str | None, Any]:
    if not isinstance(value, Mapping):
        return None, None
    errors = value.get("errors")
    if not isinstance(errors, Sequence) or isinstance(errors, (str, bytes)) or not errors:
        return None, None
    first = errors[0]
    if not isinstance(first, Mapping):
        return None, None
    message = first.get("message")
    return (message if isinstance(message, str) else None), first.get("code")


def _is_text_model(raw: Mapping[str, Any]) -> bool:
    task = raw.get("task")
    if isinstance(task, Mapping):
        task = task.get("name", task.get("id"))
    if not isinstance(task, str):
        return False
    normalized = task.lower().replace("_", "-")
    return any(term in normalized for term in ("text-generation", "text generation", "chat"))


def _contains_dot_segment(value: str) -> bool:
    return any(segment in {".", ".."} for segment in value.split("/"))


def _cloudflare_content(
    value: Any,
) -> tuple[str, str | None, Usage, tuple[Mapping[str, Any], ...]]:
    if isinstance(value, str):
        return value, None, Usage(), ()
    if not isinstance(value, Mapping):
        return "", None, Usage(), ()
    if isinstance(value.get("response"), str):
        return (
            value["response"],
            _string_or_none(value.get("finish_reason")),
            _usage(value),
            _message_tool_calls(value),
        )
    choices = value.get("choices")
    if isinstance(choices, Sequence) and choices and isinstance(choices[0], Mapping):
        choice = choices[0]
        message = choice.get("message", choice.get("delta", {}))
        content = message.get("content", "") if isinstance(message, Mapping) else ""
        text = content if isinstance(content, str) else ""
        return (
            text,
            _string_or_none(choice.get("finish_reason")),
            _usage(value.get("usage")),
            _message_tool_calls(message),
        )
    return (
        "",
        _string_or_none(value.get("finish_reason")),
        _usage(value.get("usage", value)),
        _message_tool_calls(value),
    )


def _usage(value: Any) -> Usage:
    if not isinstance(value, Mapping):
        return Usage()
    return Usage(
        input_tokens=_int_or_none(value.get("prompt_tokens", value.get("input_tokens"))),
        output_tokens=_int_or_none(value.get("completion_tokens", value.get("output_tokens"))),
        total_tokens=_int_or_none(value.get("total_tokens")),
    )


def _bounded_positive_int(value: Any, *, default: int, maximum: int) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return min(value, maximum)
    return default


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _string_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) else None
