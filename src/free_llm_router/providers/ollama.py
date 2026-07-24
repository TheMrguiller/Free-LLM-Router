"""Native Ollama Cloud ``/api/chat`` adapter."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import aclosing
from dataclasses import replace
from types import MappingProxyType
from typing import Any

import httpx

from ..errors import ProviderError
from ..types import (
    ChatRequest,
    ChatResponse,
    DiscoverySource,
    FreeStatus,
    FreeTierInfo,
    FreeTierKind,
    ModelInfo,
    StreamChunk,
    Usage,
)
from .base import ProviderAdapter, _decode_stream_json, _message_tool_calls


class OllamaAdapter(ProviderAdapter):
    """Ollama's native JSON and newline-delimited streaming protocol."""

    @property
    def _is_local(self) -> bool:
        return self._local_ollama

    def _model_info(
        self,
        model_id: str,
        raw: Mapping[str, Any],
        source: DiscoverySource,
    ) -> ModelInfo:
        model = super()._model_info(model_id, raw, source)
        if not self._is_local:
            return model
        return replace(
            model,
            free_tier=FreeTierInfo(
                status=FreeStatus.VERIFIED_FREE,
                kind=FreeTierKind.LOCAL,
                source=source,
                evidence_url="https://docs.ollama.com/api/introduction",
                verified_at=self.spec.verified_at,
                note="Local inference uses the user's own hardware and has no API quota.",
            ),
        )

    def _model_discovery_requires_credentials(self) -> bool:
        return not self._is_local

    def validate_inference_configuration(self) -> None:
        if not self._client_managed or not self._is_local:
            super().validate_inference_configuration()

    async def _load_live_models(self) -> tuple[Mapping[str, Any], ...]:
        if self.spec.models_path is None:
            return ()
        result = await self._request_json(
            "GET",
            self.spec.models_path,
            auth_required=not self._is_local,
        )
        body = self._body(result.payload)
        records = body.get("models", ())
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            raise ProviderError(self.spec.name, "model catalog has an unexpected shape")
        candidates: list[Mapping[str, Any]] = []
        seen_ids: set[str] = set()
        for item in records:
            if not isinstance(item, Mapping):
                continue
            copied = dict(item)
            copied["id"] = item.get("model", item.get("name"))
            if (
                isinstance(copied["id"], str)
                and copied["id"]
                and copied["id"] not in seen_ids
            ):
                seen_ids.add(copied["id"])
                candidates.append(copied)

        concurrency = _bounded_positive_int(
            self.config.options.get("model_detail_concurrency"),
            default=8,
            maximum=32,
        )

        async def inspect(item: Mapping[str, Any]) -> Mapping[str, Any] | None:
            model_id = item["id"]
            try:
                detail = await self._request_json(
                    "POST",
                    "/api/show",
                    payload={"model": model_id},
                    auth_required=not self._is_local,
                    validate_inference=False,
                )
            except ProviderError as error:
                if error.status_code == 404:
                    return None
                raise
            if not isinstance(detail.payload, Mapping):
                raise ProviderError(
                    self.spec.name,
                    "Ollama model details have an unexpected shape",
                )
            capabilities = detail.payload.get("capabilities")
            if not isinstance(capabilities, Sequence) or isinstance(
                capabilities, (str, bytes)
            ):
                return None
            normalized_capabilities = tuple(
                capability for capability in capabilities if isinstance(capability, str)
            )
            if "completion" not in normalized_capabilities:
                return None
            copied = dict(item)
            copied["supported_parameters"] = normalized_capabilities
            model_info = detail.payload.get("model_info")
            if isinstance(model_info, Mapping):
                context = next(
                    (
                        parsed
                        for key, value in model_info.items()
                        if (parsed := _positive_int_or_none(value)) is not None
                        if str(key).endswith(".context_length")
                    ),
                    None,
                )
                if context is not None:
                    copied["context_window"] = context
            return copied

        if not candidates:
            return ()

        inspected: list[Mapping[str, Any] | None] = [None] * len(candidates)
        pending = iter(enumerate(candidates))

        async def worker() -> None:
            for index, item in pending:
                inspected[index] = await inspect(item)

        workers = [
            asyncio.create_task(worker())
            for _ in range(min(concurrency, len(candidates)))
        ]
        try:
            await asyncio.gather(*workers)
        except BaseException:
            for worker_task in workers:
                worker_task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            raise
        return tuple(item for item in inspected if item is not None)

    async def chat(self, request: ChatRequest) -> ChatResponse:
        payload = self._chat_payload(request, stream=False)
        result = await self._request_json(
            "POST",
            self.spec.chat_path,
            payload=payload,
            auth_required=not self._is_local,
        )
        body = self._body(result.payload)
        message = body.get("message", {})
        content = message.get("content", "") if isinstance(message, Mapping) else ""
        tool_calls = _message_tool_calls(message)
        return ChatResponse(
            provider=self.spec.name,
            model=_string(body.get("model"), request.model),
            text=content if isinstance(content, str) else "",
            finish_reason=_optional_string(body.get("done_reason")),
            usage=_ollama_usage(body),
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
                if not line:
                    continue
                value = _decode_stream_json(self.spec.name, line)
                body = self._body(value)
                message = body.get("message", {})
                content = message.get("content", "") if isinstance(message, Mapping) else ""
                finish = _optional_string(body.get("done_reason"))
                usage = _ollama_usage(body) if body.get("done") is True else None
                text = content if isinstance(content, str) else ""
                tool_calls = _message_tool_calls(message)
                if text or finish is not None or usage is not None or tool_calls:
                    yield StreamChunk(
                        provider=self.spec.name,
                        model=_string(body.get("model"), request.model),
                        delta=text,
                        finish_reason=finish,
                        usage=usage,
                        tool_calls=tool_calls,
                        raw=MappingProxyType(dict(body)),
                    )

        stream = self._stream_request(
            self.spec.chat_path,
            payload,
            parse,
            model=request.model,
            auth_required=not self._is_local,
        )
        async with aclosing(stream):
            async for chunk in stream:
                yield chunk

    def _chat_payload(self, request: ChatRequest, *, stream: bool) -> dict[str, Any]:
        options: dict[str, Any] = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        if request.top_p is not None:
            options["top_p"] = request.top_p
        if request.stop is not None:
            options["stop"] = (
                [request.stop] if isinstance(request.stop, str) else list(request.stop)
            )
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": [dict(message) for message in request.messages],
            "stream": stream,
        }
        if options:
            payload["options"] = options
        if request.tools:
            payload["tools"] = [dict(tool) for tool in request.tools]
        if request.response_format is not None:
            response_type = request.response_format.get("type")
            if response_type in {"json_object", "json_schema"}:
                payload["format"] = "json"
        payload.update(request.provider_options)
        payload["model"] = request.model
        payload["stream"] = stream
        return payload

    def _body(self, value: Any) -> Mapping[str, Any]:
        if not isinstance(value, Mapping):
            raise ProviderError(self.spec.name, "Ollama response has an unexpected shape")
        error = self._payload_error(value)
        if error is not None:
            raise error
        return value


def _ollama_usage(value: Mapping[str, Any]) -> Usage:
    input_tokens = _int_or_none(value.get("prompt_eval_count"))
    output_tokens = _int_or_none(value.get("eval_count"))
    total = None
    if input_tokens is not None and output_tokens is not None:
        total = input_tokens + output_tokens
    return Usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total,
    )


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _optional_string(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _string(value: Any, default: str) -> str:
    return value if isinstance(value, str) else default


def _bounded_positive_int(value: Any, *, default: int, maximum: int) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return min(value, maximum)
    return default


def _positive_int_or_none(value: Any) -> int | None:
    if (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 < value <= 2**63 - 1
    ):
        return value
    if (
        isinstance(value, str)
        and len(value) <= 19
        and value.isascii()
        and value.isdigit()
    ):
        parsed = int(value)
        return parsed if 0 < parsed <= 2**63 - 1 else None
    return None
