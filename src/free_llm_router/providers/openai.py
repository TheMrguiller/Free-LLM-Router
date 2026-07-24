"""OpenAI-compatible adapter used by most hosted providers."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import aclosing
from types import MappingProxyType
from typing import Any

import httpx

from ..errors import ProviderError
from ..types import ChatRequest, ChatResponse, DiscoverySource, ModelInfo, StreamChunk, Usage
from .base import (
    ProviderAdapter,
    _decode_stream_json,
    _message_tool_calls,
    _semantic_provider_error,
)


class OpenAIAdapter(ProviderAdapter):
    """Adapter for ``/models`` and ``/chat/completions`` APIs."""

    async def _load_live_models(self) -> tuple[Mapping[str, Any], ...]:
        if self.spec.models_path is None:
            return ()
        result = await self._request_json(
            "GET",
            self.spec.models_path,
            auth_required=self.spec.models_auth_required,
        )
        payload = result.payload
        if isinstance(payload, Mapping):
            records = payload.get("data", payload.get("models", ()))
        else:
            records = payload
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            raise ProviderError(self.spec.name, "model catalog has an unexpected shape")
        return tuple(item for item in records if isinstance(item, Mapping))

    async def chat(self, request: ChatRequest) -> ChatResponse:
        payload = self._chat_payload(request, stream=False)
        result = await self._request_json(
            "POST",
            self.spec.chat_path,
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
        model = body.get("model", request.model)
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
                    model = item.get("model", request.model)
                    yield StreamChunk(
                        provider=self.spec.name,
                        model=model if isinstance(model, str) else request.model,
                        delta=text,
                        finish_reason=finish_reason,
                        usage=usage,
                        tool_calls=tool_calls,
                        raw=MappingProxyType(dict(item)),
                    )

        stream = self._stream_request(self.spec.chat_path, payload, parse, model=request.model)
        async with aclosing(stream):
            async for chunk in stream:
                yield chunk

    def _chat_payload(self, request: ChatRequest, *, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model,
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
        payload["model"] = request.model
        payload["stream"] = stream
        return payload

    def _mapping_payload(self, value: Any, label: str) -> Mapping[str, Any]:
        if not isinstance(value, Mapping):
            raise ProviderError(self.spec.name, f"{label} has an unexpected shape")
        _raise_stream_error(self.spec.name, value, self._known_secrets())
        return value


class OpenRouterAdapter(OpenAIAdapter):
    """Only expose zero-priced models whose output is text for this text client."""

    async def _load_live_models(self) -> tuple[Mapping[str, Any], ...]:
        records = await super()._load_live_models()
        selected: list[Mapping[str, Any]] = []
        for raw in records:
            architecture = raw.get("architecture")
            if not isinstance(architecture, Mapping):
                continue
            output = architecture.get("output_modalities")
            if (
                isinstance(output, Sequence)
                and not isinstance(output, (str, bytes))
                and output
                and all(item == "text" for item in output)
            ):
                selected.append(raw)
        return tuple(selected)


class FireworksAdapter(OpenAIAdapter):
    """OpenAI-compatible inference plus Fireworks' paginated chat catalog."""

    async def _load_live_models(self) -> tuple[Mapping[str, Any], ...]:
        if self.spec.models_path is None:
            return ()

        page_size = _bounded_positive_int(
            self.config.options.get("models_page_size"),
            default=200,
            maximum=200,
        )
        max_pages = _bounded_positive_int(
            self.config.options.get("model_catalog_max_pages"),
            default=20,
            maximum=100,
        )
        base = httpx.URL(self.spec.models_path).copy_set_param("pageSize", str(page_size))
        page_token: str | None = None
        seen_tokens: set[str] = set()
        selected: list[Mapping[str, Any]] = []

        for _ in range(max_pages):
            url = base
            if page_token is not None:
                url = url.copy_set_param("pageToken", page_token)
            result = await self._request_json(
                "GET",
                str(url),
                auth_required=self.spec.models_auth_required,
            )
            payload = result.payload
            if not isinstance(payload, Mapping):
                raise ProviderError(self.spec.name, "model catalog has an unexpected shape")
            records = payload.get("models", payload.get("data", ()))
            if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
                raise ProviderError(self.spec.name, "model catalog has an unexpected shape")
            selected.extend(
                item
                for item in records
                if isinstance(item, Mapping) and _is_fireworks_chat_model(item)
            )

            next_token = payload.get("nextPageToken")
            if not isinstance(next_token, str) or not next_token or next_token in seen_tokens:
                break
            seen_tokens.add(next_token)
            page_token = next_token

        return tuple(selected)


class NvidiaAdapter(OpenAIAdapter):
    """Exclude NVIDIA catalog entries that cannot use chat completions.

    NVIDIA's hosted ``/models`` response uses the minimal OpenAI model shape
    for part of its catalog, so capability metadata is not always available.
    When it is present, it must affirm a text/chat task. For the minimal shape,
    well-known non-generative model families are rejected conservatively.
    """

    async def _load_live_models(self) -> tuple[Mapping[str, Any], ...]:
        records = await super()._load_live_models()
        return tuple(raw for raw in records if _is_nvidia_chat_model(raw))


class CohereAdapter(OpenAIAdapter):
    """OpenAI-compatible Cohere API with its documented auth status."""

    @staticmethod
    def _retryable_status(status: int) -> bool:
        return status == 498 or ProviderAdapter._retryable_status(status)

    @staticmethod
    def _invalid_credential_error(error: ProviderError) -> bool:
        return error.status_code in {401, 498}


class AI21Adapter(OpenAIAdapter):
    """Apply AI21's small request-shape differences before acquiring a key."""

    def _chat_payload(self, request: ChatRequest, *, stream: bool) -> dict[str, Any]:
        if stream and request.tools:
            raise ProviderError(
                self.spec.name,
                "AI21 does not support tools and streaming in the same request",
            )
        payload = super()._chat_payload(request, stream=stream)
        if isinstance(request.stop, str):
            payload["stop"] = [request.stop]
        return payload


class MistralAdapter(OpenAIAdapter):
    """Only expose models explicitly compatible with chat completions."""

    async def _load_live_models(self) -> tuple[Mapping[str, Any], ...]:
        records = await super()._load_live_models()
        selected: list[Mapping[str, Any]] = []
        for raw in records:
            capabilities = raw.get("capabilities")
            if isinstance(capabilities, Mapping) and capabilities.get("completion_chat") is True:
                selected.append(raw)
        return tuple(selected)


class VercelAdapter(OpenAIAdapter):
    """Vercel's gateway catalog also contains image, video, and embedding models."""

    async def _load_live_models(self) -> tuple[Mapping[str, Any], ...]:
        records = await super()._load_live_models()
        return tuple(raw for raw in records if raw.get("type") == "language")


class ModelScopeAdapter(OpenAIAdapter):
    """OpenAI-compatible ModelScope adapter with documented catalog fallback."""

    def _fallback_models(self) -> tuple[ModelInfo, ...]:
        fallback = super()._fallback_models()
        if fallback or self.spec.default_model is None:
            return fallback
        model_id = self.spec.default_model
        return (
            self._model_info(
                model_id,
                {"id": model_id, "registry_fallback": True},
                DiscoverySource.OFFICIAL_REGISTRY,
            ),
        )

    async def _load_live_models(self) -> tuple[Mapping[str, Any], ...]:
        records = await super()._load_live_models()
        if records or self.spec.default_model is None:
            return records
        return ({"id": self.spec.default_model, "registry_fallback": True},)


class LLM7Adapter(OpenAIAdapter):
    """LLM7 adapter that excludes paid and non-chat catalog records.

    LLM7's catalog is richer than the OpenAI shape: ``turbo`` identifies the
    tier available to free-token users, while ``usage_based_only`` marks models
    that require a paid balance.  Both fields must make an affirmative
    free-safe claim; unknown values are deliberately excluded.
    """

    async def _load_live_models(self) -> tuple[Mapping[str, Any], ...]:
        records = await super()._load_live_models()
        selected: list[Mapping[str, Any]] = []
        for raw in records:
            if (
                raw.get("model_type") != "chat"
                or raw.get("tier") != "turbo"
                or raw.get("usage_based_only") is not False
            ):
                continue
            normalized = dict(raw)
            context = raw.get("context_window")
            if isinstance(context, Mapping):
                tokens = context.get("tokens")
                if isinstance(tokens, int) and not isinstance(tokens, bool):
                    normalized["context_window"] = tokens
            supported: list[str] = []
            for field, capability in (
                ("stream", "streaming"),
                ("json_mode", "response_format"),
                ("reasoning", "reasoning"),
                ("tools_calling", "tools"),
            ):
                if raw.get(field) is True:
                    supported.append(capability)
            if supported:
                normalized["supported_parameters"] = supported
            selected.append(MappingProxyType(normalized))

        # These are documented free-token chat selectors. They remain useful
        # even though selectors are not concrete entries in the model catalog.
        selected_ids = {self._model_id(raw) for raw in selected}
        for selector in ("default", "fast"):
            if selector in selected_ids:
                continue
            selected.append(
                MappingProxyType(
                    {
                        "id": selector,
                        "model_type": "chat",
                        "tier": "turbo",
                        "usage_based_only": False,
                        "registry_fallback": True,
                    }
                )
            )
        return tuple(selected)


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        fragments: list[str] = []
        for part in content:
            if isinstance(part, str):
                fragments.append(part)
            elif isinstance(part, Mapping):
                text = part.get("text")
                if isinstance(text, str):
                    fragments.append(text)
        return "".join(fragments)
    return ""


def _usage(value: Any) -> Usage:
    if not isinstance(value, Mapping):
        return Usage()
    return Usage(
        input_tokens=_int_or_none(value.get("prompt_tokens", value.get("input_tokens"))),
        output_tokens=_int_or_none(value.get("completion_tokens", value.get("output_tokens"))),
        total_tokens=_int_or_none(value.get("total_tokens")),
    )


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _optional_string(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _bounded_positive_int(value: Any, *, default: int, maximum: int) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return min(value, maximum)
    return default


def _is_fireworks_chat_model(raw: Mapping[str, Any]) -> bool:
    kind = raw.get("kind")
    if isinstance(kind, str) and any(
        marker in kind.casefold() for marker in ("embed", "rerank")
    ):
        return False

    details = raw.get("baseModelDetails")
    if isinstance(details, Mapping):
        model_type = details.get("modelType")
        if isinstance(model_type, str) and any(
            marker in model_type.casefold() for marker in ("embed", "rerank")
        ):
            return False

    conversation = raw.get("conversationConfig")
    return (
        raw.get("useHfApplyChatTemplate") is True
        or raw.get("supportsTools") is True
        or (isinstance(conversation, Mapping) and bool(conversation))
    )


_NVIDIA_NON_CHAT_HINTS = frozenset(
    {
        "asr",
        "bge",
        "calibration",
        "clip",
        "detect",
        "detector",
        "diffusion",
        "embed",
        "embedding",
        "embeddings",
        "ocr",
        "parse",
        "pii",
        "parakeet",
        "reward",
        "rerank",
        "reranker",
        "retrieval",
        "safety",
        "segment",
        "segmentation",
        "speech",
        "transcribe",
        "transcription",
        "tts",
        "whisper",
        "yolo",
        "yolox",
    }
)
_NVIDIA_CHAT_HINTS = frozenset(
    {
        "chat",
        "codegemma",
        "codellama",
        "codestral",
        "cosmos-reason",
        "dbrx",
        "deepseek",
        "dracarys",
        "fuyu",
        "gemma",
        "glm",
        "gpt",
        "granite",
        "instruct",
        "jamba",
        "kimi",
        "kosmos",
        "laguna",
        "language",
        "llama",
        "llm",
        "minimax",
        "ministral",
        "mistral",
        "mixtral",
        "nemotron",
        "neva",
        "palmyra",
        "phi",
        "qwen",
        "sarvam",
        "sea-lion",
        "seed",
        "solar",
        "starcoder",
        "step",
        "text-generation",
        "vila",
        "yi",
        "zamba",
    }
)
_NVIDIA_CHAT_TASKS = frozenset(
    {
        "chat",
        "chat-completion",
        "chat_completions",
        "conversational",
        "language",
        "llm",
        "text-generation",
        "text_generation",
    }
)
_NVIDIA_NON_CHAT_TASKS = frozenset(
    {
        "audio",
        "classification",
        "embedding",
        "embeddings",
        "image-generation",
        "image_generation",
        "reranking",
        "speech",
        "transcription",
    }
)


def _is_nvidia_chat_model(raw: Mapping[str, Any]) -> bool:
    task_values = tuple(
        value.casefold()
        for field in ("task", "type", "model_type")
        if isinstance((value := raw.get(field)), str) and value
    )
    if task_values:
        if any(value in _NVIDIA_NON_CHAT_TASKS for value in task_values):
            return False
        return any(value in _NVIDIA_CHAT_TASKS for value in task_values)

    endpoints = raw.get("endpoints", raw.get("capabilities"))
    if isinstance(endpoints, Sequence) and not isinstance(endpoints, (str, bytes)):
        normalized = {
            item.casefold()
            for item in endpoints
            if isinstance(item, str)
        }
        if normalized:
            return any("chat/completions" in item or item == "chat" for item in normalized)

    model_id = raw.get("id", raw.get("name", raw.get("model")))
    if not isinstance(model_id, str) or not model_id:
        return False
    normalized_id = model_id.casefold()
    tokens = {token for token in re.split(r"[^a-z0-9]+", normalized_id) if token}
    if any(hint in normalized_id for hint in _NVIDIA_NON_CHAT_HINTS):
        return False
    # NVIDIA's public endpoint currently returns only the minimal OpenAI model
    # shape. Unknown families therefore fail closed until metadata or the
    # reviewed hint set establishes compatibility with chat completions.
    return any(
        hint in tokens or hint in normalized_id
        for hint in _NVIDIA_CHAT_HINTS
    )


def _raise_stream_error(
    provider: str,
    payload: Mapping[str, Any],
    known_secrets: tuple[str, ...],
) -> None:
    error = _semantic_provider_error(provider, payload, known_secrets)
    if error is not None:
        raise error
