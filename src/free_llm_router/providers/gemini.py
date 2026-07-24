"""Native Google Gemini Developer API adapter."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import aclosing
from types import MappingProxyType
from typing import Any
from urllib.parse import quote

import httpx

from .._util import json_loads, redact
from ..errors import ProviderError
from ..keys import KeyLease
from ..types import ChatRequest, ChatResponse, StreamChunk, Usage
from .base import ProviderAdapter, _decode_stream_json, _freeze_tool_calls

_CREDENTIAL_ERROR_REASONS = frozenset(
    {
        "API_KEY_ANDROID_APP_BLOCKED",
        "API_KEY_HTTP_REFERRER_BLOCKED",
        "API_KEY_INVALID",
        "API_KEY_IOS_APP_BLOCKED",
        "API_KEY_IP_ADDRESS_BLOCKED",
        "API_KEY_SERVICE_BLOCKED",
    }
)
_GEMINI_VERSION = re.compile(r"^gemini-(\d+)(?:\.(\d+))?(?:-|$)")


class GeminiAdapter(ProviderAdapter):
    """Gemini's native REST shape and ``x-goog-api-key`` authentication."""

    def _headers(self, lease: KeyLease | None) -> dict[str, str]:
        headers = {
            name: value
            for name, value in {"accept": "application/json", **self.config.headers}.items()
            if name.lower() not in {"authorization", "x-goog-api-key"}
        }
        if lease is not None:
            headers["x-goog-api-key"] = lease.api_key
        return headers

    def _provider_error(self, response: httpx.Response) -> ProviderError:
        error = super()._provider_error(response)
        credential_code = _credential_error_code(response.content)
        if response.status_code in {400, 403} and credential_code is not None:
            return ProviderError(
                self.spec.name,
                "API key is invalid or unusable from this client",
                status_code=response.status_code,
                code=credential_code,
                retryable=True,
                retry_after=error.retry_after,
            )
        return error

    @staticmethod
    def _invalid_credential_error(error: ProviderError) -> bool:
        return error.status_code == 401 or (
            error.status_code in {400, 403}
            and error.code in _CREDENTIAL_ERROR_REASONS | {"API_KEY_LEAKED"}
        )

    def _defer_provider(
        self,
        error: ProviderError,
        *,
        credential_scoped: bool = True,
    ) -> bool:
        # Gemini's 400/403 meaning is only known after decoding ErrorInfo.
        # Never arm a provider-wide breaker from those headers alone.
        if error.status_code in {400, 403}:
            return False
        return super()._defer_provider(
            error,
            credential_scoped=credential_scoped,
        )

    async def _load_live_models(self) -> tuple[Mapping[str, Any], ...]:
        if self.spec.models_path is None:
            return ()
        normalized: list[Mapping[str, Any]] = []
        page_token: str | None = None
        seen_tokens: set[str] = set()
        page_size = _bounded_positive_int(
            self.config.options.get("models_page_size"),
            default=1_000,
            maximum=1_000,
        )
        max_pages = _bounded_positive_int(
            self.config.options.get("model_catalog_max_pages"),
            default=20,
            maximum=100,
        )
        for _ in range(max_pages):
            query = f"pageSize={page_size}"
            if page_token:
                query += f"&pageToken={quote(page_token, safe='')}"
            result = await self._request_json(
                "GET",
                f"{self.spec.models_path}?{query}",
                auth_required=self.spec.models_auth_required,
            )
            if not isinstance(result.payload, Mapping):
                raise ProviderError(self.spec.name, "model catalog has an unexpected shape")
            records = result.payload.get("models", ())
            if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
                raise ProviderError(self.spec.name, "model catalog has an unexpected shape")
            for item in records:
                if not isinstance(item, Mapping):
                    continue
                methods = item.get("supportedGenerationMethods")
                if (
                    not isinstance(methods, Sequence)
                    or isinstance(methods, (str, bytes))
                    or "generateContent" not in methods
                ):
                    continue
                copied = dict(item)
                copied["id"] = str(item.get("name", "")).removeprefix("models/")
                if "inputTokenLimit" in item:
                    copied["context_length"] = item["inputTokenLimit"]
                if "outputTokenLimit" in item:
                    copied["max_output_tokens"] = item["outputTokenLimit"]
                normalized.append(copied)
            next_token = result.payload.get("nextPageToken")
            if (
                not isinstance(next_token, str)
                or not next_token
                or next_token in seen_tokens
            ):
                break
            seen_tokens.add(next_token)
            page_token = next_token
        return tuple(normalized)

    async def chat(self, request: ChatRequest) -> ChatResponse:
        payload = self._chat_payload(request)
        model = quote(request.model.removeprefix("models/"), safe="-._")
        result = await self._request_json(
            "POST",
            f"/models/{model}:generateContent",
            payload=payload,
        )
        body = self._response_mapping(result.payload)
        text, finish_reason, tool_calls = self._candidate(body)
        return ChatResponse(
            provider=self.spec.name,
            model=request.model.removeprefix("models/"),
            text=text,
            finish_reason=finish_reason,
            usage=_gemini_usage(body.get("usageMetadata")),
            latency_seconds=result.latency_seconds,
            credential_id=result.credential_id,
            raw=MappingProxyType(dict(body)),
            tool_calls=tool_calls,
            attempts=result.attempts,
        )

    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        payload = self._chat_payload(request)
        model_id = request.model.removeprefix("models/")
        model = quote(model_id, safe="-._")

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
                body = self._response_mapping(value)
                text, finish_reason, tool_calls = self._candidate(
                    body,
                    require_candidate=False,
                )
                usage_value = body.get("usageMetadata")
                usage = _gemini_usage(usage_value) if usage_value is not None else None
                if text or finish_reason is not None or usage is not None or tool_calls:
                    yield StreamChunk(
                        provider=self.spec.name,
                        model=model_id,
                        delta=text,
                        finish_reason=finish_reason,
                        usage=usage,
                        tool_calls=tool_calls,
                        raw=MappingProxyType(dict(body)),
                    )

        stream = self._stream_request(
            f"/models/{model}:streamGenerateContent?alt=sse",
            payload,
            parse,
            model=model_id,
        )
        async with aclosing(stream):
            async for chunk in stream:
                yield chunk

    def _chat_payload(self, request: ChatRequest) -> dict[str, Any]:
        fixed_sampling = _requires_default_sampling(request.model)
        if fixed_sampling and _last_nonempty_role(request.messages) in {
            "assistant",
            "model",
        }:
            raise ProviderError(
                self.spec.name,
                f"{request.model} does not accept a prefilled model turn",
            )
        contents: list[dict[str, Any]] = []
        system_parts: list[dict[str, Any]] = []
        for message in request.messages:
            role = message.get("role", "user")
            parts = _gemini_parts(message.get("content"))
            if role in {"system", "developer"}:
                system_parts.extend(parts)
                continue
            gemini_role = "model" if role == "assistant" else "user"
            if contents and contents[-1]["role"] == gemini_role:
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({"role": gemini_role, "parts": parts})

        payload: dict[str, Any] = {"contents": contents}
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}
        generation: dict[str, Any] = {}
        # Gemini 3.6 Flash, Gemini 3.5 Flash-Lite, and newer releases require
        # these deprecated sampling fields to be removed.
        if request.temperature is not None and not fixed_sampling:
            generation["temperature"] = request.temperature
        if request.max_tokens is not None:
            generation["maxOutputTokens"] = request.max_tokens
        if request.top_p is not None and not fixed_sampling:
            generation["topP"] = request.top_p
        if request.stop is not None:
            generation["stopSequences"] = (
                [request.stop] if isinstance(request.stop, str) else list(request.stop)
            )
        if request.response_format is not None:
            generation["responseMimeType"] = "application/json"
            schema = request.response_format.get("json_schema")
            if isinstance(schema, Mapping):
                actual_schema = schema.get("schema", schema)
                generation["responseJsonSchema"] = dict(actual_schema)
        if generation:
            payload["generationConfig"] = generation
        declarations = _function_declarations(request.tools)
        if declarations:
            payload["tools"] = [{"functionDeclarations": declarations}]
        tool_config = _tool_config(request.tool_choice)
        if tool_config is not None:
            payload["toolConfig"] = tool_config
        payload.update(request.provider_options)
        return payload

    def _response_mapping(self, value: Any) -> Mapping[str, Any]:
        if not isinstance(value, Mapping):
            raise ProviderError(self.spec.name, "Gemini response has an unexpected shape")
        error = self._payload_error(value)
        if error is not None:
            raise error
        return value

    def _candidate(
        self,
        body: Mapping[str, Any],
        *,
        require_candidate: bool = True,
    ) -> tuple[str, str | None, tuple[Mapping[str, Any], ...]]:
        candidates = body.get("candidates", ())
        if not isinstance(candidates, Sequence) or not candidates:
            if require_candidate:
                block = body.get("promptFeedback")
                detail = "no candidates"
                if isinstance(block, Mapping) and block.get("blockReason"):
                    safe_reason = redact(
                        block["blockReason"],
                        known_secrets=self._known_secrets(),
                    )
                    detail = f"blocked: {safe_reason}"
                raise ProviderError(self.spec.name, f"Gemini response contains {detail}")
            return "", None, ()
        candidate = candidates[0]
        if not isinstance(candidate, Mapping):
            raise ProviderError(self.spec.name, "Gemini candidate has an unexpected shape")
        content = candidate.get("content", {})
        parts = content.get("parts", ()) if isinstance(content, Mapping) else ()
        fragments: list[str] = []
        function_calls: list[Mapping[str, Any]] = []
        if isinstance(parts, Sequence) and not isinstance(parts, (str, bytes)):
            for part in parts:
                if not isinstance(part, Mapping):
                    continue
                if isinstance(part.get("text"), str):
                    fragments.append(part["text"])
                function_call = part.get("functionCall")
                if isinstance(function_call, Mapping):
                    function_calls.append(function_call)
        finish = candidate.get("finishReason")
        return (
            "".join(fragments),
            finish if isinstance(finish, str) else None,
            _freeze_tool_calls(function_calls),
        )


def _gemini_parts(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"text": content}]
    if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
        return [{"text": ""}]
    result: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, str):
            result.append({"text": part})
            continue
        if not isinstance(part, Mapping):
            continue
        if any(name in part for name in ("text", "inlineData", "fileData", "functionResponse")):
            result.append(dict(part))
            continue
        if part.get("type") in {"text", "input_text"} and isinstance(part.get("text"), str):
            result.append({"text": part["text"]})
    return result or [{"text": ""}]


def _requires_default_sampling(model: str) -> bool:
    model_id = model.removeprefix("models/")
    if model_id.startswith("gemini-3.5-flash-lite"):
        return True
    match = _GEMINI_VERSION.match(model_id)
    if match is None:
        return False
    major_text = match.group(1).lstrip("0") or "0"
    minor_text = (match.group(2) or "0").lstrip("0") or "0"
    # Arbitrarily long user-supplied version strings must not reach int(),
    # whose conversion limit would otherwise surface as an unrelated error.
    if len(major_text) > 4 or len(minor_text) > 4:
        return True
    major = int(major_text)
    minor = int(minor_text)
    return major > 3 or (major == 3 and minor >= 6)


def _last_nonempty_role(messages: Sequence[Mapping[str, Any]]) -> str | None:
    for message in reversed(messages):
        content = message.get("content")
        if content is None or content == "":
            continue
        if isinstance(content, Sequence) and not isinstance(content, (str, bytes)) and not content:
            continue
        role = message.get("role")
        return role if isinstance(role, str) else None
    return None


def _function_declarations(tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    declarations: list[dict[str, Any]] = []
    for tool in tools:
        function = tool.get("function")
        if not isinstance(function, Mapping) or not isinstance(function.get("name"), str):
            continue
        declaration: dict[str, Any] = {"name": function["name"]}
        if isinstance(function.get("description"), str):
            declaration["description"] = function["description"]
        parameters = function.get("parameters")
        if isinstance(parameters, Mapping):
            declaration["parameters"] = dict(parameters)
        declarations.append(declaration)
    return declarations


def _tool_config(value: str | Mapping[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, str):
        mode = {"none": "NONE", "auto": "AUTO", "required": "ANY"}.get(value.lower(), "AUTO")
        return {"functionCallingConfig": {"mode": mode}}
    function = value.get("function")
    if isinstance(function, Mapping) and isinstance(function.get("name"), str):
        return {
            "functionCallingConfig": {
                "mode": "ANY",
                "allowedFunctionNames": [function["name"]],
            }
        }
    return None


def _gemini_usage(value: Any) -> Usage:
    if not isinstance(value, Mapping):
        return Usage()
    return Usage(
        input_tokens=_int_or_none(value.get("promptTokenCount")),
        output_tokens=_int_or_none(value.get("candidatesTokenCount")),
        total_tokens=_int_or_none(value.get("totalTokenCount")),
    )


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _bounded_positive_int(value: Any, default: int, maximum: int) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return min(value, maximum)
    return default


def _credential_error_code(content: bytes) -> str | None:
    try:
        payload = json_loads(content)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, Mapping):
        return None
    error = payload.get("error")
    if not isinstance(error, Mapping):
        return None
    details = error.get("details")
    if isinstance(details, Sequence) and not isinstance(details, (str, bytes)):
        for detail in details:
            if not isinstance(detail, Mapping):
                continue
            reason = detail.get("reason")
            if isinstance(reason, str) and reason in _CREDENTIAL_ERROR_REASONS:
                return reason
    message = error.get("message")
    if isinstance(message, str) and message.strip().lower().startswith(
        "your api key was reported as leaked"
    ):
        return "API_KEY_LEAKED"
    return None
