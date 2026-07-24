"""High-level asynchronous and synchronous clients.

The async client owns one shared HTTP connection pool for every provider.  The
sync facade keeps a single event loop alive in a background thread, avoiding
the cost and correctness problems of creating a loop for each request.
"""

from __future__ import annotations

import asyncio
import math
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeVar

import httpx

from ._util import redact
from .config import FreeLLMConfig, ProviderConfig, load_config, load_default_config
from .errors import (
    AllRoutesFailed,
    ClientClosedError,
    ConfigurationError,
    FailedAttempt,
    NoFreeModelsError,
    ProviderError,
    StreamInterruptedError,
    UnknownProviderError,
)
from .keys import KeyPool, NoAvailableKeyError
from .providers import _build_provider
from .providers.base import ProviderAdapter
from .registry import ProviderSpec, get_provider_spec, list_provider_specs
from .types import (
    ChatRequest,
    ChatResponse,
    FreeTierKind,
    ModelInfo,
    ProviderHealth,
    RouteTarget,
    StreamChunk,
)

_T = TypeVar("_T")
_LOOP_SHUTDOWN_TIMEOUT = 1.0
_JSON_INT_MIN = -(2**63)
_JSON_INT_MAX = 2**64 - 1


def _validate_json_string(value: str, label: str) -> str:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"{label} contains an invalid Unicode surrogate") from None
    return value


def _json_snapshot(
    value: Any,
    label: str,
    *,
    active: set[int] | None = None,
) -> Any:
    """Validate and copy JSON-compatible input without retaining caller mutables."""

    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return _validate_json_string(value, label)
    if isinstance(value, int):
        if not _JSON_INT_MIN <= value <= _JSON_INT_MAX:
            raise ValueError(f"{label} contains an integer outside the supported 64-bit range")
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} contains a non-finite number")
        return value
    if not isinstance(value, (Mapping, Sequence)) or isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{label} must contain only JSON-compatible values")
    if active is None:
        active = set()
    identity = id(value)
    if identity in active:
        raise ValueError(f"{label} contains a circular reference")
    active.add(identity)
    try:
        if isinstance(value, Mapping):
            copied: dict[str, Any] = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError(f"{label} object keys must be strings")
                _validate_json_string(key, f"{label} object key")
                copied[key] = _json_snapshot(item, label, active=active)
            return copied
        return [_json_snapshot(item, label, active=active) for item in value]
    finally:
        active.remove(identity)


async def _resolve_awaitable(awaitable: Awaitable[_T]) -> _T:
    return await awaitable


def _consume_task_result(task: asyncio.Task[Any]) -> None:
    if task.cancelled():
        return
    with suppress(BaseException):
        task.result()


async def _wait_tasks_bounded(
    tasks: set[asyncio.Task[Any]],
    *,
    cancel_pending: bool,
) -> None:
    if not tasks:
        return
    done, pending = await asyncio.wait(tasks, timeout=_LOOP_SHUTDOWN_TIMEOUT)
    for task in done:
        _consume_task_result(task)
    if cancel_pending:
        for task in pending:
            task.cancel()
    for task in pending:
        task.add_done_callback(_consume_task_result)


@dataclass(slots=True)
class _ActiveStream:
    iterator: AsyncIterator[StreamChunk]
    task: asyncio.Task[Any] | None
    awaiting_next: bool = False
    closing: bool = False
    close_task: asyncio.Task[Any] | None = None


class AsyncLLMClient:
    """Route requests across configured free-tier providers and API keys."""

    def __init__(
        self,
        config: FreeLLMConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None
        self._owns_http = http_client is None
        self._http = http_client or self._build_http_client(config)
        self._adapters: dict[str, ProviderAdapter] = {}
        self._catalog_adapters: dict[str, ProviderAdapter] = {}
        self._catalog_errors: dict[str, str] = {}
        self._active_operations: set[asyncio.Task[Any]] = set()
        self._active_streams: dict[int, _ActiveStream] = {}

        for provider in config.enabled_providers:
            spec = get_provider_spec(provider.name)
            self._adapters[provider.name] = self._make_adapter(spec, provider)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        environ: Mapping[str, str] | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> AsyncLLMClient:
        return cls(load_config(path, environ=environ), http_client=http_client)

    @classmethod
    def from_default(
        cls,
        path: str | Path | None = None,
        *,
        environ: Mapping[str, str] | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> AsyncLLMClient:
        """Load ``FREE_LLM_CONFIG`` or ``./free-llm.toml`` / ``./free-llm.json``."""

        return cls(load_default_config(path, environ=environ), http_client=http_client)

    @staticmethod
    def _build_http_client(config: FreeLLMConfig) -> httpx.AsyncClient:
        transport = config.transport
        timeout = httpx.Timeout(
            timeout=transport.request_timeout_seconds,
            connect=transport.connect_timeout_seconds,
            read=transport.read_timeout_seconds,
            write=transport.write_timeout_seconds,
            pool=transport.pool_timeout_seconds,
        )
        limits = httpx.Limits(
            max_connections=transport.max_connections,
            max_keepalive_connections=transport.max_keepalive_connections,
            keepalive_expiry=transport.keepalive_expiry_seconds,
        )
        try:
            return httpx.AsyncClient(
                timeout=timeout,
                limits=limits,
                http2=transport.http2,
                verify=transport.verify_tls,
                proxy=transport.proxy,
                trust_env=False,
                headers={"User-Agent": transport.user_agent},
            )
        except (ValueError, httpx.InvalidURL):
            label = "transport.proxy" if transport.proxy is not None else "HTTP transport"
            raise ConfigurationError(f"{label} configuration is invalid") from None

    def _make_adapter(
        self,
        spec: ProviderSpec,
        provider: ProviderConfig,
    ) -> ProviderAdapter:
        pool = KeyPool.from_provider(
            provider,
            strategy=self.config.router.strategy,
            default_cooldown=self.config.router.default_cooldown_seconds,
            max_cooldown=self.config.router.max_cooldown_seconds,
        )
        return _build_provider(
            spec,
            provider,
            self._http,
            pool,
            router=self.config.router,
            _client_managed=True,
        )

    def _ensure_open(self) -> None:
        if self._closed:
            raise ClientClosedError("The LLM client is closed")

    @property
    def configured_providers(self) -> tuple[str, ...]:
        return tuple(self._adapters)

    @property
    def catalog_errors(self) -> Mapping[str, str]:
        """Last best-effort multi-provider discovery errors, without secrets."""

        return MappingProxyType(dict(self._catalog_errors))

    def provider_specs(self, *, include_paid: bool = False) -> tuple[ProviderSpec, ...]:
        self._require_bool("include_paid", include_paid)
        return list_provider_specs(include_paid=include_paid)

    @staticmethod
    def _require_bool(name: str, value: object) -> None:
        if not isinstance(value, bool):
            raise TypeError(f"{name} must be a boolean")

    @staticmethod
    def _is_local_ollama(configured: ProviderConfig) -> bool:
        explicit = configured.options.get("local")
        if explicit is False or configured.base_url is None:
            return False
        try:
            parsed = httpx.URL(configured.base_url)
        except httpx.InvalidURL:
            return False
        return parsed.host in {"localhost", "127.0.0.1", "::1"}

    def _catalog_adapter(self, name: str) -> ProviderAdapter:
        normalized = name.strip().lower()
        adapter = self._adapters.get(normalized)
        if adapter is not None:
            return adapter
        adapter = self._catalog_adapters.get(normalized)
        if adapter is not None:
            return adapter
        spec = get_provider_spec(normalized)
        provider = ProviderConfig(name=normalized)
        adapter = self._make_adapter(spec, provider)
        self._catalog_adapters[normalized] = adapter
        return adapter

    @staticmethod
    def _tier_allowed(
        spec: ProviderSpec,
        *,
        include_trials: bool,
        include_paid: bool,
    ) -> bool:
        if spec.free_kind is FreeTierKind.NONE:
            return include_paid
        if spec.free_kind is FreeTierKind.TRIAL_CREDIT:
            return include_trials
        return True

    async def list_free_models(
        self,
        provider: str | None = None,
        *,
        refresh: bool = False,
        include_trials: bool = False,
        include_paid: bool = False,
        configured_only: bool = True,
        strict: bool = False,
    ) -> tuple[ModelInfo, ...]:
        """Discover models covered by free allowance.

        Live provider catalogs are combined with the dated official registry.
        When querying every provider, failures are isolated by default and are
        exposed through :attr:`catalog_errors`; pass ``strict=True`` to fail fast.
        """

        self._ensure_open()
        operation = asyncio.current_task()
        if operation is not None:
            self._active_operations.add(operation)
        try:
            models = await self._list_free_models(
                provider,
                refresh=refresh,
                include_trials=include_trials,
                include_paid=include_paid,
                configured_only=configured_only,
                strict=strict,
            )
            self._ensure_open()
            return models
        finally:
            if operation is not None:
                self._active_operations.discard(operation)

    async def _list_free_models(
        self,
        provider: str | None,
        *,
        refresh: bool,
        include_trials: bool,
        include_paid: bool,
        configured_only: bool,
        strict: bool,
    ) -> tuple[ModelInfo, ...]:
        for name, value in (
            ("refresh", refresh),
            ("include_trials", include_trials),
            ("include_paid", include_paid),
            ("configured_only", configured_only),
            ("strict", strict),
        ):
            self._require_bool(name, value)
        if provider is not None:
            spec = get_provider_spec(provider)
            if not self._tier_allowed(
                spec, include_trials=include_trials, include_paid=include_paid
            ):
                return ()
            return await self._catalog_adapter(spec.name).list_free_models(refresh=refresh)

        specs = (
            tuple(get_provider_spec(name) for name in self._adapters)
            if configured_only
            else list_provider_specs(include_paid=include_paid)
        )
        specs = tuple(
            spec
            for spec in specs
            if self._tier_allowed(spec, include_trials=include_trials, include_paid=include_paid)
        )
        adapters = tuple(self._catalog_adapter(spec.name) for spec in specs)
        calls = tuple(adapter.list_free_models(refresh=refresh) for adapter in adapters)
        results = await asyncio.gather(*calls, return_exceptions=not strict)
        self._catalog_errors.clear()
        models: list[ModelInfo] = []
        for spec, result in zip(specs, results, strict=True):
            if isinstance(result, BaseException):
                self._catalog_errors[spec.name] = (
                    f"{type(result).__name__}: {self._safe_message(result)}"
                )
                continue
            models.extend(result)
        return tuple(sorted(models, key=lambda item: (item.provider, item.id)))

    # ``models`` is the short spelling expected by CLI users.
    models = list_free_models

    async def _routes(
        self,
        model: str,
        *,
        providers: Sequence[str] | None,
        include_trials: bool,
        allow_paid: bool,
    ) -> tuple[RouteTarget, ...]:
        self._require_bool("include_trials", include_trials)
        self._require_bool("allow_paid", allow_paid)
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        value = model.strip()
        if providers is None:
            provider_filter: set[str] | None = None
        else:
            if isinstance(providers, (str, bytes)):
                raise TypeError("providers must be a sequence of provider names, not a string")
            provider_filter = set()
            for provider in providers:
                if not isinstance(provider, str):
                    raise TypeError("providers must contain only strings")
                normalized = provider.strip().lower()
                if not normalized:
                    raise ValueError("providers must not contain empty names")
                if normalized not in self._adapters:
                    raise UnknownProviderError(
                        f"Provider {normalized!r} is not enabled in this client configuration"
                    )
                provider_filter.add(normalized)

        if value.startswith("auto:"):
            raise ValueError("Unknown auto profile; the supported automatic route is 'auto'")

        if value == "auto":
            routes: list[RouteTarget] = []
            specs = sorted(
                (adapter.spec for adapter in self._adapters.values()),
                key=lambda spec: (spec.priority, spec.name),
            )
            for spec in specs:
                if provider_filter is not None and spec.name not in provider_filter:
                    continue
                configured = self.config.providers[spec.name]
                is_local_ollama = spec.name == "ollama" and self._is_local_ollama(configured)
                automatic = configured.options.get(
                    "automatic", True if is_local_ollama else spec.automatic
                )
                if not isinstance(automatic, bool):
                    raise ConfigurationError(
                        f"Provider {spec.name!r} options.automatic must be boolean"
                    )
                selected_model = configured.default_model or spec.default_model
                if not automatic or selected_model is None:
                    continue
                if not allow_paid and not is_local_ollama and not spec.evidence_is_current:
                    self._catalog_errors[spec.name] = (
                        "Registry evidence expired; refresh the provider registry"
                    )
                    continue
                if not configured.has_api_keys and not is_local_ollama:
                    continue
                if not self._tier_allowed(
                    spec,
                    include_trials=include_trials,
                    include_paid=allow_paid,
                ):
                    continue
                if spec.requires_allow_paid and not allow_paid:
                    continue
                if (
                    spec.name == "huggingface"
                    and not allow_paid
                    and any(name.lower() == "x-hf-bill-to" for name in configured.headers)
                ):
                    self._catalog_errors[spec.name] = (
                        "X-HF-Bill-To can charge an organization; allow_paid=True is required"
                    )
                    continue
                try:
                    self._adapters[spec.name].validate_inference_configuration()
                except Exception as error:
                    self._catalog_errors[spec.name] = (
                        f"{type(error).__name__}: {self._safe_message(error)}"
                    )
                    continue
                routes.append(RouteTarget(spec.name, selected_model))
            if not allow_paid and routes:
                checks = await asyncio.gather(
                    *(self._validate_free_model(target) for target in routes),
                    return_exceptions=True,
                )
                validated: list[RouteTarget] = []
                for target, result in zip(routes, checks, strict=True):
                    if isinstance(result, BaseException):
                        self._catalog_errors[target.provider] = (
                            f"{type(result).__name__}: {self._safe_message(result)}"
                        )
                    else:
                        validated.append(target)
                routes = validated
            if not routes:
                raise NoFreeModelsError(
                    "No configured automatic free-tier route has credentials and a default model"
                )
            return tuple(routes)

        if ":" in value:
            target = RouteTarget.parse(value)
        elif len(self._adapters) == 1:
            only_provider = next(iter(self._adapters))
            target = RouteTarget(only_provider, value)
        else:
            raise ValueError("Use 'provider:model' for a concrete model, or 'auto' for failover")
        if target.provider not in self._adapters:
            registered = {spec.name for spec in list_provider_specs(include_paid=True)}
            if target.provider not in registered:
                raise UnknownProviderError(f"Unknown provider {target.provider!r}")
            raise UnknownProviderError(
                f"Provider {target.provider!r} is not enabled in this client configuration"
            )
        if provider_filter is not None and target.provider not in provider_filter:
            raise UnknownProviderError(
                f"Provider {target.provider!r} is excluded by the providers filter"
            )
        spec = self._adapters[target.provider].spec
        if not self._tier_allowed(
            spec,
            include_trials=include_trials,
            include_paid=allow_paid,
        ):
            if spec.free_kind is FreeTierKind.NONE:
                raise NoFreeModelsError(
                    f"{target.provider} is not a free API; pass allow_paid=True explicitly"
                )
            raise NoFreeModelsError(
                f"{target.provider} only has trial access; pass include_trials=True explicitly"
            )
        if spec.requires_allow_paid and not allow_paid:
            raise NoFreeModelsError(
                f"{target.provider} can automatically incur charges after its free allowance; "
                "pass allow_paid=True explicitly"
            )
        if (
            target.provider == "huggingface"
            and not allow_paid
            and any(
                name.lower() == "x-hf-bill-to"
                for name in self.config.providers[target.provider].headers
            )
        ):
            raise NoFreeModelsError(
                "Hugging Face X-HF-Bill-To can charge an organization; "
                "pass allow_paid=True explicitly"
            )
        self._adapters[target.provider].validate_inference_configuration()
        if not allow_paid:
            await self._validate_free_model(target)
        return (target,)

    async def _validate_free_model(self, target: RouteTarget) -> None:
        models = await self._adapters[target.provider].list_free_models()
        match = next((model for model in models if model.id == target.model), None)
        if (
            match is None
            or not match.free_tier.evidence_is_current
            or not match.free_tier.is_usable_without_payment
        ):
            raise NoFreeModelsError(
                f"Model {target.ref!r} is not verified by the current free-tier catalog; "
                "pass allow_paid=True only if you accept possible charges"
            )

    def _known_secrets(self) -> tuple[str, ...]:
        secrets: list[str] = []
        for provider in self.config.providers.values():
            secrets.extend(provider.api_keys)
            secrets.extend(value for value in provider.headers.values() if value)
        return tuple(secrets)

    def _safe_message(self, error: BaseException) -> str:
        return str(redact(str(error), known_secrets=self._known_secrets()))[:400]

    def _safe_provider_error(
        self,
        provider: str,
        error: BaseException,
    ) -> ProviderError:
        status = error.status_code if isinstance(error, ProviderError) else None
        raw_code = error.code if isinstance(error, ProviderError) else None
        safe_code = redact(raw_code, known_secrets=self._known_secrets())
        return ProviderError(
            provider,
            self._safe_message(error),
            status_code=status,
            code=None if safe_code is None else str(safe_code)[:200],
            retryable=False,
        )

    @staticmethod
    def _request(
        target: RouteTarget,
        messages: Sequence[Mapping[str, Any]],
        *,
        temperature: float | None,
        max_tokens: int | None,
        top_p: float | None,
        stop: str | Sequence[str] | None,
        tools: Sequence[Mapping[str, Any]],
        tool_choice: str | Mapping[str, Any] | None,
        response_format: Mapping[str, Any] | None,
        provider_options: Mapping[str, Any] | None,
        allow_paid: bool,
    ) -> ChatRequest:
        if not isinstance(target.model, str) or not target.model.strip():
            raise ValueError("model must be a non-empty string")
        _validate_json_string(target.model, "model")
        if not isinstance(allow_paid, bool):
            raise TypeError("allow_paid must be a boolean")
        if isinstance(messages, (str, bytes, bytearray)) or not isinstance(messages, Sequence):
            raise TypeError("messages must be a sequence of objects")
        if len(messages) == 0:
            raise ValueError("messages must not be empty")
        copied_messages: list[Mapping[str, Any]] = []
        for index, message in enumerate(messages):
            if not isinstance(message, Mapping):
                raise TypeError(f"messages[{index}] must be an object")
            copied = _json_snapshot(message, f"messages[{index}]")
            role = copied.get("role")
            if not isinstance(role, str) or not role.strip():
                raise ValueError(f"messages[{index}].role must be a non-empty string")
            copied_messages.append(copied)

        def optional_number(
            name: str,
            value: float | None,
            *,
            minimum: float,
            maximum: float,
        ) -> float | None:
            if value is None:
                return None
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number or null")
            try:
                number = float(value)
            except OverflowError:
                raise ValueError(f"{name} must be finite") from None
            if not math.isfinite(number):
                raise ValueError(f"{name} must be finite")
            if not minimum <= number <= maximum:
                raise ValueError(f"{name} must be between {minimum:g} and {maximum:g}")
            return number

        checked_temperature = optional_number("temperature", temperature, minimum=0.0, maximum=2.0)
        checked_top_p = optional_number("top_p", top_p, minimum=0.0, maximum=1.0)
        if max_tokens is not None and (
            isinstance(max_tokens, bool) or not isinstance(max_tokens, int)
        ):
            raise TypeError("max_tokens must be an integer or null")
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if max_tokens is not None and max_tokens > _JSON_INT_MAX:
            raise ValueError("max_tokens is outside the supported 64-bit range")

        checked_stop: str | tuple[str, ...] | None
        if stop is None:
            checked_stop = None
        elif isinstance(stop, str):
            if not stop:
                raise ValueError("stop must not be empty")
            checked_stop = _validate_json_string(stop, "stop")
        elif isinstance(stop, Sequence) and not isinstance(stop, (bytes, bytearray)):
            copied_stop: list[str] = []
            for index, item in enumerate(stop):
                if not isinstance(item, str):
                    raise TypeError(f"stop[{index}] must be a string")
                if not item:
                    raise ValueError(f"stop[{index}] must not be empty")
                copied_stop.append(_validate_json_string(item, f"stop[{index}]"))
            if not copied_stop:
                raise ValueError("stop must not be an empty sequence")
            checked_stop = tuple(copied_stop)
        else:
            raise TypeError("stop must be a string, a sequence of strings, or null")

        if isinstance(tools, (str, bytes, bytearray)) or not isinstance(tools, Sequence):
            raise TypeError("tools must be a sequence of objects")
        copied_tools: list[Mapping[str, Any]] = []
        for index, tool in enumerate(tools):
            if not isinstance(tool, Mapping):
                raise TypeError(f"tools[{index}] must be an object")
            copied_tool = _json_snapshot(tool, f"tools[{index}]")
            tool_type = copied_tool.get("type")
            if tool_type is not None and not isinstance(tool_type, str):
                raise TypeError(f"tools[{index}].type must be a string")
            copied_tools.append(copied_tool)

        checked_tool_choice: str | Mapping[str, Any] | None
        if tool_choice is None:
            checked_tool_choice = None
        elif isinstance(tool_choice, str):
            if not tool_choice.strip():
                raise ValueError("tool_choice must not be empty")
            checked_tool_choice = _validate_json_string(tool_choice, "tool_choice")
        elif isinstance(tool_choice, Mapping):
            checked_tool_choice = _json_snapshot(tool_choice, "tool_choice")
        else:
            raise TypeError("tool_choice must be a string, an object, or null")

        if response_format is not None and not isinstance(response_format, Mapping):
            raise TypeError("response_format must be an object or null")
        checked_response_format = (
            None if response_format is None else _json_snapshot(response_format, "response_format")
        )
        if provider_options is not None and not isinstance(provider_options, Mapping):
            raise TypeError("provider_options must be an object or null")
        options = (
            {} if provider_options is None else _json_snapshot(provider_options, "provider_options")
        )
        if options and not allow_paid:
            names = ", ".join(sorted(str(name) for name in options))
            raise NoFreeModelsError(
                f"provider_options {names} are advanced provider controls and may be billable; "
                "pass allow_paid=True only if you accept possible charges"
            )
        if not allow_paid:
            hosted_tool_types = {
                str(tool.get("type"))
                for tool in copied_tools
                if tool.get("type") not in {None, "function"}
            }
            if hosted_tool_types:
                names = ", ".join(sorted(hosted_tool_types))
                raise NoFreeModelsError(
                    f"hosted tool types {names} may be billable; pass allow_paid=True "
                    "only if you accept possible charges"
                )
        return ChatRequest(
            model=target.model.strip(),
            messages=tuple(copied_messages),
            temperature=checked_temperature,
            max_tokens=max_tokens,
            top_p=checked_top_p,
            stop=checked_stop,
            tools=tuple(copied_tools),
            tool_choice=checked_tool_choice,
            response_format=checked_response_format,
            provider_options=options,
        )

    def _failed_attempt(self, target: RouteTarget, error: BaseException) -> FailedAttempt:
        status = error.status_code if isinstance(error, ProviderError) else None
        return FailedAttempt(
            provider=target.provider,
            model=target.model,
            error_type=type(error).__name__,
            message=self._safe_message(error),
            status_code=status,
        )

    async def chat(
        self,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        providers: Sequence[str] | None = None,
        include_trials: bool = False,
        allow_paid: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: str | Sequence[str] | None = None,
        tools: Sequence[Mapping[str, Any]] = (),
        tool_choice: str | Mapping[str, Any] | None = None,
        response_format: Mapping[str, Any] | None = None,
        provider_options: Mapping[str, Any] | None = None,
    ) -> ChatResponse:
        """Complete a chat, failing over providers only within free routes."""

        self._ensure_open()
        request_template = self._request(
            RouteTarget("_pending", model),
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stop=stop,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            provider_options=provider_options,
            allow_paid=allow_paid,
        )
        operation = asyncio.current_task()
        if operation is not None:
            self._active_operations.add(operation)
        try:
            routes = (
                await self._routes(
                    model,
                    providers=providers,
                    include_trials=include_trials,
                    allow_paid=allow_paid,
                )
            )[: self.config.router.max_attempts_per_request]
            self._ensure_open()
            failures: list[FailedAttempt] = []
            attempted: list[str] = []
            for target in routes:
                self._ensure_open()
                attempted.append(target.ref)
                request = replace(request_template, model=target.model)
                try:
                    response = await self._adapters[target.provider].chat(request)
                except NoAvailableKeyError as error:
                    self._ensure_open()
                    failures.append(self._failed_attempt(target, error))
                except Exception as error:
                    self._ensure_open()
                    failures.append(self._failed_attempt(target, error))
                else:
                    self._ensure_open()
                    return replace(response, attempts=tuple(attempted))
            raise AllRoutesFailed(failures)
        finally:
            if operation is not None:
                self._active_operations.discard(operation)

    async def stream_chat(
        self,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        *,
        providers: Sequence[str] | None = None,
        include_trials: bool = False,
        allow_paid: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        stop: str | Sequence[str] | None = None,
        tools: Sequence[Mapping[str, Any]] = (),
        tool_choice: str | Mapping[str, Any] | None = None,
        response_format: Mapping[str, Any] | None = None,
        provider_options: Mapping[str, Any] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream with failover before the first delta, never after output begins."""

        self._ensure_open()
        request_template = self._request(
            RouteTarget("_pending", model),
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stop=stop,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            provider_options=provider_options,
            allow_paid=allow_paid,
        )
        route_operation = asyncio.current_task()
        if route_operation is not None:
            self._active_operations.add(route_operation)
        try:
            routes = (
                await self._routes(
                    model,
                    providers=providers,
                    include_trials=include_trials,
                    allow_paid=allow_paid,
                )
            )[: self.config.router.max_attempts_per_request]
        finally:
            if route_operation is not None:
                self._active_operations.discard(route_operation)
        self._ensure_open()
        failures: list[FailedAttempt] = []
        for target in routes:
            self._ensure_open()
            request = replace(request_template, model=target.model)
            delivered = 0
            provider_stream = self._adapters[target.provider].stream_chat(request)
            active = _ActiveStream(provider_stream, asyncio.current_task())
            self._active_streams[id(provider_stream)] = active
            interruption_cause: ProviderError | None = None
            try:
                while True:
                    if active.closing or self._closed:
                        raise ClientClosedError("The LLM client was closed during streaming")
                    active.task = asyncio.current_task()
                    active.awaiting_next = True
                    try:
                        chunk = await anext(provider_stream)
                    except StopAsyncIteration:
                        break
                    finally:
                        active.awaiting_next = False
                    if active.closing or self._closed:
                        raise ClientClosedError("The LLM client was closed during streaming")
                    delivered += 1
                    yield chunk
            except ClientClosedError:
                raise
            except StreamInterruptedError:
                raise
            except Exception as error:
                if delivered:
                    interruption_cause = self._safe_provider_error(
                        target.provider,
                        error,
                    )
                else:
                    failures.append(self._failed_attempt(target, error))
                    continue
            finally:
                self._active_streams.pop(id(provider_stream), None)
                # ``aclose`` may already own iterator finalization. Avoid a
                # concurrent second aclose(), which async generators reject.
                close_task = active.close_task
                close_failed = (
                    close_task is not None
                    and close_task.done()
                    and (close_task.cancelled() or close_task.exception() is not None)
                )
                if close_task is None or close_failed:
                    await self._close_async_iterator(provider_stream)
            if interruption_cause is not None:
                raise StreamInterruptedError(
                    target.provider,
                    target.model,
                    delivered,
                ) from interruption_cause
            return
        raise AllRoutesFailed(failures)

    @staticmethod
    async def _close_async_iterator(stream: AsyncIterator[StreamChunk]) -> None:
        close = getattr(stream, "aclose", None)
        if close is None:
            return
        close_failed = False
        try:
            await close()
        except asyncio.CancelledError:
            raise
        except BaseException:
            close_failed = True
        if close_failed:
            # Raise only after leaving the handler so the arbitrary transport
            # exception is absent from both __cause__ and __context__.
            raise ClientClosedError("Stream iterator cleanup failed") from None

    async def clear_model_cache(self, provider: str | None = None) -> None:
        """Invalidate one or every provider model catalog cache."""

        self._ensure_open()
        if provider is not None:
            self._catalog_adapter(provider).clear_model_cache()
            return
        seen: set[int] = set()
        for adapter in (*self._adapters.values(), *self._catalog_adapters.values()):
            if id(adapter) in seen:
                continue
            seen.add(id(adapter))
            adapter.clear_model_cache()

    def health(self) -> Mapping[str, ProviderHealth]:
        self._ensure_open()
        return MappingProxyType(
            {name: adapter.health() for name, adapter in self._adapters.items()}
        )

    async def aclose(self) -> None:
        close_task = self._close_task
        if close_task is None:
            self._closed = True
            close_task = asyncio.create_task(self._aclose_impl())
            self._close_task = close_task
        await asyncio.shield(close_task)

    async def _aclose_impl(self) -> None:
        operations = tuple(self._active_operations)
        self._active_operations.clear()
        active = tuple(self._active_streams.values())
        self._active_streams.clear()
        cache_tasks: set[asyncio.Task[Any]] = set()
        seen_adapters: set[int] = set()
        for adapter in (*self._adapters.values(), *self._catalog_adapters.values()):
            if id(adapter) in seen_adapters:
                continue
            seen_adapters.add(id(adapter))
            cancel_discovery = getattr(adapter, "cancel_model_discovery", None)
            if cancel_discovery is not None:
                cache_tasks.update(cancel_discovery())
        for state in active:
            state.closing = True
        current = asyncio.current_task()
        tasks = {task for task in operations if task is not current and not task.done()}
        tasks.update(task for task in cache_tasks if task is not current and not task.done())
        tasks.update(
            {
                state.task
                for state in active
                if state.awaiting_next
                and state.task is not None
                and state.task is not current
                and not state.task.done()
            }
        )
        for task in tasks:
            task.cancel()
        await _wait_tasks_bounded(tasks, cancel_pending=False)
        if active:
            closing: set[asyncio.Task[Any]] = set()
            for state in active:
                close_task = asyncio.create_task(self._close_async_iterator(state.iterator))
                state.close_task = close_task
                closing.add(close_task)
            await _wait_tasks_bounded(closing, cancel_pending=True)
        if self._owns_http:
            await self._http.aclose()

    async def __aenter__(self) -> AsyncLLMClient:
        self._ensure_open()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()


class _LoopRunner:
    def __init__(self) -> None:
        self._ready = threading.Event()
        self._state_lock = threading.RLock()
        self._closed = False
        self._startup_error: BaseException | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._submitted: set[Future[Any]] = set()
        self._thread = threading.Thread(
            target=self._run,
            name="free-llm-router-loop",
            daemon=True,
        )
        self._thread.start()
        if not self._ready.wait(timeout=5.0):
            self._closed = True
            raise RuntimeError("Timed out while starting the synchronous LLM runtime")
        if self._startup_error is not None:
            self._closed = True
            raise RuntimeError(
                "Could not start the synchronous LLM runtime"
            ) from self._startup_error

    def _run(self) -> None:
        try:
            loop = asyncio.new_event_loop()
        except BaseException as error:
            self._startup_error = error
            self._ready.set()
            return
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._ready.set()
        loop.run_forever()
        pending = asyncio.all_tasks(loop)
        for task in pending:
            task.cancel()
        if pending:
            done, _ = loop.run_until_complete(asyncio.wait(pending, timeout=_LOOP_SHUTDOWN_TIMEOUT))
            for task in done:
                if not task.cancelled():
                    task.exception()
        shutdown = loop.create_task(loop.shutdown_asyncgens())
        done, pending_shutdown = loop.run_until_complete(
            asyncio.wait({shutdown}, timeout=_LOOP_SHUTDOWN_TIMEOUT)
        )
        for task in done:
            if not task.cancelled():
                task.exception()
        # ``wait_for`` is intentionally avoided: it waits for cancellation
        # cleanup and can hang forever when a third-party async generator
        # suppresses CancelledError. The loop shutdown deadline is hard.
        for task in pending_shutdown:
            task.cancel()
        loop.close()

    def submit(self, awaitable: Awaitable[_T]) -> Future[_T]:
        with self._state_lock:
            if self._closed or self._loop is None:
                close = getattr(awaitable, "close", None)
                if callable(close):
                    close()
                raise ClientClosedError("The synchronous LLM client is closed")
            future = asyncio.run_coroutine_threadsafe(_resolve_awaitable(awaitable), self._loop)
            self._submitted.add(future)
            future.add_done_callback(self._forget_submitted)
            return future

    def _forget_submitted(self, future: Future[Any]) -> None:
        with self._state_lock:
            self._submitted.discard(future)

    def run(self, awaitable: Awaitable[_T], *, timeout: float | None = None) -> _T:
        future = self.submit(awaitable)
        try:
            return future.result(timeout=timeout)
        except BaseException:
            if not future.done():
                future.cancel()
            raise

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            loop = self._loop
            submitted = tuple(self._submitted)
            self._submitted.clear()
        # Cancel the public concurrent futures before stopping the loop. This
        # unblocks callers even if an underlying coroutine suppresses cancel.
        for future in submitted:
            future.cancel()
        if loop is not None:
            loop.call_soon_threadsafe(loop.stop)
        self._thread.join(timeout=2 * _LOOP_SHUTDOWN_TIMEOUT + 0.5)


class SyncStream(Iterator[StreamChunk]):
    def __init__(
        self,
        runner: _LoopRunner,
        stream: AsyncIterator[StreamChunk],
        on_close: Callable[[SyncStream], None] | None = None,
    ) -> None:
        self._runner = runner
        self._stream = stream
        self._iteration_lock = asyncio.Lock()
        self._state_lock = threading.RLock()
        self._closed = False
        self._next_future: Future[StreamChunk] | None = None
        self._close_future: Future[None] | None = None
        self._on_close = on_close

    def __iter__(self) -> SyncStream:
        return self

    async def _next_chunk(self) -> StreamChunk:
        async with self._iteration_lock:
            return await anext(self._stream)

    async def _close_iterator(self) -> None:
        async with self._iteration_lock:
            close = getattr(self._stream, "aclose", None)
            if close is None:
                return
            close_failed = False
            try:
                await close()
            except asyncio.CancelledError:
                raise
            except BaseException:
                close_failed = True
            if close_failed:
                raise ClientClosedError("Stream iterator cleanup failed") from None

    def __next__(self) -> StreamChunk:
        with self._state_lock:
            if self._closed:
                raise StopIteration
            if self._next_future is not None:
                raise RuntimeError("concurrent next() calls on one stream are not supported")
            try:
                future = self._runner.submit(self._next_chunk())
            except BaseException:
                self._mark_closed()
                raise
            self._next_future = future
        try:
            chunk = future.result()
            with self._state_lock:
                if self._closed:
                    raise StopIteration
            return chunk
        except StopAsyncIteration:
            self._mark_closed()
            raise StopIteration from None
        except BaseException:
            self._mark_closed()
            raise
        finally:
            with self._state_lock:
                if self._next_future is future:
                    self._next_future = None

    def _mark_closed(self) -> None:
        callback: Callable[[SyncStream], None] | None = None
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            callback = self._on_close
        if callback is not None:
            callback(self)

    def close(self) -> None:
        callback: Callable[[SyncStream], None] | None = None
        close_future: Future[None] | None
        submission_error: BaseException | None = None
        with self._state_lock:
            if self._closed:
                close_future = self._close_future
            else:
                self._closed = True
                callback = self._on_close
                pending_next = self._next_future
                if pending_next is not None and not pending_next.done():
                    pending_next.cancel()
                try:
                    close_future = self._runner.submit(self._close_iterator())
                except BaseException as error:
                    close_future = None
                    submission_error = error
                self._close_future = close_future
        if callback is not None:
            callback(self)
        if submission_error is not None:
            raise submission_error
        if close_future is None:
            return
        try:
            close_future.result(timeout=_LOOP_SHUTDOWN_TIMEOUT)
        except FutureTimeoutError:
            # Leave the close coroutine queued behind the active ``anext``.
            # Once cancellation cleanup releases the iteration lock, it owns
            # finalization even if this blocking facade has already returned.
            return

    def __enter__(self) -> SyncStream:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


async def _new_async_client(
    config: FreeLLMConfig,
    http_client: httpx.AsyncClient | None,
) -> AsyncLLMClient:
    return AsyncLLMClient(config, http_client=http_client)


class LLMClient:
    """Blocking facade backed by one persistent async runtime."""

    def __init__(
        self,
        config: FreeLLMConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._runner = _LoopRunner()
        try:
            self._async = self._runner.run(_new_async_client(config, http_client))
        except BaseException:
            self._runner.close()
            raise
        self._state_lock = threading.RLock()
        self._closed = False
        self._close_complete = threading.Event()
        self._streams: set[SyncStream] = set()

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        environ: Mapping[str, str] | None = None,
    ) -> LLMClient:
        return cls(load_config(path, environ=environ))

    @classmethod
    def from_default(
        cls,
        path: str | Path | None = None,
        *,
        environ: Mapping[str, str] | None = None,
    ) -> LLMClient:
        """Load ``FREE_LLM_CONFIG`` or ``./free-llm.toml`` / ``./free-llm.json``."""

        return cls(load_default_config(path, environ=environ))

    @property
    def configured_providers(self) -> tuple[str, ...]:
        return self._async.configured_providers

    @property
    def catalog_errors(self) -> Mapping[str, str]:
        return self._async.catalog_errors

    def provider_specs(self, *, include_paid: bool = False) -> tuple[ProviderSpec, ...]:
        return self._async.provider_specs(include_paid=include_paid)

    def _run_open(self, awaitable: Awaitable[_T]) -> _T:
        with self._state_lock:
            if self._closed:
                close = getattr(awaitable, "close", None)
                if callable(close):
                    close()
                raise ClientClosedError("The synchronous LLM client is closed")
            future = self._runner.submit(awaitable)
        try:
            return future.result()
        except BaseException:
            if not future.done():
                future.cancel()
            raise

    def list_free_models(self, *args: Any, **kwargs: Any) -> tuple[ModelInfo, ...]:
        return self._run_open(self._async.list_free_models(*args, **kwargs))

    models = list_free_models

    def clear_model_cache(self, provider: str | None = None) -> None:
        self._run_open(self._async.clear_model_cache(provider))

    def chat(self, *args: Any, **kwargs: Any) -> ChatResponse:
        return self._run_open(self._async.chat(*args, **kwargs))

    def _discard_stream(self, stream: SyncStream) -> None:
        with self._state_lock:
            self._streams.discard(stream)

    def stream_chat(self, *args: Any, **kwargs: Any) -> SyncStream:
        with self._state_lock:
            if self._closed:
                raise ClientClosedError("The synchronous LLM client is closed")
            stream = SyncStream(
                self._runner,
                self._async.stream_chat(*args, **kwargs),
                self._discard_stream,
            )
            self._streams.add(stream)
            return stream

    def health(self) -> Mapping[str, ProviderHealth]:
        with self._state_lock:
            if self._closed:
                raise ClientClosedError("The synchronous LLM client is closed")
            return self._async.health()

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                close_complete = self._close_complete
                streams: tuple[SyncStream, ...] = ()
                owns_close = False
            else:
                self._closed = True
                streams = tuple(self._streams)
                self._streams.clear()
                close_complete = self._close_complete
                owns_close = True
        if not owns_close:
            close_complete.wait()
            return
        try:
            try:
                for stream in streams:
                    with suppress(Exception):
                        stream.close()
                self._runner.run(self._async.aclose(), timeout=2 * _LOOP_SHUTDOWN_TIMEOUT)
            except FutureTimeoutError:
                pass
            finally:
                self._runner.close()
        finally:
            close_complete.set()

    def __enter__(self) -> LLMClient:
        with self._state_lock:
            if self._closed:
                raise ClientClosedError("The synchronous LLM client is closed")
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# Friendly aliases for users coming from provider SDKs.
AsyncClient = AsyncLLMClient
Client = LLMClient


__all__ = ["AsyncClient", "AsyncLLMClient", "Client", "LLMClient", "SyncStream"]
