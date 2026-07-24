"""Shared provider machinery: discovery, retries, rotation, and safe streaming."""

from __future__ import annotations

import asyncio
import random
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from time import monotonic
from types import MappingProxyType
from typing import Any

import httpx

from .._util import json_dumps, json_loads, parse_retry_after, redact
from ..cache import AsyncTTLCache
from ..config import ProviderConfig, RouterConfig
from ..errors import (
    ClientClosedError,
    ConfigurationError,
    KeyPoolExhausted,
    NoCredentialsError,
    ProviderError,
    StreamInterruptedError,
)
from ..keys import FailureKind, KeyLease, KeyPool, NoAvailableKeyError
from ..registry import DiscoveryPolicy, ProviderSpec
from ..types import (
    ChatRequest,
    ChatResponse,
    DiscoverySource,
    FreeStatus,
    FreeTierInfo,
    ModelInfo,
    ProviderHealth,
    StreamChunk,
)


@dataclass(frozen=True, slots=True)
class JSONResult:
    """A decoded response plus secret-free routing metadata."""

    payload: Any = field(repr=False)
    credential_id: str
    latency_seconds: float
    attempts: tuple[str, ...]


StreamParser = Callable[[httpx.Response], AsyncIterator[StreamChunk]]
RequestPath = str | Callable[[KeyLease | None], str]

_AUTH_ERROR_MARKERS = (
    "api_key_invalid",
    "api key invalid",
    "api key not valid",
    "invalid api key",
    "invalid_api_key",
    "incorrect api key",
    "authentication_error",
    "authentication error",
    "authentication failed",
    "invalid authentication",
    "invalid token",
    "invalid_token",
    "unauthenticated",
    "unauthorized",
)
_QUOTA_ERROR_MARKERS = (
    "allocationquota.freetieronly",
    "billing hard limit",
    "billing limit reached",
    "billing not active",
    "billing required",
    "billing_hard_limit_reached",
    "billing_not_active",
    "billing_required",
    "credit balance",
    "credit exhausted",
    "credits exhausted",
    "free quota exhausted",
    "insufficient credits",
    "insufficient_quota",
    "payment required",
    "payment_required",
    "trial quota exhausted",
)
_RATE_LIMIT_MARKERS = (
    "rate limit",
    "rate_limit",
    "ratequota",
    "request limit exceeded",
    "resource exhausted",
    "resource_exhausted",
    "throttled",
    "throttling",
    "too many requests",
    "too_many_requests",
)
_TRANSIENT_ERROR_MARKERS = (
    "bad gateway",
    "gateway timeout",
    "internal server error",
    "overloaded",
    "server_error",
    "service unavailable",
    "service_unavailable",
    "temporarily unavailable",
)


def _freeze_json_value(value: Any) -> Any:
    """Return an immutable copy of provider-owned JSON-like data."""

    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(key): _freeze_json_value(item) for key, item in value.items()}
        )
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(_freeze_json_value(item) for item in value)
    return value


def _freeze_tool_calls(value: Any) -> tuple[Mapping[str, Any], ...]:
    """Copy a provider tool-call array without exposing mutable response state."""

    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return ()
    calls: list[Mapping[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        frozen = _freeze_json_value(item)
        if isinstance(frozen, Mapping):
            calls.append(frozen)
    return tuple(calls)


def _message_tool_calls(value: Any) -> tuple[Mapping[str, Any], ...]:
    """Extract modern or legacy OpenAI-compatible tool calls."""

    if not isinstance(value, Mapping):
        return ()
    calls = _freeze_tool_calls(value.get("tool_calls"))
    if calls:
        return calls
    legacy = value.get("function_call")
    if not isinstance(legacy, Mapping):
        return ()
    return _freeze_tool_calls(({"type": "function", "function": legacy},))


def _decode_stream_json(provider: str, value: str | bytes) -> Any:
    """Decode one stream event without retaining a raw-body exception.

    ``JSONDecodeError`` implementations retain the input in attributes such as
    ``doc``.  Raising the normalized error after leaving the ``except`` block
    keeps malformed provider bytes out of both ``__cause__`` and ``__context__``.
    """

    try:
        decoded = json_loads(value)
    except (TypeError, ValueError):
        pass
    else:
        return decoded
    raise ProviderError(
        provider,
        "stream returned invalid JSON",
        retryable=False,
    )


def _semantic_provider_error(
    provider: str,
    payload: Any,
    known_secrets: tuple[str, ...],
) -> ProviderError | None:
    """Normalize an error envelope carried inside a successful HTTP response."""

    if not isinstance(payload, Mapping):
        return None
    raw_error = payload.get("error")
    if raw_error is None:
        return None

    status: int | None = None
    retry_after: float | None = None
    if isinstance(raw_error, Mapping):
        message = raw_error.get(
            "message",
            raw_error.get("detail", raw_error.get("type", "provider returned an error")),
        )
        code_value = raw_error.get(
            "code",
            raw_error.get("type", raw_error.get("status")),
        )
        for candidate in (
            raw_error.get("status_code"),
            raw_error.get("http_status"),
            raw_error.get("code"),
        ):
            if (
                isinstance(candidate, int)
                and not isinstance(candidate, bool)
                and 400 <= candidate <= 599
            ):
                status = candidate
                break
        raw_retry_after = raw_error.get("retry_after")
        if isinstance(raw_retry_after, (str, int, float)) and not isinstance(raw_retry_after, bool):
            retry_after = parse_retry_after({"retry-after": str(raw_retry_after)})
    else:
        message = raw_error
        code_value = None

    # Classification must use the original decoded JSON. Redaction can replace
    # arbitrary substrings (for example, an API key literally equal to
    # ``invalid`` inside ``invalid_api_key``) and must therefore affect only
    # externally visible fields, never routing decisions.
    classification = str(raw_error).casefold()
    safe_message = redact(message, known_secrets=known_secrets)
    safe_code = redact(code_value, known_secrets=known_secrets)

    if any(marker in classification for marker in _AUTH_ERROR_MARKERS):
        status = 401
    elif any(marker in classification for marker in _QUOTA_ERROR_MARKERS):
        status = 402
    elif any(marker in classification for marker in _RATE_LIMIT_MARKERS):
        status = 429
    elif status is None and any(marker in classification for marker in _TRANSIENT_ERROR_MARKERS):
        status = 503

    retryable = status in {401, 402, 408, 409, 425, 429} or (
        status is not None and 500 <= status <= 599
    )
    return ProviderError(
        provider,
        str(safe_message)[:400],
        status_code=status,
        code=None if safe_code is None else str(safe_code)[:200],
        retryable=retryable,
        retry_after=retry_after,
    )


class ProviderAdapter(ABC):
    """Base class for an asynchronous provider adapter.

    The caller owns ``http`` and may share it among every adapter.  This keeps
    connection pools hot and avoids creating a client per request.
    """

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
        if config.name != spec.name:
            raise ValueError("provider config and registry spec names do not match")
        self.spec = spec
        self.config = config
        self.http = http
        self.key_pool = key_pool
        self.router = RouterConfig() if router is None else router
        self._client_managed = _client_managed
        self.base_url = (config.base_url or spec.base_url).rstrip("/")
        try:
            parsed_base = httpx.URL(self.base_url)
        except httpx.InvalidURL:
            raise ConfigurationError(f"Provider {spec.name!r} has an invalid base_url") from None
        if not parsed_base.host:
            raise ConfigurationError(f"Provider {spec.name!r} base_url must include a host")
        if parsed_base.username or parsed_base.password:
            raise ConfigurationError(
                f"Provider {spec.name!r} base_url must not contain embedded credentials"
            )
        if parsed_base.query or parsed_base.fragment:
            raise ConfigurationError(
                f"Provider {spec.name!r} base_url must not contain a query or fragment"
            )
        local_hosts = {"localhost", "127.0.0.1", "::1"}
        local_option = config.options.get("local")
        if (
            spec.name == "ollama"
            and local_option is not None
            and not isinstance(local_option, bool)
        ):
            raise ConfigurationError("Provider 'ollama' options.local must be boolean")
        if spec.name == "ollama" and local_option is True and parsed_base.host not in local_hosts:
            raise ConfigurationError(
                "Provider 'ollama' options.local=true requires a loopback base_url"
            )
        allow_insecure = config.options.get("allow_insecure_http") is True
        if parsed_base.scheme != "https" and not (
            parsed_base.scheme == "http" and (parsed_base.host in local_hosts or allow_insecure)
        ):
            raise ConfigurationError(
                f"Provider {spec.name!r} base_url must use HTTPS; "
                "plain HTTP is allowed only for loopback or with "
                "options.allow_insecure_http=true"
            )
        official_base = httpx.URL(spec.base_url.rstrip("/"))
        self._base_origin = self._origin(parsed_base)
        self._custom_base_url = config.base_url is not None and parsed_base != official_base
        self._local_ollama = (
            spec.name == "ollama" and parsed_base.host in local_hosts and local_option is not False
        )
        self._model_cache: AsyncTTLCache[tuple[ModelInfo, ...]] = AsyncTTLCache(
            config.model_cache_ttl_seconds,
            stale_if_error_seconds=0,
        )
        self._provider_defer_until = 0.0
        self._provider_defer_status: int | None = None
        self._closing = False

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(provider={self.spec.name!r}, credentials={len(self.key_pool)})"
        )

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def pool(self) -> KeyPool:
        """Alias useful to health/observability integrations."""

        return self.key_pool

    async def list_free_models(self, refresh: bool = False) -> tuple[ModelInfo, ...]:
        """Return models covered by this provider's free allowance.

        Machine-readable catalogs are preferred.  Dated registry models remain
        available when a provider has no catalog or credentials, which is
        important for Gemini/Groq-style pricing intersections and static-only
        providers.
        """

        policy = self.spec.discovery
        if policy is DiscoveryPolicy.NONE:
            return ()
        if (
            self._custom_base_url
            and not self._local_ollama
            and self.config.options.get("custom_base_url_confirmed") is not True
        ):
            # Do not send a credential to an override merely to discover its
            # catalog. Fallbacks remain visible but are marked UNKNOWN.
            return self._fallback_models()
        if policy is DiscoveryPolicy.STATIC_ONLY:
            return self._fallback_models()

        async def load() -> tuple[ModelInfo, ...]:
            if self.spec.models_path is None:
                return self._fallback_models()
            if self._model_discovery_requires_credentials() and len(self.key_pool) == 0:
                fallback = self._fallback_models()
                if fallback:
                    return fallback
                raise NoCredentialsError(
                    f"No API keys configured for {self.spec.name} model discovery"
                )
            try:
                raw_models = await self._load_live_models()
            except (NoCredentialsError, KeyPoolExhausted, ProviderError):
                # With credentials, do not turn a live catalog failure into a
                # claim that a dated model is currently accessible. The cache
                # may still serve a previously validated stale value.
                if len(self.key_pool) == 0:
                    fallback = self._fallback_models()
                    if fallback:
                        return fallback
                raise
            return self._apply_discovery_policy(raw_models)

        models = await self._model_cache.get_or_load(
            self.spec.name,
            load,
            refresh=refresh,
        )
        # A cache entry can outlive dated economic evidence when users choose a
        # long TTL or when the process crosses midnight. Never keep serving the
        # former free status after its evidence expires.
        current: list[ModelInfo] = []
        for model in models:
            if model.free_tier.evidence_is_current:
                current.append(model)
                continue
            note = model.free_tier.note
            expiry_note = "The registry evidence expired; refresh the provider registry."
            if expiry_note not in note:
                note = f"{note} {expiry_note}".strip()
            current.append(
                replace(
                    model,
                    free_tier=replace(
                        model.free_tier,
                        status=FreeStatus.UNKNOWN,
                        note=note,
                    ),
                )
            )
        return tuple(current)

    @abstractmethod
    async def _load_live_models(self) -> tuple[Mapping[str, Any], ...]:
        """Load the provider's raw live model records."""

    def _model_discovery_requires_credentials(self) -> bool:
        return self.spec.models_auth_required

    @abstractmethod
    async def chat(self, request: ChatRequest) -> ChatResponse:
        """Create a non-streaming completion."""

    @abstractmethod
    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        """Create a streaming completion."""
        raise NotImplementedError
        yield  # pragma: no cover - keeps static type checkers aware of the iterator

    def health(self) -> ProviderHealth:
        snapshot = self.key_pool.snapshot()
        cooling = sum(not key.disabled and key.cooldown_remaining > 0 for key in snapshot.keys)
        return ProviderHealth(
            name=self.spec.name,
            configured_keys=snapshot.total,
            ready_keys=snapshot.available,
            cooling_keys=cooling,
            disabled_keys=snapshot.disabled,
            in_flight=snapshot.in_flight,
        )

    def clear_model_cache(self) -> None:
        self._model_cache.clear()

    def cancel_model_discovery(self) -> tuple[asyncio.Task[Any], ...]:
        """Mark the adapter closed and cancel its owned catalog loaders."""

        self._closing = True
        return self._model_cache.cancel_inflight()

    def _fallback_models(self) -> tuple[ModelInfo, ...]:
        ids = list(self.spec.static_free_models)
        if (
            not ids
            and self.spec.discovery is DiscoveryPolicy.ZERO_PRICING
            and self.spec.default_model
        ):
            ids.append(self.spec.default_model)
        return tuple(
            self._model_info(
                model_id,
                {"id": model_id, "registry_fallback": True},
                DiscoverySource.OFFICIAL_REGISTRY,
            )
            for model_id in ids
        )

    def _apply_discovery_policy(
        self, raw_models: Sequence[Mapping[str, Any]]
    ) -> tuple[ModelInfo, ...]:
        policy = self.spec.discovery
        by_id: dict[str, Mapping[str, Any]] = {}
        for raw in raw_models:
            model_id = self._model_id(raw)
            if model_id:
                by_id.setdefault(model_id, raw)

        selected: list[tuple[str, Mapping[str, Any], DiscoverySource]] = []
        if policy is DiscoveryPolicy.ZERO_PRICING:
            for model_id, raw in by_id.items():
                suffix_is_free = model_id.endswith(":free") and not self._has_nonzero_pricing(raw)
                if suffix_is_free or self._has_zero_pricing(raw):
                    selected.append((model_id, raw, DiscoverySource.PROVIDER_PRICING))
            default = self.spec.default_model
            default_has_conflicting_price = (
                default is not None
                and default in by_id
                and self._has_nonzero_pricing(by_id[default])
            )
            if (
                default
                and default not in {item[0] for item in selected}
                and not default_has_conflicting_price
            ):
                selected.append(
                    (
                        default,
                        {"id": default, "registry_fallback": True},
                        DiscoverySource.OFFICIAL_REGISTRY,
                    )
                )
        elif policy is DiscoveryPolicy.STATIC_INTERSECTION:
            for model_id in self.spec.static_free_models:
                live_raw = by_id.get(model_id)
                if live_raw is not None:
                    selected.append((model_id, live_raw, DiscoverySource.OFFICIAL_REGISTRY))
        elif policy in {
            DiscoveryPolicy.ACCESSIBLE_ON_PLAN,
            DiscoveryPolicy.CREDIT_CATALOG,
            DiscoveryPolicy.TRIAL_CATALOG,
        }:
            selected.extend(
                (model_id, raw, DiscoverySource.PROVIDER_API) for model_id, raw in by_id.items()
            )
        elif policy is DiscoveryPolicy.STATIC_ONLY:
            return self._fallback_models()
        elif policy is DiscoveryPolicy.NONE:
            return ()

        return tuple(self._model_info(model_id, raw, source) for model_id, raw, source in selected)

    def _model_id(self, raw: Mapping[str, Any]) -> str | None:
        value = raw.get("id", raw.get("name", raw.get("model")))
        if not isinstance(value, str) or not value:
            return None
        return value.removeprefix("models/")

    @staticmethod
    def _has_zero_pricing(raw: Mapping[str, Any]) -> bool:
        pricing = raw.get("pricing")
        if not isinstance(pricing, Mapping):
            return False
        input_price = pricing.get("prompt", pricing.get("input"))
        output_price = pricing.get("completion", pricing.get("output"))
        if input_price is None or output_price is None:
            return False
        try:
            if float(input_price) != 0 or float(output_price) != 0:
                return False
            return ProviderAdapter._mapping_is_all_zero_pricing(pricing)
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _has_nonzero_pricing(raw: Mapping[str, Any]) -> bool:
        pricing = raw.get("pricing")
        return isinstance(pricing, Mapping) and not ProviderAdapter._has_zero_pricing(raw)

    @staticmethod
    def _mapping_is_all_zero_pricing(value: Mapping[Any, Any]) -> bool:
        for item in value.values():
            if isinstance(item, Mapping):
                if not ProviderAdapter._mapping_is_all_zero_pricing(item):
                    return False
                continue
            if item is None:
                continue
            if isinstance(item, bool):
                return False
            try:
                if float(item) != 0:
                    return False
            except (TypeError, ValueError, OverflowError):
                return False
        return True

    def _model_info(
        self,
        model_id: str,
        raw: Mapping[str, Any],
        source: DiscoverySource,
    ) -> ModelInfo:
        name = raw.get("display_name", raw.get("name", model_id))
        if not isinstance(name, str):
            name = model_id
        capabilities: set[str] = set()
        supported = raw.get("supported_parameters")
        if isinstance(supported, Sequence) and not isinstance(supported, (str, bytes)):
            capabilities.update(str(item) for item in supported)
        architecture = raw.get("architecture")
        if isinstance(architecture, Mapping):
            modality = architecture.get("modality")
            if isinstance(modality, str):
                capabilities.update(part for part in modality.replace("->", ",").split(",") if part)
        context = self._first_int(raw, "context_length", "context_window", "max_model_len")
        output = self._first_int(raw, "max_output_tokens", "max_completion_tokens")
        owned_by = raw.get("owned_by")
        evidence_current = self.spec.evidence_is_current
        missing_options = self._missing_required_options()
        note = self.spec.note
        evidence_applies = not self._custom_base_url or self._local_ollama
        if not evidence_current:
            note = (
                f"{note} " if note else ""
            ) + "The registry evidence expired; refresh the registry before inference."
        if missing_options:
            joined = ", ".join(f"options.{name}" for name in missing_options)
            note = (f"{note} " if note else "") + (
                f"Free-plan status is unconfirmed; inference requires {joined}."
            )
        if not evidence_applies:
            note = (f"{note} " if note else "") + (
                "Official free-tier evidence does not cover the configured custom base_url."
            )
        is_confirmed = evidence_current and evidence_applies and not missing_options
        return ModelInfo(
            provider=self.spec.name,
            id=model_id,
            name=name,
            free_tier=FreeTierInfo(
                status=(self.spec.free_status if is_confirmed else FreeStatus.UNKNOWN),
                kind=self.spec.free_kind,
                source=source,
                evidence_url=self.spec.evidence_url,
                verified_at=self.spec.verified_at,
                expires_at=self.spec.evidence_expires_at,
                note=note,
            ),
            context_window=context,
            max_output_tokens=output,
            capabilities=frozenset(capabilities),
            owned_by=owned_by if isinstance(owned_by, str) else None,
            raw=MappingProxyType(dict(raw)),
        )

    @staticmethod
    def _first_int(raw: Mapping[str, Any], *names: str) -> int | None:
        for name in names:
            value = raw.get(name)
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
                if 0 < parsed <= 2**63 - 1:
                    return parsed
        return None

    def _url(self, path: str) -> str:
        if path.startswith(("https://", "http://")):
            try:
                absolute = httpx.URL(path)
            except httpx.InvalidURL:
                raise ConfigurationError(
                    f"Provider {self.spec.name!r} has an invalid absolute endpoint"
                ) from None
            if absolute.username or absolute.password:
                raise ConfigurationError(
                    f"Provider {self.spec.name!r} endpoint must not contain credentials"
                )
            if self._custom_base_url and self._origin(absolute) != self._base_origin:
                raise ConfigurationError(
                    f"Provider {self.spec.name!r} absolute catalog endpoint is outside "
                    "the confirmed custom base_url"
                )
            return str(absolute)
        if not path.startswith("/"):
            path = f"/{path}"
        return f"{self.base_url}{path}"

    @staticmethod
    def _origin(url: httpx.URL) -> tuple[str, str, int]:
        host = url.host
        if not host:
            raise ConfigurationError("Provider endpoint must include a host")
        default_port = 443 if url.scheme == "https" else 80
        return url.scheme, host, url.port or default_port

    def _headers(self, lease: KeyLease | None) -> dict[str, str]:
        headers = {
            "accept": "application/json",
            **self.config.headers,
        }
        if lease is not None:
            headers = {
                name: value for name, value in headers.items() if name.lower() != "authorization"
            }
            headers["authorization"] = f"Bearer {lease.api_key}"
        return headers

    def _acquire(
        self,
        allowed_fingerprints: frozenset[str] | None = None,
    ) -> KeyLease:
        if len(self.key_pool) == 0:
            raise NoCredentialsError(f"No API keys configured for {self.spec.name}")
        try:
            return self.key_pool.acquire(allowed_fingerprints=allowed_fingerprints)
        except NoAvailableKeyError as exc:
            raise KeyPoolExhausted(self.spec.name, exc.retry_after) from None

    def validate_inference_configuration(self) -> None:
        """Fail before acquiring a key when economic-safety options are absent."""

        if not self._client_managed:
            raise ConfigurationError(
                "Provider adapters are internal; use AsyncLLMClient or LLMClient "
                "so free-tier and paid-use policy is enforced"
            )
        missing = self._missing_required_options()
        if missing:
            joined = ", ".join(f"options.{name}" for name in missing)
            raise ConfigurationError(
                f"Provider {self.spec.name!r} requires {joined} before inference"
            )

    def _missing_required_options(self) -> tuple[str, ...]:
        missing: list[str] = []
        required = list(self.spec.required_options)
        if self._custom_base_url and not self._local_ollama:
            required.append("custom_base_url_confirmed")
        for name in required:
            value = self.config.options.get(name)
            valid = self._required_option_is_valid(name, value)
            if not valid and self.config.credentials:
                valid = all(
                    self._required_option_is_valid(
                        name,
                        credential.options.get(name),
                    )
                    for credential in self.config.credentials
                )
            if not valid:
                missing.append(name)
        return tuple(missing)

    @staticmethod
    def _required_option_is_valid(name: str, value: Any) -> bool:
        if name.endswith("_confirmed"):
            return value is True
        return value is not None and value != ""

    def _validate_required_options(self) -> None:
        # Dispatch through the public preflight so native adapters can refine it.
        self.validate_inference_configuration()

    def _ensure_provider_ready(self) -> None:
        remaining = self._provider_defer_until - monotonic()
        if remaining <= 0:
            return
        raise ProviderError(
            self.spec.name,
            "provider requested a retry delay",
            status_code=self._provider_defer_status,
            retryable=True,
            retry_after=remaining,
        )

    def _ensure_adapter_open(self) -> None:
        if self._closing:
            raise ClientClosedError(
                f"Provider adapter {self.spec.name!r} belongs to a closed LLM client"
            )

    def _payload_error(self, payload: Any) -> ProviderError | None:
        """Return a normalized semantic error embedded in a decoded payload."""

        return _semantic_provider_error(
            self.spec.name,
            payload,
            self._known_secrets(),
        )

    @staticmethod
    def _resolve_request_path(path: RequestPath, lease: KeyLease | None) -> str:
        return path(lease) if callable(path) else path

    def _payload_for_lease(
        self,
        payload: Mapping[str, Any] | None,
        lease: KeyLease | None,
    ) -> Mapping[str, Any] | None:
        return payload

    def _record_provider_defer(self, error: ProviderError) -> None:
        if error.retry_after is None:
            return
        delay = min(
            max(0.0, float(error.retry_after)),
            self.router.max_cooldown_seconds,
        )
        self._provider_defer_until = max(
            self._provider_defer_until,
            monotonic() + delay,
        )
        self._provider_defer_status = error.status_code

    async def _request_json(
        self,
        method: str,
        path: RequestPath,
        *,
        payload: Mapping[str, Any] | None = None,
        auth_required: bool = True,
        extra_headers: Mapping[str, str] | None = None,
        allowed_fingerprints: frozenset[str] | None = None,
        validate_inference: bool | None = None,
    ) -> JSONResult:
        if validate_inference is None:
            validate_inference = method.upper() not in {"GET", "HEAD", "OPTIONS"}
        if validate_inference:
            self._validate_required_options()
        self._ensure_adapter_open()
        self._ensure_provider_ready()
        started = monotonic()
        traces: list[str] = []
        last_error: ProviderError | None = None
        attempts = self.router.max_attempts_per_provider
        if not auth_required:
            attempts = max(1, attempts)
        base_content: bytes | None = None
        if payload is not None:
            base_content = json_dumps(payload)

        for attempt in range(attempts):
            self._ensure_adapter_open()
            self._ensure_provider_ready()
            retry_delay: float | None = None
            lease: KeyLease | None = None
            if auth_required:
                try:
                    lease = self._acquire(allowed_fingerprints)
                except KeyPoolExhausted:
                    if last_error is not None:
                        raise last_error from None
                    raise
            credential_id = "anonymous" if lease is None else lease.fingerprint
            settled = False
            try:
                headers = self._headers(lease)
                if extra_headers:
                    headers.update(extra_headers)
                attempt_payload = self._payload_for_lease(payload, lease)
                content = (
                    base_content
                    if attempt_payload is payload
                    else (None if attempt_payload is None else json_dumps(attempt_payload))
                )
                if content is not None:
                    headers.setdefault("content-type", "application/json")
                url = self._url(self._resolve_request_path(path, lease))
                response = await self.http.request(
                    method,
                    url,
                    headers=headers,
                    content=content,
                    follow_redirects=False,
                )
            except asyncio.CancelledError:
                if lease is not None:
                    self.key_pool.report_failure(lease, kind=FailureKind.OTHER)
                    settled = True
                raise
            except httpx.TransportError:
                error = ProviderError(
                    self.spec.name,
                    "transport error",
                    retryable=True,
                )
                retry_delay = self._settle_failure(lease, error, attempt)
                settled = True
                traces.append(f"{credential_id}:transport")
                last_error = error
            else:
                if not 200 <= response.status_code < 300:
                    error = self._provider_error(response)
                    retry_delay = self._settle_failure(
                        lease,
                        error,
                        attempt,
                        response.headers,
                    )
                    settled = True
                    traces.append(f"{credential_id}:HTTP {response.status_code}")
                    if not error.retryable:
                        raise error
                    last_error = error
                    if self._defer_provider(
                        error,
                        credential_scoped=lease is not None,
                    ):
                        self._record_provider_defer(error)
                        raise error
                    if lease is None and error.status_code in {401, 402}:
                        # Retrying an anonymous endpoint cannot rotate a
                        # credential, so repeating the same rejected request
                        # only creates a tight loop.
                        raise error
                else:
                    try:
                        decoded = json_loads(response.content)
                    except (TypeError, ValueError):
                        error = ProviderError(
                            self.spec.name,
                            "provider returned invalid JSON",
                            retryable=True,
                        )
                        retry_delay = self._settle_failure(lease, error, attempt)
                        settled = True
                        traces.append(f"{credential_id}:invalid-json")
                        last_error = error
                    else:
                        semantic_error = self._payload_error(decoded)
                        if semantic_error is not None:
                            if (
                                semantic_error.retry_after is None
                                and self.router.respect_retry_after
                            ):
                                semantic_error.retry_after = parse_retry_after(response.headers)
                            retry_delay = self._settle_failure(
                                lease,
                                semantic_error,
                                attempt,
                                response.headers,
                            )
                            settled = True
                            status = (
                                f"HTTP {semantic_error.status_code}"
                                if semantic_error.status_code is not None
                                else "semantic-error"
                            )
                            traces.append(f"{credential_id}:{status}")
                            if not semantic_error.retryable:
                                raise semantic_error
                            last_error = semantic_error
                            if self._defer_provider(
                                semantic_error,
                                credential_scoped=lease is not None,
                            ):
                                self._record_provider_defer(semantic_error)
                                raise semantic_error
                            if lease is None and semantic_error.status_code in {401, 402}:
                                raise semantic_error
                        else:
                            if lease is not None:
                                self.key_pool.report_success(lease)
                                settled = True
                            return JSONResult(
                                payload=decoded,
                                credential_id=credential_id,
                                latency_seconds=monotonic() - started,
                                attempts=tuple(traces),
                            )
            finally:
                if lease is not None and not settled:
                    self.key_pool.report_failure(lease, kind=FailureKind.OTHER)

            if attempt + 1 < attempts:
                await self._backoff(
                    attempt,
                    last_error,
                    credential_scoped=lease is not None,
                    delay=retry_delay,
                )

        if last_error is not None:
            raise last_error
        raise ProviderError(self.spec.name, "request failed", retryable=False)

    async def _stream_request(
        self,
        path: RequestPath,
        payload: Mapping[str, Any],
        parser: StreamParser,
        *,
        auth_required: bool = True,
        extra_headers: Mapping[str, str] | None = None,
        model: str | None = None,
    ) -> AsyncGenerator[StreamChunk, None]:
        self._validate_required_options()
        self._ensure_adapter_open()
        self._ensure_provider_ready()
        last_error: ProviderError | None = None
        attempts = self.router.max_attempts_per_provider
        base_content = json_dumps(payload)

        for attempt in range(attempts):
            self._ensure_adapter_open()
            self._ensure_provider_ready()
            retry_delay: float | None = None
            lease: KeyLease | None = None
            if auth_required:
                try:
                    lease = self._acquire()
                except KeyPoolExhausted:
                    if last_error is not None:
                        raise last_error from None
                    raise
            response: httpx.Response | None = None
            settled = False
            emitted = 0
            interruption_cause: ProviderError | None = None
            try:
                headers = self._headers(lease)
                headers.setdefault("content-type", "application/json")
                if extra_headers:
                    headers.update(extra_headers)
                attempt_payload = self._payload_for_lease(payload, lease)
                content = (
                    base_content if attempt_payload is payload else json_dumps(attempt_payload)
                )
                url = self._url(self._resolve_request_path(path, lease))
                request = self.http.build_request(
                    "POST",
                    url,
                    headers=headers,
                    content=content,
                )
                response = await self.http.send(
                    request,
                    stream=True,
                    follow_redirects=False,
                )
                if not 200 <= response.status_code < 300:
                    provisional = ProviderError(
                        self.spec.name,
                        response.reason_phrase or "provider request failed",
                        status_code=response.status_code,
                        retryable=self._retryable_status(response.status_code),
                        retry_after=(
                            parse_retry_after(response.headers)
                            if self.router.respect_retry_after
                            else None
                        ),
                    )
                    if (
                        response.status_code not in {400, 403}
                        and self._defer_provider(
                            provisional,
                            credential_scoped=lease is not None,
                        )
                    ):
                        # Headers arrive before a streaming body. Arm the
                        # provider-wide breaker immediately so another request
                        # cannot stampede while this error body is still read.
                        # A 400/403 is intentionally deferred until the body is
                        # decoded: several APIs use those statuses for a
                        # credential-specific error that must rotate only the
                        # affected key, even when Retry-After is present.
                        self._record_provider_defer(provisional)
                    if lease is not None and (
                        response.status_code in {402, 429}
                        or self._invalid_credential_error(provisional)
                    ):
                        # These statuses have enough economic meaning in the
                        # headers alone. Apply their key/account state before
                        # reading a potentially slow error body so concurrent
                        # requests cannot reuse an invalid or exhausted quota
                        # bucket. Marking the lease settled prevents duplicate
                        # accounting after the body is decoded.
                        retry_delay = self._settle_failure(
                            lease,
                            provisional,
                            attempt,
                            response.headers,
                        )
                        settled = True
                    await response.aread()
                    error = self._provider_error(response)
                    if (
                        settled
                        and lease is not None
                        and response.status_code == 429
                    ):
                        if error.status_code == 402:
                            self.key_pool.disable(lease.fingerprint, shared=True)
                        elif self._invalid_credential_error(error):
                            self.key_pool.disable(lease.fingerprint)
                    if not settled:
                        retry_delay = self._settle_failure(
                            lease,
                            error,
                            attempt,
                            response.headers,
                        )
                        settled = True
                    if not error.retryable:
                        raise error
                    last_error = error
                    if self._defer_provider(
                        error,
                        credential_scoped=lease is not None,
                    ):
                        raise error
                    if lease is None and error.status_code in {401, 402}:
                        raise error
                else:
                    async for chunk in parser(response):
                        emitted += 1
                        yield chunk
                    if emitted == 0:
                        error = ProviderError(
                            self.spec.name,
                            "stream ended before producing any output",
                            retryable=True,
                        )
                        retry_delay = self._settle_failure(lease, error, attempt)
                        settled = True
                        last_error = error
                    else:
                        if lease is not None:
                            self.key_pool.report_success(lease)
                        settled = True
                        return
            except asyncio.CancelledError:
                if lease is not None and not settled:
                    self.key_pool.report_failure(lease, kind=FailureKind.OTHER)
                    settled = True
                raise
            except httpx.TransportError:
                if lease is not None and not settled:
                    retry_delay = self._backoff_seconds(attempt)
                    self.key_pool.report_failure(
                        lease,
                        kind=FailureKind.TRANSIENT,
                        cooldown=retry_delay,
                    )
                    settled = True
                if emitted:
                    interruption_cause = ProviderError(
                        self.spec.name,
                        "stream transport error",
                        retryable=False,
                    )
                else:
                    last_error = ProviderError(
                        self.spec.name,
                        "stream transport error",
                        retryable=True,
                    )
            except ProviderError as error:
                if lease is not None and not settled:
                    retry_delay = self._settle_failure(lease, error, attempt)
                    settled = True
                if emitted:
                    safe_message = redact(
                        str(error),
                        known_secrets=self._known_secrets(),
                    )
                    safe_code = redact(
                        error.code,
                        known_secrets=self._known_secrets(),
                    )
                    interruption_cause = ProviderError(
                        self.spec.name,
                        str(safe_message)[:400],
                        status_code=error.status_code,
                        code=None if safe_code is None else str(safe_code)[:200],
                        retryable=False,
                        retry_after=error.retry_after,
                    )
                elif not error.retryable:
                    raise
                elif self._defer_provider(
                    error,
                    credential_scoped=lease is not None,
                ):
                    self._record_provider_defer(error)
                    raise
                elif lease is None and error.status_code in {401, 402}:
                    raise
                elif not emitted:
                    last_error = error
            finally:
                if lease is not None and not settled:
                    self.key_pool.report_failure(lease, kind=FailureKind.OTHER)
                    settled = True
                if response is not None:
                    try:
                        await response.aclose()
                    except asyncio.CancelledError:
                        raise
                    except BaseException:
                        # Cleanup failures from a provider transport must not
                        # mask the primary result or expose arbitrary messages.
                        pass

            if interruption_cause is not None:
                raise StreamInterruptedError(
                    self.spec.name,
                    model or str(payload.get("model", "unknown")),
                    emitted,
                ) from interruption_cause

            if attempt + 1 < attempts:
                await self._backoff(
                    attempt,
                    last_error,
                    credential_scoped=lease is not None,
                    delay=retry_delay,
                )

        if last_error is not None:
            raise last_error
        raise ProviderError(self.spec.name, "stream request failed", retryable=False)

    def _provider_error(self, response: httpx.Response) -> ProviderError:
        status = response.status_code
        code: str | None = None
        message = response.reason_phrase or "provider request failed"
        try:
            body = json_loads(response.content)
        except (TypeError, ValueError):
            # Redact the complete decoded body before truncating below. A key
            # may straddle the old 400-character boundary.
            body = response.text
        safe_body = redact(body, known_secrets=self._known_secrets())
        if isinstance(safe_body, Mapping):
            error = safe_body.get("error", safe_body)
            if isinstance(error, Mapping):
                raw_message = error.get("message", error.get("detail", error.get("type")))
                raw_code = error.get("code", error.get("type"))
                if isinstance(raw_message, str):
                    message = raw_message
                if raw_code is not None:
                    code = str(raw_code)
            elif isinstance(error, str):
                message = error
        elif isinstance(safe_body, str) and safe_body.strip():
            message = safe_body.strip()
        message = str(redact(message, known_secrets=self._known_secrets()))[:400]
        if code is not None:
            code = str(redact(code, known_secrets=self._known_secrets()))[:200]
        semantic = _semantic_provider_error(
            self.spec.name,
            body,
            self._known_secrets(),
        )
        if (
            status in {400, 401, 402, 403, 429}
            and semantic is not None
            and semantic.status_code in {401, 402, 429}
        ):
            # Some OpenAI-compatible APIs return HTTP 429 for both a temporary
            # rate limit and exhausted credits. Preserve that economic
            # distinction so a spent account is not retried indefinitely.
            status = semantic.status_code
        return ProviderError(
            self.spec.name,
            message,
            status_code=status,
            code=code,
            retryable=self._retryable_status(status),
            retry_after=(
                parse_retry_after(response.headers) if self.router.respect_retry_after else None
            ),
        )

    @staticmethod
    def _retryable_status(status: int) -> bool:
        return status in {401, 402, 408, 409, 425, 429} or 500 <= status <= 599

    def _defer_provider(
        self,
        error: ProviderError,
        *,
        credential_scoped: bool = True,
    ) -> bool:
        """Stop this provider when it explicitly asks clients to wait."""

        return (
            error.retry_after is not None
            and not (credential_scoped and error.status_code == 402)
            and not (credential_scoped and error.status_code == 429)
            and not (credential_scoped and self._invalid_credential_error(error))
        )

    @staticmethod
    def _invalid_credential_error(error: ProviderError) -> bool:
        """Whether an error proves that only the leased credential is invalid."""

        return error.status_code == 401

    def _settle_failure(
        self,
        lease: KeyLease | None,
        error: ProviderError,
        attempt: int,
        headers: Mapping[str, str] | None = None,
    ) -> float | None:
        if lease is None:
            return None
        status = error.status_code
        retry_after: Any = error.retry_after
        if retry_after is None and headers is not None and self.router.respect_retry_after:
            retry_after = headers
        if self._invalid_credential_error(error):
            self.key_pool.report_failure(lease, status_code=401)
            return None
        elif status == 402:
            self.key_pool.report_failure(lease, kind=FailureKind.QUOTA_EXHAUSTED)
            return None
        elif status == 429:
            self.key_pool.report_failure(
                lease,
                kind=FailureKind.RATE_LIMIT,
                retry_after=retry_after,
            )
            return None
        elif status in {408, 409, 425} or (status is not None and 500 <= status <= 599):
            if retry_after is None:
                delay = self._backoff_seconds(attempt)
                self.key_pool.report_failure(
                    lease,
                    kind=FailureKind.TRANSIENT,
                    cooldown=delay,
                )
                return delay
            else:
                self.key_pool.report_failure(
                    lease,
                    kind=FailureKind.TRANSIENT,
                    retry_after=retry_after,
                )
                return None
        elif status == 403:
            # A 403 is often account/model policy, not a malformed credential.
            self.key_pool.report_failure(lease, kind=FailureKind.OTHER)
            return None
        elif error.retryable:
            delay = self._backoff_seconds(attempt)
            self.key_pool.report_failure(
                lease,
                kind=FailureKind.TRANSIENT,
                cooldown=delay,
            )
            return delay
        else:
            self.key_pool.report_failure(lease, kind=FailureKind.OTHER)
            return None

    def _known_secrets(self) -> tuple[str, ...]:
        header_secrets = tuple(value for value in self.config.headers.values() if value)
        return self.config.api_keys + header_secrets

    def _backoff_seconds(self, attempt: int) -> float:
        base = float(
            min(
                self.router.max_backoff_seconds,
                self.router.base_backoff_seconds * (2**attempt),
            )
        )
        spread = base * self.router.jitter_ratio
        if spread == 0:
            return base
        return random.uniform(
            max(0.0, base - spread),
            min(self.router.max_backoff_seconds, base + spread),
        )

    async def _backoff(
        self,
        attempt: int,
        error: ProviderError | None,
        *,
        credential_scoped: bool = True,
        delay: float | None = None,
    ) -> None:
        # Key-specific auth/quota errors can immediately move to the next key.
        if error is not None and (
            (credential_scoped and error.status_code == 402)
            or (credential_scoped and error.status_code == 429)
            or (credential_scoped and self._invalid_credential_error(error))
        ):
            return
        if delay is None:
            delay = self._backoff_seconds(attempt)
        if delay > 0:
            await asyncio.sleep(delay)
