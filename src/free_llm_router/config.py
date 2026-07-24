"""Configuration loading for :mod:`free_llm_router`.

The module deliberately depends only on the Python standard library.  API keys
are kept as plain strings at the boundary where an HTTP client needs them, but
all dataclass representations and all errors emitted here redact their values.
"""

from __future__ import annotations

import json
import math
import os
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeAlias

from .errors import ConfigurationError

PathLike: TypeAlias = str | os.PathLike[str]
_EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})
_HTTP_HEADER_NAME = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_RESERVED_HTTP_HEADERS = frozenset(
    {
        "connection",
        "content-length",
        "host",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)


def _has_unsafe_control(value: str) -> bool:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return True
    return any(ord(character) < 0x20 or ord(character) == 0x7F for character in value)


def _is_safe_http_header_value(value: str) -> bool:
    """Match the ASCII encoding used by httpx for string header values."""

    try:
        value.encode("ascii")
    except UnicodeEncodeError:
        return False
    return not _has_unsafe_control(value)


class ConfigError(ConfigurationError, ValueError):
    """Raised for an invalid configuration without echoing secret values."""


def _frozen(value: Any) -> Any:
    """Recursively make configuration extension values immutable."""

    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _frozen(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_frozen(item) for item in value)
    if isinstance(value, set):
        return frozenset(_frozen(item) for item in value)
    return value


def _positive_number(value: Any, label: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{label} must be a number")
    number = float(value)
    if not math.isfinite(number) or number < 0 or (number == 0 and not allow_zero):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ConfigError(f"{label} must be {qualifier}")
    return number


def _positive_integer(value: Any, label: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{label} must be an integer")
    if value < 0 or (value == 0 and not allow_zero):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ConfigError(f"{label} must be {qualifier}")
    return value


def _boolean(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{label} must be a boolean")
    return value


@dataclass(frozen=True, slots=True)
class RouterConfig:
    """Retry and key-selection policy shared by provider adapters."""

    strategy: str = "round_robin"
    max_attempts_per_request: int = 8
    max_attempts_per_provider: int = 3
    default_cooldown_seconds: float = 60.0
    max_cooldown_seconds: float = 86_400.0
    base_backoff_seconds: float = 0.25
    max_backoff_seconds: float = 8.0
    jitter_ratio: float = 0.2
    respect_retry_after: bool = True
    extra: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING, repr=False)

    def __post_init__(self) -> None:
        strategy = self.strategy.strip().lower().replace("-", "_")
        if strategy not in {"round_robin", "least_loaded"}:
            raise ConfigError("router.strategy must be 'round_robin' or 'least_loaded'")
        object.__setattr__(self, "strategy", strategy)
        object.__setattr__(
            self,
            "max_attempts_per_request",
            _positive_integer(self.max_attempts_per_request, "router.max_attempts_per_request"),
        )
        object.__setattr__(
            self,
            "max_attempts_per_provider",
            _positive_integer(self.max_attempts_per_provider, "router.max_attempts_per_provider"),
        )
        for name in (
            "default_cooldown_seconds",
            "max_cooldown_seconds",
            "base_backoff_seconds",
            "max_backoff_seconds",
        ):
            object.__setattr__(
                self,
                name,
                _positive_number(getattr(self, name), f"router.{name}", allow_zero=True),
            )
        jitter = _positive_number(self.jitter_ratio, "router.jitter_ratio", allow_zero=True)
        if jitter > 1:
            raise ConfigError("router.jitter_ratio must be between 0 and 1")
        object.__setattr__(self, "jitter_ratio", jitter)
        object.__setattr__(
            self,
            "respect_retry_after",
            _boolean(self.respect_retry_after, "router.respect_retry_after"),
        )
        if self.max_backoff_seconds < self.base_backoff_seconds:
            raise ConfigError("router.max_backoff_seconds must not be below base_backoff_seconds")
        if self.max_cooldown_seconds < self.default_cooldown_seconds:
            raise ConfigError(
                "router.max_cooldown_seconds must not be below default_cooldown_seconds"
            )
        object.__setattr__(self, "extra", _frozen(self.extra))


@dataclass(frozen=True, slots=True)
class TransportConfig:
    """HTTP transport limits; adapters may map these onto their HTTP client."""

    request_timeout_seconds: float = 60.0
    connect_timeout_seconds: float = 10.0
    read_timeout_seconds: float = 60.0
    write_timeout_seconds: float = 30.0
    pool_timeout_seconds: float = 10.0
    max_connections: int = 100
    max_keepalive_connections: int = 20
    keepalive_expiry_seconds: float = 30.0
    http2: bool = True
    verify_tls: bool = True
    proxy: str | None = field(default=None, repr=False)
    user_agent: str = "free-llm-router"
    extra: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING, repr=False)

    def __post_init__(self) -> None:
        for name in (
            "request_timeout_seconds",
            "connect_timeout_seconds",
            "read_timeout_seconds",
            "write_timeout_seconds",
            "pool_timeout_seconds",
            "keepalive_expiry_seconds",
        ):
            object.__setattr__(
                self,
                name,
                _positive_number(getattr(self, name), f"transport.{name}", allow_zero=True),
            )
        object.__setattr__(
            self,
            "max_connections",
            _positive_integer(self.max_connections, "transport.max_connections"),
        )
        object.__setattr__(
            self,
            "max_keepalive_connections",
            _positive_integer(
                self.max_keepalive_connections,
                "transport.max_keepalive_connections",
                allow_zero=True,
            ),
        )
        if self.max_keepalive_connections > self.max_connections:
            raise ConfigError("transport.max_keepalive_connections must not exceed max_connections")
        object.__setattr__(self, "http2", _boolean(self.http2, "transport.http2"))
        object.__setattr__(self, "verify_tls", _boolean(self.verify_tls, "transport.verify_tls"))
        if self.proxy is not None and not isinstance(self.proxy, str):
            raise ConfigError("transport.proxy must be a string or null")
        if self.proxy is not None and (not self.proxy.strip() or _has_unsafe_control(self.proxy)):
            raise ConfigError("transport.proxy is invalid")
        if self.proxy is not None:
            object.__setattr__(self, "proxy", self.proxy.strip())
        if not isinstance(self.user_agent, str) or not self.user_agent.strip():
            raise ConfigError("transport.user_agent must be a non-empty string")
        if not _is_safe_http_header_value(self.user_agent):
            raise ConfigError("transport.user_agent contains invalid characters")
        object.__setattr__(self, "user_agent", self.user_agent.strip())
        object.__setattr__(self, "extra", _frozen(self.extra))


@dataclass(frozen=True, slots=True, repr=False)
class ProviderCredential:
    """One API key plus account-scoped routing metadata."""

    api_key: str = field(repr=False)
    quota_group: str | None = None
    options: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.api_key, str) or not self.api_key.strip():
            raise ConfigError("credential api_key must be a non-empty string")
        api_key = self.api_key.strip()
        if not _is_safe_http_header_value(api_key):
            raise ConfigError("credential contains an invalid API key")
        object.__setattr__(self, "api_key", api_key)
        if self.quota_group is not None and (
            not isinstance(self.quota_group, str)
            or not self.quota_group.strip()
            or _has_unsafe_control(self.quota_group)
        ):
            raise ConfigError("credential quota_group must be a non-empty string or null")
        if self.quota_group is not None:
            object.__setattr__(self, "quota_group", self.quota_group.strip())
        if not isinstance(self.options, Mapping):
            raise ConfigError("credential options must be an object")
        for name in self.options:
            if not isinstance(name, str) or not name or _has_unsafe_control(name):
                raise ConfigError("credential option names must be non-empty safe strings")
        object.__setattr__(self, "options", _frozen(self.options))

    @property
    def fingerprint(self) -> str:
        # Import lazily to keep configuration independent of key-pool internals
        # during module initialization.
        from .keys import fingerprint_key

        return fingerprint_key(self.api_key)

    def __repr__(self) -> str:
        return (
            f"ProviderCredential(fingerprint={self.fingerprint!r}, "
            f"quota_group={self.quota_group!r}, "
            f"options=<{len(self.options)} configured>)"
        )


@dataclass(frozen=True, slots=True, repr=False)
class ProviderConfig:
    """Resolved configuration for one provider.

    ``api_keys`` contains fully resolved values.  ``api_key_files`` contains the
    absolute files that contributed values, which is useful for diagnostics and
    config reloaders.  Neither is included in the representation.
    """

    name: str
    api_keys: tuple[str, ...] = field(default=(), repr=False)
    credentials: tuple[ProviderCredential, ...] = field(default=(), repr=False)
    api_key_files: tuple[Path, ...] = field(default=(), repr=False)
    enabled: bool = True
    base_url: str | None = field(default=None, repr=False)
    default_model: str | None = None
    model_cache_ttl_seconds: float = 300.0
    quota_group: str | None = None
    headers: Mapping[str, str] = field(default_factory=lambda: _EMPTY_MAPPING, repr=False)
    options: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING, repr=False)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or not self.name.strip()
            or _has_unsafe_control(self.name)
        ):
            raise ConfigError("provider name must be a non-empty string")
        object.__setattr__(self, "name", self.name.strip().lower())
        if isinstance(self.api_keys, str):
            raise ConfigError(f"provider {self.name!r} api_keys must be a sequence")
        clean_keys: list[str] = []
        seen: set[str] = set()
        for key in self.api_keys:
            if not isinstance(key, str) or not key.strip():
                raise ConfigError(f"provider {self.name!r} contains an invalid API key")
            key = key.strip()
            if not _is_safe_http_header_value(key):
                raise ConfigError(f"provider {self.name!r} contains an invalid API key")
            if key not in seen:
                clean_keys.append(key)
                seen.add(key)
        object.__setattr__(self, "api_keys", tuple(clean_keys))
        if isinstance(self.api_key_files, (str, bytes)):
            raise ConfigError(f"provider {self.name!r} api_key_files must be a sequence")
        object.__setattr__(self, "api_key_files", tuple(Path(path) for path in self.api_key_files))
        object.__setattr__(
            self,
            "enabled",
            _boolean(self.enabled, f"provider {self.name!r} enabled"),
        )
        if self.base_url is not None and not isinstance(self.base_url, str):
            raise ConfigError(f"provider {self.name!r} base_url must be a string or null")
        if self.base_url is not None and (
            not self.base_url.strip() or _has_unsafe_control(self.base_url)
        ):
            raise ConfigError(f"provider {self.name!r} base_url is invalid")
        if self.base_url is not None:
            object.__setattr__(self, "base_url", self.base_url.strip())
        if self.default_model is not None and (
            not isinstance(self.default_model, str)
            or not self.default_model.strip()
            or _has_unsafe_control(self.default_model)
        ):
            raise ConfigError(
                f"provider {self.name!r} default_model must be a non-empty string or null"
            )
        if self.default_model is not None:
            object.__setattr__(self, "default_model", self.default_model.strip())
        object.__setattr__(
            self,
            "model_cache_ttl_seconds",
            _positive_number(
                self.model_cache_ttl_seconds,
                f"provider {self.name!r} model_cache_ttl_seconds",
                allow_zero=True,
            ),
        )
        if self.quota_group is not None and (
            not isinstance(self.quota_group, str)
            or not self.quota_group.strip()
            or _has_unsafe_control(self.quota_group)
        ):
            raise ConfigError(
                f"provider {self.name!r} quota_group must be a non-empty string or null"
            )
        if self.quota_group is not None:
            object.__setattr__(self, "quota_group", self.quota_group.strip())
        if isinstance(self.credentials, (str, bytes)):
            raise ConfigError(f"provider {self.name!r} credentials must be a sequence")
        merged: list[ProviderCredential] = [
            ProviderCredential(key, self.quota_group) for key in clean_keys
        ]
        positions = {credential.api_key: index for index, credential in enumerate(merged)}
        explicit_keys: set[str] = set()
        for credential in self.credentials:
            if not isinstance(credential, ProviderCredential):
                raise ConfigError(
                    f"provider {self.name!r} credentials must contain ProviderCredential values"
                )
            effective = ProviderCredential(
                credential.api_key,
                credential.quota_group if credential.quota_group is not None else self.quota_group,
                credential.options,
            )
            existing_position = positions.get(effective.api_key)
            if effective.api_key in explicit_keys:
                existing = merged[existing_position] if existing_position is not None else None
                if existing != effective:
                    raise ConfigError(
                        f"provider {self.name!r} contains conflicting credential metadata"
                    )
                continue
            explicit_keys.add(effective.api_key)
            if existing_position is None:
                positions[effective.api_key] = len(merged)
                merged.append(effective)
            else:
                merged[existing_position] = effective
        object.__setattr__(self, "credentials", tuple(merged))
        object.__setattr__(
            self,
            "api_keys",
            tuple(credential.api_key for credential in merged),
        )
        headers: dict[str, str] = {}
        if not isinstance(self.headers, Mapping):
            raise ConfigError(f"provider {self.name!r} headers must be an object")
        normalized_headers: set[str] = set()
        for header, value in self.headers.items():
            if not isinstance(header, str) or not isinstance(value, str):
                raise ConfigError(f"provider {self.name!r} headers must contain strings")
            normalized = header.lower()
            if (
                not _HTTP_HEADER_NAME.fullmatch(header)
                or not _is_safe_http_header_value(value)
                or normalized in normalized_headers
                or normalized in _RESERVED_HTTP_HEADERS
            ):
                raise ConfigError(f"provider {self.name!r} contains an invalid HTTP header")
            normalized_headers.add(normalized)
            headers[header] = value
        object.__setattr__(self, "headers", MappingProxyType(headers))
        if not isinstance(self.options, Mapping):
            raise ConfigError(f"provider {self.name!r} options must be an object")
        if "automatic" in self.options and not isinstance(self.options["automatic"], bool):
            raise ConfigError(f"provider {self.name!r} options.automatic must be a boolean")
        object.__setattr__(self, "options", _frozen(self.options))

    @property
    def has_api_keys(self) -> bool:
        return bool(self.api_keys)

    def __repr__(self) -> str:
        return (
            f"ProviderConfig(name={self.name!r}, enabled={self.enabled!r}, "
            f"api_keys=<{len(self.api_keys)} configured>, "
            f"default_model={self.default_model!r})"
        )


@dataclass(frozen=True, slots=True, repr=False)
class FreeLLMConfig:
    """Top-level immutable configuration."""

    providers: Mapping[str, ProviderConfig]
    router: RouterConfig = field(default_factory=RouterConfig)
    transport: TransportConfig = field(default_factory=TransportConfig)
    source: Path | None = None
    extra: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.providers, Mapping):
            raise ConfigError("providers must be an object")
        providers: dict[str, ProviderConfig] = {}
        for raw_name, provider in self.providers.items():
            name = str(raw_name).strip().lower()
            if not name:
                raise ConfigError("provider names must be non-empty")
            if not isinstance(provider, ProviderConfig):
                raise ConfigError(f"provider {name!r} was not resolved")
            if provider.name != name:
                raise ConfigError(f"provider mapping name {name!r} does not match its config")
            providers[name] = provider
        object.__setattr__(self, "providers", MappingProxyType(providers))
        if self.source is not None:
            object.__setattr__(self, "source", Path(self.source))
        object.__setattr__(self, "extra", _frozen(self.extra))

    def provider(self, name: str) -> ProviderConfig:
        """Return one provider, raising a secret-safe error if it is unknown."""

        normalized = name.strip().lower()
        try:
            return self.providers[normalized]
        except KeyError:
            raise ConfigError(f"unknown provider {normalized!r}") from None

    @property
    def enabled_providers(self) -> tuple[ProviderConfig, ...]:
        return tuple(provider for provider in self.providers.values() if provider.enabled)

    @classmethod
    def load(
        cls,
        path: PathLike,
        *,
        environ: Mapping[str, str] | None = None,
    ) -> FreeLLMConfig:
        return load_config(path, environ=environ)

    def __repr__(self) -> str:
        names = ", ".join(repr(name) for name in self.providers)
        return f"FreeLLMConfig(providers=[{names}], source={self.source!r})"


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigError(f"{label} must be an object")
    return value


def _router_config(raw: Any) -> RouterConfig:
    values = dict(_mapping(raw, "router"))
    aliases = {
        "max_attempts": "max_attempts_per_request",
        "provider_max_attempts": "max_attempts_per_provider",
        "cooldown_seconds": "default_cooldown_seconds",
        "backoff_seconds": "base_backoff_seconds",
    }
    for alias, canonical in aliases.items():
        if alias in values and canonical not in values:
            values[canonical] = values.pop(alias)
    known = {
        "strategy",
        "max_attempts_per_request",
        "max_attempts_per_provider",
        "default_cooldown_seconds",
        "max_cooldown_seconds",
        "base_backoff_seconds",
        "max_backoff_seconds",
        "jitter_ratio",
        "respect_retry_after",
    }
    kwargs = {name: values.pop(name) for name in tuple(values) if name in known}
    kwargs["extra"] = values
    return RouterConfig(**kwargs)


def _transport_config(raw: Any) -> TransportConfig:
    values = dict(_mapping(raw, "transport"))
    aliases = {
        "timeout": "request_timeout_seconds",
        "timeout_seconds": "request_timeout_seconds",
        "connect_timeout": "connect_timeout_seconds",
        "read_timeout": "read_timeout_seconds",
        "write_timeout": "write_timeout_seconds",
        "pool_timeout": "pool_timeout_seconds",
        "keepalive_expiry": "keepalive_expiry_seconds",
        "verify_ssl": "verify_tls",
    }
    for alias, canonical in aliases.items():
        if alias in values and canonical not in values:
            values[canonical] = values.pop(alias)
    known = {
        "request_timeout_seconds",
        "connect_timeout_seconds",
        "read_timeout_seconds",
        "write_timeout_seconds",
        "pool_timeout_seconds",
        "max_connections",
        "max_keepalive_connections",
        "keepalive_expiry_seconds",
        "http2",
        "verify_tls",
        "proxy",
        "user_agent",
    }
    kwargs = {name: values.pop(name) for name in tuple(values) if name in known}
    kwargs["extra"] = values
    return TransportConfig(**kwargs)


def _string_sequence(value: Any, label: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, Sequence) or isinstance(value, (bytes, bytearray)):
        raise ConfigError(f"{label} must be a string or array of strings")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ConfigError(f"{label} must contain only strings")
        result.append(item)
    return tuple(result)


def _external_key_list(value: str, source_label: str) -> tuple[str, ...]:
    """Parse a JSON string/array or a comma, semicolon, or whitespace list."""

    stripped = value.strip()
    if not stripped:
        return ()
    if stripped[0] in '[{"':
        try:
            parsed = json.loads(stripped)
        except (json.JSONDecodeError, TypeError):
            raise ConfigError(f"{source_label} does not contain a valid API key list") from None
        if isinstance(parsed, Mapping):
            parsed = parsed.get("api_keys", parsed.get("keys"))
        if isinstance(parsed, str):
            return (parsed,)
        if not isinstance(parsed, list) or any(not isinstance(item, str) for item in parsed):
            raise ConfigError(f"{source_label} must contain a JSON string or array of strings")
        return tuple(parsed)
    return tuple(part for part in re.split(r"[\s,;]+", stripped) if part)


def _resolve_key_token(
    token: str,
    *,
    environ: Mapping[str, str],
    source_label: str,
    env_stack: frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    token = token.strip()
    if not token:
        return ()
    if not token.lower().startswith("env:"):
        return (token,)
    variable = token[4:].strip()
    if not variable:
        raise ConfigError(f"{source_label} contains an empty environment reference")
    if variable in env_stack:
        raise ConfigError(f"cyclic API key environment reference involving {variable!r}")
    if variable not in environ:
        raise ConfigError(f"required API key environment variable {variable!r} is not set")
    values = _external_key_list(environ[variable], f"environment variable {variable!r}")
    resolved: list[str] = []
    next_stack = env_stack | {variable}
    for value in values:
        resolved.extend(
            _resolve_key_token(
                value,
                environ=environ,
                source_label=f"environment variable {variable!r}",
                env_stack=next_stack,
            )
        )
    return tuple(resolved)


def _read_key_file(path: Path, *, environ: Mapping[str, str]) -> tuple[str, ...]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        raise ConfigError(f"could not read API key file {path.name!r}") from None
    source = f"API key file {path.name!r}"
    if path.suffix.lower() == ".json":
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            raise ConfigError(f"{source} is not valid JSON") from None
        if isinstance(parsed, Mapping):
            parsed = parsed.get("api_keys", parsed.get("keys"))
        values = _string_sequence(parsed, source)
    else:
        # Whole-line comments are supported; inline '#' remains part of a key.
        content = "\n".join(
            line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")
        )
        values = _external_key_list(content, source)
    result: list[str] = []
    for value in values:
        result.extend(_resolve_key_token(value, environ=environ, source_label=source))
    return tuple(result)


def _provider_environment_name(provider_name: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", provider_name).strip("_").upper()
    return f"FREE_LLM_{normalized}_API_KEYS"


def _provider_config(
    name: str,
    raw: Any,
    *,
    base_dir: Path,
    environ: Mapping[str, str],
) -> ProviderConfig:
    values = dict(_mapping(raw, f"provider {name!r}"))
    enabled = values.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ConfigError(f"provider {name!r} enabled must be a boolean")
    key_tokens = _string_sequence(values.pop("api_keys", ()), f"provider {name!r} api_keys")
    raw_credentials = values.pop("credentials", ())
    if not isinstance(raw_credentials, Sequence) or isinstance(
        raw_credentials, (str, bytes, bytearray)
    ):
        raise ConfigError(f"provider {name!r} credentials must be an array of objects")
    file_tokens = _string_sequence(
        values.pop("api_key_files", ()), f"provider {name!r} api_key_files"
    )
    resolved: list[str] = []
    credentials: list[ProviderCredential] = []
    files: list[Path] = []
    if enabled:
        for token in key_tokens:
            resolved.extend(
                _resolve_key_token(
                    token,
                    environ=environ,
                    source_label=f"provider {name!r} api_keys",
                )
            )
        for file_token in file_tokens:
            file_path = Path(file_token).expanduser()
            if not file_path.is_absolute():
                file_path = base_dir / file_path
            file_path = file_path.resolve()
            files.append(file_path)
            resolved.extend(_read_key_file(file_path, environ=environ))
        provider_environment = _provider_environment_name(name)
        if provider_environment in environ:
            for token in _external_key_list(
                environ[provider_environment],
                f"environment variable {provider_environment!r}",
            ):
                resolved.extend(
                    _resolve_key_token(
                        token,
                        environ=environ,
                        source_label=f"environment variable {provider_environment!r}",
                    )
                )
        for index, raw_credential in enumerate(raw_credentials):
            label = f"provider {name!r} credentials[{index}]"
            profile = dict(_mapping(raw_credential, label))
            token = profile.pop(
                "api_key",
                profile.pop("key", profile.pop("value", None)),
            )
            if not isinstance(token, str) or not token.strip():
                raise ConfigError(f"{label}.api_key must be a non-empty string")
            quota_group = profile.pop("quota_group", None)
            explicit_options = profile.pop("options", {})
            if not isinstance(explicit_options, Mapping):
                raise ConfigError(f"{label}.options must be an object")
            profile_options = dict(explicit_options)
            profile_options.update(profile)
            for api_key in _resolve_key_token(
                token,
                environ=environ,
                source_label=f"{label}.api_key",
            ):
                credentials.append(
                    ProviderCredential(
                        api_key=api_key,
                        quota_group=quota_group,
                        options=profile_options,
                    )
                )
    deduplicated = tuple(dict.fromkeys(key.strip() for key in resolved if key.strip()))
    known = {
        "enabled",
        "base_url",
        "default_model",
        "model_cache_ttl_seconds",
        "quota_group",
        "headers",
        "options",
    }
    kwargs = {key: values.pop(key) for key in tuple(values) if key in known}
    explicit_options = kwargs.pop("options", {})
    if not isinstance(explicit_options, Mapping):
        raise ConfigError(f"provider {name!r} options must be an object")
    options = dict(explicit_options)
    options.update(values)
    return ProviderConfig(
        name=name,
        api_keys=deduplicated,
        credentials=tuple(credentials),
        api_key_files=tuple(files),
        options=options,
        **kwargs,
    )


def config_from_mapping(
    data: Mapping[str, Any],
    *,
    base_dir: PathLike | None = None,
    environ: Mapping[str, str] | None = None,
    source: PathLike | None = None,
) -> FreeLLMConfig:
    """Resolve a parsed mapping into an immutable :class:`FreeLLMConfig`."""

    if not isinstance(data, Mapping):
        raise ConfigError("configuration root must be an object")
    environment = os.environ if environ is None else environ
    root = Path.cwd() if base_dir is None else Path(base_dir)
    source_path = None if source is None else Path(source)
    values = dict(data)
    raw_providers = _mapping(values.pop("providers", {}), "providers")
    providers: dict[str, ProviderConfig] = {}
    for raw_name, raw_provider in raw_providers.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ConfigError("provider names must be non-empty strings")
        name = raw_name.strip().lower()
        if name in providers:
            raise ConfigError(f"provider {name!r} is configured more than once")
        providers[name] = _provider_config(
            name,
            raw_provider,
            base_dir=root,
            environ=environment,
        )
    router = _router_config(values.pop("router", {}))
    transport = _transport_config(values.pop("transport", {}))
    return FreeLLMConfig(
        providers=providers,
        router=router,
        transport=transport,
        source=source_path,
        extra=values,
    )


def loads_config(
    text: str,
    *,
    format: str = "toml",
    base_dir: PathLike | None = None,
    environ: Mapping[str, str] | None = None,
) -> FreeLLMConfig:
    """Load configuration text in TOML or JSON format."""

    normalized_format = format.strip().lower().lstrip(".")
    try:
        if normalized_format == "toml":
            parsed = tomllib.loads(text)
        elif normalized_format == "json":
            parsed = json.loads(text)
        else:
            raise ConfigError("configuration format must be TOML or JSON")
    except (tomllib.TOMLDecodeError, json.JSONDecodeError):
        raise ConfigError(f"invalid {normalized_format.upper()} configuration") from None
    if not isinstance(parsed, Mapping):
        raise ConfigError("configuration root must be an object")
    return config_from_mapping(parsed, base_dir=base_dir, environ=environ)


def load_config(
    path: PathLike,
    *,
    environ: Mapping[str, str] | None = None,
) -> FreeLLMConfig:
    """Load TOML/JSON, resolving key files relative to the config file."""

    config_path = Path(path).expanduser().resolve()
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError:
        raise ConfigError(f"could not read configuration file {config_path.name!r}") from None
    suffix = config_path.suffix.lower()
    if suffix == ".json":
        format_name = "json"
    elif suffix in {".toml", ".tml"}:
        format_name = "toml"
    else:
        format_name = "json" if text.lstrip().startswith("{") else "toml"
    try:
        parsed = json.loads(text) if format_name == "json" else tomllib.loads(text)
    except (tomllib.TOMLDecodeError, json.JSONDecodeError):
        raise ConfigError(
            f"invalid {format_name.upper()} configuration in {config_path.name!r}"
        ) from None
    if not isinstance(parsed, Mapping):
        raise ConfigError("configuration root must be an object")
    return config_from_mapping(
        parsed,
        base_dir=config_path.parent,
        environ=environ,
        source=config_path,
    )


DEFAULT_CONFIG_FILENAMES = ("free-llm.toml", "free-llm.json")


def resolve_config_path(
    path: PathLike | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    cwd: PathLike | None = None,
) -> Path | None:
    """Resolve ``--config``, ``FREE_LLM_CONFIG``, or a default local config file."""

    if path is not None:
        return Path(path).expanduser().resolve()
    environment = os.environ if environ is None else environ
    configured = environment.get("FREE_LLM_CONFIG")
    if configured:
        return Path(configured).expanduser().resolve()
    root = Path.cwd() if cwd is None else Path(cwd)
    for name in DEFAULT_CONFIG_FILENAMES:
        candidate = root / name
        if candidate.is_file():
            return candidate.resolve()
    return None


def load_default_config(
    path: PathLike | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    cwd: PathLike | None = None,
) -> FreeLLMConfig:
    """Load the default config path, raising a clear error when none exists."""

    resolved = resolve_config_path(path, environ=environ, cwd=cwd)
    if resolved is None:
        raise ConfigError(
            "no configuration found; pass a path, set FREE_LLM_CONFIG, "
            "or create ./free-llm.toml (try: free-llm init)"
        )
    return load_config(resolved, environ=environ)


# Short aliases make the public API pleasant while keeping descriptive class names.
Config = FreeLLMConfig
load = load_config


__all__ = [
    "Config",
    "ConfigError",
    "DEFAULT_CONFIG_FILENAMES",
    "FreeLLMConfig",
    "ProviderConfig",
    "ProviderCredential",
    "RouterConfig",
    "TransportConfig",
    "config_from_mapping",
    "load",
    "load_config",
    "load_default_config",
    "loads_config",
    "resolve_config_path",
]
