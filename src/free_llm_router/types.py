"""Dependency-light public value types."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Any


class FreeTierKind(StrEnum):
    """How a provider makes inference available without payment."""

    ALWAYS_FREE_MODELS = "always_free_models"
    RECURRING_QUOTA = "recurring_quota"
    MONTHLY_CREDIT = "monthly_credit"
    TRIAL_CREDIT = "trial_credit"
    LOCAL = "local"
    NONE = "none"
    UNKNOWN = "unknown"


class FreeStatus(StrEnum):
    """Confidence that a concrete model can consume free allowance."""

    VERIFIED_FREE = "verified_free"
    PLAN_INCLUDED = "plan_included"
    CREDIT_COVERED = "credit_covered"
    TRIAL_ONLY = "trial_only"
    PAID = "paid"
    UNKNOWN = "unknown"


class DiscoverySource(StrEnum):
    PROVIDER_API = "provider_api"
    PROVIDER_PRICING = "provider_pricing"
    OFFICIAL_REGISTRY = "official_registry"
    USER_OVERRIDE = "user_override"


@dataclass(frozen=True, slots=True)
class FreeTierInfo:
    status: FreeStatus
    kind: FreeTierKind
    source: DiscoverySource
    evidence_url: str
    verified_at: str
    expires_at: str | None = None
    note: str = ""

    @property
    def evidence_is_current(self) -> bool:
        if self.expires_at is None:
            return True
        try:
            return date.today() <= date.fromisoformat(self.expires_at)
        except ValueError:
            return False

    @property
    def is_usable_without_payment(self) -> bool:
        return self.evidence_is_current and self.status in {
            FreeStatus.VERIFIED_FREE,
            FreeStatus.PLAN_INCLUDED,
            FreeStatus.CREDIT_COVERED,
            FreeStatus.TRIAL_ONLY,
        }


@dataclass(frozen=True, slots=True)
class ModelInfo:
    provider: str
    id: str
    name: str
    free_tier: FreeTierInfo
    context_window: int | None = None
    max_output_tokens: int | None = None
    capabilities: frozenset[str] = field(default_factory=frozenset)
    owned_by: str | None = None
    raw: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}), repr=False, compare=False
    )

    @property
    def ref(self) -> str:
        return f"{self.provider}:{self.id}"


@dataclass(frozen=True, slots=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class RouteTarget:
    provider: str
    model: str

    @classmethod
    def parse(cls, value: str) -> RouteTarget:
        provider, separator, model = value.partition(":")
        if not separator or not provider or not model:
            raise ValueError(f"Model route must use 'provider:model', received {value!r}")
        if provider == "auto":
            raise ValueError("auto routes are policies, not concrete RouteTarget values")
        return cls(provider=provider, model=model)

    @property
    def ref(self) -> str:
        return f"{self.provider}:{self.model}"


@dataclass(frozen=True, slots=True)
class ChatResponse:
    provider: str
    model: str
    text: str
    finish_reason: str | None
    usage: Usage
    latency_seconds: float
    credential_id: str
    raw: Mapping[str, Any] = field(repr=False, compare=False)
    attempts: tuple[str, ...] = ()
    tool_calls: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class StreamChunk:
    provider: str
    model: str
    delta: str
    finish_reason: str | None = None
    usage: Usage | None = None
    raw: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({}), repr=False, compare=False
    )
    tool_calls: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class ChatRequest:
    model: str
    messages: tuple[Mapping[str, Any], ...]
    temperature: float | None = None
    max_tokens: int | None = None
    top_p: float | None = None
    stop: str | Sequence[str] | None = None
    tools: tuple[Mapping[str, Any], ...] = ()
    tool_choice: str | Mapping[str, Any] | None = None
    response_format: Mapping[str, Any] | None = None
    provider_options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ProviderHealth:
    name: str
    configured_keys: int
    ready_keys: int
    cooling_keys: int
    disabled_keys: int
    in_flight: int


def utc_now_iso() -> str:
    return datetime.now(tz=UTC).replace(microsecond=0).isoformat()
