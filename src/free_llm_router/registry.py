"""Versioned built-in provider registry backed by official sources."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from functools import lru_cache
from importlib.resources import files
from types import MappingProxyType
from typing import Any

from .errors import UnknownProviderError
from .types import FreeStatus, FreeTierKind


class DiscoveryPolicy(StrEnum):
    ZERO_PRICING = "zero_pricing"
    STATIC_INTERSECTION = "static_intersection"
    ACCESSIBLE_ON_PLAN = "accessible_on_plan"
    CREDIT_CATALOG = "credit_catalog"
    TRIAL_CATALOG = "trial_catalog"
    STATIC_ONLY = "static_only"
    NONE = "none"


@dataclass(frozen=True, slots=True)
class ProviderSpec:
    name: str
    display_name: str
    adapter: str
    base_url: str
    models_path: str | None
    chat_path: str
    discovery: DiscoveryPolicy
    free_kind: FreeTierKind
    free_status: FreeStatus
    default_model: str | None
    automatic: bool
    priority: int
    evidence_url: str
    verified_at: str
    evidence_expires_at: str | None = None
    note: str = ""
    static_free_models: tuple[str, ...] = ()
    required_options: tuple[str, ...] = ()
    models_auth_required: bool = True
    non_production: bool = False
    experimental: bool = False
    requires_allow_paid: bool = False

    @property
    def evidence_is_current(self) -> bool:
        """Whether dated price/quota evidence may still authorize a free call."""

        return self.evidence_expires_at is None or date.today() <= date.fromisoformat(
            self.evidence_expires_at
        )


@dataclass(frozen=True, slots=True)
class Registry:
    schema_version: int
    verified_at: str
    providers: Mapping[str, ProviderSpec]


@lru_cache(maxsize=1)
def load_registry() -> Registry:
    resource = files("free_llm_router").joinpath("data/providers.json")
    payload = json.loads(resource.read_text(encoding="utf-8"))
    schema_version = payload.get("schema_version")
    if schema_version != 1:
        raise ValueError(f"Unsupported provider registry schema {schema_version!r}")
    verified_at = _iso_date(payload["verified_at"], "registry verified_at")
    raw_providers = payload.get("providers")
    if not isinstance(raw_providers, Mapping):
        raise ValueError("Provider registry must contain a providers object")
    parsed: dict[str, ProviderSpec] = {}
    for name, raw in raw_providers.items():
        if not isinstance(name, str) or not isinstance(raw, Mapping):
            raise ValueError("Provider registry entries must be named objects")
        parsed[name] = _parse_spec(name, raw, verified_at)
    return Registry(
        schema_version=schema_version,
        verified_at=verified_at,
        providers=MappingProxyType(parsed),
    )


def get_provider_spec(name: str) -> ProviderSpec:
    normalized = name.strip().lower()
    try:
        return load_registry().providers[normalized]
    except KeyError as exc:
        raise UnknownProviderError(f"Unknown provider {name!r}") from exc


def list_provider_specs(*, include_paid: bool = False) -> tuple[ProviderSpec, ...]:
    specs: Iterable[ProviderSpec] = load_registry().providers.values()
    if not include_paid:
        specs = (spec for spec in specs if spec.free_kind is not FreeTierKind.NONE)
    return tuple(sorted(specs, key=lambda spec: (spec.priority, spec.name)))


def _parse_spec(name: str, raw: Mapping[str, Any], verified_at: str) -> ProviderSpec:
    automatic = raw.get("automatic", False)
    models_auth_required = raw.get("models_auth_required", True)
    non_production = raw.get("non_production", False)
    experimental = raw.get("experimental", False)
    requires_allow_paid = raw.get("requires_allow_paid", False)
    for label, value in (
        ("automatic", automatic),
        ("models_auth_required", models_auth_required),
        ("non_production", non_production),
        ("experimental", experimental),
        ("requires_allow_paid", requires_allow_paid),
    ):
        if not isinstance(value, bool):
            raise ValueError(f"Provider {name!r} field {label!r} must be boolean")
    expires = raw.get("evidence_expires_at")
    if expires is not None:
        expires = _iso_date(expires, f"provider {name!r} evidence_expires_at")
    return ProviderSpec(
        name=name,
        display_name=str(raw["display_name"]),
        adapter=str(raw["adapter"]),
        base_url=str(raw["base_url"]).rstrip("/"),
        models_path=raw.get("models_path"),
        chat_path=str(raw["chat_path"]),
        discovery=DiscoveryPolicy(raw["discovery"]),
        free_kind=FreeTierKind(raw["free_kind"]),
        free_status=FreeStatus(raw["free_status"]),
        default_model=raw.get("default_model"),
        automatic=automatic,
        priority=int(raw.get("priority", 100)),
        evidence_url=str(raw["evidence_url"]),
        verified_at=verified_at,
        evidence_expires_at=expires,
        note=str(raw.get("note", "")),
        static_free_models=tuple(raw.get("static_free_models", ())),
        required_options=tuple(raw.get("required_options", ())),
        models_auth_required=models_auth_required,
        non_production=non_production,
        experimental=experimental,
        requires_allow_paid=requires_allow_paid,
    )


def _iso_date(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be an ISO date")
    try:
        date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{label} must be an ISO date") from None
    return value
