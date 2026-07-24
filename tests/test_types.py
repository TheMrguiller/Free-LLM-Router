from __future__ import annotations

import sys
from pathlib import Path
from types import MappingProxyType

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from free_llm_router.types import (  # noqa: E402
    ChatResponse,
    DiscoverySource,
    FreeStatus,
    FreeTierInfo,
    FreeTierKind,
    StreamChunk,
    Usage,
)


@pytest.mark.parametrize(
    ("expires_at", "usable"),
    [
        (None, True),
        ("2999-01-01", True),
        ("2000-01-01", False),
        ("not-a-date", False),
    ],
)
def test_free_tier_usability_includes_evidence_expiry(
    expires_at: str | None,
    usable: bool,
) -> None:
    info = FreeTierInfo(
        status=FreeStatus.VERIFIED_FREE,
        kind=FreeTierKind.RECURRING_QUOTA,
        source=DiscoverySource.OFFICIAL_REGISTRY,
        evidence_url="https://example.test/evidence",
        verified_at="2026-07-23",
        expires_at=expires_at,
    )

    assert info.is_usable_without_payment is usable


def test_paid_status_is_never_usable_without_payment() -> None:
    info = FreeTierInfo(
        status=FreeStatus.PAID,
        kind=FreeTierKind.NONE,
        source=DiscoverySource.OFFICIAL_REGISTRY,
        evidence_url="https://example.test/pricing",
        verified_at="2026-07-23",
    )

    assert not info.is_usable_without_payment


def test_tool_calls_extension_preserves_existing_positional_field_order() -> None:
    raw = MappingProxyType({"native": True})
    response = ChatResponse(
        "provider",
        "model",
        "text",
        "stop",
        Usage(total_tokens=1),
        0.1,
        "credential",
        raw,
        ("provider:model",),
    )
    chunk = StreamChunk(
        "provider",
        "model",
        "delta",
        "stop",
        Usage(total_tokens=1),
        raw,
    )

    assert response.attempts == ("provider:model",)
    assert response.tool_calls == ()
    assert chunk.raw is raw
    assert chunk.tool_calls == ()
