from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from free_llm_router.config import ProviderConfig  # noqa: E402
from free_llm_router.keys import KeyPool  # noqa: E402
from free_llm_router.providers import _build_provider  # noqa: E402
from free_llm_router.providers.base import ProviderAdapter  # noqa: E402
from free_llm_router.providers.gemini import (  # noqa: E402
    _bounded_positive_int,
    _requires_default_sampling,
)
from free_llm_router.providers.ollama import _positive_int_or_none  # noqa: E402
from free_llm_router.registry import get_provider_spec  # noqa: E402


def test_provider_integer_metadata_rejects_invalid_or_pathological_values() -> None:
    enormous = "9" * 10_000

    assert ProviderAdapter._first_int({"context_length": enormous}, "context_length") is None
    assert ProviderAdapter._first_int({"context_length": -1}, "context_length") is None
    assert ProviderAdapter._first_int({"context_length": "32768"}, "context_length") == 32768
    assert _positive_int_or_none(enormous) is None
    assert _positive_int_or_none(str(2**63)) is None


def test_gemini_version_and_catalog_limits_are_bounded() -> None:
    assert _requires_default_sampling(f"gemini-{'9' * 10_000}-flash")
    assert _bounded_positive_int(10_000, default=20, maximum=100) == 100
    assert _bounded_positive_int("100", default=20, maximum=100) == 20


@pytest.mark.asyncio
async def test_gemini_catalog_requires_generate_content_capability() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "models": [
                    {"name": "models/gemini-2.5-flash"},
                    {
                        "name": "models/gemini-2.5-pro",
                        "supportedGenerationMethods": ["generateContent"],
                    },
                    {
                        "name": "models/gemini-2.5-flash-lite",
                        "supportedGenerationMethods": ["embedContent"],
                    },
                ]
            },
            request=request,
        )

    config = ProviderConfig(
        name="gemini",
        api_keys=("test-key",),
        options={"free_tier_project_confirmed": True},
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        adapter = _build_provider(
            get_provider_spec("gemini"),
            config,
            http,
            KeyPool.from_provider(config),
            _client_managed=True,
        )

        models = await adapter.list_free_models()

    assert [model.id for model in models] == ["gemini-2.5-pro"]
