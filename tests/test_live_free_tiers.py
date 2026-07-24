"""Optional live probes that vendors still expose free / zero-price catalogs.

Skipped unless ``FREE_LLM_LIVE_TESTS=1``. These are smoke checks against public
endpoints (no API keys). They cannot prove account-level free quotas remain.
"""

from __future__ import annotations

import os

import httpx
import pytest

from free_llm_router.registry import get_provider_spec

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("FREE_LLM_LIVE_TESTS") != "1",
        reason="Set FREE_LLM_LIVE_TESTS=1 to probe public free catalogs",
    ),
]


@pytest.mark.asyncio
async def test_openrouter_still_lists_zero_price_or_free_suffix_models() -> None:
    spec = get_provider_spec("openrouter")
    assert spec.models_path is not None
    url = f"{spec.base_url}{spec.models_path}"
    async with httpx.AsyncClient(timeout=30.0, trust_env=False) as http:
        response = await http.get(url)
    response.raise_for_status()
    payload = response.json()
    models = payload.get("data", payload)
    assert isinstance(models, list) and models

    freeish = []
    for item in models:
        if not isinstance(item, dict):
            continue
        model_id = str(item.get("id", ""))
        pricing = item.get("pricing") or {}
        prompt = pricing.get("prompt")
        completion = pricing.get("completion")
        zero = False
        try:
            zero = float(prompt or 1) == 0.0 and float(completion or 1) == 0.0
        except (TypeError, ValueError):
            zero = False
        if model_id.endswith(":free") or zero:
            freeish.append(model_id)
    assert freeish, "OpenRouter returned models but none look free/zero-priced"
