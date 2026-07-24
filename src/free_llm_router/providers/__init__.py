"""Internal provider-adapter factory.

Provider adapters deliberately are not part of the public API: only the
high-level clients apply model-catalog and paid-use authorization policy.
"""

from __future__ import annotations

import httpx

from ..config import ProviderConfig, RouterConfig
from ..errors import ConfigurationError
from ..keys import KeyPool
from ..registry import ProviderSpec
from .base import ProviderAdapter
from .cloudflare import CloudflareAdapter
from .gemini import GeminiAdapter
from .ibm import IBMAdapter
from .ollama import OllamaAdapter
from .openai import (
    AI21Adapter,
    CohereAdapter,
    FireworksAdapter,
    LLM7Adapter,
    MistralAdapter,
    ModelScopeAdapter,
    NvidiaAdapter,
    OpenAIAdapter,
    OpenRouterAdapter,
    VercelAdapter,
)


def _build_provider(
    spec: ProviderSpec,
    config: ProviderConfig,
    http: httpx.AsyncClient,
    key_pool: KeyPool,
    *,
    router: RouterConfig | None = None,
    _client_managed: bool = False,
) -> ProviderAdapter:
    """Build the internal adapter named by a registry spec.

    ``http`` is intentionally injected: one shared :class:`httpx.AsyncClient`
    gives every provider persistent HTTP/2-capable connection pooling.
    """

    provider_adapters: dict[str, type[ProviderAdapter]] = {
        "ai21": AI21Adapter,
        "cohere": CohereAdapter,
        "fireworks": FireworksAdapter,
        "mistral": MistralAdapter,
        "nvidia": NvidiaAdapter,
        "openrouter": OpenRouterAdapter,
        "vercel": VercelAdapter,
    }
    adapters: dict[str, type[ProviderAdapter]] = {
        "openai": OpenAIAdapter,
        "gemini": GeminiAdapter,
        "cloudflare": CloudflareAdapter,
        "ollama": OllamaAdapter,
        "modelscope": ModelScopeAdapter,
        "llm7": LLM7Adapter,
        "ibm": IBMAdapter,
    }
    try:
        adapter = provider_adapters.get(spec.name)
        if adapter is None:
            adapter = adapters[spec.adapter]
    except KeyError:
        raise ConfigurationError(
            f"Provider {spec.name!r} uses unsupported adapter {spec.adapter!r}"
        ) from None
    return adapter(
        spec,
        config,
        http,
        key_pool,
        router=router,
        _client_managed=_client_managed,
    )


__all__: list[str] = []
