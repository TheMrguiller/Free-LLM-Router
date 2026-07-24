"""Public exception hierarchy.

Exception messages intentionally contain provider and anonymous credential IDs,
never API keys or authorization headers.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


class FreeLLMError(Exception):
    """Base class for all library errors."""


class ConfigurationError(FreeLLMError):
    """The configuration is invalid or references a missing secret."""


class UnknownProviderError(FreeLLMError):
    """A provider name is not registered."""


class NoCredentialsError(FreeLLMError):
    """No usable credentials are configured for a provider."""


class NoFreeModelsError(FreeLLMError):
    """No verified free-tier model satisfies the request."""


class ClientClosedError(FreeLLMError):
    """An operation was attempted after closing the client."""


class StreamInterruptedError(FreeLLMError):
    """A stream failed after at least one chunk was delivered."""

    def __init__(self, provider: str, model: str, chunks_delivered: int) -> None:
        self.provider = provider
        self.model = model
        self.chunks_delivered = chunks_delivered
        super().__init__(
            f"Stream from {provider}:{model} stopped after {chunks_delivered} chunk(s); "
            "it was not retried to avoid duplicated output"
        )


class KeyPoolExhausted(NoCredentialsError):
    """Every credential is invalid, busy, or cooling down."""

    def __init__(self, provider: str, retry_after: float | None = None) -> None:
        self.provider = provider
        self.retry_after = retry_after
        suffix = ""
        if retry_after is not None:
            suffix = f"; next credential may be ready in {max(0.0, retry_after):.3f}s"
        super().__init__(f"No credential is currently available for {provider}{suffix}")


class ProviderError(FreeLLMError):
    """Normalized provider or transport failure."""

    def __init__(
        self,
        provider: str,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        retryable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        self.provider = provider
        self.status_code = status_code
        self.code = code
        self.retryable = retryable
        self.retry_after = retry_after
        status = f" HTTP {status_code}" if status_code is not None else ""
        error_code = f" ({code})" if code else ""
        super().__init__(f"{provider}{status}{error_code}: {message}")


@dataclass(frozen=True, slots=True)
class FailedAttempt:
    provider: str
    model: str
    error_type: str
    message: str
    status_code: int | None = None


class AllRoutesFailed(FreeLLMError):
    """All explicitly authorized provider/model routes failed."""

    def __init__(self, attempts: Iterable[FailedAttempt]) -> None:
        self.attempts = tuple(attempts)
        summary = "; ".join(
            f"{item.provider}:{item.model} -> {item.error_type}" for item in self.attempts
        )
        super().__init__(f"All LLM routes failed: {summary or 'no eligible route'}")
