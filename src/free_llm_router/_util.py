"""Small internal utilities kept off the public import surface."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from email.utils import parsedate_to_datetime
from time import time
from typing import Any

_SECRET_FIELDS = re.compile(
    r"(api[-_]?key|authorization|credential|password|token|secret|cookie|session)",
    re.IGNORECASE,
)


try:  # pragma: no cover - optional acceleration
    import orjson
except ImportError:  # pragma: no cover - ordinary path in minimal installs
    orjson = None  # type: ignore[assignment]


def json_loads(value: str | bytes) -> Any:
    if orjson is not None:
        return orjson.loads(value)
    return json.loads(value, parse_constant=_reject_json_constant)


def json_dumps(value: Any) -> bytes:
    _validate_json_numbers(value)
    if orjson is not None:
        return orjson.dumps(value)
    return json.dumps(
        value,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON numeric constant {value!r}")


def _validate_json_numbers(value: Any, active: set[int] | None = None) -> None:
    """Keep accelerated and stdlib JSON behavior identical for numeric edges."""

    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, int):
        if not -(2**63) <= value <= 2**64 - 1:
            raise ValueError("JSON integer exceeds the supported 64-bit range")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("JSON numbers must be finite")
        return
    if not isinstance(value, (Mapping, list, tuple)):
        return
    if active is None:
        active = set()
    identity = id(value)
    if identity in active:
        raise ValueError("JSON payload contains a circular reference")
    active.add(identity)
    try:
        items = value.values() if isinstance(value, Mapping) else value
        for item in items:
            _validate_json_numbers(item, active)
    finally:
        active.remove(identity)


def redact(value: Any, *, known_secrets: tuple[str, ...] = ()) -> Any:
    """Recursively remove common secret fields and literal configured secrets."""

    if isinstance(value, Mapping):
        return {
            str(key): "[REDACTED]"
            if _SECRET_FIELDS.search(str(key))
            else redact(item, known_secrets=known_secrets)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact(item, known_secrets=known_secrets) for item in value]
    if isinstance(value, tuple):
        return tuple(redact(item, known_secrets=known_secrets) for item in value)
    if isinstance(value, str):
        redacted = value
        for secret in sorted(known_secrets, key=len, reverse=True):
            if secret:
                redacted = redacted.replace(secret, "[REDACTED]")
        return redacted
    return value


def parse_retry_after(
    headers: Mapping[str, str], *, now_epoch: float | None = None
) -> float | None:
    """Parse standard Retry-After and common provider reset headers into seconds."""

    lowered = {key.lower(): value for key, value in headers.items()}
    retry_after = lowered.get("retry-after")
    if retry_after:
        try:
            parsed_seconds = float(retry_after)
            if math.isfinite(parsed_seconds):
                return parsed_seconds if parsed_seconds >= 0 else None
        except ValueError:
            pass
        try:
            target = parsedate_to_datetime(retry_after).timestamp()
            return max(0.0, target - (time() if now_epoch is None else now_epoch))
        except (TypeError, ValueError, OverflowError):
            pass

    candidates = (
        "x-ratelimit-reset-requests",
        "x-ratelimit-reset-requests-day",
        "x-ratelimit-reset-tokens",
        "x-ratelimit-reset-tokens-minute",
        "ratelimit-reset",
    )
    durations: list[float] = []
    for name in candidates:
        raw = lowered.get(name)
        if not raw:
            continue
        parsed = _parse_duration(raw, now_epoch=now_epoch)
        if parsed is not None:
            durations.append(parsed)
    # Several independent buckets can be exhausted at once. Waiting for the
    # longest advertised reset avoids immediately hitting the longer quota.
    return max(durations) if durations else None


def _parse_duration(value: str, *, now_epoch: float | None) -> float | None:
    value = value.strip().lower()
    try:
        numeric = float(value)
    except ValueError:
        numeric = math.nan
    if math.isfinite(numeric):
        # Epoch values are common; short values represent durations.
        if numeric > 1_000_000_000:
            return max(0.0, numeric - (time() if now_epoch is None else now_epoch))
        return numeric if numeric >= 0 else None

    total = 0.0
    matched = False
    for amount, unit in re.findall(r"([0-9]+(?:\.[0-9]+)?)(ms|s|m|h|d)", value):
        matched = True
        multiplier = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}[unit]
        total += float(amount) * multiplier
    return total if matched else None
