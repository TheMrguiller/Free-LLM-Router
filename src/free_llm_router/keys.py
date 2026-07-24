"""Thread-safe API-key selection, accounting, and cooldown management."""

from __future__ import annotations

import hashlib
import math
import threading
import time
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Any


class SelectionStrategy(StrEnum):
    ROUND_ROBIN = "round_robin"
    LEAST_LOADED = "least_loaded"

    @classmethod
    def parse(cls, value: SelectionStrategy | str) -> SelectionStrategy:
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ValueError("key selection strategy must be a string")
        normalized = value.strip().lower().replace("-", "_")
        try:
            return cls(normalized)
        except ValueError:
            raise ValueError(
                "key selection strategy must be 'round_robin' or 'least_loaded'"
            ) from None


class FailureKind(StrEnum):
    AUTH = "auth"
    QUOTA_EXHAUSTED = "quota_exhausted"
    RATE_LIMIT = "rate_limit"
    TRANSIENT = "transient"
    OTHER = "other"

    @classmethod
    def parse(cls, value: FailureKind | str | None) -> FailureKind | None:
        if value is None or isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ValueError("failure kind must be a string")
        normalized = value.strip().lower().replace("-", "_")
        aliases = {
            "authentication": "auth",
            "quota": "rate_limit",
            "payment_required": "quota_exhausted",
            "retryable": "transient",
        }
        normalized = aliases.get(normalized, normalized)
        try:
            return cls(normalized)
        except ValueError:
            raise ValueError("unknown failure kind") from None


def fingerprint_key(api_key: str, *, length: int = 16) -> str:
    """Return a stable, one-way identifier suitable for logs and metrics."""

    if not isinstance(api_key, str) or not api_key:
        raise ValueError("API key must be a non-empty string")
    if not isinstance(length, int) or length < 8 or length > 64:
        raise ValueError("fingerprint length must be between 8 and 64")
    try:
        encoded = api_key.encode("ascii")
    except UnicodeEncodeError:
        raise ValueError("API key must contain only valid ASCII characters") from None
    if any(byte < 0x20 or byte == 0x7F for byte in encoded):
        raise ValueError("API key contains invalid control characters")
    digest = hashlib.sha256(encoded).hexdigest()
    return f"sha256:{digest[:length]}"


# A concise alias is convenient in adapters.
key_fingerprint = fingerprint_key


def _frozen_options(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _frozen_options(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_frozen_options(item) for item in value)
    if isinstance(value, set):
        return frozenset(_frozen_options(item) for item in value)
    return value


@dataclass(frozen=True, slots=True, repr=False)
class KeySpec:
    """An input key, shared quota bucket, and secret-adjacent account context."""

    api_key: str = field(repr=False)
    quota_group: str | None = None
    options: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.api_key, str) or not self.api_key.strip():
            raise ValueError("API key must be a non-empty string")
        clean_key = self.api_key.strip()
        fingerprint_key(clean_key)
        object.__setattr__(self, "api_key", clean_key)
        if self.quota_group is not None:
            if not isinstance(self.quota_group, str) or not self.quota_group.strip():
                raise ValueError("quota_group must be a non-empty string or null")
            clean_group = self.quota_group.strip()
            try:
                clean_group.encode("utf-8")
            except UnicodeEncodeError:
                raise ValueError("quota_group contains invalid Unicode") from None
            if any(ord(character) < 0x20 or ord(character) == 0x7F for character in clean_group):
                raise ValueError("quota_group contains invalid control characters")
            object.__setattr__(self, "quota_group", clean_group)
        if not isinstance(self.options, Mapping):
            raise ValueError("key options must be an object")
        for name in self.options:
            if (
                not isinstance(name, str)
                or not name
                or any(ord(character) < 0x20 or ord(character) == 0x7F for character in name)
            ):
                raise ValueError("key option names must be non-empty safe strings")
            try:
                name.encode("utf-8")
            except UnicodeEncodeError:
                raise ValueError("key option names contain invalid Unicode") from None
        object.__setattr__(self, "options", _frozen_options(self.options))

    @property
    def key(self) -> str:
        return self.api_key

    @property
    def fingerprint(self) -> str:
        return fingerprint_key(self.api_key)

    def __repr__(self) -> str:
        return f"KeySpec(fingerprint={self.fingerprint!r}, quota_group={self.quota_group!r})"


@dataclass(frozen=True, slots=True, repr=False)
class KeyLease:
    """A checked-out key.  The API key is intentionally absent from ``repr``."""

    api_key: str = field(repr=False)
    fingerprint: str
    quota_group: str | None
    options: Mapping[str, Any] = field(repr=False, compare=False)
    acquired_at: float = field(repr=False)
    _token: int = field(repr=False, compare=False)
    _pool_token: object = field(repr=False, compare=False)

    @property
    def key(self) -> str:
        return self.api_key

    def __repr__(self) -> str:
        return f"KeyLease(fingerprint={self.fingerprint!r}, quota_group={self.quota_group!r})"


@dataclass(frozen=True, slots=True)
class KeySnapshot:
    """Secret-free observable state for one key."""

    fingerprint: str
    quota_group: str | None
    available: bool
    disabled: bool
    in_flight: int
    successes: int
    failures: int
    auth_failures: int
    rate_limits: int
    consecutive_failures: int
    cooldown_remaining: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "fingerprint": self.fingerprint,
            "quota_group": self.quota_group,
            "available": self.available,
            "disabled": self.disabled,
            "in_flight": self.in_flight,
            "successes": self.successes,
            "failures": self.failures,
            "auth_failures": self.auth_failures,
            "rate_limits": self.rate_limits,
            "consecutive_failures": self.consecutive_failures,
            "cooldown_remaining": self.cooldown_remaining,
        }


@dataclass(frozen=True, slots=True)
class PoolSnapshot:
    """Secret-free aggregate and per-key state."""

    strategy: str
    total: int
    available: int
    disabled: int
    in_flight: int
    next_available_in: float | None
    keys: tuple[KeySnapshot, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "total": self.total,
            "available": self.available,
            "disabled": self.disabled,
            "in_flight": self.in_flight,
            "next_available_in": self.next_available_in,
            "keys": [item.as_dict() for item in self.keys],
        }


class NoAvailableKeyError(RuntimeError):
    """Raised when every key is disabled, cooling down, or at its load cap."""

    def __init__(
        self,
        *,
        retry_after: float | None,
        total: int,
        disabled: int,
    ) -> None:
        message = f"no API key is currently available ({disabled}/{total} disabled)"
        if retry_after is not None:
            message += f"; retry in {retry_after:.3f}s"
        super().__init__(message)
        self.retry_after = retry_after
        self.total = total
        self.disabled = disabled


class UnknownKeyError(KeyError):
    """Raised for a key/lease not owned by a pool, without echoing its value."""

    def __init__(self) -> None:
        super().__init__("unknown API key or lease")


@dataclass(slots=True, repr=False)
class _KeyState:
    api_key: str = field(repr=False)
    fingerprint: str
    quota_group: str | None
    options: Mapping[str, Any] = field(repr=False)
    disabled: bool = False
    cooldown_until: float = 0.0
    in_flight: int = 0
    successes: int = 0
    failures: int = 0
    auth_failures: int = 0
    rate_limits: int = 0
    consecutive_failures: int = 0


def parse_retry_after(
    value: Any,
    *,
    now: float | datetime | None = None,
) -> float | None:
    """Parse Retry-After seconds or an RFC 7231 HTTP date into a delay.

    A headers mapping is accepted directly and looked up case-insensitively.
    Invalid or negative values return ``None`` rather than disrupting routing.
    """

    if isinstance(value, Mapping):
        found: Any = None
        for header, item in value.items():
            if str(header).lower() == "retry-after":
                found = item
                break
        value = found
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        delay = float(value)
        return delay if math.isfinite(delay) and delay >= 0 else None
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        delay = float(stripped)
    except ValueError:
        delay = -1.0
    if math.isfinite(delay) and delay >= 0:
        return delay
    try:
        target = parsedate_to_datetime(stripped)
    except (TypeError, ValueError, OverflowError):
        return None
    if target.tzinfo is None:
        target = target.replace(tzinfo=UTC)
    if isinstance(now, datetime):
        current = now
        if current.tzinfo is None:
            current = current.replace(tzinfo=UTC)
        current_timestamp = current.timestamp()
    elif now is None:
        current_timestamp = time.time()
    elif isinstance(now, (int, float)) and not isinstance(now, bool):
        current_timestamp = float(now)
    else:
        return None
    return max(0.0, target.timestamp() - current_timestamp)


class KeyPool:
    """Fast, thread-safe rotation over a provider's API keys.

    ``acquire`` increments in-flight load and returns a :class:`KeyLease`.
    Call exactly one of :meth:`report_success` or :meth:`report_failure` when
    the request completes.  Leases make duplicate reports idempotent.
    """

    def __init__(
        self,
        keys: Iterable[
            str
            | KeySpec
            | tuple[str, str | None]
            | tuple[str, str | None, Mapping[str, Any]]
            | Mapping[str, Any]
        ],
        *,
        strategy: SelectionStrategy | str = SelectionStrategy.ROUND_ROBIN,
        quota_groups: Mapping[str, str | None] | None = None,
        default_cooldown: float = 60.0,
        max_cooldown: float = 86_400.0,
        max_in_flight_per_key: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self._strategy = SelectionStrategy.parse(strategy)
        self._default_cooldown = self._duration(default_cooldown, "default_cooldown")
        self._max_cooldown = self._duration(max_cooldown, "max_cooldown")
        if self._max_cooldown < self._default_cooldown:
            raise ValueError("max_cooldown must not be below default_cooldown")
        if max_in_flight_per_key is not None and (
            isinstance(max_in_flight_per_key, bool)
            or not isinstance(max_in_flight_per_key, int)
            or max_in_flight_per_key <= 0
        ):
            raise ValueError("max_in_flight_per_key must be a positive integer or null")
        self._max_in_flight = max_in_flight_per_key
        if not callable(clock) or not callable(wall_clock):
            raise ValueError("clock and wall_clock must be callable")
        self._clock = clock
        self._wall_clock = wall_clock
        self._lock = threading.RLock()
        self._cursor = 0
        self._group_cooldowns: dict[str, float] = {}
        self._active_leases: dict[int, _KeyState] = {}
        self._pool_token = object()
        self._lease_counter = 0
        states: list[_KeyState] = []
        by_key: dict[str, _KeyState] = {}
        by_fingerprint: dict[str, _KeyState] = {}
        groups = {} if quota_groups is None else dict(quota_groups)
        for item in keys:
            spec = self._coerce_spec(item)
            group = groups.get(spec.api_key, spec.quota_group)
            if group is not None and (not isinstance(group, str) or not group.strip()):
                raise ValueError("quota group assignments must be non-empty strings or null")
            group = None if group is None else group.strip()
            existing = by_key.get(spec.api_key)
            if existing is not None:
                if existing.quota_group != group or existing.options != spec.options:
                    raise ValueError(
                        f"duplicate API key {existing.fingerprint} has conflicting metadata"
                    )
                continue
            fingerprint = fingerprint_key(spec.api_key)
            if fingerprint in by_fingerprint:
                raise ValueError("API key fingerprint collision")
            state = _KeyState(spec.api_key, fingerprint, group, spec.options)
            states.append(state)
            by_key[spec.api_key] = state
            by_fingerprint[fingerprint] = state
        if set(by_key).intersection(by_fingerprint):
            raise ValueError("API key values must not collide with fingerprint identifiers")
        self._states = states
        self._by_key = by_key
        self._by_fingerprint = by_fingerprint

    @staticmethod
    def _duration(value: Any, label: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{label} must be a non-negative number")
        result = float(value)
        if not math.isfinite(result) or result < 0:
            raise ValueError(f"{label} must be a non-negative number")
        return result

    @staticmethod
    def _coerce_spec(
        item: str
        | KeySpec
        | tuple[str, str | None]
        | tuple[str, str | None, Mapping[str, Any]]
        | Mapping[str, Any],
    ) -> KeySpec:
        if isinstance(item, KeySpec):
            return item
        if isinstance(item, str):
            return KeySpec(item)
        if isinstance(item, tuple) and len(item) == 2:
            return KeySpec(item[0], item[1])
        if isinstance(item, tuple) and len(item) == 3:
            return KeySpec(item[0], item[1], item[2])
        if isinstance(item, Mapping):
            value = item.get("api_key", item.get("key", item.get("value")))
            return KeySpec(value, item.get("quota_group"), item.get("options", {}))
        raise ValueError("keys must contain strings, KeySpec values, pairs, triples, or mappings")

    @classmethod
    def from_provider(
        cls,
        provider: Any,
        *,
        strategy: SelectionStrategy | str = SelectionStrategy.ROUND_ROBIN,
        **kwargs: Any,
    ) -> KeyPool:
        """Build from any ProviderConfig-like object without importing config."""

        try:
            keys = provider.api_keys
            quota_group = provider.quota_group
        except AttributeError:
            raise ValueError("provider must expose api_keys and quota_group") from None
        credentials = getattr(provider, "credentials", ())
        if credentials:
            specs = (
                KeySpec(
                    credential.api_key,
                    credential.quota_group if credential.quota_group is not None else quota_group,
                    credential.options,
                )
                for credential in credentials
            )
        else:
            specs = (KeySpec(key, quota_group) for key in keys)
        return cls(specs, strategy=strategy, **kwargs)

    @property
    def strategy(self) -> SelectionStrategy:
        return self._strategy

    @property
    def fingerprints(self) -> tuple[str, ...]:
        return tuple(state.fingerprint for state in self._states)

    def __len__(self) -> int:
        return len(self._states)

    def __repr__(self) -> str:
        with self._lock:
            disabled = sum(state.disabled for state in self._states)
            return (
                f"KeyPool(strategy={self._strategy.value!r}, keys={len(self._states)}, "
                f"disabled={disabled})"
            )

    def _cooldown_until(self, state: _KeyState) -> float:
        if state.quota_group is None:
            return state.cooldown_until
        return max(state.cooldown_until, self._group_cooldowns.get(state.quota_group, 0.0))

    def _is_available(self, state: _KeyState, now: float) -> bool:
        return (
            not state.disabled
            and self._cooldown_until(state) <= now
            and (self._max_in_flight is None or state.in_flight < self._max_in_flight)
        )

    def _choose(
        self,
        now: float,
        allowed_fingerprints: frozenset[str] | None = None,
    ) -> tuple[int, _KeyState] | None:
        size = len(self._states)
        if not size:
            return None
        if self._strategy is SelectionStrategy.ROUND_ROBIN:
            for offset in range(size):
                index = (self._cursor + offset) % size
                state = self._states[index]
                if (
                    allowed_fingerprints is not None
                    and state.fingerprint not in allowed_fingerprints
                ):
                    continue
                if self._is_available(state, now):
                    return index, state
            return None

        selected: tuple[int, _KeyState] | None = None
        selected_load: int | None = None
        for offset in range(size):
            index = (self._cursor + offset) % size
            state = self._states[index]
            if (
                allowed_fingerprints is not None
                and state.fingerprint not in allowed_fingerprints
            ):
                continue
            if not self._is_available(state, now):
                continue
            if selected_load is None or state.in_flight < selected_load:
                selected = (index, state)
                selected_load = state.in_flight
                if selected_load == 0:
                    break
        return selected

    def acquire(
        self,
        *,
        allowed_fingerprints: Collection[str] | None = None,
    ) -> KeyLease:
        """Checkout one available key according to the configured strategy."""

        allowed: frozenset[str] | None
        if allowed_fingerprints is None:
            allowed = None
        elif isinstance(allowed_fingerprints, (str, bytes)):
            raise ValueError("allowed_fingerprints must be a collection of identifiers")
        else:
            allowed = frozenset(allowed_fingerprints)
        with self._lock:
            now = float(self._clock())
            selected = self._choose(now, allowed)
            if selected is None:
                states = (
                    self._states
                    if allowed is None
                    else [
                        state
                        for state in self._states
                        if state.fingerprint in allowed
                    ]
                )
                waits = [
                    max(0.0, self._cooldown_until(state) - now)
                    for state in states
                    if not state.disabled and self._cooldown_until(state) > now
                ]
                raise NoAvailableKeyError(
                    retry_after=min(waits) if waits else None,
                    total=len(states),
                    disabled=sum(state.disabled for state in states),
                )
            index, state = selected
            self._cursor = (index + 1) % len(self._states)
            state.in_flight += 1
            self._lease_counter += 1
            token = self._lease_counter
            self._active_leases[token] = state
            return KeyLease(
                api_key=state.api_key,
                fingerprint=state.fingerprint,
                quota_group=state.quota_group,
                options=state.options,
                acquired_at=now,
                _token=token,
                _pool_token=self._pool_token,
            )

    # Familiar aliases for adapters with different vocabulary.
    checkout = acquire
    lease = acquire

    def try_acquire(self) -> KeyLease | None:
        try:
            return self.acquire()
        except NoAvailableKeyError:
            return None

    def acquire_key(self) -> str:
        """Checkout and return only the raw key; report it when the call finishes."""

        return self.acquire().api_key

    def _resolve(self, key_or_lease: KeyLease | str) -> tuple[_KeyState, int | None]:
        if isinstance(key_or_lease, KeyLease):
            if key_or_lease._pool_token is not self._pool_token:
                raise UnknownKeyError()
            state = self._active_leases.get(key_or_lease._token)
            if state is None:
                raise UnknownKeyError()
            if state.fingerprint != key_or_lease.fingerprint:
                raise UnknownKeyError()
            return state, key_or_lease._token
        if not isinstance(key_or_lease, str):
            raise UnknownKeyError()
        # Exact raw-key matching must win over the public fingerprint namespace;
        # construction rejects the otherwise ambiguous collision case.
        state = self._by_key.get(key_or_lease)
        if state is None:
            state = self._by_fingerprint.get(key_or_lease)
            if state is None:
                raise UnknownKeyError()
        token = next(
            (token for token, leased_state in self._active_leases.items() if leased_state is state),
            None,
        )
        return state, token

    def _settle(self, state: _KeyState, token: int | None) -> None:
        if token is not None:
            self._active_leases.pop(token, None)
        if state.in_flight:
            state.in_flight -= 1

    def report_success(
        self,
        key_or_lease: KeyLease | str,
        *,
        clear_key_cooldown: bool = False,
    ) -> bool:
        """Finish a successful request and update load/health counters."""

        with self._lock:
            try:
                state, token = self._resolve(key_or_lease)
            except UnknownKeyError:
                if (
                    isinstance(key_or_lease, KeyLease)
                    and key_or_lease._pool_token is self._pool_token
                ):
                    return False  # An already-settled lease is intentionally idempotent.
                raise
            self._settle(state, token)
            state.successes += 1
            state.consecutive_failures = 0
            if clear_key_cooldown:
                state.cooldown_until = 0.0
            return True

    def report_failure(
        self,
        key_or_lease: KeyLease | str,
        *,
        status_code: int | None = None,
        kind: FailureKind | str | None = None,
        retry_after: Any = None,
        cooldown: float | None = None,
        auth_error: bool = False,
        rate_limited: bool = False,
    ) -> bool:
        """Finish a failed request, disabling auth failures and cooling retries.

        Status 401 is classified as authentication failure and disables only
        the affected key. A bare 403 is left to the adapter because it often
        means plan, region, or model permission rather than an invalid secret.
        Status 429 cools the whole ``quota_group`` when one is
        configured.  408/409/425 and 5xx failures receive a key-local cooldown.
        Explicit flags or ``kind`` can override classification for SDK errors.
        """

        parsed_kind = FailureKind.parse(kind)
        if status_code is not None and (
            isinstance(status_code, bool) or not isinstance(status_code, int)
        ):
            raise ValueError("status_code must be an integer or null")
        if not isinstance(auth_error, bool) or not isinstance(rate_limited, bool):
            raise ValueError("failure flags must be boolean")
        explicit_cooldown = None if cooldown is None else self._duration(cooldown, "cooldown")
        with self._lock:
            try:
                state, token = self._resolve(key_or_lease)
            except UnknownKeyError:
                if (
                    isinstance(key_or_lease, KeyLease)
                    and key_or_lease._pool_token is self._pool_token
                ):
                    return False
                raise
            self._settle(state, token)
            state.failures += 1
            state.consecutive_failures += 1
            if auth_error or parsed_kind is FailureKind.AUTH or status_code == 401:
                classification = FailureKind.AUTH
            elif rate_limited or parsed_kind is FailureKind.RATE_LIMIT or status_code == 429:
                classification = FailureKind.RATE_LIMIT
            elif parsed_kind is not None:
                classification = parsed_kind
            elif status_code in {408, 409, 425} or (
                status_code is not None and 500 <= status_code <= 599
            ):
                classification = FailureKind.TRANSIENT
            else:
                classification = FailureKind.OTHER
            if classification is FailureKind.AUTH:
                state.auth_failures += 1
                state.disabled = True
                return True
            if classification is FailureKind.QUOTA_EXHAUSTED:
                if state.quota_group is None:
                    state.disabled = True
                else:
                    # A payment/quota exhaustion response applies to the
                    # account bucket, not only to the token that observed it.
                    for grouped_state in self._states:
                        if grouped_state.quota_group == state.quota_group:
                            grouped_state.disabled = True
                return True
            now = float(self._clock())
            retry_delay = parse_retry_after(retry_after, now=float(self._wall_clock()))
            duration = explicit_cooldown
            if duration is None and retry_delay is not None:
                duration = retry_delay
            if duration is None and classification in {
                FailureKind.RATE_LIMIT,
                FailureKind.TRANSIENT,
            }:
                duration = self._default_cooldown
            if duration is not None:
                duration = min(duration, self._max_cooldown)
                deadline = now + duration
                if classification is FailureKind.RATE_LIMIT and state.quota_group is not None:
                    self._group_cooldowns[state.quota_group] = max(
                        self._group_cooldowns.get(state.quota_group, 0.0), deadline
                    )
                else:
                    state.cooldown_until = max(state.cooldown_until, deadline)
            if classification is FailureKind.RATE_LIMIT:
                state.rate_limits += 1
            return True

    def disable(self, key_or_fingerprint: str, *, shared: bool = False) -> None:
        with self._lock:
            state, _ = self._resolve(key_or_fingerprint)
            if shared and state.quota_group is not None:
                for grouped_state in self._states:
                    if grouped_state.quota_group == state.quota_group:
                        grouped_state.disabled = True
            else:
                state.disabled = True

    def enable(self, key_or_fingerprint: str, *, clear_cooldown: bool = True) -> None:
        with self._lock:
            state, _ = self._resolve(key_or_fingerprint)
            state.disabled = False
            if clear_cooldown:
                state.cooldown_until = 0.0

    def set_cooldown(
        self,
        key_or_fingerprint: str,
        seconds: float,
        *,
        shared: bool = False,
    ) -> None:
        duration = min(self._duration(seconds, "seconds"), self._max_cooldown)
        with self._lock:
            state, _ = self._resolve(key_or_fingerprint)
            deadline = float(self._clock()) + duration
            if shared and state.quota_group is not None:
                self._group_cooldowns[state.quota_group] = max(
                    self._group_cooldowns.get(state.quota_group, 0.0), deadline
                )
            else:
                state.cooldown_until = max(state.cooldown_until, deadline)

    cooldown = set_cooldown

    def clear_cooldowns(self, *, quota_group: str | None = None) -> None:
        with self._lock:
            if quota_group is None:
                self._group_cooldowns.clear()
                for state in self._states:
                    state.cooldown_until = 0.0
            else:
                self._group_cooldowns.pop(quota_group, None)
                for state in self._states:
                    if state.quota_group == quota_group:
                        state.cooldown_until = 0.0

    def _snapshot_locked(self, now: float) -> PoolSnapshot:
        keys: list[KeySnapshot] = []
        waits: list[float] = []
        for state in self._states:
            remaining = max(0.0, self._cooldown_until(state) - now)
            available = self._is_available(state, now)
            if not state.disabled and remaining > 0:
                waits.append(remaining)
            keys.append(
                KeySnapshot(
                    fingerprint=state.fingerprint,
                    quota_group=state.quota_group,
                    available=available,
                    disabled=state.disabled,
                    in_flight=state.in_flight,
                    successes=state.successes,
                    failures=state.failures,
                    auth_failures=state.auth_failures,
                    rate_limits=state.rate_limits,
                    consecutive_failures=state.consecutive_failures,
                    cooldown_remaining=remaining,
                )
            )
        available_count = sum(item.available for item in keys)
        if available_count:
            next_available: float | None = 0.0
        elif waits:
            next_available = min(waits)
        else:
            next_available = None
        return PoolSnapshot(
            strategy=self._strategy.value,
            total=len(keys),
            available=available_count,
            disabled=sum(item.disabled for item in keys),
            in_flight=sum(item.in_flight for item in keys),
            next_available_in=next_available,
            keys=tuple(keys),
        )

    def snapshot(self) -> PoolSnapshot:
        """Return an immutable snapshot containing no API-key values."""

        with self._lock:
            return self._snapshot_locked(float(self._clock()))

    def snapshots(self) -> tuple[KeySnapshot, ...]:
        """Return only the per-key portion of :meth:`snapshot`."""

        return self.snapshot().keys


__all__ = [
    "FailureKind",
    "KeyLease",
    "KeyPool",
    "KeySnapshot",
    "KeySpec",
    "NoAvailableKeyError",
    "PoolSnapshot",
    "SelectionStrategy",
    "UnknownKeyError",
    "fingerprint_key",
    "key_fingerprint",
    "parse_retry_after",
]
