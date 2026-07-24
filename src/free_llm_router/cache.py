"""In-memory TTL cache with stale-if-error and async singleflight."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from time import monotonic
from typing import Generic, TypeVar

T = TypeVar("T")


@dataclass(slots=True)
class _Entry(Generic[T]):
    value: T
    fresh_until: float
    stale_until: float


class AsyncTTLCache(Generic[T]):
    """Coalesce concurrent loads and optionally serve stale data on API errors."""

    def __init__(self, ttl_seconds: float, stale_if_error_seconds: float = 86_400.0) -> None:
        durations = (ttl_seconds, stale_if_error_seconds)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or value < 0
            for value in durations
        ):
            raise ValueError("Cache durations must be finite non-negative numbers")
        self._ttl = float(ttl_seconds)
        self._stale = float(stale_if_error_seconds)
        self._entries: dict[str, _Entry[T]] = {}
        self._inflight: dict[str, asyncio.Task[T]] = {}
        self._generation: dict[str, int] = {}
        self._meta_lock = asyncio.Lock()

    async def get_or_load(
        self,
        key: str,
        loader: Callable[[], Awaitable[T]],
        *,
        refresh: bool = False,
    ) -> T:
        now = monotonic()
        entry = self._entries.get(key)
        if not refresh and entry is not None and entry.fresh_until > now:
            return entry.value

        async with self._meta_lock:
            now = monotonic()
            entry = self._entries.get(key)
            if not refresh and entry is not None and entry.fresh_until > now:
                return entry.value
            task = self._inflight.get(key)
            if task is None:
                task = asyncio.create_task(
                    self._load_and_store(
                        key,
                        loader,
                        self._generation.get(key, 0),
                    )
                )
                self._inflight[key] = task
                task.add_done_callback(partial(self._finish_load, key))

        try:
            value = await asyncio.shield(task)
        except Exception:
            now = monotonic()
            stale = self._entries.get(key)
            if stale is not None and stale.stale_until > now:
                return stale.value
            raise

        return value

    async def _load_and_store(
        self,
        key: str,
        loader: Callable[[], Awaitable[T]],
        generation: int,
    ) -> T:
        value = await loader()
        if self._generation.get(key, 0) == generation:
            now = monotonic()
            self._entries[key] = _Entry(
                value=value,
                fresh_until=now + self._ttl,
                stale_until=now + self._ttl + self._stale,
            )
        return value

    def _finish_load(self, key: str, task: asyncio.Task[T]) -> None:
        if self._inflight.get(key) is task:
            self._inflight.pop(key, None)
        if not task.cancelled():
            # Retrieve failures even if every waiter was cancelled.
            task.exception()

    def clear(self) -> None:
        keys = set(self._entries) | set(self._inflight)
        for key in keys:
            self._generation[key] = self._generation.get(key, 0) + 1
        self._entries.clear()
        # Existing waiters may finish, but callers arriving after clear() must
        # start a new generation instead of joining an obsolete load.
        self._inflight.clear()

    def cancel_inflight(self) -> tuple[asyncio.Task[T], ...]:
        """Invalidate and cancel every loader owned by this cache.

        Individual callers await loaders through ``shield`` so cancelling one
        waiter does not poison all other waiters.  The cache owner still needs
        an explicit shutdown path, otherwise a detached loader can retain an
        API-key lease and continue issuing retries after its client is closed.
        """

        keys = set(self._entries) | set(self._inflight)
        tasks = tuple(set(self._inflight.values()))
        for key in keys:
            self._generation[key] = self._generation.get(key, 0) + 1
        self._entries.clear()
        self._inflight.clear()
        for task in tasks:
            task.cancel()
        return tasks
