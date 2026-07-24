from __future__ import annotations

import asyncio
import math

import pytest

from free_llm_router.cache import AsyncTTLCache


@pytest.mark.parametrize("value", [True, math.nan, math.inf, -math.inf, -1])
def test_cache_rejects_invalid_durations(value: object) -> None:
    with pytest.raises(ValueError, match="finite non-negative"):
        AsyncTTLCache(value)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite non-negative"):
        AsyncTTLCache(1, stale_if_error_seconds=value)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_concurrent_forced_refresh_is_singleflight() -> None:
    cache: AsyncTTLCache[int] = AsyncTTLCache(300)
    calls = 0

    async def seed() -> int:
        nonlocal calls
        calls += 1
        return calls

    assert await cache.get_or_load("models", seed) == 1
    entered = asyncio.Event()
    release = asyncio.Event()

    async def refresh() -> int:
        nonlocal calls
        calls += 1
        entered.set()
        await release.wait()
        return calls

    tasks = [
        asyncio.create_task(cache.get_or_load("models", refresh, refresh=True)) for _ in range(20)
    ]
    await entered.wait()
    await asyncio.sleep(0)
    release.set()

    assert await asyncio.gather(*tasks) == [2] * 20
    assert calls == 2


@pytest.mark.asyncio
async def test_stale_value_is_served_when_refresh_fails() -> None:
    cache: AsyncTTLCache[str] = AsyncTTLCache(0, stale_if_error_seconds=60)

    async def initial() -> str:
        return "last-known"

    async def broken() -> str:
        raise RuntimeError("catalog offline")

    assert await cache.get_or_load("models", initial) == "last-known"
    assert await cache.get_or_load("models", broken, refresh=True) == "last-known"


@pytest.mark.asyncio
async def test_concurrent_failed_load_is_coalesced() -> None:
    cache: AsyncTTLCache[str] = AsyncTTLCache(0, stale_if_error_seconds=60)
    calls = 0
    entered = asyncio.Event()
    release = asyncio.Event()

    async def initial() -> str:
        return "stale"

    async def broken() -> str:
        nonlocal calls
        calls += 1
        entered.set()
        await release.wait()
        raise RuntimeError("catalog offline")

    assert await cache.get_or_load("models", initial) == "stale"
    tasks = [asyncio.create_task(cache.get_or_load("models", broken)) for _ in range(30)]
    await entered.wait()
    await asyncio.sleep(0)
    release.set()

    assert await asyncio.gather(*tasks) == ["stale"] * 30
    assert calls == 1


@pytest.mark.asyncio
async def test_clear_is_a_barrier_for_inflight_loader() -> None:
    cache: AsyncTTLCache[int] = AsyncTTLCache(300)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def slow() -> int:
        entered.set()
        await release.wait()
        return 1

    request = asyncio.create_task(cache.get_or_load("models", slow))
    await entered.wait()
    cache.clear()

    async def replacement() -> int:
        return 99

    # A caller arriving after clear must not join the obsolete generation.
    assert await cache.get_or_load("models", replacement) == 99
    release.set()
    assert await request == 1
    assert await cache.get_or_load("models", replacement) == 99


@pytest.mark.asyncio
async def test_cancel_inflight_is_a_shutdown_barrier() -> None:
    cache: AsyncTTLCache[int] = AsyncTTLCache(300)
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow() -> int:
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
        return 1  # pragma: no cover

    request = asyncio.create_task(cache.get_or_load("models", slow))
    await entered.wait()
    owned = cache.cancel_inflight()

    assert owned
    assert cache._inflight == {}
    with pytest.raises(asyncio.CancelledError):
        await request
    assert cancelled.is_set()

    async def replacement() -> int:
        return 99

    assert await cache.get_or_load("models", replacement) == 99
