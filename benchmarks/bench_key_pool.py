#!/usr/bin/env python3
"""Microbenchmark for KeyPool's acquire/report-success hot path.

Run directly from the repository root (installation is not required):

    python benchmarks/bench_key_pool.py

The generated key material is synthetic and is never included in output.
"""

from __future__ import annotations

import argparse
import gc
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from free_llm_router.keys import KeyPool, SelectionStrategy  # noqa: E402, I001


KEY_COUNTS = (1, 10, 100)
STRATEGIES = (
    SelectionStrategy.ROUND_ROBIN,
    SelectionStrategy.LEAST_LOADED,
)


def _run_once(strategy: SelectionStrategy, key_count: int, iterations: int) -> float:
    keys = tuple(f"benchmark-placeholder-{index}" for index in range(key_count))
    pool = KeyPool(keys, strategy=strategy)

    # Prime imports, allocation paths, and the selector before timing.
    warmup_iterations = min(iterations, 5_000)
    for _ in range(warmup_iterations):
        lease = pool.acquire()
        pool.report_success(lease)

    was_gc_enabled = gc.isenabled()
    gc.disable()
    try:
        started = perf_counter_ns()
        for _ in range(iterations):
            lease = pool.acquire()
            pool.report_success(lease)
        elapsed_seconds = (perf_counter_ns() - started) / 1_000_000_000
    finally:
        if was_gc_enabled:
            gc.enable()

    snapshot = pool.snapshot()
    expected_successes = warmup_iterations + iterations
    actual_successes = sum(item.successes for item in snapshot.keys)
    if snapshot.in_flight != 0 or actual_successes != expected_successes:
        raise RuntimeError("KeyPool accounting check failed during benchmark")
    return elapsed_seconds


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark KeyPool acquire + report_success without printing keys."
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=100_000,
        help="acquire/report pairs per repetition (default: 100000)",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=5,
        help="timed repetitions per case; median is reported (default: 5)",
    )
    args = parser.parse_args()
    if args.iterations <= 0:
        parser.error("--iterations must be positive")
    if args.repeat <= 0:
        parser.error("--repeat must be positive")
    return args


def main() -> int:
    args = _parse_args()
    print(
        "strategy        keys  pairs/s       operations/s  median_s",
        flush=True,
    )
    for strategy in STRATEGIES:
        for key_count in KEY_COUNTS:
            samples = [_run_once(strategy, key_count, args.iterations) for _ in range(args.repeat)]
            median_seconds = statistics.median(samples)
            pairs_per_second = args.iterations / median_seconds
            # One pair is exactly two measured public operations: acquire + report.
            operations_per_second = (2 * args.iterations) / median_seconds
            print(
                f"{strategy.value:<16} {key_count:>4}  "
                f"{pairs_per_second:>12,.0f}  {operations_per_second:>12,.0f}  "
                f"{median_seconds:>8.4f}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
