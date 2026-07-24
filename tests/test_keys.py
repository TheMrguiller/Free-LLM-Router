from __future__ import annotations

import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from email.utils import format_datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from free_llm_router.keys import (  # noqa: E402
    FailureKind,
    KeyPool,
    KeySpec,
    NoAvailableKeyError,
    UnknownKeyError,
    fingerprint_key,
    parse_retry_after,
)


class FakeClock:
    def __init__(self, monotonic: float = 100.0, wall: float = 1_700_000_000.0) -> None:
        self.monotonic = monotonic
        self.wall = wall

    def tick(self, seconds: float) -> None:
        self.monotonic += seconds
        self.wall += seconds


class KeyPoolTests(unittest.TestCase):
    def test_round_robin_and_idempotent_lease_reporting(self) -> None:
        pool = KeyPool(["secret-a", "secret-b", "secret-c"])
        leases = [pool.acquire() for _ in range(4)]
        self.assertEqual(
            [lease.fingerprint for lease in leases],
            [
                fingerprint_key("secret-a"),
                fingerprint_key("secret-b"),
                fingerprint_key("secret-c"),
                fingerprint_key("secret-a"),
            ],
        )
        self.assertTrue(pool.report_success(leases[0]))
        self.assertFalse(pool.report_success(leases[0]))
        self.assertEqual(pool.snapshot().in_flight, 3)

    def test_credential_options_follow_the_rotated_lease(self) -> None:
        pool = KeyPool(
            [
                KeySpec("secret-a", "account-a", {"account_id": "a"}),
                KeySpec("secret-b", "account-b", {"account_id": "b"}),
            ]
        )
        first = pool.acquire()
        second = pool.acquire()
        self.assertEqual(first.options["account_id"], "a")
        self.assertEqual(second.options["account_id"], "b")
        self.assertNotIn("account_id", repr(first))
        pool.report_success(first)
        pool.report_success(second)

    def test_acquire_can_be_scoped_to_an_account_credential_set(self) -> None:
        pool = KeyPool(["account-a-1", "account-b", "account-a-2"])
        allowed = frozenset(
            {
                fingerprint_key("account-a-1"),
                fingerprint_key("account-a-2"),
            }
        )

        leases = [pool.acquire(allowed_fingerprints=allowed) for _ in range(3)]

        self.assertEqual(
            [lease.fingerprint for lease in leases],
            [
                fingerprint_key("account-a-1"),
                fingerprint_key("account-a-2"),
                fingerprint_key("account-a-1"),
            ],
        )
        for lease in leases:
            pool.report_success(lease)

    def test_lease_from_another_pool_is_rejected(self) -> None:
        first = KeyPool(["same-secret"])
        second = KeyPool(["same-secret"])
        first_lease = first.acquire()
        second_lease = second.acquire()

        with self.assertRaises(UnknownKeyError):
            first.report_success(second_lease)
        self.assertEqual(first.snapshot().in_flight, 1)
        self.assertEqual(second.snapshot().in_flight, 1)

        first.report_success(first_lease)
        second.report_success(second_lease)

    def test_raw_key_cannot_collide_with_another_keys_fingerprint(self) -> None:
        victim = "victim-key"
        colliding_literal = fingerprint_key(victim)

        with self.assertRaisesRegex(ValueError, "fingerprint identifiers"):
            KeyPool([victim, colliding_literal])

    def test_least_loaded_prefers_the_key_with_less_work(self) -> None:
        pool = KeyPool(["secret-a", "secret-b"], strategy="least-loaded")
        first = pool.acquire()
        second = pool.acquire()
        pool.report_success(second)
        third = pool.acquire()
        self.assertEqual(first.fingerprint, fingerprint_key("secret-a"))
        self.assertEqual(second.fingerprint, fingerprint_key("secret-b"))
        self.assertEqual(third.fingerprint, fingerprint_key("secret-b"))

    def test_quota_group_cooldown_uses_monotonic_clock(self) -> None:
        clock = FakeClock()
        pool = KeyPool(
            [KeySpec("secret-a", "account-1"), KeySpec("secret-b", "account-1")],
            clock=lambda: clock.monotonic,
            wall_clock=lambda: clock.wall,
        )
        lease = pool.acquire()
        pool.report_failure(lease, status_code=429, retry_after="5")
        snapshot = pool.snapshot()
        self.assertEqual(snapshot.available, 0)
        self.assertAlmostEqual(snapshot.next_available_in or -1, 5.0)
        with self.assertRaises(NoAvailableKeyError) as caught:
            pool.acquire()
        self.assertAlmostEqual(caught.exception.retry_after or -1, 5.0)
        clock.tick(5)
        self.assertIsNotNone(pool.try_acquire())

    def test_auth_failure_disables_only_the_bad_key(self) -> None:
        pool = KeyPool(["bad-secret", "good-secret"])
        bad = pool.acquire()
        pool.report_failure(bad, status_code=401)
        selected = pool.acquire()
        self.assertEqual(selected.fingerprint, fingerprint_key("good-secret"))
        snapshot = pool.snapshot()
        self.assertEqual(snapshot.disabled, 1)
        self.assertEqual(snapshot.keys[0].auth_failures, 1)

    def test_quota_exhaustion_disables_the_shared_account_group(self) -> None:
        pool = KeyPool(
            [
                KeySpec("account-a-key-1", "account-a"),
                KeySpec("account-a-key-2", "account-a"),
                KeySpec("account-b-key", "account-b"),
            ]
        )
        lease = pool.acquire()

        pool.report_failure(lease, kind=FailureKind.QUOTA_EXHAUSTED)

        snapshot = pool.snapshot()
        self.assertEqual(snapshot.disabled, 2)
        self.assertEqual(pool.acquire().fingerprint, fingerprint_key("account-b-key"))

    def test_bare_403_does_not_permanently_disable_a_key(self) -> None:
        pool = KeyPool(["key-a"])
        lease = pool.acquire()

        pool.report_failure(lease, status_code=403)

        snapshot = pool.snapshot()
        self.assertEqual(snapshot.disabled, 0)
        self.assertEqual(snapshot.available, 1)

    def test_retry_after_parses_seconds_headers_and_http_dates(self) -> None:
        self.assertEqual(parse_retry_after({"Retry-After": "2.5"}), 2.5)
        now = datetime(2025, 1, 1, tzinfo=UTC)
        later = datetime(2025, 1, 1, 0, 0, 7, tzinfo=UTC)
        self.assertEqual(parse_retry_after(format_datetime(later), now=now), 7.0)
        self.assertIsNone(parse_retry_after("not a retry value"))
        self.assertIsNone(parse_retry_after("-1"))

    def test_snapshots_repr_and_errors_never_contain_secrets(self) -> None:
        secret = "do-not-log-this-api-key"
        pool = KeyPool([secret])
        lease = pool.acquire()
        visible = repr(pool) + repr(lease) + repr(pool.snapshot()) + repr(KeySpec(secret))
        self.assertNotIn(secret, visible)
        with self.assertRaises(UnknownKeyError) as caught:
            pool.report_success("another-highly-sensitive-value")
        self.assertNotIn("another-highly-sensitive-value", str(caught.exception))

    def test_key_metadata_rejects_values_that_cannot_be_sent_or_logged_safely(self) -> None:
        for key in ("bad\tkey", "non-ascii-é", "bad\ud800key"):
            with self.subTest(key=repr(key)), self.assertRaises(ValueError):
                KeySpec(key)
            with self.subTest(fingerprint=repr(key)), self.assertRaises(ValueError):
                fingerprint_key(key)
        for group in ("bad\x7fgroup", "bad\ud800group"):
            with self.subTest(group=repr(group)), self.assertRaises(ValueError):
                KeySpec("safe-key", group)

    def test_raw_key_reporting_and_fingerprint_management(self) -> None:
        pool = KeyPool(["secret-a"])
        raw = pool.acquire_key()
        self.assertTrue(pool.report_success(raw))
        self.assertEqual(pool.snapshot().in_flight, 0)
        pool.set_cooldown(fingerprint_key(raw), 0)
        pool.disable(fingerprint_key(raw))
        self.assertEqual(pool.snapshot().disabled, 1)
        pool.enable(fingerprint_key(raw))
        self.assertEqual(pool.snapshot().available, 1)

    def test_thread_safe_accounting(self) -> None:
        pool = KeyPool([f"secret-{index}" for index in range(4)], strategy="least_loaded")
        barrier = threading.Barrier(8)

        def worker() -> None:
            barrier.wait()
            for _ in range(100):
                lease = pool.acquire()
                pool.report_success(lease)

        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(worker) for _ in range(8)]
            for future in futures:
                future.result()
        snapshot = pool.snapshot()
        self.assertEqual(snapshot.in_flight, 0)
        self.assertEqual(sum(item.successes for item in snapshot.keys), 800)
        self.assertEqual(snapshot.available, 4)


if __name__ == "__main__":
    unittest.main()
