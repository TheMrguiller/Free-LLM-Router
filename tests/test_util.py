from __future__ import annotations

import math

import pytest

import free_llm_router._util as util
from free_llm_router._util import parse_retry_after


def test_rate_limit_reset_uses_longest_advertised_bucket() -> None:
    assert (
        parse_retry_after(
            {
                "x-ratelimit-reset-requests": "2s",
                "x-ratelimit-reset-requests-day": "1d",
                "x-ratelimit-reset-tokens-minute": "30s",
            }
        )
        == 86_400
    )


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_retry_after_rejects_non_finite_values(value: str) -> None:
    assert parse_retry_after({"retry-after": value}) is None
    assert parse_retry_after({"x-ratelimit-reset-requests": value}) is None


def test_retry_after_rejects_negative_values() -> None:
    assert parse_retry_after({"retry-after": "-1"}) is None
    assert parse_retry_after({"x-ratelimit-reset-requests": "-1"}) is None


def test_json_numeric_contract_matches_without_orjson(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(util, "orjson", None)
    assert util.json_dumps({"text": "á", "number": 1}) == b'{"text":"\xc3\xa1","number":1}'
    assert util.json_loads(b'{"number":1}') == {"number": 1}
    for invalid in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            util.json_dumps({"number": invalid})
    for invalid in ("NaN", "Infinity", "-Infinity"):
        with pytest.raises(ValueError, match="invalid JSON numeric constant"):
            util.json_loads(f'{{"number":{invalid}}}')


def test_json_numeric_validation_is_backend_independent() -> None:
    for invalid in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            util.json_dumps({"number": invalid})
    with pytest.raises(ValueError, match="64-bit"):
        util.json_dumps({"number": 2**64})
