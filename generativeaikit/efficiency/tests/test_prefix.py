"""Tests for the prefix cache."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import efficiency as ef


def requests(seed: int, n: int = 40) -> list[list[int]]:
    """Requests over few symbols, so that many share a prefix."""
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 3, rng.integers(1, 12)).tolist() for _ in range(n)]


@pytest.mark.parametrize("seed", range(3))
def test_unlimited_cache_matches_brute_force(seed: int) -> None:
    cache, seen = ef.PrefixCache(10_000), set()
    for r in requests(seed):
        want = max((n for n in range(len(r) + 1) if tuple(r[:n]) in seen or n == 0), default=0)
        assert cache.match(r) == want
        cache.insert(r)
        seen |= {tuple(r[:n]) for n in range(1, len(r) + 1)}
        assert cache.size == len(seen)


@pytest.mark.parametrize("capacity", [1, 5, 20])
def test_capacity_is_respected(capacity: int) -> None:
    cache = ef.PrefixCache(capacity)
    for r in requests(0):
        cache.insert(r)
        assert cache.size <= capacity
        assert cache.match(r) == min(len(r), capacity)


def test_least_recently_used_leaf_goes_first() -> None:
    cache = ef.PrefixCache(4)
    cache.insert([1, 2, 3])
    cache.insert([1, 2, 4])
    cache.insert([1, 2, 3])  # refresh the first branch
    cache.insert([1, 2, 5])
    assert cache.match([1, 2, 3]) == 3
    assert cache.match([1, 2, 4]) == 2


def test_longest_prefix_order_reaches_the_bound() -> None:
    batch = requests(1)
    distinct = {tuple(r[:n]) for r in batch for n in range(1, len(r) + 1)}
    bound = 1 - len(distinct) / sum(map(len, batch))
    longest = max(map(len, batch))
    assert np.isclose(ef.prefix_hit_rate(batch, longest, "longest-prefix"), bound, rtol=1e-6)
    assert ef.prefix_hit_rate(batch, longest) < bound


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="capacity"):
        ef.PrefixCache(0)
    with pytest.raises(ValueError, match="order"):
        ef.prefix_hit_rate([[1]], 4, order="random")
    with pytest.raises(ValueError, match="at least one token"):
        ef.prefix_hit_rate([], 4)
