import functools

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.attention import (
    MaskedAttention,
    density,
    fixed_mask,
    reachable,
    sliding_window_mask,
    strided_mask,
)


def test_strided_parts_split_the_pattern() -> None:
    both, local, stride = (~strided_mask(16, 4, p) for p in ("both", "local", "stride"))
    assert np.array_equal(both, local | stride)
    assert local.sum(1).max() == 4  # the last stride keys
    assert stride[15].nonzero()[0].tolist() == [3, 7, 11, 15]
    with pytest.raises(ValueError, match="part"):
        strided_mask(4, 2, "diagonal")


def test_two_factorized_heads_reach_every_earlier_position_one_does_not() -> None:
    local, other = strided_mask(16, 4, part="local"), strided_mask(16, 4, part="stride")
    assert np.array_equal(reachable([local, other]), np.tril(np.ones((16, 16), bool)))
    assert not reachable([local])[15, 0]
    # fixed: earlier blocks reach a query through their summary key
    reach = reachable([fixed_mask(16, 4, part="local"), fixed_mask(16, 4, part="stride")])
    i, j = np.arange(16)[:, None], np.arange(16)[None, :]
    assert reach[i // 4 > j // 4].all()
    assert not reachable([fixed_mask(16, 4, part="local")])[15, 0]


def test_fixed_pattern_summaries_and_validation() -> None:
    m = ~fixed_mask(8, 4, c=2, part="stride")
    assert m[7].nonzero()[0].tolist() == [2, 3, 6, 7]
    with pytest.raises(ValueError, match="at most"):
        fixed_mask(8, 2, c=3)


def test_sliding_window_density_matches_its_closed_form() -> None:
    n, w = 20, 4
    kept = w * n - w * (w - 1) // 2  # rows have min(i + 1, w) keys
    assert abs(density(sliding_window_mask(n, w)) - kept / (n * (n + 1) / 2)) < 1e-10
    sym = ~sliding_window_mask(5, 2, causal=False)
    assert np.array_equal(sym, sym.T)
    assert sym[0, 1] and not sym[0, 2]


def test_reachable_needs_a_mask() -> None:
    with pytest.raises(ValueError, match="at least one"):
        reachable([])


def test_masked_attention_follows_its_pattern_even_without_causality(x: nn.Tensor) -> None:
    pattern = functools.partial(sliding_window_mask, window=2, causal=False)
    attn = MaskedAttention(8, 2, rng=0, causal=False, pattern=pattern)
    p = attn.probs(x)
    assert np.array_equal(p[0, 0] > 0, ~pattern(6))


def test_masked_attention_rejects_bad_patterns(x: nn.Tensor) -> None:
    with pytest.raises(TypeError, match="callable"):
        MaskedAttention(8, 2, pattern=np.zeros((6, 6)))  # type: ignore[arg-type]
    attn = MaskedAttention(8, 2, pattern=lambda n: np.zeros((n, n + 1), bool))
    with pytest.raises(ValueError, match="shape"):
        attn(x)
