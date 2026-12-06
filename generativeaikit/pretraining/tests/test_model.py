import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt


def test_special_tokens_follow_the_base_vocabulary() -> None:
    s = pt.special_tokens(10, 3)
    ids = [s.mask, s.prefix, s.suffix, s.middle, *s.sentinels]
    assert sorted(ids) == list(range(10, 17))
    assert s.size == 17


def test_shapes_and_heads() -> None:
    m = pt.TinyTransformer(7, 8, 1, 2, 6, n_future=3, seed=0)
    ids = np.zeros((2, 5), dtype=int)
    assert m(ids).shape == (2, 5, 7)
    heads = m.all_heads(ids)
    assert len(heads) == 3
    assert np.allclose(heads[0].data, m(ids).data)
    assert pt.TinyTransformer(7, 8, 1, 2, 6, out=1, seed=0)(ids).shape == (2, 5, 1)
    assert m.num_parameters() < 25_000


def test_causal_model_ignores_the_future() -> None:
    ids = np.array([[1, 2, 3, 4]])
    later = np.array([[1, 2, 3, 0]])
    causal = pt.TinyTransformer(5, 8, 1, 2, 4, seed=0)
    assert np.allclose(causal(ids).data[0, :3], causal(later).data[0, :3])
    bidir = pt.TinyTransformer(5, 8, 1, 2, 4, causal=False, seed=0)
    assert not np.allclose(bidir(ids).data[0, :3], bidir(later).data[0, :3])


def test_gradients_match_finite_differences() -> None:
    m = pt.TinyTransformer(4, 4, 1, 1, 3, seed=0)
    ids = np.array([[0, 1, 2]])
    w = m.heads[0].weight
    result = nn.gradcheck(lambda W: pt.objective_loss(m, pt.causal_lm(ids)) + 0 * W.sum(), [w])
    assert result.passed


def test_too_long_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="exceed the context"):
        pt.TinyTransformer(5, 8, 1, 2, 3, seed=0)(np.zeros((1, 4), dtype=int))
