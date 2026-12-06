"""Deep belief nets: the tied-weights identity, the tight bound and greedy improvement."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit.autoencoders.core.base import DBN
from generativeaikit.autoencoders.systems.dbn import (
    dbn_log_likelihood,
    dbn_sample,
    dbn_variational_bound,
    greedy_pretrain,
    transpose_rbm,
)
from generativeaikit.autoencoders.systems.rbm import init_rbm, rbm_log_likelihood
from generativeaikit.autoencoders.utils.data import all_binary_states, bars_and_stripes


def test_tied_stack_has_the_rbm_distribution_and_a_tight_bound() -> None:
    r = init_rbm(5, 4, scale=1.0, seed=0)
    d = DBN((r, transpose_rbm(r)))
    v = all_binary_states(5)
    assert np.allclose(dbn_log_likelihood(d, v), rbm_log_likelihood(r, v))
    # A complementary prior makes the factorial posterior exact, so the bound is tight.
    assert np.allclose(dbn_variational_bound(d, v), dbn_log_likelihood(d, v))


def test_three_layer_dbn_normalises_and_bounds() -> None:
    d = DBN((init_rbm(4, 3, scale=1.0, seed=0), init_rbm(3, 3, scale=1.0, seed=1),
             init_rbm(3, 2, scale=1.0, seed=2)))  # fmt: skip
    v = all_binary_states(4)
    ll = dbn_log_likelihood(d, v)
    assert abs(np.exp(ll).sum() - 1.0) < 1e-12
    assert (dbn_variational_bound(d, v) <= ll + 1e-12).all()


def test_adding_a_trained_layer_raises_the_bound() -> None:
    # A bottom RBM far from the data leaves room: its aggregated posterior differs from its
    # own hidden marginal, so a top RBM fitted to that posterior raises the bound (eq. 8).
    data = np.repeat(bars_and_stripes(3), 20, axis=0)
    first = init_rbm(9, 9, scale=1.0, seed=0)
    before = rbm_log_likelihood(first, data).mean()
    r = greedy_pretrain(data, (9, 9), steps=200, lr=0.05, tied_init=True, first=first,
                        log_every=200, seed=0)  # fmt: skip
    after = dbn_variational_bound(r.dbn, data).mean()
    assert after > before + 1.0
    assert dbn_log_likelihood(r.dbn, data).mean() >= after
    assert len(r.layer_curves) == 1


def test_greedy_shapes_and_sampling() -> None:
    r = greedy_pretrain(bars_and_stripes(3), (6, 4), steps=10, log_every=10, seed=1)
    assert [c.steps.tolist() for c in r.layer_curves] == [[0, 10], [0, 10]]
    s = dbn_sample(r.dbn, 5, gibbs_steps=3, seed=0)
    assert s.shape == (5, 9) and ((s > 0) & (s < 1)).all()


def test_validation() -> None:
    r = init_rbm(4, 3, seed=0)
    with pytest.raises(ValueError, match="two layers"):
        dbn_log_likelihood(DBN((r,)), np.zeros((1, 4)))
    with pytest.raises(ValueError, match="two layers"):
        dbn_sample(DBN((r,)), 1)
    with pytest.raises(ValueError, match="at most"):
        dbn_log_likelihood(DBN((init_rbm(4, 21), init_rbm(21, 2))), np.zeros((1, 4)))
    with pytest.raises(ValueError, match="empty"):
        greedy_pretrain(np.zeros((2, 4)), (), steps=1)
    with pytest.raises(ValueError, match="first"):
        greedy_pretrain(np.zeros((2, 4)), (2,), steps=1, first=r)
