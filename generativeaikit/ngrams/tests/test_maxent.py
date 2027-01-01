"""Maximum-entropy models: the constraints hold and training never loses ground."""

import numpy as np
import pytest

from generativeaikit import ngrams as ng

IDS = np.random.default_rng(5).choice(4, size=400, p=[0.4, 0.3, 0.2, 0.1])


def test_loss_never_rises_and_constraints_are_met():
    model = ng.train_maxent(IDS, 4, (1, 2), iterations=500)
    assert (np.diff(model.losses) <= 1e-12).all()
    h = np.stack([IDS[1:-1], IDS[:-2]], 1)
    p = np.exp(model.log_probs(h))
    for j in range(2):  # expected and observed count of every (earlier, next) pair
        expected, observed = np.zeros((4, 4)), np.zeros((4, 4))
        np.add.at(expected, h[:, j], p)
        np.add.at(observed, (h[:, j], IDS[2:]), 1)
        assert np.allclose(expected, observed, rtol=1e-6)


def test_bigram_features_recover_the_maximum_likelihood_bigram():
    model = ng.train_maxent(IDS, 4, (1,), iterations=500)
    ml = ng.maximum_likelihood(IDS, 4, 2)
    h, w = (a.ravel() for a in np.meshgrid(np.arange(4), np.arange(4)))
    assert np.allclose(model.prob(h[:, None], w), ml.prob(h[:, None], w), rtol=1e-6)
    assert model.order == 2
    assert model.n_features == 20


def test_prob_reads_the_offsets_from_the_end_of_the_context():
    model = ng.train_maxent(IDS, 4, (3,), iterations=20)
    assert model.order == 4
    a = model.prob(np.array([[2, 0, 1]]), np.array([1]))
    assert np.allclose(a, np.exp(model.log_probs(np.array([[2]])))[:, 1], rtol=1e-6)


@pytest.mark.parametrize("offsets", [(), (0,), (1, 1)])
def test_rejects_bad_offsets(offsets):
    with pytest.raises(ValueError, match="offsets"):
        ng.train_maxent(IDS, 4, offsets)


def test_rejects_bad_ids():
    with pytest.raises(ValueError, match="longer"):
        ng.train_maxent(np.array([0]), 4)
    with pytest.raises(ValueError, match="vocab_size"):
        ng.train_maxent(np.array([0, 4]), 4)
