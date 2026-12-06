"""The NPLM's hand-written gradients against central differences, and its training."""

import numpy as np
import pytest

from generativeaikit import ngrams as ng
from generativeaikit.ngrams.utils.gradcheck import numerical_gradient

CTX = np.array([[0, 1], [2, 2], [1, 3], [4, 0], [0, 1]])
TGT = np.array([2, 0, 4, 1, 3])


@pytest.mark.parametrize("direct", [True, False])
def test_gradients_match_central_differences(direct):
    model = ng.init_nplm(5, 3, 3, 4, direct=direct, seed=1)
    _, grads = ng.nplm_gradients(model, CTX, TGT)
    for name in ("C", "H", "d", "U", "b", "W"):
        param = getattr(model, name)
        if param is None:
            assert getattr(grads, name) is None
            continue
        idx, num = numerical_gradient(lambda: ng.nplm_loss(model, CTX, TGT), param)
        assert np.allclose(getattr(grads, name).reshape(-1)[idx], num, atol=1e-8), name


def test_numerical_gradient_subsample():
    x = np.arange(10.0)
    idx, g = numerical_gradient(lambda: float((x**3).sum()), x, max_entries=4, seed=3)
    assert len(idx) == 4 and np.allclose(g, 3 * x[idx] ** 2, atol=1e-6)
    assert x.tolist() == list(range(10))  # restored


def test_model_shapes_and_normalization():
    model = ng.init_nplm(6, 4, 2, 5, seed=0)
    assert model.order == 4 and model.vocab_size == 6
    assert model.n_params == 6 * 2 + 5 * 6 + 5 + 6 * 5 + 6 + 6 * 6
    p = model.prob(np.repeat([[1, 2, 3]], 6, 0), np.arange(6))
    assert abs(p.sum() - 1) < 1e-12
    assert abs(ng.nplm_loss(model, CTX[:, :1].repeat(3, 1), TGT) - np.log(6)) < 0.3
    with pytest.raises(ValueError):
        ng.init_nplm(6, 1, 2, 5)


def test_training_learns_a_deterministic_stream():
    ids = np.array([0, 1, 2, 3, 4] * 10)
    model = ng.init_nplm(5, 2, 4, 6, direct=False, seed=2)
    run = ng.train_nplm(ids, model, steps=150, batch_size=8, lr=1.0)
    assert run.losses.shape == (150,) and run.losses[-10:].mean() < 0.2 * run.losses[:10].mean()
    assert ng.perplexity(run.model, ids) < 1.5
    assert model.C is not run.model.C  # the input model is not modified
    assert ng.train_nplm(ids, model, steps=0).losses.size == 0
    with pytest.raises(ValueError, match="order"):
        ng.train_nplm(np.array([1]), model, steps=1)
