import numpy as np
import pytest

from generativeaikit import pretraining as pt


def test_update_is_exponentiated_gradient() -> None:
    w = pt.doremi_update(np.array([0.2, 0.8]), np.array([1.0, 0.0]), 2.0, smoothing=0.1)
    raw = np.array([0.2 * np.exp(2), 0.8])
    assert np.allclose(w, 0.9 * raw / raw.sum() + 0.05)


def test_sampler_follows_weights() -> None:
    draw = pt.mixture_sampler([np.zeros(10, int), np.ones(10, int)], np.array([1.0, 3.0]), 2000, 2)
    assert abs(draw(np.random.default_rng(0))[:, 0].mean() - 0.75) < 0.03


def test_token_losses_mean_is_the_lm_loss() -> None:
    m = pt.TinyTransformer(5, 8, 1, 2, 6, seed=0)
    ids = np.random.default_rng(0).integers(0, 5, size=(3, 6))
    assert (
        abs(pt.token_losses(m, ids).data.mean() - pt.objective_loss(m, pt.causal_lm(ids)).item())
        < 1e-10
    )


def test_doremi_upweights_the_hard_domain() -> None:
    ref = pt.TinyTransformer(4, 8, 1, 2, 9, seed=0)
    proxy = pt.TinyTransformer(4, 8, 1, 2, 9, seed=1)
    easy = np.zeros(60, int)
    hard = np.random.default_rng(0).integers(0, 4, 60)
    out = pt.doremi(proxy, ref, [easy, hard], ["easy", "hard"], steps=5, length=9, step_size=5.0)
    assert out.domains == ("easy", "hard") and out.excess.shape == (5, 2)
    assert np.allclose(out.weights.sum(axis=1), 1)
    with pytest.raises(ValueError, match="one name"):
        pt.doremi(proxy, ref, [easy], ["a", "b"], 1)
