"""The beta-VAE metric on hand-built codes, and latent traversals."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit.autoencoders.systems.beta_vae import (
    disentanglement_score,
    factor_difference_batches,
    latent_traversal,
)
from generativeaikit.autoencoders.systems.vae import VAE, train_vae
from generativeaikit.autoencoders.utils.data import render_sprites, sprites

_GRID = np.arange(8.0)


def _moments(x: np.ndarray) -> np.ndarray:
    """A disentangled code by construction: blob centroid column, row, and total mass."""
    im = x.reshape(-1, 8, 8)
    mass = im.sum(axis=(1, 2))
    col = (im.sum(axis=1) * _GRID).sum(axis=1) / mass
    row = (im.sum(axis=2) * _GRID).sum(axis=1) / mass
    return np.stack([col, row, mass], axis=1)


def test_metric_scores_a_disentangled_code_perfectly_and_a_blind_one_at_chance() -> None:
    assert disentanglement_score(_moments, 400, seed=0) == 1.0
    blind = disentanglement_score(lambda x: np.zeros((len(x), 3)), 400, seed=0)
    assert abs(blind - 1 / 3) < 0.1


def test_metric_penalises_a_code_that_merges_two_factors() -> None:
    def merged(x: np.ndarray) -> np.ndarray:
        m = _moments(x)
        return np.stack([m[:, 0] + m[:, 1], m[:, 2]], axis=1)

    # Column-fixed and row-fixed batches look alike: about 2/3 accuracy.
    assert 0.55 < disentanglement_score(merged, 400, seed=0) < 0.8


def _lookup(x: np.ndarray) -> np.ndarray:
    """The exact factor levels of each sprite, by matching against every rendering."""
    grid = np.stack(np.meshgrid(range(5), range(5), range(3), indexing="ij"), -1).reshape(-1, 3)
    table = render_sprites(grid).reshape(len(grid), -1)
    nearest = ((x[:, None, :] - table[None]) ** 2).sum(axis=2).argmin(axis=1)
    return grid[nearest].astype(float)


def test_fixed_factor_has_zero_difference() -> None:
    feats, labels = factor_difference_batches(_lookup, 30, pairs=8, seed=0)
    rows = np.arange(30)
    assert np.all(feats[rows, labels] == 0.0)
    others = feats.sum(axis=1) - feats[rows, labels]
    assert np.all(others > 0)


def test_render_matches_sprites_and_traversal_moves_the_decoder() -> None:
    s = sprites(10, seed=3)
    assert np.allclose(render_sprites(s.factors), s.images)
    data = s.images.reshape(10, -1)
    model = VAE(64, 2, hidden=(16,), likelihood="gaussian", noise_var=0.1, rng=0)
    train_vae(model, data, 20, lr=0.01, beta=4.0)
    sweep = latent_traversal(model, data[0], 0, [-2.0, 0.0, 2.0])
    base = model.posterior_mean(data[:1])
    base[0, 0] = 0.0
    assert np.allclose(sweep[1], model.mean(base)[0])
    assert not np.allclose(sweep[0], sweep[2])


def test_validation() -> None:
    model = VAE(4, 2, rng=0)
    with pytest.raises(ValueError, match="latent_dim"):
        latent_traversal(model, np.ones(4), 2, [0.0])
    with pytest.raises(ValueError, match="at least 2"):
        disentanglement_score(_moments, 1)
