"""The masked autoencoder: patching, masking, what the encoder sees, and the loss."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.autoencoders.systems.mae import (
    MAE,
    patchify,
    random_masking,
    train_mae,
    unpatchify,
)
from generativeaikit.datasets import digits

_X = digits(256, seed=0).images.astype(np.float64)


def _small() -> MAE:
    return MAE(8, 2, d_model=16, n_layers=1, decoder_dim=16, rng=0)


def test_patchify_round_trip_and_layout() -> None:
    x = np.random.default_rng(0).random((3, 8, 8))
    p = patchify(x, 2)
    assert p.shape == (3, 16, 4)
    assert np.array_equal(p[1, 5], x[1, 2:4, 2:4].ravel())  # patch (1, 1) of a 4x4 grid
    assert np.array_equal(unpatchify(p, 8), x)


def test_masking_is_a_partition_with_an_inverse() -> None:
    keep, restore, mask = random_masking(50, 16, 0.75, np.random.default_rng(0))
    assert keep.shape == (50, 4) and np.all(mask.sum(axis=1) == 12)
    assert np.all(~np.take_along_axis(mask, keep, axis=1))
    assert all(len(set(row)) == 4 for row in keep)
    shuffle = np.argsort(restore, axis=1)
    assert np.array_equal(shuffle[:, :4], keep)
    assert np.array_equal(
        np.take_along_axis(shuffle, restore, axis=1), np.tile(np.arange(16), (50, 1))
    )
    # Over many rows every patch is hidden about 75% of the time.
    assert np.all(np.abs(mask.mean(axis=0) - 0.75) < 0.2)
    assert random_masking(1, 4, 1.0, np.random.default_rng(0))[0].shape == (1, 1)


def test_predictions_ignore_the_content_of_hidden_patches() -> None:
    model = _small()
    x = _X[:4]
    with nn.no_grad():
        pred, mask = model.predict(x, 0.75, np.random.default_rng(3))
        noisy = patchify(x, 2) + mask[..., None] * 5.0
        again, mask2 = model.predict(unpatchify(noisy, 8), 0.75, np.random.default_rng(3))
    assert np.array_equal(mask, mask2)
    assert np.allclose(pred.data, again.data)


def test_loss_only_counts_hidden_patches() -> None:
    model = _small()
    x = _X[:4]
    pred, mask = model.predict(x, 0.75, np.random.default_rng(1))
    expected = ((pred.data - patchify(x, 2)) ** 2)[mask].mean()
    loss = model.loss(x, 0.75, np.random.default_rng(1))
    assert abs(loss.item() - expected) < 1e-10
    # Changing visible target pixels moves the encoder input, so test the head directly.
    head = nn.Tensor(pred.data, requires_grad=True)
    target = patchify(x, 2)
    ((head - target) ** 2 * (mask[..., None] / (mask.sum() * 4))).sum().backward()
    assert head.grad is not None and np.all(head.grad[~mask] == 0.0)


def test_training_beats_the_mean_image() -> None:
    model = _small()
    assert model.num_parameters() < 25_000
    r = train_mae(model, _X, 300, lr=3e-3)
    assert r.mask_ratio == 0.75
    baseline = ((_X - _X.mean(axis=0)) ** 2).mean()
    assert r.losses[-30:].mean() < baseline
    filled, mask = model.reconstruct(_X[:5], seed=0)
    visible = ~np.repeat(np.repeat(mask.reshape(5, 4, 4), 2, axis=1), 2, axis=2)
    assert np.array_equal(filled[visible], _X[:5][visible])


def test_validation() -> None:
    with pytest.raises(ValueError, match="divisible"):
        patchify(np.zeros((1, 5, 5)), 2)
    with pytest.raises(ValueError, match="tile"):
        unpatchify(np.zeros((1, 3, 4)), 4)
    with pytest.raises(ValueError, match="divisible"):
        MAE(9, 2)
    with pytest.raises(ValueError, match="images"):
        _small().predict(np.zeros((1, 4, 4)), 0.5, np.random.default_rng(0))
