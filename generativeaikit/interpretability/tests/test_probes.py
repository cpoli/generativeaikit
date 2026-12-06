"""Tests for probes and lenses."""

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.interpretability import (
    HookedTransformer,
    fit_tuned_lens,
    logit_lens,
    probe_accuracy,
    residual_streams,
    train_probe,
    tuned_lens,
)


def test_probe_separable() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    y = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(int)
    probe = train_probe(x, y, 2, steps=300)
    assert probe.weight.shape == (3, 2) and probe_accuracy(probe, x, y) > 0.97


def test_probe_multi_label_ignore() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(150, 2))
    y = np.stack([(x[:, 0] > 0), (x[:, 1] > 0)], axis=1).astype(int)
    y[:10, 1] = -1
    probe = train_probe(x, y, 2, steps=300)
    assert probe.weight.shape == (2, 2, 2) and probe.bias.shape == (2, 2)
    assert probe_accuracy(probe, x, y) > 0.95


def test_logit_lens_last_layer(full: HookedTransformer) -> None:
    ids = np.array([[1, 2, 3, 4]])
    streams = residual_streams(full, ids)
    assert streams.shape == (3, 1, 4, 8)
    lens = logit_lens(full, ids)
    with nn.no_grad():
        assert np.allclose(lens[-1], full(ids).data)


def test_tuned_lens_fits_identity_at_final(full: HookedTransformer) -> None:
    ids = np.random.default_rng(0).integers(0, 7, (20, 8))
    lens = fit_tuned_lens(full, ids, ridge=1e-9)
    streams = residual_streams(full, ids)
    # the least-squares translator of the last block's input predicts the final residual
    h = streams[-2].reshape(-1, 8)
    pred = h @ lens.weights[-1] + lens.biases[-1]
    beta = np.linalg.lstsq(
        np.hstack([h, np.ones((len(h), 1))]), streams[-1].reshape(-1, 8), rcond=None
    )[0]
    assert np.allclose(pred, np.hstack([h, np.ones((len(h), 1))]) @ beta, atol=1e-5)
    out = tuned_lens(full, lens, ids)
    assert np.allclose(out[-1], logit_lens(full, ids)[-1])
    mask = np.zeros((20, 8), bool)
    mask[:, :4] = True
    assert fit_tuned_lens(full, ids, mask=mask).weights.shape == (2, 8, 8)
