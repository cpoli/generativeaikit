import numpy as np
import pytest

from generativeaikit.multimodal.systems.pairs import image_text
from generativeaikit.multimodal.systems.pixelcnn import (
    PixelCNN,
    binarize,
    independent_bits,
    mask_offsets,
    train_pixelcnn,
)


def test_offsets():
    a, b = mask_offsets("A"), mask_offsets("B")
    assert (0, 0) not in a and (0, 0) in b and len(b) == len(a) + 1
    assert all(dy < 0 or (dy == 0 and dx <= 0) for dy, dx in b)
    with pytest.raises(ValueError):
        mask_offsets("C")


def test_raster_causality():
    m = PixelCNN(channels=4, n_layers=2, seed=1)
    x = np.random.default_rng(0).integers(0, 2, (1, 6, 6))
    base = m(x).data
    i, j = 3, 2
    x2 = x.copy()
    x2[0, i, j] ^= 1
    diff = np.abs(m(x2).data - base).max(axis=-1)[0]
    order = np.arange(36).reshape(6, 6)
    assert np.all(diff[order <= order[i, j]] == 0)
    assert diff[i, j + 1] > 0  # the next pixel does depend on it


def test_independent_baseline_closed_form():
    train = np.array([[[1]], [[0]]])
    # p = (1 + 1) / (2 + 2) = 0.5 -> exactly one bit
    assert abs(independent_bits(train, train) - 1.0) < 1e-10


def test_learns_beyond_baseline_and_conditioning():
    d = image_text(200, seed=0)
    x = binarize(d)
    h = np.eye(4)[d.shape]
    m = PixelCNN(channels=6, n_layers=1, cond_dim=4, seed=0)
    with pytest.raises(ValueError, match="pass h"):
        m(x)
    train_pixelcnn(m, x, h, steps=40, batch=16, lr=3e-2)
    assert m.bits_per_pixel(x, h) < independent_bits(x, x)
    s = m.sample(2, size=4, h=h[:2], seed=0)
    assert s.shape == (2, 4, 4) and set(np.unique(s)) <= {0, 1}


def test_unconditioned_training():
    x = binarize(image_text(16, seed=1))
    m = PixelCNN(channels=4, n_layers=1)
    assert len(train_pixelcnn(m, x, steps=3, batch=4).losses) == 3
