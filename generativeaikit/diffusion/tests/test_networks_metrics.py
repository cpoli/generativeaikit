"""Shapes and conditioning of the denoising networks; sample-quality metrics."""

import numpy as np

from generativeaikit import diffusion as df
from generativeaikit import neural as nn


def test_score_mlp_class_conditioning():
    net = df.ScoreMLP(2, 16, depth=1, n_classes=3, rng=0)
    x, t = nn.Tensor(np.ones((2, 2))), np.array([0.1, 0.5])
    a, b = net(x, t, np.array([0, 1])).data, net(x, t).data
    assert a.shape == (2, 2) and not np.allclose(a, b)
    assert np.allclose(net(x, t, np.array([3, 3])).data, b)  # None is the null class
    f = df.time_features(np.array([0.0, 1.0]), 8)
    assert f.shape == (2, 8)


def test_image_networks():
    x = nn.Tensor(np.random.default_rng(0).normal(size=(2, 3, 8, 8)))
    t = np.array([0.2, 0.7])
    conv = df.ConvDenoiser(3, width=4, n_classes=2, rng=0)
    assert conv(x, t, np.array([0, 1])).shape == (2, 3, 8, 8)
    dit = df.TinyDiT(3, size=8, patch=4, d=8, layers=1, heads=2, n_classes=2, rng=0)
    assert dit(x, t, np.array([0, 1])).shape == (2, 3, 8, 8)
    ae = df.ConvAutoencoder(3, latent=2, width=4, rng=0)
    z = ae.encode(x)
    assert z.shape == (2, 2, 2, 2) and ae.decode(z).shape == (2, 3, 8, 8)
    assert ae(x).shape == (2, 3, 8, 8)
    assert conv.num_parameters() < 25_000 and dit.num_parameters() < 25_000


def test_token_denoiser_time_default():
    net = df.TokenDenoiser(5, 4, length=3, d=8, layers=1, heads=2, rng=0)
    ids = np.array([[0, 1, 2]])
    assert np.allclose(net(ids).data, net(ids, np.zeros(1)).data)
    assert not np.allclose(net(ids).data, net(ids, np.ones(1)).data)


def test_dyck_valid_and_dataset():
    from generativeaikit import datasets

    data = datasets.dyck(20, 2, 8, seed=0)
    assert df.dyck_valid(data.tokens).all()
    assert df.dyck_valid(np.array([[1, 0], [0, 2], [0, 3]])).tolist() == [False, False, False]


def test_mode_coverage_and_mmd():
    m = df.GaussianMixture(np.array([[-2.0, 0.0], [2.0, 0.0]]), np.ones(2) / 2, 0.2)
    x = m.sample(400, 0)[0]
    cov = df.mode_coverage(x, m)
    assert abs(cov.sum() - 1) < 0.01 and abs(cov[0] - 0.5) < 0.1
    assert df.mode_coverage(np.full((5, 2), 50.0), m).sum() == 0
    y = m.sample(400, 1)[0]
    assert df.mmd(x, y) < 0.02 < df.mmd(x, x + 1.0)


def test_checkpoint_state_prefix():
    full = df.checkpoint_state("cola")
    vae = df.checkpoint_state("cola", "vae.")
    assert "mean" in full and "tok.weight" in vae
    assert set(vae) == {k[4:] for k in full if k.startswith("vae.")}
    assert all(v.dtype == np.float64 for v in vae.values())
