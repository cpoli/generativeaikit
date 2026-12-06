"""pix2pix, PatchGAN and CycleGAN (Isola et al. 2017; Zhu et al. 2017)."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import adversarial as adv
from generativeaikit import datasets
from generativeaikit import neural as nn


@given(st.lists(st.sampled_from([1, 2]), max_size=3))
@settings(max_examples=15, deadline=None)
def test_patch_size_matches_the_measured_receptive_field(strides):
    # The input pixels with a nonzero gradient of one central logit span the patch.
    D = adv.PatchDiscriminator(1, width=3, strides=strides, rng=0)
    x = nn.Tensor(np.random.default_rng(0).random((1, 1, 48, 48)), True)
    logits = D.logit_map(x)
    c = logits.shape[1] // 2
    logits[0, c, c].backward()
    rows = np.nonzero(np.abs(x.grad[0, 0]).max(axis=1) > 0)[0]
    assert rows.max() - rows.min() + 1 == D.patch_size == adv.receptive_field([*strides, 1])


def test_patch_discriminator_without_hidden_layers():
    D = adv.PatchDiscriminator(2, strides=(), rng=0)
    assert D.patch_size == 3 and D(nn.Tensor(np.zeros((2, 2, 4, 4)))).shape == (32,)


def test_unet_skip_reaches_the_output():
    G = adv.UNet(1, 2, width=4, rng=0)
    x = np.random.default_rng(0).random((2, 1, 8, 8))
    assert G(nn.Tensor(x)).shape == (2, 2, 8, 8)
    assert nn.gradcheck(lambda t: G(t).sum(), [nn.Tensor(x[:1, :, :4, :4], True)]).passed


def test_outlines():
    m = np.zeros((5, 5))
    m[1:4, 1:4] = 1
    edge = adv.outlines(m)
    assert edge.sum() == 8 and edge[2, 2] == 0 and np.all(edge <= m)
    assert adv.outlines(np.ones((2, 1, 1))).tolist() == [[[1.0]], [[1.0]]]
    with pytest.raises(ValueError, match="2 dimensions"):
        adv.outlines(np.ones(3))


def _silhouettes(n):
    m = (datasets.shapes(n, size=8, seed=0).images.max(axis=-1) > 0).astype(float)
    return adv.outlines(m)[:, None], m[:, None]


@pytest.mark.parametrize("gan", [False, True])
def test_pix2pix_learns_outline_to_silhouette(gan):
    x, y = _silhouettes(256)
    r = adv.train_pix2pix(x, y, steps=150, batch=32, gan=gan, seed=0)
    identity = np.abs(x[:16] - y[:16]).mean()
    assert np.abs(r.outputs - y[:16]).mean() < identity and r.l1[-10:].mean() < 0.15
    assert (np.any(r.d_losses != 0) and np.any(r.g_losses != 0)) == gan


def test_cyclegan_lowers_the_cycle_loss():
    x = datasets.digits(128, size=8, seed=0).images[:, None]
    y = 1 - datasets.digits(128, size=8, seed=1).images[:, None]
    r = adv.train_cyclegan(x, y, steps=80, batch=16, cycle_weight=3, seed=0)
    assert r.cycle[-10:].mean() < 0.5 * r.cycle[:10].mean()
    assert np.all(np.isfinite(r.g_losses)) and r.reconstructed.shape == (16, 1, 8, 8)


def test_translation_validation():
    x = np.zeros((4, 1, 8, 8))
    with pytest.raises(ValueError, match="aligned"):
        adv.train_pix2pix(x, np.zeros((3, 1, 8, 8)), steps=1)
    with pytest.raises(ValueError, match="aligned"):
        adv.train_pix2pix(x, np.zeros((4, 1, 4, 4)), steps=1)
    with pytest.raises(ValueError, match="same image size"):
        adv.train_cyclegan(x, np.zeros((4, 1, 4, 4)), steps=1)
    with pytest.raises(ValueError):
        adv.train_pix2pix(np.zeros((4, 8, 8)), np.zeros((4, 8, 8)), steps=1)
