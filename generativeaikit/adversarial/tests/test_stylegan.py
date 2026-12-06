"""Tests for StyleGAN pieces: pixel norm, AdaIN, the generator, style mixing."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import neural as nn
from generativeaikit.adversarial import (
    MappingNetwork,
    StyleGenerator,
    adain,
    pixel_norm,
    style_mix,
    stylegan_digits,
    train_gan,
)
from generativeaikit.adversarial.systems import ConvDiscriminator


def test_pixel_norm_unit_rms() -> None:
    z = np.random.default_rng(0).normal(size=(5, 7)) * 3
    out = pixel_norm(nn.Tensor(z)).data
    assert np.allclose((out**2).mean(axis=1), 1.0)
    assert np.allclose(out, z / np.sqrt((z**2).mean(axis=1, keepdims=True) + 1e-8))


@settings(max_examples=20, deadline=None)
@given(st.integers(0, 10_000))
def test_adain_output_statistics_equal_the_style(seed: int) -> None:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(2, 3, 4, 4)) * rng.uniform(0.5, 3) + rng.normal()
    scale, bias = rng.uniform(0.2, 2.0, size=(2, 3)), rng.normal(size=(2, 3))
    y = adain(nn.Tensor(x), nn.Tensor(scale), nn.Tensor(bias), eps=1e-12).data
    assert np.allclose(y.mean(axis=(2, 3)), bias)
    assert np.allclose(y.std(axis=(2, 3)), scale)


def test_adain_gradcheck_and_content_invariance() -> None:
    rng = np.random.default_rng(1)
    x, s, b = rng.normal(size=(1, 2, 3, 3)), rng.normal(size=(1, 2)), rng.normal(size=(1, 2))
    tensors = [nn.Tensor(x, True), nn.Tensor(s, True), nn.Tensor(b, True)]
    assert nn.gradcheck(lambda *t: (adain(*t) ** 2).sum(), tensors).passed
    # an affine change of a map's contrast or brightness does not change the output
    a = adain(nn.Tensor(x), nn.Tensor(s), nn.Tensor(b), eps=1e-12).data
    c = adain(nn.Tensor(4 * x + 7), nn.Tensor(s), nn.Tensor(b), eps=1e-12).data
    assert np.allclose(a, c)


def test_mapping_network_and_generator_shapes() -> None:
    assert MappingNetwork(3, 5, layers=1, rng=0)(nn.Tensor(np.ones((2, 3)))).shape == (2, 5)
    with pytest.raises(ValueError):
        MappingNetwork(3, 5, layers=0)
    for size, styles in ((4, 1), (8, 2), (16, 3)):
        G = StyleGenerator(3, 4, size=size, width=4, rng=0)
        out = G(nn.Tensor(np.zeros((2, 3)))).data
        assert G.num_styles == styles and out.shape == (2, 1, size, size)
        assert np.all((out > 0) & (out < 1))
    with pytest.raises(ValueError, match="size"):
        StyleGenerator(3, size=32)


def test_style_mix_endpoints_and_locality() -> None:
    G = StyleGenerator(4, 4, size=16, width=4, rng=2)
    rng = np.random.default_rng(3)
    z1, z2 = nn.Tensor(rng.normal(size=(2, 4))), nn.Tensor(rng.normal(size=(2, 4)))
    assert np.allclose(style_mix(G, z1, z2, 0).data, G(z2).data)
    assert np.allclose(style_mix(G, z1, z2, 3).data, G(z1).data)
    mixed = style_mix(G, z1, z2, 1).data
    assert not np.allclose(mixed, G(z1).data) and not np.allclose(mixed, G(z2).data)
    # per-layer w equal to a single w gives the same image
    w = G.mapping(z1)
    assert np.allclose(G.synthesize(nn.stack([w, w, w], axis=1)).data, G.synthesize(w).data)
    with pytest.raises(ValueError, match="num_styles"):
        style_mix(G, z1, z2, 4)


def test_style_generator_trains_with_train_gan() -> None:
    images = np.zeros((16, 1, 8, 8))
    images[:, :, 2:6, 2:6] = 1.0
    G = StyleGenerator(4, 4, size=8, width=4, rng=0)
    D = ConvDiscriminator(size=8, channels=1, width=4, rng=0)
    r = train_gan(
        G, D, lambda rng, n: images[rng.integers(16, size=n)], 4, steps=10, batch=8, seed=0
    )
    assert r.d_losses.shape == (10,) and np.all(np.isfinite(r.g_losses))


def test_stylegan_digits_checkpoint_loads_in_eval_mode():
    G = stylegan_digits()
    assert not G.training and G.num_styles == 2
    assert all(p.data.dtype == np.float64 for p in G.parameters())
    with nn.no_grad():
        x = G(nn.Tensor(np.random.default_rng(0).normal(size=(3, 8)))).data
    assert x.shape == (3, 1, 8, 8) and np.all((x >= 0) & (x <= 1))
