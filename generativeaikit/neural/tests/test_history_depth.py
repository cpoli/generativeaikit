"""Initialization, gradient flow, batch norm and checkpointing (neural history modules)."""

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.neural.systems.history import (
    BatchNorm1d,
    activation_scales,
    batch_norm,
    build_stack,
    checkpointed_backward,
    layer_gradient_norms,
    orthogonal,
    segment_boundaries,
)


@pytest.mark.parametrize("shape", [(6, 6), (8, 3), (3, 8)])
def test_orthogonal_is_an_isometry(shape):
    q = orthogonal(shape, np.random.default_rng(0), gain=2.0)
    small = min(shape)
    gram = q.T @ q if shape[0] >= shape[1] else q @ q.T
    assert q.shape == shape and np.allclose(gram, 4.0 * np.eye(small))


def test_orthogonal_validation():
    with pytest.raises(ValueError, match="2D"):
        orthogonal((3,), np.random.default_rng(0))


def test_orthogonal_linear_network_preserves_signals_exactly():
    s = activation_scales(12, width=16, activation="linear", init=orthogonal, n=32)
    assert np.allclose(s.forward_rms, s.forward_rms[0])
    assert np.allclose(s.backward_rms, s.backward_rms[0])


def test_he_keeps_relu_and_xavier_keeps_linear_second_moments():
    relu_he = activation_scales(10, width=128, activation="relu", init=nn.he_normal, n=256)
    relu_xav = activation_scales(10, width=128, activation="relu", init=nn.xavier_normal, n=256)
    lin_xav = activation_scales(10, width=128, activation="linear", n=256)
    assert 0.6 < relu_he.forward_rms[-1] < 1.6
    assert relu_xav.forward_rms[-1] < 0.1  # halves the variance per layer: 2^-5
    assert 0.6 < lin_xav.forward_rms[-1] < 1.6


def test_init_scale_multiplies_linear_variance_by_width_sigma_squared():
    width, std = 64, 0.25

    def init(shape, rng):
        return nn.init_normal(shape, rng, std)

    s = activation_scales(3, width=width, activation="linear", init=init, n=512)
    per_layer = (s.forward_rms[1:] / s.forward_rms[:-1]) ** 2
    assert np.allclose(per_layer, width * std**2, rtol=0.2)


def test_build_stack_validation():
    with pytest.raises(ValueError):
        build_stack(0, 4)
    with pytest.raises(ValueError, match="activation"):
        activation_scales(2, activation="softplus")


def test_linear_orthogonal_gradient_norms_are_equal_at_every_layer():
    g = layer_gradient_norms(8, width=16, activation="linear", init=orthogonal)
    assert np.allclose(g.norms, g.norms[0]) and np.allclose(g.weight_norms, g.weight_norms[0])
    assert abs(g.ratio - 1.0) < 1e-10


def test_gradients_vanish_through_sigmoid_but_not_with_skips():
    plain = layer_gradient_norms(12, activation="sigmoid")
    skip = layer_gradient_norms(12, activation="sigmoid", residual=True)
    assert plain.ratio < 1e-5 and plain.activation == "sigmoid" and not plain.residual
    assert skip.ratio > 1.0 and skip.residual  # the identity path carries the gradient
    shallow = layer_gradient_norms(3, activation="tanh").ratio
    deep = layer_gradient_norms(20, activation="tanh").ratio
    assert deep < shallow < 1.0


def test_batch_norm_statistics_and_gradcheck():
    rng = np.random.default_rng(0)
    x = rng.normal(3.0, 5.0, size=(16, 4))
    y = batch_norm(nn.Tensor(x)).data
    assert np.allclose(y.mean(axis=0), 0.0) and np.allclose(y.var(axis=0), 1.0, atol=1e-5)
    xs = nn.Tensor(rng.normal(size=(5, 3)), requires_grad=True)
    gain = nn.Tensor(rng.normal(size=3), requires_grad=True)
    bias = nn.Tensor(rng.normal(size=3), requires_grad=True)
    assert nn.gradcheck(batch_norm, [xs, gain, bias]).passed


def test_batch_norm_gradient_sums_to_zero_over_the_batch():
    # Shifting every sample by the same amount changes nothing, so dL/dx sums to 0.
    x = nn.Tensor(np.random.default_rng(1).normal(size=(6, 2)), requires_grad=True)
    (batch_norm(x) * np.arange(12.0).reshape(6, 2)).sum().backward()
    assert np.allclose(x.grad.sum(axis=0), 0.0)


def test_batch_norm_validation():
    with pytest.raises(ValueError, match="2 samples"):
        batch_norm(nn.Tensor(np.ones((1, 3))))
    with pytest.raises(ValueError, match="2D"):
        batch_norm(nn.Tensor(np.ones(3)))


def test_batchnorm_module_running_stats_and_modes():
    rng = np.random.default_rng(0)
    bn = BatchNorm1d(3, momentum=0.5)
    assert [name for name, _ in bn.named_parameters()] == ["gain", "bias"]
    batches = [rng.normal(2.0, 3.0, size=(8, 3)) for _ in range(2)]
    for b in batches:
        bn(nn.Tensor(b))
    m0, m1 = batches[0].mean(axis=0), batches[1].mean(axis=0)
    assert np.allclose(bn.running_mean, 0.25 * m0 + 0.5 * m1)
    v1 = batches[1].var(axis=0, ddof=1)
    v0 = batches[0].var(axis=0, ddof=1)
    assert np.allclose(bn.running_var, 0.25 + 0.25 * v0 + 0.5 * v1)
    bn.eval()
    single = bn(nn.Tensor(batches[0][:1])).data  # batch size 1 works in eval mode
    expected = (batches[0][:1] - bn.running_mean) / np.sqrt(bn.running_var + bn.eps)
    assert np.allclose(single, expected)


def test_segment_boundaries():
    assert segment_boundaries(9, 3) == (0, 3, 6)
    assert segment_boundaries(5, 1) == (0,)
    with pytest.raises(ValueError, match="exceed"):
        segment_boundaries(2, 3)


@pytest.mark.parametrize("segments", [1, 2, 4, 16])
def test_checkpointing_gives_exact_gradients(segments):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 6))
    target = rng.normal(size=(4, 6))

    def make():
        lin = [nn.Linear(6, 6, rng=i) for i in range(16)]
        return lin, [lambda h, m=m: nn.tanh(m(h)) for m in lin]

    def loss_fn(h):
        return ((h - target) ** 2).mean()

    ref_mods, ref_layers = make()
    h = nn.Tensor(x)
    for f in ref_layers:
        h = f(h)
    ref_loss = loss_fn(h)
    ref_loss.backward()

    mods, layers = make()
    r = checkpointed_backward(layers, x, loss_fn, segments=segments)
    assert abs(r.loss - ref_loss.item()) < 1e-12
    for a, b in zip(ref_mods, mods, strict=True):
        assert np.allclose(a.weight.grad, b.weight.grad) and np.allclose(a.bias.grad, b.bias.grad)
    if segments == 1:
        assert r.peak_activations == 17 and r.forward_calls == 16
    if segments == 4:
        assert r.peak_activations == 8 and r.forward_calls == 16 + 12


def test_checkpointing_default_segments_and_validation():
    layers = [nn.Linear(2, 2, rng=i) for i in range(100)]
    r = checkpointed_backward(layers, np.ones((1, 2)), lambda h: h.sum())
    assert len(r.boundaries) == 10 and r.peak_activations == 20
    with pytest.raises(ValueError, match="one layer"):
        checkpointed_backward([], np.ones(2), lambda h: h.sum())
