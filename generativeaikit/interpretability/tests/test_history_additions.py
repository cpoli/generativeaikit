"""Tests for activation maximization, relevance, influence, Grad-CAM, sanity checks,
control tasks and causal abstraction."""

import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit.interpretability import (
    ShapeCNN,
    align_subspace,
    control_labels,
    deeplift,
    equality_inputs,
    equality_label,
    fit_softmax,
    grad_cam,
    influence_on_loss,
    input_gradient,
    interchange,
    interchange_accuracy,
    leave_one_out,
    lrp,
    maximize_activation,
    probe_selectivity,
    randomize_top_layers,
    rank_correlation,
    roughness,
    self_influence,
    shape_scenes,
    train_equality,
    train_shape_cnn,
    train_word_model,
    word_corpus,
)


@pytest.fixture
def mlp() -> nn.MLP:
    return nn.MLP([6, 5, 4, 3], activation="relu", rng=0)


@pytest.fixture
def x() -> np.ndarray:
    return np.random.default_rng(0).uniform(0.1, 1.0, (4, 6))


def _regression() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.normal(size=(60, 3)), np.ones(60)])
    y = (x[:, :3] + rng.normal(size=(60, 3))).argmax(axis=1)
    return x, y


def test_fit_softmax_reaches_the_minimum() -> None:
    x, y = _regression()
    w = fit_softmax(x, y, 3, l2=0.1)
    z = np.exp(x @ w)
    p = z / z.sum(axis=1, keepdims=True)
    grad = x.T @ (p - np.eye(3)[y]) / len(x) + 0.1 * w
    np.testing.assert_allclose(grad, 0.0, atol=1e-10)
    np.testing.assert_allclose(fit_softmax(x, y, 3, l2=0.1, start=w), w, rtol=1e-6)
    with pytest.raises(ValueError, match="l2"):
        fit_softmax(x, y, 3, l2=0.0)
    far = 1e3 * np.random.default_rng(0).normal(size=w.shape)
    with pytest.raises(RuntimeError, match="converge"):
        fit_softmax(x, y, 3, l2=1e-6, start=far)


def test_influence_matches_retraining() -> None:
    x, y = _regression()
    w = fit_softmax(x, y, 3, l2=0.1)
    predicted = influence_on_loss(w, x, y, x, y, l2=0.1)
    actual = leave_one_out(w, x, y, x, y, l2=0.1)
    assert predicted.shape == actual.shape == (60, 60)
    assert np.corrcoef(predicted.ravel(), actual.ravel())[0, 1] > 0.98
    np.testing.assert_allclose(self_influence(w, x, y, l2=0.1), np.diag(predicted), rtol=1e-6)
    assert self_influence(w, x, y, l2=0.1).min() >= 0


def test_grad_cam_is_the_class_activation_map() -> None:
    model = ShapeCNN(seed=1)
    images = np.random.default_rng(0).random((3, 8, 10, 3))
    cam = grad_cam(model, images, np.array([0, 1, 2]))
    maps = model.features(images).data
    weight = model.out.weight.data[:, [0, 1, 2]].T
    expected = np.maximum(np.einsum("nk,nkhw->nhw", weight, maps), 0.0) / 80
    np.testing.assert_allclose(cam, expected, rtol=1e-6, atol=1e-12)


def test_grad_cam_points_at_the_named_shape() -> None:
    model = train_shape_cnn()
    images, labels = shape_scenes(100, seed=3)
    left = grad_cam(model, images, labels[:, 0])
    assert (left[:, :, :8].sum(axis=(1, 2)) > left[:, :, 8:].sum(axis=(1, 2))).mean() > 0.8


def test_randomize_top_layers(mlp: nn.MLP) -> None:
    trained = [layer.weight.data.copy() for layer in mlp.layers]
    out = randomize_top_layers(mlp, 2, seed=1)
    for i, (layer, w) in enumerate(zip(out.layers, trained, strict=True)):
        np.testing.assert_array_equal(mlp.layers[i].weight.data, w)
        np.testing.assert_array_equal(np.sort(layer.weight.data.ravel()), np.sort(w.ravel()))
        assert np.array_equal(layer.weight.data, w) == (i == 0)
    with pytest.raises(ValueError, match="at most 3"):
        randomize_top_layers(mlp, 4)


def test_rank_correlation() -> None:
    a = np.array([[1.0, 2.0, 2.0, 5.0], [1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 1.0, 1.0]])
    b = np.array([[0.0, 7.0, 7.0, 9.0], [4.0, 3.0, 2.0, 1.0], [1.0, 2.0, 3.0, 4.0]])
    np.testing.assert_allclose(rank_correlation(a, b), [1.0, -1.0, 0.0], rtol=1e-6, atol=1e-12)
    # ranks 0, 1.5, 1.5, 3 against 0, 1, 2, 3
    tied = rank_correlation(a[:1], np.array([[0.0, 1.0, 2.0, 3.0]]))
    np.testing.assert_allclose(tied, 4.5 / np.sqrt(4.5 * 5.0), rtol=1e-6)


def test_lrp(mlp: nn.MLP, x: np.ndarray) -> None:
    target = np.array([0, 1, 2, 0])
    basic = lrp(mlp, x, target, eps=1e-12)
    np.testing.assert_allclose(basic, x * input_gradient(mlp, x, target), rtol=1e-6, atol=1e-9)
    # keep only targets with a positive route from the input
    score = mlp(nn.Tensor(x)).data[np.arange(4), target]
    plus = lrp(mlp, x, target, rule="zplus", eps=1e-12)
    lost = np.isclose(plus, 0.0).all(axis=1)
    np.testing.assert_allclose(plus.sum(axis=1)[~lost], score[~lost], rtol=1e-6)
    assert (~lost).any()
    with pytest.raises(ValueError, match="rule"):
        lrp(mlp, x, 0, rule="gamma")
    with pytest.raises(ValueError, match="ReLU"):
        lrp(nn.MLP([6, 5, 3], activation="tanh", rng=0), x, 0)


def test_deeplift_is_complete_and_sees_saturation(mlp: nn.MLP, x: np.ndarray) -> None:
    base = np.random.default_rng(1).normal(size=6)
    gap = mlp(nn.Tensor(x)).data[:, 2] - mlp(nn.Tensor(base[None])).data[0, 2]
    np.testing.assert_allclose(deeplift(mlp, x, 2, baseline=base).sum(axis=1), gap, rtol=1e-6)
    np.testing.assert_allclose(deeplift(mlp, x, 2, baseline=x), 0.0, atol=1e-12)
    toy = nn.MLP([2, 1, 1], activation="relu", rng=0)
    toy.layers[0].weight.data = np.array([[-1.0], [-1.0]])
    toy.layers[1].weight.data = np.array([[-1.0]])
    for layer in toy.layers:
        layer.bias.data = np.array([1.0])
    one = np.ones((1, 2))
    np.testing.assert_array_equal(input_gradient(toy, one, 0), 0.0)
    np.testing.assert_allclose(deeplift(toy, one, 0), 0.5, rtol=1e-6)


def test_maximize_activation_trades_activation_for_smoothness() -> None:
    w = nn.Tensor(np.random.default_rng(0).normal(size=(48, 1)))
    free = maximize_activation(lambda q: q @ w, (4, 4, 3))
    smooth = maximize_activation(lambda q: q @ w, (4, 4, 3), smoothness=1.0)
    best = w.data[w.data > 0].sum()
    np.testing.assert_allclose(free.activation, best, rtol=1e-6)
    assert smooth.activation < free.activation
    assert smooth.roughness < free.roughness
    np.testing.assert_allclose(roughness(free.image[None])[0], free.roughness, rtol=1e-6)
    with pytest.raises(ValueError, match="smoothness"):
        maximize_activation(lambda q: q @ w, (4, 4, 3), smoothness=-1.0)


def test_equality_label() -> None:
    base, source = np.array([[0, 0, 1, 2]]), np.array([[0, 1, 3, 3]])
    assert equality_label(base).tolist() == [0]
    assert equality_label(base, source, 0).tolist() == [1]
    assert equality_label(base, source, 1).tolist() == [1]
    assert base.tolist() == [[0, 0, 1, 2]]
    with pytest.raises(ValueError, match="variable"):
        equality_label(base, source, 2)


def test_interchange_limits() -> None:
    net = train_equality(steps=5)
    base, source = equality_inputs(20, 0), equality_inputs(20, 1)
    logits = net(nn.Tensor(np.eye(4)[base].reshape(20, -1))).data
    swapped = net(nn.Tensor(np.eye(4)[source].reshape(20, -1))).data
    nothing = interchange(net, base, source, 2, np.zeros((64, 1)))
    np.testing.assert_allclose(nothing, logits, rtol=1e-6)
    np.testing.assert_allclose(
        interchange(net, base, source, 2, np.eye(64)), swapped, rtol=1e-6, atol=1e-12
    )


def test_interchange_training_installs_the_variable() -> None:
    net = train_equality(interchange_layer=2)
    basis = align_subspace(net, 2, k=1, variable=1, steps=200)
    np.testing.assert_allclose(basis.T @ basis, 1.0, rtol=1e-6)
    assert interchange_accuracy(net, 2, basis, variable=1) > 0.9
    assert interchange_accuracy(net, 2, np.eye(64)[:, :32], variable=0) > 0.9


def test_word_corpus() -> None:
    sentences, classes = word_corpus(2000, 0)
    np.testing.assert_array_equal(np.bincount(classes), 50)
    c = classes[sentences]
    follows = ((c[:, 1:] - c[:, :-1]) % 4 == 1).mean()
    np.testing.assert_allclose(follows, 0.85, atol=0.01)


def test_probe_selectivity() -> None:
    # one-hot words: a linear probe can memorize anything, so selectivity is zero
    words = np.random.default_rng(0).integers(0, 10, 2000)
    labels = np.arange(10) % 2
    x = np.eye(10)[words]
    memorized = probe_selectivity(x, words, x[:500], words[:500], labels)
    assert memorized.task == memorized.control == 1.0
    assert memorized.selectivity == 0.0
    # only the property is present: the control cannot be solved
    x = np.eye(2)[labels[words]]
    honest = probe_selectivity(x, words, x[:500], words[:500], labels, hidden=8)
    assert honest.task == 1.0
    assert honest.selectivity > 0.2


def test_word_model_and_control_labels() -> None:
    model = train_word_model(steps=2)
    assert model(word_corpus(3)[0]).shape == (3, 12, 200)
    assert set(control_labels(500, 3).tolist()) == {0, 1, 2}
