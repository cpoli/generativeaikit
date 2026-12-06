"""Tests for the attention-as-explanation tools."""

import numpy as np
import pytest

from generativeaikit.interpretability import (
    AttentionClassifier,
    adversarial_attention,
    attention_task,
    attention_weights,
    gradient_importance,
    jensen_shannon,
    kendall_tau,
    permutation_change,
    train_attention_classifier,
)


def test_task_and_training() -> None:
    ids, y = attention_task(120, length=8, vocab=10, group=2, seed=0)
    model = train_attention_classifier(ids, y, 10, d=8, steps=150, lr=3e-2)
    with pytest.raises(ValueError, match="two groups"):
        attention_task(4, vocab=5, group=3)
    a = attention_weights(model, ids[:5])
    assert np.allclose(a.sum(axis=1), 1.0)
    with __import__("generativeaikit").neural.no_grad():
        acc = (model(ids).data.argmax(1) == y).mean()
    assert acc > 0.9


def test_gradient_importance_finite_differences() -> None:
    from generativeaikit import neural as nn

    m = AttentionClassifier(6, 4, seed=1)
    ids = np.array([[1, 2, 3]])
    g = gradient_importance(m, ids)
    pred = int(m(ids).data.argmax())
    # d logit / d embedding by central differences, then |grad . e|
    E = m.embed.weight.data
    eps, expected = 1e-6, np.zeros(3)
    for t in range(3):
        e = E[ids[0, t]]
        grad = np.zeros(4)
        for i in range(4):

            def logit(delta: float, i: int = i, t: int = t) -> float:
                def hook(out: nn.Tensor, name: str) -> nn.Tensor:
                    x = out.data.copy()
                    x[0, t, i] += delta
                    return nn.Tensor(x)

                from generativeaikit.interpretability import hooks

                with nn.no_grad(), hooks(m, {"hook_embed": hook}):
                    return float(m(ids).data[0, pred])

            grad[i] = (logit(eps) - logit(-eps)) / (2 * eps)
        expected[t] = abs(grad @ e)
    assert np.allclose(g[0], expected, atol=1e-6)


def test_kendall_tau_and_errors() -> None:
    assert kendall_tau(np.array([1.0, 2, 3]), np.array([2.0, 4, 9])) == 1.0
    for a, b in (([1, 2], [1, 2, 3]), ([[1, 2]], [[1, 2]]), ([1], [1])):
        with pytest.raises(ValueError, match="two vectors"):
            kendall_tau(np.array(a), np.array(b))


def test_jensen_shannon_bounds() -> None:
    p = np.array([[0.5, 0.5, 0.0], [0.2, 0.3, 0.5]])
    assert np.allclose(jensen_shannon(p, p), 0.0)
    q = np.array([[0.0, 0.0, 1.0], [0.5, 0.3, 0.2]])
    js = jensen_shannon(p, q)
    assert abs(js[0] - np.log(2)) < 1e-10 and 0 < js[1] < np.log(2)


def test_permutation_and_adversarial() -> None:
    m = AttentionClassifier(8, 4, seed=2)
    ids = np.array([[0, 1, 2, 3, 4], [5, 6, 7, 0, 1]])
    assert permutation_change(m, ids, 5).shape == (2,)
    res = adversarial_attention(m, ids, tolerance=0.05, steps=30)
    assert np.all(res.output_change <= 0.05 + 1e-9)
    assert np.all(res.jsd <= np.log(2) + 1e-12) and np.allclose(res.adversarial.sum(1), 1.0)
