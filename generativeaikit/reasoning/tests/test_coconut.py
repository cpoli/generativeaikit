"""Coconut: continuous thoughts in place of written steps."""

import numpy as np
import pytest

from generativeaikit import neural
from generativeaikit.reasoning.systems import coconut as C
from generativeaikit.reasoning.systems import formats as F
from generativeaikit.reasoning.systems.backbone import Backbone


def _lm():
    return C.LatentLM(d_model=16, n_layers=1, n_heads=2, context=24, seed=0)


def test_latent_batch_drops_the_first_steps():
    ops = np.array([[7, 45], [99, 1]])
    for latent in range(3):
        b = C.latent_batch(ops, 2, latent)
        for i, (a, c) in enumerate(ops):
            steps = F.true_steps(f"{a:02d}+{c:02d}=")[latent:]
            text = F.decode(b.targets[i][b.targets[i] != F.IGNORE])
            assert text == ",".join(steps) + f"]{a + c}."
        assert b.answers.tolist() == [52, 100]
    with pytest.raises(ValueError, match="cannot exceed"):
        C.latent_batch(ops, 2, 3)


def test_thoughts_are_fed_back_hidden_states():
    lm = _lm()
    b = C.latent_batch(np.array([[12, 34]]), 2, latent=1)
    with neural.no_grad():
        h = lm.tok(b.prompts)
        thought = lm.backbone(h)[:, -1:]
        manual = lm.head(lm.backbone(neural.concat([h, thought], axis=1))).data[:, -1]
        logits = lm(b.prompts, 1, b.suffix[:, :1]).data
    assert logits.shape == (1, 1, len(F.VOCAB))
    assert np.allclose(logits[:, 0], manual)


def test_gradients_flow_through_the_thoughts():
    lm = _lm()
    b = C.latent_batch(np.array([[12, 34]]), 2, latent=2)
    loss = C._loss(lm, b)
    loss.backward()
    # Only the prompt embeddings feed the thoughts; the suffix "]46." does not use "1"-"3".
    used_by_thought_only = F.VOCAB.index("1")
    assert np.abs(lm.tok.weight.grad[used_by_thought_only]).sum() > 0


def test_backbone_rejects_long_inputs():
    with pytest.raises(ValueError, match="exceed the context"):
        Backbone(8, 1, 2, context=3)(neural.Tensor(np.zeros((1, 4, 8))))


def test_training_and_accuracy():
    lm = _lm()
    res = C.train_coconut(lm, 1, [0, 1], steps=5, batch=8, seed=0)
    assert len(res) == 2 and all(len(r.losses) == 5 for r in res)
    acc = C.latent_accuracy(lm, np.array([[1, 2], [3, 4]]), 1, latent=1, max_new=4)
    assert 0.0 <= acc <= 1.0
    # A model that always writes "." stops at once and answers nothing.
    lm.head.bias.data[F.VOCAB.index(".")] = 1e3
    assert C.latent_accuracy(lm, np.array([[1, 2]]), 1, latent=0) == 0.0
