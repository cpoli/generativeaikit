"""Grokking: generalization long after memorization, on modular addition.

Power et al. (2022) trained small transformers on ``a + b mod p`` from a fraction of the
table. Training accuracy reached 100% early; validation accuracy stayed near chance for
far longer and then climbed to 100%. Weight decay is what drives the late jump: it keeps
shrinking the memorizing solution until a lower-norm, generalizing one wins. *How* the
generalizing network adds, with Fourier features, belongs to
:mod:`generativeaikit.interpretability`; this module only records the curves.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit._validation import integer, positive
from generativeaikit._validation import seed as check_seed
from generativeaikit.scaling.core.base import GrokkingRun

__all__ = ["train_grokking"]


def train_grokking(
    p: int = 31,
    *,
    train_fraction: float = 0.4,
    weight_decay: float = 1.0,
    steps: int = 4000,
    d_model: int = 32,
    n_heads: int = 4,
    lr: float = 3e-3,
    eval_every: int = 100,
    seed: int = 0,
) -> GrokkingRun:
    """Train a one-layer :class:`~generativeaikit.neural.TinyGPT` on ``a + b mod p``, full batch.

    The inputs are the three tokens ``a, b, =`` of ``generativeaikit.datasets.modular_addition``
    and the loss is the cross-entropy of the answer at the last position. Optimization is
    AdamW with ``betas = (0.9, 0.98)`` and constant ``lr``, as in Power et al.

    Parameters
    ----------
    p
        The modulus.
    train_fraction
        Fraction of the ``p²`` pairs trained on.
    weight_decay
        AdamW's decoupled weight decay.
    steps
        Full-batch steps.
    d_model, n_heads
        Model width and heads.
    lr
        Learning rate.
    eval_every
        Steps between evaluations.
    seed
        Seed of the split and the initialization.

    Returns
    -------
    GrokkingRun
        Accuracy, loss and weight-norm curves.

    References
    ----------
    Power, A., Burda, Y., Edwards, H., Babuschkin, I. and Misra, V. (2022). Grokking:
    generalization beyond overfitting on small algorithmic datasets. arXiv:2201.02177.

    Examples
    --------
    >>> run = train_grokking(5, train_fraction=0.8, steps=20, d_model=8, n_heads=2,
    ...                      eval_every=10)
    >>> run.steps.tolist()
    [0, 10, 20]
    """
    integer(steps, "steps", minimum=1)
    integer(eval_every, "eval_every", minimum=1)
    positive(lr, "lr")
    if not weight_decay >= 0:
        raise ValueError("weight_decay must be non-negative")
    check_seed(seed)
    data = datasets.modular_addition(p, train_fraction, seed=seed)
    x = data.tokens.astype(np.int64)
    y = data.targets.astype(np.int64)
    model = nn.TinyGPT(p + 1, d_model, 1, n_heads, 3, seed=seed)
    opt = nn.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=weight_decay)
    xt, yt = x[data.train], y[data.train]

    def loss(m: nn.Module, _: object) -> nn.Tensor:
        return nn.cross_entropy(m(xt)[:, -1], yt)

    rows = []

    def evaluate(step: int) -> None:
        with nn.no_grad():
            logits = model(x).data[:, -1]
        logp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
        nll = -logp[np.arange(y.size), y]
        hit = logits.argmax(1) == y
        norm = np.sqrt(sum(float((t.data**2).sum()) for t in model.parameters()))
        rows.append(
            (
                step,
                hit[data.train].mean(),
                hit[data.val].mean(),
                nll[data.train].mean(),
                nll[data.val].mean(),
                norm,
            )
        )

    evaluate(0)
    done = 0
    while done < steps:
        chunk = min(eval_every, steps - done)
        nn.train(model, lambda _: None, loss, opt, chunk, seed=seed, log_every=chunk)
        done += chunk
        evaluate(done)
    t = np.array(rows)
    return GrokkingRun(t[:, 0].astype(np.int64), t[:, 1], t[:, 2], t[:, 3], t[:, 4], t[:, 5])
