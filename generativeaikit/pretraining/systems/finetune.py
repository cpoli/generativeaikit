"""Transfer from pretraining: a downstream task, linear probes and fine-tuning recipes."""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.pretraining.core.base import (
    ClassificationTask,
    FloatArray,
    IntArray,
    ProbeResult,
)
from generativeaikit.pretraining.systems.model import TinyTransformer
from generativeaikit.pretraining.systems.objectives import causal_lm, objective_loss
from generativeaikit.pretraining.systems.optim import OptimizerGroup

__all__ = [
    "Classifier",
    "classification_loss",
    "corruption_task",
    "discriminative_optimizer",
    "linear_probe",
    "pooled_features",
]


def corruption_task(
    ids: IntArray, vocab: int, n: int, length: int, rate: float = 0.2, seed: int = DEFAULT_SEED
) -> ClassificationTask:
    """Real text windows (label 0) and windows with ``rate`` of their characters
    replaced by uniform random ones (label 1), half each, shuffled.

    Telling them apart needs a sense of what text looks like, which is what a
    language model learns, so it is a cheap downstream task for transfer.

    Parameters
    ----------
    ids
        1-D token ids of the source text, at least ``length`` long.
    vocab
        Vocabulary size; replacements are drawn from ``0 .. vocab - 1``.
    n
        Number of windows; ``n // 2`` of them are corrupted.
    length
        Tokens per window.
    rate
        Probability of replacing each token of a corrupted window. A replacement can equal
        the original.
    seed
        Seed of the random draws.

    Returns
    -------
    generativeaikit.pretraining.core.base.ClassificationTask
        The ``(n, length)`` windows and their labels.

    Examples
    --------
    >>> t = generativeaikit.pretraining.corruption_task(np.arange(100) % 5, 5, 6, 10, seed=0)
    >>> t.ids.shape, int(t.labels.sum())
    ((6, 10), 3)
    """
    _validation.array(ids, "ids", ndim=1, kind="iu")
    _validation.integer(vocab, "vocab", minimum=1)
    _validation.integer(n, "n", minimum=2)
    _validation.integer(length, "length", minimum=1)
    _validation.probability(rate, "rate")
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(ids) - length + 1, size=n)
    x = np.asarray(ids)[starts[:, None] + np.arange(length)]
    labels = (np.arange(n) < n // 2).astype(np.int64)
    k = max(1, round(rate * length))
    for row in np.flatnonzero(labels):
        where = rng.choice(length, size=k, replace=False)
        x[row, where] = rng.integers(0, vocab, size=k)
    order = rng.permutation(n)
    return ClassificationTask(x[order], labels[order])


def pooled_features(model: TinyTransformer, ids: IntArray, batch: int = 256) -> FloatArray:
    """Mean-pooled final hidden states ``(n, d_model)``, computed without gradients.

    Parameters
    ----------
    model
        The pretrained trunk.
    ids
        ``(n, T)`` token ids, with ``T`` at most the model's context.
    batch
        Rows per forward pass; it affects memory, not the result.

    Returns
    -------
    numpy.ndarray
        ``(n, d_model)`` mean over the positions of the final hidden states.

    Examples
    --------
    >>> m = generativeaikit.pretraining.TinyTransformer(5, 8, 1, 2, 6, seed=0)
    >>> generativeaikit.pretraining.pooled_features(m, np.zeros((3, 6), dtype=int)).shape
    (3, 8)
    """
    _validation.integer(batch, "batch", minimum=1)
    out = []
    with nn.no_grad():
        for i in range(0, len(ids), batch):
            out.append(model.features(ids[i : i + batch]).data.mean(axis=1))
    return np.concatenate(out)


def linear_probe(
    train: FloatArray,
    train_labels: IntArray,
    test: FloatArray,
    test_labels: IntArray,
    ridge: float = 1e-2,
) -> ProbeResult:
    """Fit a ridge-regression classifier to frozen features, in closed form.

    Targets are :math:`\\pm 1`; with standardized features :math:`X` (plus a bias
    column), :math:`w = (X^\\top X + \\lambda I)^{-1} X^\\top y` and the prediction
    is :math:`\\operatorname{sign}(Xw)`.

    Parameters
    ----------
    train
        ``(n, d)`` training features.
    train_labels
        ``(n,)`` training labels, 0 or 1.
    test
        ``(m, d)`` test features, standardized with the training mean and deviation.
    test_labels
        ``(m,)`` test labels, 0 or 1.
    ridge
        Ridge penalty ``lambda``, applied to the bias too.

    Returns
    -------
    generativeaikit.pretraining.core.base.ProbeResult
        Train and test accuracy and the fitted weights.

    References
    ----------
    G. Alain and Y. Bengio, "Understanding intermediate layers using linear classifier
    probes", arXiv:1610.01644, 2016.

    Examples
    --------
    >>> x = np.array([[0.0], [1.0], [2.0], [3.0]])
    >>> y = np.array([0, 0, 1, 1])
    >>> generativeaikit.pretraining.linear_probe(x, y, x, y).test_accuracy
    1.0
    """
    _validation.array(train, "train", ndim=2, kind="f")
    _validation.array(test, "test", shape=(None, train.shape[1]), kind="f")
    _validation.positive(ridge, "ridge")
    mu, sd = train.mean(axis=0), train.std(axis=0) + 1e-8

    def design(x: FloatArray) -> FloatArray:
        return np.concatenate([(x - mu) / sd, np.ones((len(x), 1))], axis=1)

    X = design(train)
    y = 2.0 * train_labels - 1
    w = np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ y)

    def accuracy(x: FloatArray, labels: IntArray) -> float:
        return float(np.mean((design(x) @ w > 0) == (labels == 1)))

    return ProbeResult(accuracy(train, train_labels), accuracy(test, test_labels), w)


class Classifier(nn.Module):
    """A pretrained trunk with a new linear head on its mean-pooled features.

    Parameters
    ----------
    trunk
        Pretrained model. It is shared, not copied, so fine-tuning changes it.
    classes
        Number of classes.
    seed
        Seed of the new head's initial weights.

    Examples
    --------
    >>> pt = generativeaikit.pretraining
    >>> c = pt.Classifier(pt.TinyTransformer(5, 8, 1, 2, 6, seed=0), 3, seed=0)
    >>> c(np.zeros((2, 6), dtype=int)).shape
    (2, 3)
    """

    def __init__(self, trunk: TinyTransformer, classes: int = 2, seed: int = DEFAULT_SEED) -> None:
        super().__init__()
        _validation.integer(classes, "classes", minimum=2)
        self.trunk = trunk
        d_model = trunk.ln_f.gain.shape[0]
        self.head = nn.Linear(d_model, classes, rng=seed)

    def forward(self, ids: IntArray) -> nn.Tensor:
        """Class logits ``(B, classes)``.

        Parameters
        ----------
        ids
            ``(B, T)`` token ids.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, classes)`` class logits.
        """
        out: nn.Tensor = self.head(self.trunk.features(ids).mean(axis=1))
        return out


def classification_loss(
    model: Classifier, ids: IntArray, labels: IntArray, lm_weight: float = 0.0
) -> nn.Tensor:
    """Cross-entropy on the labels plus ``lm_weight`` times the language-model loss.

    GPT's fine-tuning objective, :math:`L_3 = L_2 + \\lambda L_1`, keeps the
    pretraining loss as an auxiliary term (Radford et al. 2018 use
    :math:`\\lambda = 0.5`).

    Parameters
    ----------
    model
        The classifier.
    ids
        ``(B, T)`` token ids.
    labels
        ``(B,)`` class indices.
    lm_weight
        Weight ``lambda`` of the next-token loss. Above 0 it needs a causal trunk whose
        outputs are the vocabulary.

    Returns
    -------
    generativeaikit.neural.Tensor
        Scalar loss, in nats.

    References
    ----------
    A. Radford et al., "Improving language understanding by generative pre-training",
    OpenAI, 2018, eq. 5.

    Examples
    --------
    >>> pt = generativeaikit.pretraining
    >>> c = pt.Classifier(pt.TinyTransformer(5, 8, 1, 2, 6, seed=0), seed=0)
    >>> ids, y = np.zeros((2, 6), dtype=int), np.array([0, 1])
    >>> a, b = (pt.classification_loss(c, ids, y, w).item() for w in (0.0, 0.5))
    >>> bool(b > a)
    True
    """
    _validation.array(labels, "labels", shape=(ids.shape[0],), kind="iu")
    loss = nn.cross_entropy(model(ids), labels)
    if lm_weight:
        loss = loss + objective_loss(model.trunk, causal_lm(ids)) * lm_weight
    return loss


def discriminative_optimizer(
    model: Classifier, lr: float, decay: float = 2.6, weight_decay: float = 0.0
) -> OptimizerGroup:
    """AdamW with ULMFiT's discriminative learning rates.

    The new head, with the trunk's language-model heads and final norm, trains at
    ``lr``; the last Transformer block at ``lr / decay``, the one below at
    ``lr / decay**2``, and so on down to the embeddings. ``decay=1`` is ordinary
    fine-tuning.

    Parameters
    ----------
    model
        The classifier to fine-tune.
    lr
        Learning rate of the new head.
    decay
        Factor by which the learning rate falls at each layer further down.
    weight_decay
        AdamW's decoupled weight decay.

    Returns
    -------
    generativeaikit.pretraining.systems.optim.OptimizerGroup
        One AdamW per depth, ``n_layers + 2`` in all, from the head down to the embeddings.

    References
    ----------
    J. Howard and S. Ruder, "Universal language model fine-tuning for text
    classification", *ACL*, 2018, sec. 3.2.

    Examples
    --------
    >>> pt = generativeaikit.pretraining
    >>> c = pt.Classifier(pt.TinyTransformer(5, 8, 2, 2, 6, seed=0), seed=0)
    >>> [round(o.lr, 4) for o in pt.discriminative_optimizer(c, 1.0, 2.0).optimizers]
    [1.0, 0.5, 0.25, 0.125]
    """
    _validation.positive(lr, "lr")
    _validation.positive(decay, "decay")
    trunk = model.trunk
    groups = [
        model.head.parameters()
        + [p for h in trunk.heads for p in h.parameters()]
        + trunk.ln_f.parameters(),
        *[b.parameters() for b in reversed(trunk.blocks)],
        trunk.tok.parameters() + trunk.pos.parameters(),
    ]
    ratios = [decay**-i for i in range(len(groups))]
    optimizers: list[nn.Optimizer] = [
        nn.AdamW(g, lr=lr * r, weight_decay=weight_decay)
        for g, r in zip(groups, ratios, strict=True)
    ]
    return OptimizerGroup(optimizers, ratios)
