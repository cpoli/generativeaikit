"""Is attention explanation? (Jain and Wallace 2019).

A classifier that pools token states with learned attention invites reading the weights
as the tokens that mattered. Jain and Wallace tested that reading three ways: attention
correlates only weakly with gradient importance (Kendall ``tau``); randomly permuting the
weights often barely moves the output; and very different (high Jensen-Shannon
divergence) *adversarial* attention distributions give the same prediction. Here the
classifier reads token sequences and decides whether tokens from the first "positive"
group outnumber those from the "negative" group, the rest being distractors.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.interpretability.core.base import AdversarialAttention, FloatArray, IntArray
from generativeaikit.interpretability.systems.hooks import HookPoint, hooks, run_with_cache

__all__ = [
    "AttentionClassifier",
    "adversarial_attention",
    "attention_task",
    "attention_weights",
    "gradient_importance",
    "jensen_shannon",
    "kendall_tau",
    "permutation_change",
    "train_attention_classifier",
]


class AttentionClassifier(nn.Module):
    """``p(y) = softmax(W_o sum_t a_t h_t)`` with ``h_t = tanh(W e_t)``, ``a = softmax(h v)``.

    Hook points: ``hook_embed`` ``(B, T, d)`` and ``hook_pattern`` ``(B, T)``.

    Parameters
    ----------
    vocab : int
        Number of distinct tokens.
    d : int, default 16
        Size of the embeddings and of the hidden states.
    seed : int, default 0
        Seed of the initial weights.

    Examples
    --------
    >>> import numpy as np
    >>> m = AttentionClassifier(10, 4, seed=0)
    >>> m(np.zeros((3, 5), dtype=int)).shape
    (3, 2)
    """

    def __init__(self, vocab: int, d: int = 16, seed: int = 0) -> None:
        super().__init__()
        _validation.integer(vocab, "vocab", minimum=1)
        rng = np.random.default_rng(seed)
        self.embed = nn.Embedding(vocab, d, rng=rng, std=1.0 / np.sqrt(d))
        self.hidden = nn.Linear(d, d, rng=rng)
        self.score = nn.Linear(d, 1, bias=False, rng=rng)
        self.out = nn.Linear(d, 2, rng=rng)
        self.hook_embed = HookPoint()
        self.hook_pattern = HookPoint()

    def forward(self, ids: np.ndarray) -> nn.Tensor:
        """The logits of the two classes.

        Parameters
        ----------
        ids : numpy.ndarray of int
            ``(B, T)`` tokens.

        Returns
        -------
        Tensor
            ``(B, 2)`` logits.
        """
        B, T = np.shape(ids)
        h = nn.tanh(self.hidden(self.hook_embed(self.embed(np.asarray(ids)))))
        pattern = self.hook_pattern(nn.softmax(self.score(h).reshape(B, T)))
        pooled = (pattern.reshape(B, T, 1) * h).sum(axis=1)
        out: nn.Tensor = self.out(pooled)
        return out


def attention_task(
    n: int, length: int = 12, vocab: int = 20, group: int = 4, seed: int = 0
) -> tuple[IntArray, IntArray]:
    """Uniform token sequences labelled 1 when tokens ``0..group-1`` outnumber
    ``group..2 group-1``; ties are resampled away.

    Parameters
    ----------
    n : int
        Number of sequences.
    length : int, default 12
        Tokens per sequence.
    vocab : int, default 20
        Number of distinct tokens; those from ``2 * group`` on are distractors.
    group : int, default 4
        Tokens in each of the two competing groups.
    seed : int, default 0
        Seed of the sequences.

    Returns
    -------
    ids : numpy.ndarray of int
        ``(n, length)`` tokens.
    labels : numpy.ndarray of int
        ``(n,)`` labels, 0 or 1.

    Raises
    ------
    ValueError
        If ``vocab`` is smaller than ``2 * group``.

    Examples
    --------
    >>> import numpy as np
    >>> ids, y = attention_task(200, seed=0)
    >>> pos = (ids < 4).sum(1); neg = ((ids >= 4) & (ids < 8)).sum(1)
    >>> bool(np.all(y == (pos > neg))), bool(np.all(pos != neg))
    (True, True)
    """
    _validation.integer(n, "n", minimum=1)
    _validation.integer(group, "group", minimum=1)
    if vocab < 2 * group:
        raise ValueError(f"vocab {vocab} is smaller than two groups of {group}")
    rng = np.random.default_rng(seed)
    rows: list[IntArray] = []
    while len(rows) < n:
        ids = rng.integers(0, vocab, (2 * n, length))
        pos, neg = (ids < group).sum(1), ((ids >= group) & (ids < 2 * group)).sum(1)
        rows.extend(ids[pos != neg])
    out = np.stack(rows[:n]).astype(np.int64)
    pos, neg = (out < group).sum(1), ((out >= group) & (out < 2 * group)).sum(1)
    return out, (pos > neg).astype(np.int64)


def train_attention_classifier(
    ids: IntArray,
    labels: IntArray,
    vocab: int,
    d: int = 16,
    steps: int = 300,
    lr: float = 1e-2,
    seed: int = 0,
) -> AttentionClassifier:
    """Train an :class:`AttentionClassifier` with full-batch Adam on the cross-entropy.

    Parameters
    ----------
    ids : numpy.ndarray of int
        ``(n, T)`` training sequences.
    labels : numpy.ndarray of int
        ``(n,)`` labels, 0 or 1.
    vocab : int
        Number of distinct tokens.
    d : int, default 16
        Size of the embeddings and of the hidden states.
    steps : int, default 300
        Optimizer steps.
    lr : float, default 0.01
        Learning rate.
    seed : int, default 0
        Seed of the initial weights.

    Returns
    -------
    AttentionClassifier
        The trained model.
    """
    _validation.integer(steps, "steps", minimum=1)
    model = AttentionClassifier(vocab, d, seed=seed)
    opt = nn.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        loss = nn.cross_entropy(model(ids), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def _prob(
    model: AttentionClassifier, ids: IntArray, pattern: FloatArray | None = None
) -> FloatArray:
    """``p(y = 1)``, optionally with the attention replaced by ``pattern``."""
    fns = {} if pattern is None else {"hook_pattern": lambda out, name: nn.Tensor(pattern)}
    with nn.no_grad():
        logits, _ = run_with_cache(model, ids, names=[], fns=fns)
    z = logits.data - logits.data.max(axis=1, keepdims=True)
    p = np.exp(z)
    out: FloatArray = p[:, 1] / p.sum(axis=1)
    return out


def attention_weights(model: AttentionClassifier, ids: IntArray) -> FloatArray:
    """The attention the model puts on each token.

    Parameters
    ----------
    model : AttentionClassifier
        The model to read.
    ids : numpy.ndarray of int
        ``(B, T)`` tokens.

    Returns
    -------
    numpy.ndarray
        ``(B, T)`` weights; each row sums to 1.
    """
    with nn.no_grad():
        _, cache = run_with_cache(model, ids, names=["hook_pattern"])
    out: FloatArray = cache["hook_pattern"]
    return out


def gradient_importance(model: AttentionClassifier, ids: IntArray) -> FloatArray:
    """Gradient-times-input importance ``|grad . e_t|`` of each token.

    The gradient is that of the predicted class's logit with respect to the embedding
    ``e_t`` of token ``t``.

    Parameters
    ----------
    model : AttentionClassifier
        The model to explain.
    ids : numpy.ndarray of int
        ``(B, T)`` tokens.

    Returns
    -------
    numpy.ndarray
        ``(B, T)`` non-negative importances, not normalized.

    Examples
    --------
    >>> import numpy as np
    >>> m = AttentionClassifier(10, 4, seed=0)
    >>> gradient_importance(m, np.array([[1, 2, 3]])).shape
    (1, 3)
    """
    leaves: list[nn.Tensor] = []

    def capture(out: nn.Tensor, name: str) -> nn.Tensor:
        leaf = nn.Tensor(out.data, requires_grad=True)
        leaves.append(leaf)
        return leaf

    with hooks(model, {"hook_embed": capture}):
        logits = model(ids)
    pred = logits.data.argmax(axis=1)
    mask = np.zeros(logits.shape)
    mask[np.arange(len(pred)), pred] = 1.0
    (logits * nn.Tensor(mask)).sum().backward()
    e = leaves[0]
    grad = np.zeros_like(e.data) if e.grad is None else e.grad
    out: FloatArray = np.abs((grad * e.data).sum(axis=-1))
    return out


def kendall_tau(a: FloatArray, b: FloatArray) -> float:
    """Kendall's ``tau_a`` rank correlation of two vectors.

    Concordant minus discordant pairs, over all pairs; a tied pair counts as neither.

    Parameters
    ----------
    a : numpy.ndarray
        ``(m,)`` values.
    b : numpy.ndarray
        ``(m,)`` values to compare with ``a``.

    Returns
    -------
    float
        From -1 (reversed order) to 1 (same order).

    Raises
    ------
    ValueError
        If the vectors differ in length or have fewer than 2 entries.

    Examples
    --------
    >>> kendall_tau([1, 2, 3, 4], [1, 2, 3, 4]), kendall_tau([1, 2, 3], [3, 2, 1])
    (1.0, -1.0)
    >>> kendall_tau([1, 2, 3], [1, 3, 2])
    0.3333333333333333
    """
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or len(x) < 2:
        raise ValueError("need two vectors of the same length, at least 2")
    i, j = np.triu_indices(len(x), 1)
    return float(np.mean(np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])))


def jensen_shannon(p: FloatArray, q: FloatArray) -> FloatArray:
    """Jensen-Shannon divergence (natural log) between rows of ``p`` and ``q``.

    Parameters
    ----------
    p : numpy.ndarray
        ``(..., m)`` probabilities along the last axis.
    q : numpy.ndarray
        ``(..., m)`` probabilities to compare with ``p``.

    Returns
    -------
    numpy.ndarray
        ``(...)`` divergences, from 0 (equal) to ``log 2`` (disjoint).

    Examples
    --------
    >>> import numpy as np
    >>> bool(np.isclose(jensen_shannon(np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]]))[0],
    ...                 np.log(2)))
    True
    """
    P, Q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    M = 0.5 * (P + Q)

    def kl(a: FloatArray) -> FloatArray:
        terms = np.where(a > 0, a * np.log(np.where(a > 0, a, 1.0) / np.where(M > 0, M, 1.0)), 0.0)
        out: FloatArray = terms.sum(axis=-1)
        return out

    out: FloatArray = 0.5 * (kl(P) + kl(Q))
    return out


def permutation_change(
    model: AttentionClassifier, ids: IntArray, n_permutations: int = 20, seed: int = 0
) -> FloatArray:
    """Median output change ``|p' - p|`` when each example's attention is shuffled.

    ``p`` is the probability of class 1. A small change means the prediction does not depend
    on which tokens got the attention.

    Parameters
    ----------
    model : AttentionClassifier
        The model to test.
    ids : numpy.ndarray of int
        ``(B, T)`` tokens.
    n_permutations : int, default 20
        Random permutations per example.
    seed : int, default 0
        Seed of the permutations.

    Returns
    -------
    numpy.ndarray
        ``(B,)`` medians over the permutations.

    Examples
    --------
    >>> import numpy as np
    >>> m = AttentionClassifier(10, 4, seed=0)
    >>> permutation_change(m, np.array([[1, 1, 1]])).tolist()  # identical tokens
    [0.0]
    """
    _validation.integer(n_permutations, "n_permutations", minimum=1)
    rng = np.random.default_rng(seed)
    base, pattern = _prob(model, ids), attention_weights(model, ids)
    changes = np.empty((n_permutations, len(ids)))
    for k in range(n_permutations):
        shuffled = np.stack([row[rng.permutation(len(row))] for row in pattern])
        changes[k] = np.abs(_prob(model, ids, shuffled) - base)
    out: FloatArray = np.median(changes, axis=0)
    return out


def adversarial_attention(
    model: AttentionClassifier,
    ids: IntArray,
    tolerance: float = 0.01,
    penalty: float = 100.0,
    steps: int = 200,
    lr: float = 0.1,
    seed: int = 0,
) -> AdversarialAttention:
    """Search for attention far from the model's (max JSD) that keeps its output.

    The adversarial logits ``s`` are optimized with Adam on
    ``-JSD(softmax(s), a) + penalty * relu(|p'(y=1) - p(y=1)| - tolerance)``, starting
    from a small perturbation of the model's own scores; the attention is injected at
    ``hook_pattern``. The best feasible iterate (output change within ``tolerance``) is
    kept per example.

    Parameters
    ----------
    model : AttentionClassifier
        The model to attack; its weights are not changed.
    ids : numpy.ndarray of int
        ``(B, T)`` tokens.
    tolerance : float, default 0.01
        Largest accepted change of the probability of class 1.
    penalty : float, default 100.0
        Weight of the output change beyond ``tolerance``.
    steps : int, default 200
        Optimizer steps.
    lr : float, default 0.1
        Learning rate on the adversarial logits.
    seed : int, default 0
        Seed of the starting perturbation.

    Returns
    -------
    AdversarialAttention
        Both attentions, their divergence and the output change. An example without a feasible
        iterate keeps the model's attention, with a divergence of 0.
    """
    _validation.integer(steps, "steps", minimum=1)
    _validation.positive(tolerance, "tolerance")
    base, original = _prob(model, ids), attention_weights(model, ids)
    rng = np.random.default_rng(seed)
    s = nn.Tensor(
        np.log(original + 1e-9) + rng.normal(0.0, 0.1, original.shape), requires_grad=True
    )
    target, a = nn.Tensor(base), nn.Tensor(original)
    opt = nn.Adam([s], lr=lr)
    best, best_jsd = original.copy(), np.zeros(len(ids))
    for _ in range(steps):
        q = nn.softmax(s)

        def inject(out: nn.Tensor, name: str, q: nn.Tensor = q) -> nn.Tensor:
            return q

        with hooks(model, {"hook_pattern": inject}):
            logits = model(ids)
        p1 = nn.softmax(logits)[:, 1]
        m = (q + a) * 0.5
        jsd = 0.5 * ((q * (nn.log(q + 1e-12) - nn.log(m + 1e-12))).sum(axis=1)) + 0.5 * (
            (a * (nn.log(a + 1e-12) - nn.log(m + 1e-12))).sum(axis=1)
        )
        diff = p1 - target
        gap = nn.relu((diff * diff + 1e-12) ** 0.5 - tolerance)
        ok = np.abs(diff.data) <= tolerance
        better = ok & (jsd.data > best_jsd)
        best[better], best_jsd[better] = q.data[better], jsd.data[better]
        loss = (penalty * gap - jsd).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return AdversarialAttention(
        original=original,
        adversarial=best,
        jsd=jensen_shannon(original, best),
        output_change=np.abs(_prob(model, ids, best) - base),
    )
