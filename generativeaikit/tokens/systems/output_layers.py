"""Cheap substitutes for a large softmax: hierarchical softmax and noise-contrastive estimation.

A softmax over :math:`V` words costs :math:`O(V)` scores per training example.
Hierarchical softmax (Morin and Bengio 2005) replaces it by a walk down a
binary tree, with one logistic decision per node :math:`n` on the path to
:math:`w` and :math:`b_n\\in\\{0, 1\\}` the branch taken:

.. math::

   \\log p(w\\mid h) = \\sum_{n\\in\\mathrm{path}(w)}
   \\log\\sigma\\bigl((1 - 2b_n)\\, v_n\\cdot h\\bigr).

Noise-contrastive estimation (Gutmann and Hyvärinen 2010) keeps the word scores
but learns to tell the true word from :math:`k` words drawn from a known noise
distribution, which also teaches the scores to be normalized.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.tokens.utils.sgns import log_sigmoid

__all__ = ["HuffmanTree", "OutputLayerFit", "huffman_tree", "nce_loss", "train_output_layer"]

if TYPE_CHECKING:
    ArrayLike = npt.ArrayLike
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    ArrayLike = FloatArray = IntArray = np.ndarray


@dataclass(frozen=True)
class HuffmanTree:
    """A binary tree over the vocabulary, as one path of decisions per word.

    Parameters
    ----------
    nodes
        Inner nodes from the root to each word, shape ``(V, max_depth)``, padded with 0.
    signs
        ``+1`` for a left branch, ``-1`` for a right branch and ``0`` for padding.
    """

    nodes: IntArray
    signs: FloatArray

    @property
    def depths(self) -> IntArray:
        """Decisions needed to reach each word, shape ``(V,)``."""
        out: IntArray = np.abs(self.signs).sum(axis=1).astype(np.int64)
        return out

    def log_probs(self, scores: FloatArray) -> FloatArray:
        """Log-probability of every word; they sum to one without a normalizer.

        Parameters
        ----------
        scores
            Logit of a left turn at each inner node, shape ``(..., V - 1)``.

        Returns
        -------
        numpy.ndarray
            Shape ``(..., V)``.
        """
        s = scores[..., self.nodes] * self.signs
        out: FloatArray = np.where(self.signs != 0, log_sigmoid(s), 0.0).sum(axis=-1)
        return out


def huffman_tree(counts: ArrayLike) -> HuffmanTree:
    """Huffman tree of a vocabulary: frequent words get short paths.

    Parameters
    ----------
    counts
        Count of each word, at least two words.

    Returns
    -------
    HuffmanTree
        The path to each word.

    References
    ----------
    F. Morin and Y. Bengio, "Hierarchical probabilistic neural network language
    model", *AISTATS 2005*, PMLR R5, 246-252 (the tree there comes from
    WordNet; word2vec uses a Huffman tree).

    Examples
    --------
    >>> huffman_tree([8, 4, 2, 1]).depths.tolist()
    [1, 2, 3, 3]
    """
    c = np.asarray(counts, dtype=float)
    _validation.array(c, "counts", ndim=1)
    V = len(c)
    if V < 2:
        raise ValueError("counts needs at least two words")
    heap = [(float(x), i) for i, x in enumerate(c)]
    heapq.heapify(heap)
    parent: dict[int, tuple[int, float]] = {}
    for node in range(V - 1):
        (a, i), (b, j) = heapq.heappop(heap), heapq.heappop(heap)
        parent[i], parent[j] = (node, 1.0), (node, -1.0)
        heapq.heappush(heap, (a + b, V + node))
    paths = []
    for w in range(V):
        path, at = [], w
        while at in parent:
            node, sign = parent[at]
            path.append((node, sign))
            at = V + node
        paths.append(path[::-1])
    nodes = np.zeros((V, max(map(len, paths))), dtype=np.int64)
    signs = np.zeros(nodes.shape)
    for w, path in enumerate(paths):
        for d, (node, sign) in enumerate(path):
            nodes[w, d], signs[w, d] = node, sign
    return HuffmanTree(nodes, signs)


def nce_loss(scores: FloatArray, log_noise: FloatArray, negatives: int) -> tuple[float, FloatArray]:
    """Noise-contrastive loss of a batch, with its gradient.

    The model's odds that word ``w`` came from the data rather than from the
    ``k`` noise draws are :math:`e^{s(w)} / (k\\,p_n(w))`. Negative sampling drops
    the :math:`k\\,p_n(w)` term, and with it the link to a probability.

    Parameters
    ----------
    scores
        Unnormalized log-probabilities, shape ``(B, 1 + k)``, the true word first.
    log_noise
        Log-probability of the same words under the noise distribution.
    negatives
        Noise words per true word, ``k``.

    Returns
    -------
    tuple
        The summed loss and its gradient for ``scores``.

    References
    ----------
    M. Gutmann and A. Hyvärinen, "Noise-contrastive estimation: a new
    estimation principle for unnormalized statistical models",
    *AISTATS 2010*, PMLR 9, 297-304.

    Examples
    --------
    >>> s = np.log(np.full((1, 3), 0.5))
    >>> loss, grad = nce_loss(s, s - np.log(2), 2)
    >>> bool(np.isclose(loss, 3 * np.log(2)))
    True
    """
    _validation.integer(negatives, "negatives", minimum=1)
    u = scores - log_noise - np.log(negatives)
    sign = np.full(scores.shape[1], -1.0)
    sign[0] = 1.0
    return float(-log_sigmoid(sign * u).sum()), 0.5 * (1.0 + np.tanh(0.5 * u)) - (sign > 0)


@dataclass(frozen=True)
class OutputLayerFit:
    """A bigram model trained with one of the three output layers.

    Parameters
    ----------
    log_probs
        Normalized next-word log-probabilities, shape ``(V, V)``.
    log_normalizer
        Log-sum of the raw word probabilities after each word, shape ``(V,)``; zero when they
        already sum to one.
    steps
        Training steps at which ``cross_entropy`` was measured.
    cross_entropy
        Training cross-entropy in nats per word at those steps.
    scores_per_example
        Mean dot products computed for each training pair.
    """

    log_probs: FloatArray
    log_normalizer: FloatArray
    steps: IntArray
    cross_entropy: FloatArray
    scores_per_example: float


def train_output_layer(
    ids: ArrayLike,
    vocab_size: int,
    method: str = "softmax",
    dim: int = 16,
    negatives: int = 10,
    steps: int = 1500,
    batch: int = 256,
    lr: float = 0.02,
    seed: int = DEFAULT_SEED,
) -> OutputLayerFit:
    """Train a low-rank bigram model with a full softmax, a Huffman tree or NCE.

    Parameters
    ----------
    ids
        Training text as word ids.
    vocab_size
        Number of words.
    method
        ``"softmax"``, ``"hierarchical"`` or ``"nce"`` (noise from the word frequencies).
    dim
        Dimension of the word vectors.
    negatives
        Noise words per training pair, for ``"nce"`` only.
    steps
        Adam steps.
    batch
        Word pairs per step.
    lr
        Adam step size, decayed linearly to zero.
    seed
        Seed of the initialization, the batches and the noise.

    Returns
    -------
    OutputLayerFit
        The learned distribution, its training curve and its cost.

    Examples
    --------
    >>> fit = train_output_layer([0, 1, 2] * 20, 3, "hierarchical", steps=200)
    >>> fit.log_probs.argmax(axis=1).tolist()
    [1, 2, 0]
    """
    if method not in ("softmax", "hierarchical", "nce"):
        raise ValueError(f"method must be 'softmax', 'hierarchical' or 'nce', got {method!r}")
    for value, name in ((vocab_size, "vocab_size"), (dim, "dim"), (steps, "steps")):
        _validation.integer(value, name, minimum=1)
    _validation.positive(lr, "lr")
    _validation.seed(seed)
    x = np.asarray(ids, dtype=np.int64)
    rng = np.random.default_rng(seed)
    counts = np.bincount(x, minlength=vocab_size) + 1.0
    noise = counts / counts.sum()
    tree = huffman_tree(counts)
    pairs = np.zeros((vocab_size, vocab_size))
    np.add.at(pairs, (x[:-1], x[1:]), 1.0)
    P = [rng.normal(0, 0.1, (vocab_size, dim)), np.zeros((vocab_size, dim)), np.zeros(vocab_size)]
    if method == "nce":
        P[2] = np.log(noise)
    m, v = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P]

    def evaluate() -> tuple[FloatArray, FloatArray]:
        raw = P[0] @ P[1].T + P[2]
        if method == "hierarchical":
            raw = tree.log_probs(raw[:, :-1])
        log_z: FloatArray = np.logaddexp.reduce(raw, axis=1, keepdims=True)[:, 0]
        return raw - log_z[:, None], log_z

    at, curve, cost = [], [], 0.0
    for t in range(1, steps + 1):
        i = rng.integers(len(x) - 1, size=batch)
        c, w = x[i], x[i + 1]
        h = P[0][c]
        if method == "softmax":
            s = h @ P[1].T + P[2]
            p = np.exp(s - np.logaddexp.reduce(s, axis=1, keepdims=True))
            p[np.arange(batch), w] -= 1.0
            out, g = np.broadcast_to(np.arange(vocab_size), p.shape), p
            cost += vocab_size
        elif method == "hierarchical":
            out, sign = tree.nodes[w], tree.signs[w]
            s = np.einsum("bd,bkd->bk", h, P[1][out]) + P[2][out]
            g = -sign * 0.5 * (1.0 - np.tanh(0.5 * sign * s))
            cost += float(tree.depths[w].mean())
        else:
            out = np.column_stack([w, rng.choice(vocab_size, (batch, negatives), p=noise)])
            s = np.einsum("bd,bkd->bk", h, P[1][out]) + P[2][out]
            g = nce_loss(s, np.log(noise)[out], negatives)[1]
            cost += 1 + negatives
        G = [np.zeros_like(p) for p in P]
        np.add.at(G[0], c, np.einsum("bk,bkd->bd", g, P[1][out]) / batch)
        np.add.at(G[1], out, g[:, :, None] * h[:, None, :] / batch)
        np.add.at(G[2], out, g / batch)
        step = lr * (1.0 - (t - 1) / steps)
        for j, grad in enumerate(G):
            m[j] = 0.9 * m[j] + 0.1 * grad
            v[j] = 0.999 * v[j] + 0.001 * grad**2
            P[j] -= step * (m[j] / (1 - 0.9**t)) / (np.sqrt(v[j] / (1 - 0.999**t)) + 1e-8)
        if t == 1 or t % max(steps // 30, 1) == 0 or t == steps:
            at.append(t)
            curve.append(float(-(pairs * evaluate()[0]).sum() / pairs.sum()))
    log_probs, log_z = evaluate()
    return OutputLayerFit(log_probs, log_z, np.array(at), np.array(curve), cost / steps)
