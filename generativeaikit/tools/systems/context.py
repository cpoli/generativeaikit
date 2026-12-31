"""Lost in the middle: recall accuracy against where the relevant item sits.

Liu et al. (2023) found that language models use information at the start and end of a
long context far better than information in the middle, a U-shaped curve. Here a tiny
transformer is trained on associative recall (``k1 v1 ... kP vP q -> v``) with the
queried pair's position drawn from a chosen distribution, and its accuracy is measured
at every position. Trained with uniform positions, the curve stays roughly flat; trained
with relevant items mostly at the edges (as in much natural text, where the important
sentence opens or closes a document), it bends into the U. The experiment isolates one
candidate cause, the training distribution of relevant positions, not all of them.

References
----------
N. F. Liu, K. Lin, J. Hewitt, A. Paranjape, M. Bevilacqua, F. Petroni and P. Liang,
"Lost in the middle: how language models use long contexts", *TACL*, 2024
(arXiv:2307.03172, 2023).
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation, datasets, neural
from generativeaikit.neural import Tensor
from generativeaikit.tools.core.base import FloatArray, PositionCurve
from generativeaikit.tools.utils import as_rng

__all__ = ["edge_weights", "position_curve", "recall_at_positions", "train_recall"]


def edge_weights(pairs: int, sharpness: float = 0.0) -> FloatArray:
    """Probabilities of querying each pair, :math:`\\propto e^{-s \\min(i, P - 1 - i)}`.

    ``sharpness = 0`` is uniform; larger values favour the two ends.

    Parameters
    ----------
    pairs : int
        Number of pairs ``P``, at least 1.
    sharpness : float, default 0.0
        The rate ``s``, non-negative.

    Returns
    -------
    ndarray
        Probabilities, shape ``(pairs,)``, summing to 1.

    Examples
    --------
    >>> edge_weights(5, 0.0).tolist()
    [0.2, 0.2, 0.2, 0.2, 0.2]
    >>> w = edge_weights(5, 1.0)
    >>> bool(w[0] == w[4] > w[1] == w[3] > w[2])
    True
    """
    _validation.integer(pairs, "pairs", minimum=1)
    if sharpness < 0:
        raise ValueError("sharpness must be non-negative")
    i = np.arange(pairs)
    w = np.exp(-sharpness * np.minimum(i, pairs - 1 - i))
    out: FloatArray = w / w.sum()
    return out


def recall_at_positions(
    n: int,
    pairs: int,
    weights: FloatArray,
    n_keys: int = 32,
    n_values: int = 32,
    seed: int | np.random.Generator = 0,
) -> datasets.RecallTask:
    """``n`` recall sequences whose queried pair is drawn from ``weights``, shuffled.

    Parameters
    ----------
    n : int
        Number of sequences, at least 1.
    pairs : int
        Key-value pairs in each sequence.
    weights : ndarray
        Probability of querying each position, shape ``(pairs,)``, such as
        :func:`edge_weights`.
    n_keys : int, default 32
        Size of the key vocabulary.
    n_values : int, default 32
        Size of the value vocabulary.
    seed : int or numpy.random.Generator, default 0
        Seed of the sequences.

    Returns
    -------
    RecallTask
        The sequences, with the queried position of each in ``query_index``.

    Examples
    --------
    >>> t = recall_at_positions(100, 4, np.array([1.0, 0, 0, 0]), seed=0)
    >>> bool((t.query_index == 0).all())
    True
    """
    _validation.integer(n, "n", minimum=1)
    rng = as_rng(seed)
    counts = rng.multinomial(n, np.asarray(weights) / np.sum(weights))
    parts = [
        datasets.associative_recall(int(c), pairs, n_keys, n_values, int(rng.integers(2**31)), i)
        for i, c in enumerate(counts)
        if c
    ]
    order = rng.permutation(n)
    tokens = np.concatenate([p.tokens for p in parts])[order]
    mask = np.concatenate([p.mask for p in parts])[order]
    query = np.concatenate([p.query_index for p in parts])[order]
    return datasets.RecallTask(tokens, mask, parts[0].vocab, query)


def train_recall(
    task: datasets.RecallTask,
    steps: int,
    *,
    d_model: int = 32,
    n_layers: int = 2,
    n_heads: int = 4,
    batch: int = 32,
    lr: float = 3e-3,
    seed: int = 0,
) -> neural.TinyGPT:
    """Train a :class:`~generativeaikit.neural.TinyGPT` to output the answer after the query key.

    AdamW with a linear warm-up and a cosine decay; only the last token is scored.

    Parameters
    ----------
    task : RecallTask
        The training sequences.
    steps : int
        Optimisation steps.
    d_model : int, default 32
        Model width.
    n_layers : int, default 2
        Transformer blocks.
    n_heads : int, default 4
        Attention heads.
    batch : int, default 32
        Sequences per step.
    lr : float, default 3e-3
        Peak learning rate.
    seed : int, default 0
        Seed of the initial weights and of the batches.

    Returns
    -------
    TinyGPT
        The trained model, in eval mode.
    """
    x, y = task.tokens[:, :-1], task.tokens[:, -1]
    model = neural.TinyGPT(len(task.vocab), d_model, n_layers, n_heads, x.shape[1], seed=seed)
    n = len(x)

    def loss(m: neural.Module, b: np.ndarray) -> Tensor:
        return neural.cross_entropy(model(x[b])[:, -1], y[b])

    neural.train(
        model,
        lambda rng: rng.integers(n, size=batch),
        loss,
        neural.AdamW(model.parameters(), lr=lr),
        steps=steps,
        seed=seed,
        log_every=max(steps, 1),
        schedule=lambda s: neural.cosine(s, lr, steps, warmup=min(100, steps // 10)),
    )
    model.eval()
    return model


def position_curve(
    model: neural.TinyGPT,
    pairs: int,
    n_per_position: int = 200,
    n_keys: int = 32,
    n_values: int = 32,
    seed: int = 1,
) -> PositionCurve:
    """Accuracy of ``model`` when the queried pair is at each position ``0 .. pairs - 1``.

    Parameters
    ----------
    model : TinyGPT
        A model trained with :func:`train_recall`.
    pairs : int
        Pairs in each test sequence.
    n_per_position : int, default 200
        Test sequences for each position.
    n_keys : int, default 32
        Size of the key vocabulary; use the training value.
    n_values : int, default 32
        Size of the value vocabulary; use the training value.
    seed : int, default 1
        Seed of the test sequences.

    Returns
    -------
    PositionCurve
        The positions and the accuracy at each.

    Examples
    --------
    >>> model = neural.TinyGPT(16, 8, 1, 2, 9, seed=0)
    >>> c = position_curve(model, 4, n_per_position=10, n_keys=8, n_values=8)
    >>> c.positions.tolist(), c.accuracy.shape
    ([0, 1, 2, 3], (4,))
    """
    _validation.integer(n_per_position, "n_per_position", minimum=1)
    acc = []
    for i in range(pairs):
        t = datasets.associative_recall(n_per_position, pairs, n_keys, n_values, seed + i, i)
        with neural.no_grad():
            pred = model(t.tokens[:, :-1]).data[:, -1].argmax(-1)
        acc.append(float(np.mean(pred == t.tokens[:, -1])))
    return PositionCurve(np.arange(pairs, dtype=np.int64), np.array(acc))
