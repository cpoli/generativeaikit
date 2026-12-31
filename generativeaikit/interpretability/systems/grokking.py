"""Progress measures for grokking modular addition (Nanda et al. 2023).

A network trained with weight decay on part of the pairs ``(a, b) -> (a + b) mod p``
first memorizes, then *groks*: test accuracy jumps long after train accuracy. Reverse
engineering shows the general solution is a Fourier algorithm. The embedding is sparse in
the discrete Fourier basis, using a few *key frequencies* ``w_k = 2 pi k / p``, and the
logits are built from ``cos(w_k (a + b - c))``. Two progress measures track it smoothly
through the apparent jump:

- the *restricted loss* keeps only the key-frequency components of the logits, and falls
  before the test loss does;
- the *excluded loss* removes them, and rises once the circuit carries the training
  performance.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation, datasets
from generativeaikit import neural as nn
from generativeaikit.interpretability.core.base import FloatArray, GrokRun, IntArray
from generativeaikit.interpretability.systems.hooks import HookPoint

__all__ = [
    "ModularMLP",
    "all_pairs",
    "excluded_logits",
    "fourier_basis",
    "fourier_norms",
    "frequency_directions",
    "key_frequencies",
    "logit_table",
    "restricted_logits",
    "table_loss",
    "train_grokking",
]


class ModularMLP(nn.Module):
    """``logits = W_U relu(W_h [E_a ; E_b] + b)``: a one-hidden-layer model of ``(a, b)``.

    Hook points: ``hook_hidden`` (after the ReLU).

    Parameters
    ----------
    p : int
        The modulus: the number of input tokens and of output classes.
    d_embed : int, default 32
        Size of each number's embedding.
    hidden : int, default 64
        Number of ReLU units.
    seed : int, default 0
        Seed of the initial weights.

    Examples
    --------
    >>> import numpy as np
    >>> m = ModularMLP(5, 4, 8, seed=0)
    >>> m(np.array([[1, 2], [3, 4]])).shape
    (2, 5)
    """

    def __init__(self, p: int, d_embed: int = 32, hidden: int = 64, seed: int = 0) -> None:
        super().__init__()
        _validation.integer(p, "p", minimum=2)
        rng = np.random.default_rng(seed)
        self.p = p
        self.embed = nn.Embedding(p, d_embed, rng=rng, std=1.0 / np.sqrt(d_embed))
        self.hidden = nn.Linear(2 * d_embed, hidden, rng=rng)
        self.unembed = nn.Linear(hidden, p, bias=False, rng=rng)
        self.hook_hidden = HookPoint()

    def forward(self, pairs: np.ndarray) -> nn.Tensor:
        """The logits of every possible sum.

        Parameters
        ----------
        pairs : numpy.ndarray of int
            ``(n, 2)`` numbers ``(a, b)``, each from 0 to ``p - 1``.

        Returns
        -------
        Tensor
            ``(n, p)`` logits.
        """
        e = self.embed(np.asarray(pairs))
        h = self.hook_hidden(nn.relu(self.hidden(e.reshape(len(pairs), -1))))
        out: nn.Tensor = self.unembed(h)
        return out


def all_pairs(p: int) -> IntArray:
    """Every pair ``(a, b)`` in row-major order.

    Parameters
    ----------
    p : int
        The modulus.

    Returns
    -------
    numpy.ndarray of int
        ``(p * p, 2)`` pairs; row ``a * p + b`` is ``(a, b)``.

    Examples
    --------
    >>> all_pairs(2).tolist()
    [[0, 0], [0, 1], [1, 0], [1, 1]]
    """
    a, b = np.divmod(np.arange(p * p), p)
    return np.stack([a, b], axis=1).astype(np.int64)


def fourier_basis(p: int) -> FloatArray:
    """The orthonormal real Fourier basis of ``Z_p``: rows ``1, cos(w_1 x), sin(w_1 x), ...``.

    Parameters
    ----------
    p : int
        The modulus, odd.

    Returns
    -------
    numpy.ndarray
        ``(p, p)`` orthonormal rows; rows ``2 k - 1`` and ``2 k`` have frequency ``k``.

    Raises
    ------
    ValueError
        If ``p`` is even.

    Examples
    --------
    >>> import numpy as np
    >>> B = fourier_basis(7)
    >>> B.shape, bool(np.allclose(B @ B.T, np.eye(7)))
    ((7, 7), True)
    """
    _validation.integer(p, "p", minimum=3)
    if p % 2 == 0:
        raise ValueError(f"p must be odd, got {p}")
    x = np.arange(p)
    rows = [np.ones(p)]
    for k in range(1, (p - 1) // 2 + 1):
        rows += [np.cos(2 * np.pi * k * x / p), np.sin(2 * np.pi * k * x / p)]
    B = np.stack(rows)
    out: FloatArray = B / np.linalg.norm(B, axis=1, keepdims=True)
    return out


def fourier_norms(embedding: FloatArray) -> FloatArray:
    """The embedding's norm at each frequency ``k = 1 .. (p - 1) / 2``.

    Parameters
    ----------
    embedding : numpy.ndarray
        ``(p, d)`` embedding, one row per number.

    Returns
    -------
    numpy.ndarray
        ``((p - 1) / 2,)`` norms, frequency 1 first.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.arange(7)
    >>> E = np.stack([np.cos(2 * np.pi * 2 * x / 7), np.sin(2 * np.pi * 2 * x / 7)], axis=1)
    >>> int(np.argmax(fourier_norms(E))) + 1
    2
    """
    E = np.asarray(embedding, dtype=float)
    coeffs = fourier_basis(len(E)) @ E
    pairs = coeffs[1:].reshape(-1, 2, E.shape[1])
    out: FloatArray = np.sqrt((pairs**2).sum(axis=(1, 2)))
    return out


def key_frequencies(embedding: FloatArray, n: int = 3) -> IntArray:
    """The ``n`` frequencies ``k`` with the largest embedding norm, in decreasing order.

    Parameters
    ----------
    embedding : numpy.ndarray
        ``(p, d)`` embedding, one row per number.
    n : int, default 3
        How many frequencies to return.

    Returns
    -------
    numpy.ndarray of int
        ``(n,)`` frequencies, from 1 to ``(p - 1) / 2``.
    """
    _validation.integer(n, "n", minimum=1)
    out: IntArray = (np.argsort(fourier_norms(embedding))[::-1][:n] + 1).astype(np.int64)
    return out


def logit_table(model: ModularMLP) -> FloatArray:
    """The logits of every pair, in :func:`all_pairs` order.

    Parameters
    ----------
    model : ModularMLP
        The model to tabulate.

    Returns
    -------
    numpy.ndarray
        ``(p * p, p)`` logits.
    """
    with nn.no_grad():
        out: FloatArray = model(all_pairs(model.p)).data
    return out


def frequency_directions(p: int, freqs: IntArray) -> FloatArray:
    """Orthonormal functions of ``(a, b)``: ``cos(w_k (a + b))`` and ``sin(w_k (a + b))``.

    Parameters
    ----------
    p : int
        The modulus.
    freqs : numpy.ndarray of int
        The frequencies ``k``, from 1 to ``(p - 1) / 2``.

    Returns
    -------
    numpy.ndarray
        ``(2 * len(freqs), p * p)`` directions, over pairs in :func:`all_pairs` order.

    Examples
    --------
    >>> import numpy as np
    >>> D = frequency_directions(5, np.array([1, 2]))
    >>> bool(np.allclose(D @ D.T, np.eye(4)))
    True
    """
    s = all_pairs(p).sum(axis=1)
    rows = []
    for k in np.asarray(freqs):
        w = 2 * np.pi * int(k) / p
        rows += [np.cos(w * s), np.sin(w * s)]
    D = np.stack(rows)
    out: FloatArray = D / np.linalg.norm(D, axis=1, keepdims=True)
    return out


def restricted_logits(logits: FloatArray, freqs: IntArray) -> FloatArray:
    """Keep only the mean and the key-frequency components over ``(a, b)`` of each logit.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(p * p, p)`` table from :func:`logit_table`.
    freqs : numpy.ndarray of int
        The key frequencies to keep.

    Returns
    -------
    numpy.ndarray
        ``(p * p, p)`` logits.

    Examples
    --------
    >>> import numpy as np
    >>> L = np.random.default_rng(0).normal(size=(25, 5))
    >>> freqs = np.array([1])
    >>> bool(np.allclose(restricted_logits(L, freqs) + excluded_logits(L, freqs), L + L.mean(0)))
    True
    """
    L = np.asarray(logits, dtype=float)
    p = L.shape[1]
    D = frequency_directions(p, freqs)
    out: FloatArray = L.mean(axis=0, keepdims=True) + D.T @ (D @ L)
    return out


def excluded_logits(logits: FloatArray, freqs: IntArray) -> FloatArray:
    """Remove the key-frequency components over ``(a, b)`` from each logit.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(p * p, p)`` table from :func:`logit_table`.
    freqs : numpy.ndarray of int
        The key frequencies to remove.

    Returns
    -------
    numpy.ndarray
        ``(p * p, p)`` logits.
    """
    L = np.asarray(logits, dtype=float)
    D = frequency_directions(L.shape[1], freqs)
    out: FloatArray = L - D.T @ (D @ L)
    return out


def table_loss(logits: FloatArray, rows: IntArray | None = None) -> float:
    """Cross-entropy of a logit table against ``(a + b) mod p``.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(p * p, p)`` table from :func:`logit_table`.
    rows : numpy.ndarray of int, optional
        The pairs to average over, as row indices; all by default.

    Returns
    -------
    float
        Mean loss in nats; ``log p`` for a uniform guess.

    Examples
    --------
    >>> import numpy as np
    >>> bool(np.isclose(table_loss(np.zeros((9, 3))), np.log(3)))
    True
    """
    L = np.asarray(logits, dtype=float)
    p = L.shape[1]
    idx = np.arange(len(L)) if rows is None else np.asarray(rows)
    targets = all_pairs(p)[idx].sum(axis=1) % p
    z = L[idx] - L[idx].max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-logp[np.arange(len(idx)), targets].mean())


def train_grokking(
    p: int = 31,
    d_embed: int = 32,
    hidden: int = 64,
    train_fraction: float = 0.5,
    steps: int = 2000,
    lr: float = 1e-2,
    weight_decay: float = 0.5,
    log_every: int = 50,
    n_key: int = 3,
    seed: int = 0,
) -> GrokRun:
    """Full-batch AdamW on modular addition, logging accuracy and the progress measures.

    The key frequencies are those of the final embedding; the restricted loss is measured
    on every pair and the excluded loss on the training pairs, as in Nanda et al.

    Parameters
    ----------
    p : int, default 31
        The modulus, odd.
    d_embed : int, default 32
        Size of each number's embedding.
    hidden : int, default 64
        Number of ReLU units.
    train_fraction : float, default 0.5
        Share of the ``p * p`` pairs used for training; the rest are the test set.
    steps : int, default 2000
        Optimizer steps.
    lr : float, default 0.01
        Learning rate.
    weight_decay : float, default 0.5
        AdamW weight decay, which drives the late generalization.
    log_every : int, default 50
        Steps between two logged measurements.
    n_key : int, default 3
        Number of key frequencies.
    seed : int, default 0
        Seed of the split and the initial weights.

    Returns
    -------
    GrokRun
        The trained model with its curves and progress measures.

    Examples
    --------
    >>> run = train_grokking(p=5, d_embed=4, hidden=8, steps=20, log_every=10)
    >>> run.steps.tolist(), run.frequency_norms.shape
    ([0, 10, 20], (3, 2))
    """
    _validation.integer(steps, "steps", minimum=1)
    _validation.integer(log_every, "log_every", minimum=1)
    data = datasets.modular_addition(p, train_fraction=train_fraction, seed=seed)
    pairs = all_pairs(p)
    # the dataset enumerates the same pairs in the same order
    train, test = np.asarray(data.train), np.asarray(data.val)
    model = ModularMLP(p, d_embed, hidden, seed=seed)
    opt = nn.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=weight_decay)
    targets = pairs.sum(axis=1) % p
    tables, norms, logged = [], [], []

    def log(step: int) -> None:
        tables.append(logit_table(model))
        norms.append(fourier_norms(model.embed.weight.data))
        logged.append(step)

    for step in range(steps):
        if step % log_every == 0:
            log(step)
        loss = nn.cross_entropy(model(pairs[train]), targets[train])
        opt.zero_grad()
        loss.backward()
        opt.step()
    log(steps)
    freqs = key_frequencies(model.embed.weight.data, n_key)

    def acc(table: FloatArray, rows: IntArray) -> float:
        return float((table[rows].argmax(axis=1) == targets[rows]).mean())

    return GrokRun(
        model=model,
        steps=np.array(logged),
        train_loss=np.array([table_loss(t, train) for t in tables]),
        test_loss=np.array([table_loss(t, test) for t in tables]),
        train_accuracy=np.array([acc(t, train) for t in tables]),
        test_accuracy=np.array([acc(t, test) for t in tables]),
        restricted_loss=np.array([table_loss(restricted_logits(t, freqs)) for t in tables]),
        excluded_loss=np.array([table_loss(excluded_logits(t, freqs), train) for t in tables]),
        frequency_norms=np.stack(norms),
        key_frequencies=freqs,
    )
