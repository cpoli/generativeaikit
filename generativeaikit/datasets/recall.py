"""Associative recall and the induction-head pattern ``[A][B] ... [A] -> [B]``.

Both tasks put the answer earlier in the context and ask the model to fetch
it, which softmax attention does easily and fixed-size recurrent states do
only up to their capacity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.datasets.formal import SequenceTask

__all__ = ["RecallTask", "associative_recall", "induction"]

IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class RecallTask(SequenceTask):
    """A :class:`~generativeaikit.datasets.formal.SequenceTask` that also records the queried pair.

    Attributes
    ----------
    query_index
        ``(n,)`` index of the key-value pair the query asks about, for
        accuracy-against-position curves.
    """

    query_index: IntArray


def associative_recall(
    n: int,
    pairs: int,
    n_keys: int,
    n_values: int,
    seed: int,
    query_index: int | None = None,
) -> RecallTask:
    """Return ``k1 v1 ... kP vP q v`` sequences where ``q`` is one of the keys.

    Keys are distinct within a sequence, so the answer ``v`` (the value that
    followed ``q``) is unique. Keys have ids ``0..n_keys-1`` and values
    ``n_keys..n_keys+n_values-1``.

    Parameters
    ----------
    n
        Number of sequences.
    pairs
        Key-value pairs per sequence, at most ``n_keys``.
    n_keys, n_values
        Sizes of the key and value vocabularies.
    seed
        Random seed.
    query_index
        Query this pair in every sequence; by default the pair is uniform.

    Returns
    -------
    RecallTask
        ``(n, 2 * pairs + 2)`` tokens; the mask marks the last position.

    Raises
    ------
    ValueError
        ``pairs`` is below 1 or above ``n_keys``, or ``query_index`` is out of range.

    References
    ----------
    Ba, J. et al. (2016). Using fast weights to attend to the recent past. NIPS.
    Arora, S. et al. (2023). Zoology: measuring and improving recall in
    efficient language models. arXiv:2312.04927.

    Examples
    --------
    >>> t = associative_recall(1, pairs=3, n_keys=5, n_values=5, seed=0)
    >>> " ".join(t.vocab[i] for i in t.tokens[0])
    'k3 v3 k2 v4 k1 v2 k2 v4'
    """
    _validation.integer(n, "n", 1)
    _validation.integer(pairs, "pairs", 1)
    _validation.integer(n_keys, "n_keys", 1)
    _validation.integer(n_values, "n_values", 1)
    _validation.seed(seed)
    if pairs > n_keys:
        raise ValueError("pairs must be at most n_keys, so that keys are distinct")
    if query_index is not None:
        _validation.integer(query_index, "query_index")
        if query_index >= pairs:
            raise ValueError("query_index must be below pairs")
    rng = np.random.default_rng(seed)
    keys = np.argsort(rng.random((n, n_keys)), axis=1)[:, :pairs]
    values = rng.integers(0, n_values, size=(n, pairs)) + n_keys
    if query_index is None:
        q = rng.integers(0, pairs, size=n)
    else:
        q = np.full(n, query_index)
    rows = np.arange(n)
    tokens = np.empty((n, 2 * pairs + 2), dtype=np.int64)
    tokens[:, 0 : 2 * pairs : 2] = keys
    tokens[:, 1 : 2 * pairs : 2] = values
    tokens[:, -2] = keys[rows, q]
    tokens[:, -1] = values[rows, q]
    mask = np.zeros(tokens.shape, dtype=bool)
    mask[:, -1] = True
    vocab = (*(f"k{i}" for i in range(n_keys)), *(f"v{i}" for i in range(n_values)))
    return RecallTask(tokens=tokens, mask=mask, vocab=vocab, query_index=q.astype(np.int64))


def induction(n: int, length: int, vocab_size: int, seed: int) -> SequenceTask:
    """Return random sequences ending in ``... [A][B] ... [A] -> [B]``.

    ``length`` random tokens contain ``A`` exactly once, followed by ``B``; then
    ``A`` repeats as the last context token and the target is ``B``. Only an
    induction circuit (a previous-token head feeding a copying head) solves it.

    Parameters
    ----------
    n
        Number of sequences.
    length
        Context length before the target, at least 4.
    vocab_size
        Number of token ids, at least 3.
    seed
        Random seed.

    Returns
    -------
    SequenceTask
        ``(n, length + 1)`` tokens; the mask marks the last (target) position.

    Raises
    ------
    ValueError
        ``length`` is below 4 or ``vocab_size`` below 3.

    References
    ----------
    Olsson, C. et al. (2022). In-context learning and induction heads.
    Transformer Circuits Thread.

    Examples
    --------
    >>> t = induction(1, length=6, vocab_size=5, seed=0)
    >>> t.tokens[0].tolist()
    [4, 2, 1, 1, 0, 4, 2]
    """
    _validation.integer(n, "n", 1)
    _validation.integer(length, "length", 4)
    _validation.integer(vocab_size, "vocab_size", 3)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    a = rng.integers(0, vocab_size, size=n)
    # filler tokens avoid A: draw from vocab_size - 1 symbols and skip over A
    filler = rng.integers(0, vocab_size - 1, size=(n, length + 1))
    tokens = filler + (filler >= a[:, None])
    pos = rng.integers(0, length - 2, size=n)  # A at pos, B at pos + 1, before the query
    rows = np.arange(n)
    tokens[rows, pos] = a
    tokens[:, -2] = a
    tokens[:, -1] = tokens[rows, pos + 1]
    mask = np.zeros(tokens.shape, dtype=bool)
    mask[:, -1] = True
    return SequenceTask(
        tokens=tokens.astype(np.int64), mask=mask, vocab=tuple(str(i) for i in range(vocab_size))
    )
