"""Associative recall: where fixed-size recurrent memories fail and softmax attention does not.

A sequence ``k1 v1 ... kP vP q`` from ``generativeaikit.datasets.associative_recall`` is written
into each memory with fixed random unit key embeddings in :math:`\\mathbb R^d` and one-hot
values, then read with the query. Softmax attention keeps every pair and recalls exactly; a
linear memory is a :math:`d \\times d_v` matrix, so beyond about :math:`d` pairs the keys
interfere (Schlag, Irie and Schmidhuber, 2021), and a decaying memory forgets distant pairs.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import datasets as ds
from generativeaikit.recurrent.core.base import RecallCurve
from generativeaikit.recurrent.systems.delta import delta_rule_recurrent, efla_recurrent
from generativeaikit.recurrent.systems.linear_attention import (
    feature_map,
    linear_attention_recurrent,
)
from generativeaikit.recurrent.systems.retention import retention_recurrent
from generativeaikit.recurrent.utils.checks import FloatArray, float_array

__all__ = [
    "METHODS",
    "induction_vs_length",
    "key_embeddings",
    "memory_read",
    "recall_vs_distance",
    "recall_vs_pairs",
]

METHODS: tuple[str, ...] = ("softmax", "linear", "additive", "delta", "efla", "retention")
"""Names of the memories compared, softmax attention and five linear-time recurrent memories."""


def key_embeddings(n: int, d: int, seed: int) -> FloatArray:
    """``(n, d)`` random unit vectors, one per token id.

    Parameters
    ----------
    n
        Number of token ids.
    d
        Dimension of each embedding.
    seed
        Seed of the random directions.

    Returns
    -------
    numpy.ndarray
        ``(n, d)`` embeddings, each row of norm 1.

    Examples
    --------
    >>> import numpy as np
    >>> bool(np.allclose(np.linalg.norm(key_embeddings(4, 3, seed=0), axis=1), 1.0))
    True
    """
    _validation.integer(n, "n", 1)
    _validation.integer(d, "d", 1)
    _validation.seed(seed)
    E = np.random.default_rng(seed).normal(size=(n, d))
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def memory_read(
    method: str,
    keys: FloatArray,
    values: FloatArray,
    query: FloatArray,
    beta: float = 32.0,
    gamma: float = 0.8,
) -> FloatArray:
    """Write ``(keys[i], values[i])`` in order into a memory and read it with ``query``.

    Parameters
    ----------
    method
        One of :data:`METHODS`: ``"softmax"`` (attention with inverse temperature
        ``beta``), ``"linear"`` (``elu + 1`` features, normalized), ``"additive"`` (fast
        weights), ``"delta"`` (delta rule, :math:`\\beta = 1`), ``"efla"`` (exact flow) or
        ``"retention"`` (decay ``gamma``).
    keys
        ``(P, d)`` key embeddings.
    values
        ``(P, d_v)`` values.
    query
        ``(d,)`` query.
    beta
        Inverse temperature of ``"softmax"``; the others ignore it.
    gamma
        Decay per written pair of ``"retention"``, in ``[0, 1]``; the others ignore it.

    Returns
    -------
    numpy.ndarray
        ``(d_v,)`` read-out.

    Raises
    ------
    ValueError
        Unknown ``method`` or mismatched shapes.

    Examples
    --------
    >>> import numpy as np
    >>> K = np.eye(3)
    >>> memory_read("delta", K, 2.0 * K, K[1]).tolist()
    [0.0, 2.0, 0.0]
    """
    K = float_array(keys, "keys", 2)
    V = float_array(values, "values", 2)
    q = float_array(query, "query", 1)
    if V.shape[0] != K.shape[0] or q.shape[0] != K.shape[1]:
        raise ValueError("keys, values and query have mismatched shapes")
    if method == "softmax":
        s = beta * (K @ q)
        w = np.exp(s - np.max(s))
        return np.asarray((w / w.sum()) @ V, dtype=np.float64)
    if method == "linear":
        S = linear_attention_recurrent(K, K, V).state
        z = feature_map(K).sum(axis=0)
        fq = feature_map(q)
        return np.asarray((fq @ S) / (fq @ z), dtype=np.float64)
    if method == "additive":
        return np.asarray(q @ (K.T @ V), dtype=np.float64)
    if method == "delta":
        return np.asarray(q @ delta_rule_recurrent(K, K, V).state, dtype=np.float64)
    if method == "efla":
        return np.asarray(q @ efla_recurrent(K, K, V).state, dtype=np.float64)
    if method == "retention":
        return np.asarray(q @ retention_recurrent(K, K, V, gamma).state, dtype=np.float64)
    raise ValueError(f"method must be one of {METHODS}, not {method!r}")


def _methods(methods: tuple[str, ...]) -> None:
    if not methods or any(m not in METHODS for m in methods):
        raise ValueError(f"methods must be a non-empty subset of {METHODS}")


def _recall_accuracy(
    tokens: npt.NDArray[np.int64],
    methods: tuple[str, ...],
    n_keys: int,
    n_values: int,
    E: FloatArray,
    gamma: float,
) -> FloatArray:
    """Accuracy of each method on ``k1 v1 ... kP vP q v`` rows."""
    correct = np.zeros(len(methods))
    eye = np.eye(n_values)
    for row in tokens:
        K = E[row[0:-2:2]]
        V = eye[row[1:-2:2] - n_keys]
        q, target = E[row[-2]], row[-1] - n_keys
        for i, m in enumerate(methods):
            correct[i] += int(np.argmax(memory_read(m, K, V, q, gamma=gamma)) == target)
    return np.asarray(correct / tokens.shape[0], dtype=np.float64)


def recall_vs_pairs(
    pairs: tuple[int, ...],
    d: int = 16,
    n: int = 32,
    methods: tuple[str, ...] = METHODS,
    n_keys: int = 64,
    n_values: int = 16,
    gamma: float = 0.8,
    seed: int = 0,
) -> RecallCurve:
    """Recall accuracy against the number of stored pairs with ``d``-dimensional keys.

    Parameters
    ----------
    pairs
        Numbers of key-value pairs to sweep, each at most ``n_keys``.
    d
        Key dimension, the size of each linear memory's rows.
    n
        Sequences per point.
    methods
        Memories to compare, a non-empty subset of :data:`METHODS`.
    n_keys
        Number of distinct key tokens.
    n_values
        Number of distinct value tokens, so chance accuracy is ``1 / n_values``.
    gamma
        Decay of the ``"retention"`` memory, in ``[0, 1]``; the others ignore it.
    seed
        Seed of the key embeddings; the sequences of point ``j`` use ``seed + 1 + j``.

    Returns
    -------
    RecallCurve
        One row per method, one column per entry of ``pairs``.

    Raises
    ------
    ValueError
        Empty ``pairs`` or an unknown method.

    Examples
    --------
    >>> c = recall_vs_pairs((2,), n=4, methods=("softmax",))
    >>> c.of("softmax").tolist()
    [1.0]
    """
    _methods(methods)
    if not pairs:
        raise ValueError("pairs must not be empty")
    E = key_embeddings(n_keys, d, seed)
    acc = np.stack(
        [
            _recall_accuracy(
                ds.associative_recall(n, P, n_keys, n_values, seed + 1 + j).tokens,
                methods,
                n_keys,
                n_values,
                E,
                gamma,
            )
            for j, P in enumerate(pairs)
        ],
        axis=1,
    )
    return RecallCurve(methods=tuple(methods), x=np.asarray(pairs, dtype=np.int64), accuracy=acc)


def recall_vs_distance(
    pairs: int,
    distances: tuple[int, ...],
    d: int = 16,
    n: int = 32,
    methods: tuple[str, ...] = METHODS,
    n_keys: int = 64,
    n_values: int = 16,
    gamma: float = 0.8,
    seed: int = 0,
) -> RecallCurve:
    """Recall accuracy against how many pairs were written after the queried one.

    Distance ``0`` queries the last pair and ``pairs - 1`` the first.

    Parameters
    ----------
    pairs
        Number of key-value pairs in every sequence, at most ``n_keys``.
    distances
        Distances to sweep, each in ``[0, pairs)``.
    d
        Key dimension, the size of each linear memory's rows.
    n
        Sequences per point.
    methods
        Memories to compare, a non-empty subset of :data:`METHODS`.
    n_keys
        Number of distinct key tokens.
    n_values
        Number of distinct value tokens, so chance accuracy is ``1 / n_values``.
    gamma
        Decay of the ``"retention"`` memory, in ``[0, 1]``; the others ignore it.
    seed
        Seed of the key embeddings; the sequences of point ``j`` use ``seed + 1 + j``.

    Returns
    -------
    RecallCurve
        One row per method, one column per entry of ``distances``.

    Raises
    ------
    ValueError
        A distance outside ``[0, pairs)`` or an unknown method.

    Examples
    --------
    >>> c = recall_vs_distance(4, (0, 3), n=4, methods=("retention",), gamma=0.1)
    >>> c.of("retention").tolist()
    [1.0, 0.5]
    """
    _methods(methods)
    if not distances or any(not 0 <= g < pairs for g in distances):
        raise ValueError(f"distances must lie in [0, {pairs})")
    E = key_embeddings(n_keys, d, seed)
    cols = []
    for j, g in enumerate(distances):
        task = ds.associative_recall(
            n, pairs, n_keys, n_values, seed + 1 + j, query_index=pairs - 1 - g
        )
        cols.append(_recall_accuracy(task.tokens, methods, n_keys, n_values, E, gamma))
    return RecallCurve(
        methods=tuple(methods),
        x=np.asarray(distances, dtype=np.int64),
        accuracy=np.stack(cols, axis=1),
    )


def induction_vs_length(
    lengths: tuple[int, ...],
    vocab_size: int = 16,
    d: int = 16,
    n: int = 32,
    methods: tuple[str, ...] = METHODS,
    gamma: float = 0.8,
    seed: int = 0,
) -> RecallCurve:
    """Induction-head accuracy against context length.

    Each memory stores (previous token, current token) pairs, as a previous-token head
    feeding a copying head does, and is read with the last context token ``A`` to
    predict the token ``B`` that followed it (Olsson et al., 2022).

    Parameters
    ----------
    lengths
        Context lengths in tokens to sweep.
    vocab_size
        Number of token ids, so chance accuracy is ``1 / vocab_size``.
    d
        Dimension of the token embeddings used as keys.
    n
        Sequences per point.
    methods
        Memories to compare, a non-empty subset of :data:`METHODS`.
    gamma
        Decay of the ``"retention"`` memory, in ``[0, 1]``; the others ignore it.
    seed
        Seed of the token embeddings; the sequences of point ``j`` use ``seed + 1 + j``.

    Returns
    -------
    RecallCurve
        One row per method, one column per entry of ``lengths``.

    Raises
    ------
    ValueError
        Empty ``lengths`` or an unknown method.

    Examples
    --------
    >>> induction_vs_length((6,), n=4, methods=("softmax",)).of("softmax").tolist()
    [1.0]
    """
    _methods(methods)
    if not lengths:
        raise ValueError("lengths must not be empty")
    E = key_embeddings(vocab_size, d, seed)
    eye = np.eye(vocab_size)
    acc = np.zeros((len(methods), len(lengths)))
    for j, L in enumerate(lengths):
        tokens = ds.induction(n, L, vocab_size, seed + 1 + j).tokens
        for row in tokens:
            ctx, target = row[:-1], row[-1]
            K, V, q = E[ctx[:-2]], eye[ctx[1:-1]], E[ctx[-1]]
            for i, m in enumerate(methods):
                acc[i, j] += int(np.argmax(memory_read(m, K, V, q, gamma=gamma)) == target)
    return RecallCurve(
        methods=tuple(methods), x=np.asarray(lengths, dtype=np.int64), accuracy=acc / n
    )
