r"""Maximum-entropy language models (Rosenfeld; Berger and the Della Pietras, 1996).

An n-gram model can only condition on the last words in a block. A maximum-entropy
model takes any set of yes-or-no questions about the history and the next token,
and is the flattest distribution that answers each as often as the training text
does. That distribution is a softmax of a weighted sum: the output layer of every
later neural language model.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from generativeaikit import _validation
from generativeaikit.ngrams.core.base import IntArray, MaxEntModel
from generativeaikit.ngrams.systems.counts import windows

__all__ = ["train_maxent"]


def train_maxent(
    ids: IntArray, vocab_size: int, offsets: Sequence[int] = (1,), iterations: int = 100
) -> MaxEntModel:
    r"""Fit a maximum-entropy model by generalized iterative scaling.

    The features are the next token :math:`w` itself, and for each offset
    :math:`k` the pair of :math:`w` with the token :math:`k` places before it.
    Pairs never seen in training have no feature (weight 0). At most
    :math:`C = 1 + |\text{offsets}|` features are on at once, and each round
    moves every weight towards matching its feature's count:

    .. math::

       \lambda_i \leftarrow \lambda_i
       + \frac{1}{C} \ln \frac{\tilde{E}[f_i]}{E_\lambda[f_i]}.

    No round lowers the training likelihood, and the limit is its maximum. There
    is no regularization except stopping early.

    Parameters
    ----------
    ids
        The training token ids, each in ``[0, vocab_size)``.
    vocab_size
        Vocabulary size ``V``. The weights take ``(1 + len(offsets) * V) * V``
        numbers, so this suits letters and small word lists.
    offsets
        Which earlier tokens to look at: ``(1,)`` gives a bigram model, ``(1, 2)``
        adds the token two back *without* joining the two into a trigram.
    iterations
        How many scaling rounds to run.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.MaxEntModel
        The fitted model, with its training loss per round.

    Raises
    ------
    ValueError
        ``offsets`` is empty, repeats a value or has one below 1, or ``ids`` is
        too short or out of range.

    References
    ----------
    A. L. Berger, S. A. Della Pietra and V. J. Della Pietra, "A maximum entropy
    approach to natural language processing", *Computational Linguistics* 22(1),
    39-71 (1996). J. N. Darroch and D. Ratcliff, "Generalized iterative scaling
    for log-linear models", *Annals of Mathematical Statistics* 43(5), 1470-1480
    (1972).

    Examples
    --------
    >>> model = train_maxent(np.array([0, 1, 0, 1, 0, 2, 0]), 3)
    >>> model.prob(np.array([[0], [0]]), np.array([1, 2])).round(2).tolist()
    [0.65, 0.33]
    """
    _validation.integer(vocab_size, "vocab_size", 1)
    _validation.integer(iterations, "iterations", 1)
    offs = tuple(int(k) for k in offsets)
    if not offs or min(offs) < 1 or len(set(offs)) != len(offs):
        raise ValueError("offsets must be distinct positive integers")
    arr = np.asarray(_validation.array(ids, "ids", ndim=1, kind="iu"), dtype=np.int64)
    if arr.size <= max(offs):
        raise ValueError("ids must be longer than the largest offset")
    if arr.min() < 0 or arr.max() >= vocab_size:
        raise ValueError("ids must lie in [0, vocab_size)")
    V = vocab_size
    rows = windows(arr, max(offs) + 1)
    used = rows[:, [max(offs) - k for k in offs]]
    # One row per distinct history, so a round costs (histories x V), not (tokens x V).
    histories, which = np.unique(used, axis=0, return_inverse=True)
    counts = np.zeros((len(histories), V))
    np.add.at(counts, (which.reshape(-1), rows[:, -1]), 1.0)
    totals = counts.sum(1, keepdims=True)

    def feature_sums(table: np.ndarray) -> list[np.ndarray]:
        sums = [table.sum(0)]
        for j in range(len(offs)):
            pair = np.zeros((V, V))
            np.add.at(pair, histories[:, j], table)
            sums.append(pair)
        return sums

    target = feature_sums(counts)
    weights = [np.zeros_like(t) for t in target]
    loss = np.empty(iterations)
    for i in range(iterations):
        model = MaxEntModel(V, offs, weights[0], np.stack(weights[1:]), loss)
        logp = model.log_probs(histories)
        loss[i] = -(counts * logp).sum() / totals.sum()
        for w, seen, expected in zip(
            weights, target, feature_sums(totals * np.exp(logp)), strict=True
        ):
            on = seen > 0
            w[on] += np.log(seen[on] / expected[on]) / (1 + len(offs))
    return MaxEntModel(V, offs, weights[0], np.stack(weights[1:]), loss)
