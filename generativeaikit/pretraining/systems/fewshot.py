"""Few-shot learning: a task is specified by solved examples in the input, as in GPT-3."""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.pretraining.core.base import FewShotDocuments, FloatArray, IntArray

__all__ = ["few_shot_accuracy", "few_shot_ceiling", "few_shot_documents", "task_family"]


def task_family(n_tasks: int, n_symbols: int, seed: int = DEFAULT_SEED) -> IntArray:
    """Random tasks, each a one-to-one map of ``n_symbols`` inputs to as many answers.

    Parameters
    ----------
    n_tasks
        Number of tasks. They are drawn independently, so small alphabets can repeat one.
    n_symbols
        Number of inputs, which is also the number of answers.
    seed
        Seed of the random draws.

    Returns
    -------
    numpy.ndarray
        ``(n_tasks, n_symbols)``: entry ``[t, x]`` is the answer of task ``t`` to input
        ``x``.

    Examples
    --------
    >>> generativeaikit.pretraining.task_family(2, 4, seed=0).shape
    (2, 4)
    """
    _validation.integer(n_tasks, "n_tasks", minimum=1)
    _validation.integer(n_symbols, "n_symbols", minimum=2)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    return np.array([rng.permutation(n_symbols) for _ in range(n_tasks)], dtype=np.int64)


def few_shot_documents(
    n: int, shots: int, tasks: IntArray, seed: int | np.random.Generator = DEFAULT_SEED
) -> FewShotDocuments:
    """Documents made of ``shots`` solved examples of one hidden task, a query and its answer.

    The inputs of a document are all different, so no answer can be copied from an earlier
    example: the examples only say which task it is.

    Parameters
    ----------
    n
        Number of documents.
    shots
        Solved examples before the query; fewer than the number of symbols.
    tasks
        ``(n_tasks, n_symbols)`` array from :func:`task_family`.
    seed
        Seed, or a generator to draw from.

    Returns
    -------
    generativeaikit.pretraining.core.base.FewShotDocuments
        Token ids and hidden tasks. Input ``x`` is token ``x`` and answer ``y`` is token
        ``n_symbols + y``, so the vocabulary has ``2 n_symbols`` tokens.

    Examples
    --------
    >>> pt = generativeaikit.pretraining
    >>> docs = pt.few_shot_documents(3, 2, pt.task_family(4, 8), seed=0)
    >>> docs.ids.shape
    (3, 6)
    """
    _validation.integer(n, "n", minimum=1)
    _validation.integer(shots, "shots", minimum=0)
    _validation.array(tasks, "tasks", ndim=2, kind="iu")
    n_symbols = tasks.shape[1]
    if shots >= n_symbols:
        raise ValueError(f"{shots} shots and a query need more than {n_symbols} symbols")
    rng = np.random.default_rng(seed)
    task = rng.integers(0, len(tasks), n)
    x = np.argsort(rng.random((n, n_symbols)), axis=1)[:, : shots + 1]
    ids = np.empty((n, 2 * shots + 2), dtype=np.int64)
    ids[:, ::2] = x
    ids[:, 1::2] = n_symbols + tasks[task[:, None], x]
    return FewShotDocuments(ids, task)


def few_shot_accuracy(model: nn.Module, docs: FewShotDocuments) -> FloatArray:
    """Accuracy of a causal model after 0, 1, 2, ... solved examples.

    Nothing is trained: the examples are only read.

    Parameters
    ----------
    model
        Causal model that maps ids ``(B, T)`` to logits ``(B, T, V)``.
    docs
        Documents from :func:`few_shot_documents`.

    Returns
    -------
    numpy.ndarray
        ``(shots + 1,)``: entry ``k`` is the fraction of correct answers to input ``k + 1``,
        which has ``k`` solved examples before it.
    """
    with nn.no_grad():
        logits = model(docs.ids[:, :-1]).data[:, ::2]
    out: FloatArray = np.mean(logits.argmax(-1) == docs.ids[:, 1::2], axis=0)
    return out


def few_shot_ceiling(docs: FewShotDocuments, tasks: IntArray) -> FloatArray:
    """Accuracy of the best possible reader, who knows every task but not which one it is.

    That reader keeps the tasks that agree with the examples so far and gives the answer
    that most of them share.

    Parameters
    ----------
    docs
        Documents from :func:`few_shot_documents`.
    tasks
        The tasks they were drawn from.

    Returns
    -------
    numpy.ndarray
        ``(shots + 1,)`` accuracies, in the order of :func:`few_shot_accuracy`.

    Examples
    --------
    >>> pt = generativeaikit.pretraining
    >>> tasks = np.array([[0, 1, 2], [1, 2, 0]])
    >>> docs = pt.few_shot_documents(2000, 1, tasks, seed=0)
    >>> pt.few_shot_ceiling(docs, tasks).round(1).tolist()
    [0.5, 1.0]
    """
    _validation.array(tasks, "tasks", ndim=2, kind="iu")
    n_symbols = tasks.shape[1]
    x, y = docs.ids[:, ::2], docs.ids[:, 1::2] - n_symbols
    alive = np.ones((len(x), len(tasks)), dtype=bool)
    out = np.empty(x.shape[1])
    for k in range(x.shape[1]):
        answers = tasks[:, x[:, k]].T  # (documents, tasks)
        votes = np.stack([(alive & (answers == a)).sum(1) for a in range(n_symbols)], axis=1)
        out[k] = np.mean(votes.argmax(1) == y[:, k])
        alive &= answers == y[:, k, None]
    return out
