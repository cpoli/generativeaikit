"""Irrelevant context: a number that should be ignored gets used.

Shi et al. (2023) add one irrelevant sentence to grade-school problems, and GSM-Symbolic
(Mirzadeh et al. 2024) adds a clause that sounds relevant but changes nothing. Accuracy
falls in both. Here a problem is four clauses and a running total: ``+2`` adds two and
``#2`` mentions a two that does not count.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from generativeaikit import _validation, neural
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.reasoning.core.base import AccuracyTable
from generativeaikit.reasoning.systems.formats import Examples, examples
from generativeaikit.reasoning.systems.lm import complete, fit, make_lm

__all__ = ["clause_problems", "distractor_table", "train_clauses"]

_CLAUSES = 4


def clause_problems(n: int, irrelevant: Sequence[int] = (0,), seed: int = DEFAULT_SEED) -> Examples:
    """Write four-clause sums, some of whose clauses do not count.

    Parameters
    ----------
    n
        Number of problems.
    irrelevant
        Numbers of clauses, 0 to 3, written ``#d`` instead of ``+d`` and left out of the
        total. Each problem draws one of them.
    seed
        Seed of the numbers, which are 1 or 2, and of the clauses chosen.

    Returns
    -------
    Examples
        Prompts such as ``"+2#1+1+2="`` with completions ``"2,2,3,5."``: the total after
        every clause.

    Raises
    ------
    ValueError
        An entry of ``irrelevant`` outside 0 to 3, or none.

    Examples
    --------
    >>> e = clause_problems(1, irrelevant=(1,), seed=0)
    >>> e.prompts[0], e.completions[0]
    ('+2#2+2+1=', '2,2,4,5.')
    """
    _validation.integer(n, "n", 1)
    if not irrelevant or not all(0 <= k < _CLAUSES for k in irrelevant):
        raise ValueError(f"irrelevant must hold numbers from 0 to {_CLAUSES - 1}")
    rng = np.random.default_rng(seed)
    numbers = rng.integers(1, 3, (n, _CLAUSES))
    dropped = rng.choice(np.array(irrelevant), n)
    counts = np.argsort(rng.random((n, _CLAUSES)), axis=1) >= dropped[:, None]
    totals = np.cumsum(numbers * counts, axis=1)
    prompts = [
        "".join(("+" if c else "#") + str(d) for c, d in zip(cs, ds, strict=True)) + "="
        for cs, ds in zip(counts, numbers, strict=True)
    ]
    return examples(prompts, [",".join(map(str, row)) + "." for row in totals])


def train_clauses(
    irrelevant: Sequence[int] = (0,),
    steps: int = 600,
    n_train: int = 4000,
    seed: int = DEFAULT_SEED,
) -> neural.TinyGPT:
    """Train a 25k-parameter transformer to keep a running total.

    Parameters
    ----------
    irrelevant
        Numbers of irrelevant clauses in the training problems, drawn uniformly. The
        default never shows any.
    steps
        Training steps of 64 problems.
    n_train
        Number of training problems.
    seed
        Seed of the data, the weights and the batches.

    Returns
    -------
    TinyGPT
        The trained model.

    Examples
    --------
    >>> train_clauses(steps=1, n_train=8, seed=0).num_parameters() < 30_000
    True
    """
    model = make_lm(context=20, seed=seed)
    fit(model, clause_problems(n_train, irrelevant, seed), steps, seed=seed)
    return model


def distractor_table(
    model: neural.TinyGPT, irrelevant: Sequence[int] = (0, 1, 2, 3), n: int = 300, seed: int = 99
) -> AccuracyTable:
    """Score final answers as the number of irrelevant clauses grows.

    Parameters
    ----------
    model
        A model from :func:`train_clauses`.
    irrelevant
        Numbers of irrelevant clauses to test. The problems always have four clauses, so
        their length never changes.
    n
        Problems per setting.
    seed
        Seed of the test problems.

    Returns
    -------
    AccuracyTable
        Rows ``"correct"`` and ``"adds every number"``, the share of final totals equal to
        the right one and to the sum over all four clauses. They agree at 0.

    References
    ----------
    Shi, F. et al. (2023). Large language models can be easily distracted by irrelevant
    context. ICML. arXiv:2302.00093.
    Mirzadeh, I. et al. (2024). GSM-Symbolic: understanding the limitations of
    mathematical reasoning in large language models. arXiv:2410.05229.

    Examples
    --------
    >>> table = distractor_table(train_clauses(steps=1, n_train=8, seed=0), (0, 1), n=10)
    >>> sorted(table.accuracy)
    ['adds every number', 'correct']
    """
    right, everything = [], []
    for k in irrelevant:
        data = clause_problems(n, (k,), seed)
        final = [w.rstrip(".").split(",")[-1] for w in complete(model, data.prompts, max_new=9)]
        true = [c.rstrip(".").split(",")[-1] for c in data.completions]
        total = [str(sum(int(d) for d in p if d.isdigit())) for p in data.prompts]
        right.append(float(np.mean([a == b for a, b in zip(final, true, strict=True)])))
        everything.append(float(np.mean([a == b for a, b in zip(final, total, strict=True)])))
    rows = {"correct": np.array(right), "adds every number": np.array(everything)}
    return AccuracyTable(np.array(irrelevant), rows)
