"""Faith and Fate: limits of transformers on composing steps (Dziri et al. 2023).

Long multiplication is a graph of small steps, and the graph grows with the number of
digits. A transformer trained to write only the product gets the digits that depend on a
few input digits and fails on those that need the whole graph. Which digits are easy
can be read from the task alone, as the relative information gain of an output digit
given a few input digits.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence

import numpy as np

from generativeaikit import _validation, neural
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.reasoning.systems.formats import examples
from generativeaikit.reasoning.systems.lm import complete, fit, make_lm

__all__ = [
    "digit_accuracy",
    "multiplication_split",
    "multiplications",
    "relative_information_gain",
    "train_multiplication",
]


def _product(problem: str) -> str:
    a, b = problem.rstrip("=").split("*")
    return str(int(a) * int(b))


def multiplications(digits_a: int, digits_b: int) -> tuple[str, ...]:
    """Every problem ``"a*b="`` with operands of exactly these sizes.

    Parameters
    ----------
    digits_a, digits_b
        Digits of each operand; the one-digit operands include 0.

    Returns
    -------
    tuple of str
        The problems, in numerical order.

    Examples
    --------
    >>> len(multiplications(2, 1)), multiplications(2, 1)[13]
    (900, '11*3=')
    """
    _validation.integer(digits_a, "digits_a", 1)
    _validation.integer(digits_b, "digits_b", 1)
    ranges = [range(0 if d == 1 else 10 ** (d - 1), 10**d) for d in (digits_a, digits_b)]
    return tuple(f"{a}*{b}=" for a in ranges[0] for b in ranges[1])


def multiplication_split(
    sizes: Sequence[tuple[int, int]], held_out: float = 0.2, seed: int = DEFAULT_SEED
) -> tuple[dict[tuple[int, int], tuple[str, ...]], dict[tuple[int, int], tuple[str, ...]]]:
    """Split every problem of each size at random into training and held-out sets.

    Parameters
    ----------
    sizes
        Pairs of operand sizes, in digits.
    held_out
        Share of the problems of each size kept for testing.
    seed
        Seed of the split.

    Returns
    -------
    train, test : dict of tuple to tuple of str
        The problems of each size.

    Examples
    --------
    >>> train, test = multiplication_split([(1, 1)], seed=0)
    >>> len(train[1, 1]), len(test[1, 1])
    (80, 20)
    """
    _validation.probability(held_out, "held_out")
    rng = np.random.default_rng(seed)
    train, test = {}, {}
    for size in sizes:
        problems = multiplications(*size)
        order = rng.permutation(len(problems))
        cut = round(held_out * len(problems))
        test[size] = tuple(problems[i] for i in order[:cut])
        train[size] = tuple(problems[i] for i in order[cut:])
    return train, test


def train_multiplication(
    train: dict[tuple[int, int], tuple[str, ...]], steps: int, seed: int = DEFAULT_SEED
) -> neural.TinyGPT:
    """Train a small transformer to write products with no intermediate steps.

    Parameters
    ----------
    train
        Training problems of each size. Smaller sets are repeated, by the square root of
        how much smaller they are, so the easy sizes are not drowned out.
    steps
        Number of AdamW updates.
    seed
        Seed of the initial weights and the minibatches.

    Returns
    -------
    generativeaikit.neural.TinyGPT
        The trained model.

    Examples
    --------
    >>> train_multiplication({(1, 1): multiplications(1, 1)}, steps=2).config.context
    7
    """
    largest = max(map(len, train.values()))
    problems = [
        p
        for group in train.values()
        for p in group * max(1, round(float(np.sqrt(largest / len(group)))))
    ]
    answers = [_product(p) + "." for p in problems]
    context = max(len(p) + len(a) for p, a in zip(problems, answers, strict=True))
    model = make_lm(context=context, seed=seed)
    fit(model, examples(problems, answers), steps, seed=seed)
    return model


def digit_accuracy(model: neural.TinyGPT, problems: Sequence[str]) -> dict[str, float]:
    """Greedy accuracy on the whole product and on single digits of it.

    Parameters
    ----------
    model
        A model that writes products directly.
    problems
        Multiplication problems ``"a*b="``.

    Returns
    -------
    dict of str to float
        ``"whole answer"``, ``"first digit"``, ``"tens digit"`` (0 for products below 10)
        and ``"last digit"``.

    Examples
    --------
    >>> from generativeaikit.reasoning.systems.lm import make_lm
    >>> sorted(digit_accuracy(make_lm(seed=0), ["3*4="]))
    ['first digit', 'last digit', 'tens digit', 'whole answer']
    """
    written = [a.rstrip(".") for a in complete(model, problems, max_new=None)]
    pairs = [(a, _product(p)) for a, p in zip(written, problems, strict=True)]
    return {
        "whole answer": float(np.mean([a == b for a, b in pairs])),
        "first digit": float(np.mean([a[:1] == b[0] for a, b in pairs])),
        "tens digit": float(np.mean([a.zfill(2)[-2] == b.zfill(2)[-2] for a, b in pairs])),
        "last digit": float(np.mean([a[-1:] == b[-1] for a, b in pairs])),
    }


def _entropy(labels: Sequence[Hashable]) -> float:
    counts: dict[Hashable, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    p = np.array(list(counts.values())) / len(labels)
    return float(-(p * np.log(p)).sum())


def relative_information_gain(x: Sequence[Hashable], y: Sequence[Hashable]) -> float:
    r"""Share of the entropy of ``y`` that ``x`` removes, ``(H(y) - H(y | x)) / H(y)``.

    Parameters
    ----------
    x
        One observed value per problem, such as a pair of input digits.
    y
        One output value per problem, such as a digit of the product.

    Returns
    -------
    float
        1 when ``x`` settles ``y``, 0 when it says nothing about it.

    Raises
    ------
    ValueError
        Sequences of different lengths, or a constant ``y``, which has no entropy.

    References
    ----------
    Dziri, N. et al. (2023). Faith and fate: limits of transformers on compositionality.
    NeurIPS 36. arXiv:2305.18654.

    Examples
    --------
    >>> relative_information_gain([0, 0, 1, 1], "aabb")
    1.0
    >>> relative_information_gain([0, 1, 0, 1], "aabb")
    0.0
    """
    if len(x) != len(y):
        raise ValueError("x and y must have equal length")
    h = _entropy(y)
    if h == 0:
        raise ValueError("y is constant")
    joint = _entropy(list(zip(x, y, strict=True)))
    return (h - (joint - _entropy(x))) / h
