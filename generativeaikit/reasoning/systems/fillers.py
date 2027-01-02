"""Filler tokens: what a chain of thought does besides spell out steps.

Goyal et al. (2023) append learnable pause tokens to a prompt, and Pfau et al. (2024)
replace a chain of thought by dots. The extra positions carry no information, but each is
one more column of hidden states that the network computes before it must answer. Two
tasks separate what such columns can do. Both read four or six digits ``x``, a query
``q`` and a fixed random table.

- ``"parallel"``: the answer is the sum of ``table[x_i, q]``. Every term can be looked up
  independently, so one filler per term is enough in principle.
- ``"serial"``: a state starts at ``q`` and each digit permutes it. Step ``i`` needs the
  result of step ``i - 1``, which a filler cannot hand on as a token.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation, neural
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.reasoning.systems.formats import IGNORE, VOCAB, Examples, examples
from generativeaikit.reasoning.systems.lm import complete, make_lm

__all__ = ["FILLER_STYLES", "filler_accuracy", "filler_problems", "train_filler"]

if TYPE_CHECKING:
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    IntArray = np.ndarray

FILLER_STYLES = ("none", "filler", "supervised", "steps")
"""tuple of str: What stands between the question and the answer."""

_RNG = np.random.default_rng(123)
_TABLE = _RNG.integers(0, 3, (10, 10))
_PERMUTATIONS = np.array([_RNG.permutation(4) for _ in range(10)])
_LENGTH = {"parallel": 4, "serial": 6}


def _check(task: str, style: str) -> None:
    if task not in _LENGTH:
        raise ValueError(f"task must be one of {tuple(_LENGTH)}, not {task!r}")
    if style not in FILLER_STYLES:
        raise ValueError(f"style must be one of {FILLER_STYLES}, not {style!r}")


def _solve(task: str, x: IntArray, q: IntArray) -> tuple[IntArray, IntArray]:
    """Intermediate values ``(n, length)`` and answers ``(n,)``."""
    if task == "parallel":
        values: IntArray = _TABLE[x, q[:, None]]
        return values, values.sum(axis=1)
    states, state = np.empty_like(x), q
    for i in range(x.shape[1]):
        state = _PERMUTATIONS[x[:, i], state]
        states[:, i] = state
    return states, state


def filler_problems(task: str, style: str, n: int, seed: int = DEFAULT_SEED) -> Examples:
    """Write problems whose intermediate steps are absent, blank or spelled out.

    Parameters
    ----------
    task
        ``"parallel"`` (sum of four table lookups) or ``"serial"`` (six permutations
        applied one after another).
    style
        ``"none"`` answers at once. ``"filler"`` puts one dot per step in the prompt.
        ``"supervised"`` is the same text, but during training each dot must predict its
        step's value. ``"steps"`` has the model write the values itself.
    n
        Number of problems.
    seed
        Seed of the digits and queries; the tables are fixed.

    Returns
    -------
    Examples
        Prompts, completions, tokens and training targets.

    Raises
    ------
    ValueError
        Unknown ``task`` or ``style``.

    References
    ----------
    Pfau, J., Merrill, W. and Bowman, S. R. (2024). Let's think dot by dot: hidden
    computation in transformer language models. arXiv:2404.15758.

    Examples
    --------
    >>> for style in ("none", "filler", "steps"):
    ...     e = filler_problems("parallel", style, 1, seed=0)
    ...     print(e.prompts[0], e.completions[0])
    8652?3=| 4.
    8652?3=....| 4.
    8652?3= 1210|4.
    """
    _check(task, style)
    _validation.integer(n, "n", 1)
    rng = np.random.default_rng(seed)
    length = _LENGTH[task]
    x = rng.integers(0, 10, (n, length))
    q = rng.integers(0, 10 if task == "parallel" else 4, n)
    values, answers = _solve(task, x, q)
    heads = ["".join(map(str, row)) + f"?{b}=" for row, b in zip(x, q, strict=True)]
    if style == "steps":
        chains = ["".join(map(str, row)) for row in values]
        return examples(heads, [f"{c}|{a}." for c, a in zip(chains, answers, strict=True)])
    blank = "" if style == "none" else "." * length
    data = examples([h + blank + "|" for h in heads], [f"{a}." for a in answers])
    if style != "supervised":
        return data
    targets = data.targets.copy()
    start = length + 3  # the dots follow the digits, "?", the query and "="
    targets[:, start : start + length] = values
    return Examples(data.prompts, data.completions, data.tokens, targets)


def train_filler(
    task: str, style: str, steps: int = 1500, n_train: int = 20_000, seed: int = DEFAULT_SEED
) -> neural.TinyGPT:
    """Train a 25k-parameter transformer on one task in one style.

    Parameters
    ----------
    task, style
        As in :func:`filler_problems`.
    steps
        Training steps of 64 problems, with a cosine schedule.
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
    >>> train_filler("serial", "filler", steps=1, n_train=8, seed=0).num_parameters() < 30_000
    True
    """
    data = filler_problems(task, style, n_train, seed)
    model = make_lm(n_heads=2, context=2 * _LENGTH[task] + 6, seed=seed)
    vocab = len(VOCAB)

    def batch(rng: np.random.Generator) -> tuple[IntArray, IntArray]:
        rows = rng.integers(0, n_train, 64)
        return data.tokens[rows], data.targets[rows]

    def loss(m: neural.Module, pair: tuple[IntArray, IntArray]) -> neural.Tensor:
        logits = m(pair[0])
        return neural.cross_entropy(
            logits.reshape(-1, vocab), pair[1].reshape(-1), ignore_index=IGNORE
        )

    neural.train(
        model,
        batch,
        loss,
        neural.AdamW(model.parameters(), lr=3e-3),
        steps,
        seed=seed,
        schedule=lambda s: neural.cosine(s, 3e-3, steps, warmup=min(50, steps - 1)),
        clip=1.0,
    )
    return model


def filler_accuracy(
    model: neural.TinyGPT, task: str, style: str, n: int = 500, seed: int = 99
) -> float:
    """Share of new problems whose final answer is right.

    Parameters
    ----------
    model
        A model from :func:`train_filler`.
    task, style
        The pair it was trained on.
    n
        Number of test problems.
    seed
        Seed of the test problems.

    Returns
    -------
    float
        Accuracy of the answer after the last ``"|"``; the written steps are not graded.

    Examples
    --------
    >>> model = train_filler("parallel", "none", steps=1, n_train=8, seed=0)
    >>> 0 <= filler_accuracy(model, "parallel", "none", n=20) <= 1
    True
    """
    data = filler_problems(task, style, n, seed)
    longest = max(map(len, data.completions))
    written = complete(model, data.prompts, max_new=longest)
    pairs = zip(written, data.completions, strict=True)
    return float(np.mean([w.split("|")[-1] == c.split("|")[-1] for w, c in pairs]))
