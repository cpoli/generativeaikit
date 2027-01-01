"""Why steps help: parity with and without a chain of thought (Merrill & Sabharwal 2023).

A transformer that must answer at once has a fixed number of layers to compute with;
parity of ``n`` bits needs a computation that grows with ``n``, and is a standard hard
case for fixed-depth transformers. Writing the running parities ``p_1, ..., p_n`` as
intermediate tokens turns the task into ``n`` copies of one XOR, each a constant-depth
step. Merrill & Sabharwal prove that a linear number of such steps extends transformers
to all regular languages.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from generativeaikit import _validation, neural
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.reasoning.core.base import AccuracyTable
from generativeaikit.reasoning.systems.formats import examples, final_answer
from generativeaikit.reasoning.systems.lm import complete, fit, make_lm

__all__ = ["parity_accuracy", "parity_data", "parity_table", "train_parity"]


def parity_data(
    n: int, lengths: Sequence[int], cot: bool, seed: int = DEFAULT_SEED
) -> tuple[list[str], list[str]]:
    """Bit strings of the given lengths with their parity, optionally with running parities.

    Parameters
    ----------
    n
        Number of bit strings.
    lengths
        Lengths to draw from, uniformly with replacement.
    cot
        Whether each completion writes the running parities before the answer.
    seed
        Seed of the lengths and bits.

    Returns
    -------
    tuple of list of str
        The ``n`` prompts, such as ``"101="``, and their completions.

    Examples
    --------
    >>> parity_data(1, [5], cot=True, seed=3)
    (['10000='], ['[1,1,1,1,1]1.'])
    """
    _validation.integer(n, "n", 1)
    rng = np.random.default_rng(seed)
    sizes = rng.choice(np.asarray(lengths), size=n)
    prompts, completions = [], []
    for size in sizes:
        bits = rng.integers(0, 2, size=int(size))
        running = np.cumsum(bits) % 2
        steps = "[" + ",".join(map(str, running)) + "]" if cot else ""
        prompts.append("".join(map(str, bits)) + "=")
        completions.append(f"{steps}{running[-1]}.")
    return prompts, completions


def parity_accuracy(
    model: neural.TinyGPT, length: int, n: int = 200, seed: int = DEFAULT_SEED
) -> float:
    """Greedy accuracy of ``model`` on held-out bit strings of ``length`` bits.

    Parameters
    ----------
    model
        A model trained by :func:`train_parity`; its context must hold ``3 * length + 4``
        characters.
    length
        Bits per string.
    n
        Number of test strings.
    seed
        Seed of the test strings; ``length`` is added to it.

    Returns
    -------
    float
        Fraction of strings whose final answer is the true parity.

    Examples
    --------
    >>> from generativeaikit.reasoning.systems.lm import make_lm
    >>> 0.0 <= parity_accuracy(make_lm(seed=0), 3, n=4) <= 1.0
    True
    """
    prompts, _ = parity_data(n, [length], cot=False, seed=seed + length)
    truth = [str(p[:-1].count("1") % 2) for p in prompts]
    out = complete(model, prompts, max_new=2 * length + 3)
    return float(np.mean([final_answer(c) == t for c, t in zip(out, truth, strict=True)]))


def train_parity(
    max_length: int,
    cot: bool,
    steps: int,
    n_train: int = 8000,
    seed: int = DEFAULT_SEED,
) -> neural.TinyGPT:
    """Train one model on bit strings of every length from 1 to ``max_length``.

    Mixing lengths matters: trained on one long length only, the model with a chain of
    thought stalls at copying the first parities, while the mixture acts as a curriculum.

    Parameters
    ----------
    max_length
        Longest training string, in bits; sets the context to ``3 * max_length + 4``.
    cot
        Whether the training completions write the running parities.
    steps
        Number of AdamW updates.
    n_train
        Number of training strings.
    seed
        Seed of the data, the initial weights and the minibatches.

    Returns
    -------
    generativeaikit.neural.TinyGPT
        The trained model.

    Examples
    --------
    >>> train_parity(3, cot=True, steps=2).config.context
    13
    """
    _validation.integer(max_length, "max_length", 1)
    prompts, completions = parity_data(n_train, range(1, max_length + 1), cot, seed)
    model = make_lm(context=3 * max_length + 4, seed=seed)
    fit(model, examples(prompts, completions), steps, seed=seed)
    return model


def parity_table(
    models: dict[str, neural.TinyGPT],
    lengths: Sequence[int],
    n: int = 200,
    seed: int = DEFAULT_SEED,
) -> AccuracyTable:
    """:func:`parity_accuracy` of each named model at each length.

    Parameters
    ----------
    models
        Name to trained model.
    lengths
        String lengths to test, in bits.
    n
        Test strings per length.
    seed
        Seed of the test strings, the same for every model.

    Returns
    -------
    AccuracyTable
        One column per length and one row per model.

    Examples
    --------
    >>> from generativeaikit.reasoning.systems.lm import make_lm
    >>> parity_table({"direct": make_lm(seed=0)}, [2, 3], n=4).settings.tolist()
    [2, 3]
    """
    table = {
        k: np.array([parity_accuracy(m, L, n, seed) for L in lengths]) for k, m in models.items()
    }
    return AccuracyTable(np.array(lengths), table)
