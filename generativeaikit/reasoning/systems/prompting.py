"""Eliciting intermediate steps: scratchpads, chain-of-thought prompts, least-to-most, budgets.

* Scratchpads (Nye et al. 2021): train on worked steps before the answer.
* Few-shot chain of thought (Wei et al. 2022): one worked exemplar in the prompt makes the
  model work the next problem the same way.
* Zero-shot chain of thought (Kojima et al. 2022): a trigger phrase, here the single
  character :data:`~generativeaikit.reasoning.systems.formats.TRIGGER`, elicits the steps.
* Least-to-most (Zhou et al. 2022): solve a long sum as a chain of two-operand subproblems.
* Budget forcing (Muennighoff et al. 2025): cap or extend the thinking at decode time.

The tiny models learn the prompting conventions from a mixed corpus
(:func:`cot_corpus`) in which documents keep the format of the document before them and
the trigger always precedes a scratchpad; large models pick these regularities up from
web text.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation, neural
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.datasets import verify
from generativeaikit.reasoning.core.base import AccuracyTable, BudgetCurve
from generativeaikit.reasoning.systems.formats import (
    SEP,
    TRIGGER,
    VOCAB,
    addition,
    examples,
    final_answer,
)
from generativeaikit.reasoning.systems.lm import Processor, complete, fit, make_lm

__all__ = [
    "accuracy",
    "budget_curve",
    "budget_processor",
    "chain_prompting",
    "cot_corpus",
    "least_to_most",
    "sum_problems",
    "train_lm",
]

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    FloatArray = IntArray = np.ndarray


def train_lm(
    prompts: Sequence[str],
    completions: Sequence[str],
    steps: int,
    seed: int = DEFAULT_SEED,
    context: int = 48,
    lr: float = 3e-3,
    batch: int = 64,
) -> neural.TinyGPT:
    """A fresh :func:`~generativeaikit.reasoning.systems.lm.make_lm` model fitted to the pairs.

    Examples
    --------
    >>> lm = train_lm(["1+2="], ["3."], steps=2, context=8)
    >>> lm.config.context
    8
    """
    model = make_lm(context=context, seed=seed)
    fit(model, examples(prompts, completions), steps, batch=batch, lr=lr, seed=seed)
    return model


def accuracy(
    model: neural.TinyGPT,
    problems: Sequence[str],
    prefix: str = "",
    suffix: str = "",
    max_new: int = 40,
    processor: Processor | None = None,
) -> float:
    """Greedy exact-match accuracy, checked with ``datasets.verify``.

    Each prompt is ``prefix + problem + suffix``, so ``prefix`` can hold exemplars and
    ``suffix`` a trigger.

    Examples
    --------
    >>> lm = make_lm(seed=0)
    >>> 0.0 <= accuracy(lm, ["1+2="], max_new=3) <= 1.0
    True
    """
    if not problems:
        raise ValueError("need at least one problem")
    prompts = [prefix + p + suffix for p in problems]
    out = complete(model, prompts, max_new=max_new, processor=processor)
    return float(np.mean([verify(c, p) for c, p in zip(out, problems, strict=True)]))


def cot_corpus(n: int, digits: int, seed: int = DEFAULT_SEED) -> tuple[list[str], list[str]]:
    """A mixed corpus in which prompts set the format of the answer.

    Four kinds of document, in equal numbers:

    * ``"47+51="`` answered directly;
    * ``"47+51=?"`` (the trigger) answered with a scratchpad;
    * a one-digit direct exemplar, ``"|"``, then a problem answered directly;
    * a one-digit scratchpad exemplar, ``"|"``, then a problem answered with a scratchpad.

    Examples
    --------
    >>> prompts, completions = cot_corpus(4, 2, seed=1)
    >>> prompts[1][-1], completions[1][0], prompts[3].count("|")
    ('?', '[', 1)
    """
    _validation.integer(n, "n", 1)
    direct = addition(n, digits, "direct", seed)
    scratch = addition(n, digits, "scratchpad", seed)
    ex_direct = addition(n, 1, "direct", seed + 1)
    ex_scratch = addition(n, 1, "scratchpad", seed + 1)
    prompts, completions = [], []
    for i in range(n):
        p = direct[0][i]
        kind = i % 4
        if kind == 0:
            prompts.append(p)
            completions.append(direct[1][i])
        elif kind == 1:
            prompts.append(p + TRIGGER)
            completions.append(scratch[1][i])
        elif kind == 2:
            prompts.append(ex_direct[0][i] + ex_direct[1][i] + SEP + p)
            completions.append(direct[1][i])
        else:
            prompts.append(ex_scratch[0][i] + ex_scratch[1][i] + SEP + p)
            completions.append(scratch[1][i])
    return prompts, completions


def chain_prompting(
    model: neural.TinyGPT,
    digits: Sequence[int],
    n: int = 200,
    seed: int = DEFAULT_SEED,
) -> AccuracyTable:
    """Accuracy of four prompts on held-out problems of each length.

    ``direct`` is the bare problem, ``few-shot`` and ``few-shot CoT`` prepend a direct
    or a worked one-digit exemplar (Wei et al. 2022), and ``zero-shot CoT`` appends the
    trigger (Kojima et al. 2022).

    Returns
    -------
    AccuracyTable
        One column per entry of ``digits``.
    """
    plain = addition(1, 1, "direct", seed + 7)
    worked = addition(1, 1, "scratchpad", seed + 7)
    prompts = {
        "direct": ("", ""),
        "few-shot": (plain[0][0] + plain[1][0] + SEP, ""),
        "few-shot CoT": (worked[0][0] + worked[1][0] + SEP, ""),
        "zero-shot CoT": ("", TRIGGER),
    }
    table: dict[str, list[float]] = {k: [] for k in prompts}
    for d in digits:
        problems = addition(n, d, "direct", seed + 100 + d)[0]
        for name, (prefix, suffix) in prompts.items():
            table[name].append(accuracy(model, problems, prefix, suffix))
    return AccuracyTable(np.array(digits), {k: np.array(v) for k, v in table.items()})


def sum_problems(n: int, terms: int, digits: int, seed: int = DEFAULT_SEED) -> IntArray:
    """``(n, terms)`` operands uniform in ``[0, 10**digits)``.

    Examples
    --------
    >>> sum_problems(2, 3, 2, seed=0).shape
    (2, 3)
    """
    _validation.integer(n, "n", 1)
    _validation.integer(terms, "terms", 2)
    _validation.integer(digits, "digits", 1)
    return np.random.default_rng(seed).integers(0, 10**digits, size=(n, terms))


def least_to_most(model: neural.TinyGPT, operands: IntArray, max_new: int = 40) -> IntArray:
    """Solve ``a_1 + ... + a_m`` as the chain ``s_1 = a_1 + a_2``, ``s_2 = s_1 + a_3``, ...

    Each subproblem is a two-operand addition, the only kind the model was trained on;
    its answer feeds the next one (Zhou et al. 2022). An unreadable answer gives -1.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` the final totals.
    """
    totals = operands[:, 0].astype(np.int64).copy()
    ok = np.ones(len(totals), dtype=bool)
    for j in range(1, operands.shape[1]):
        prompts = [f"{max(t, 0)}+{b}=" for t, b in zip(totals, operands[:, j], strict=True)]
        for i, c in enumerate(complete(model, prompts, max_new=max_new)):
            text = final_answer(c)
            ok[i] &= text.isdigit()
            totals[i] = int(text) if ok[i] else -1
    out: IntArray = np.where(ok, totals, -1)
    return out


def budget_processor(budget: int | None = None, minimum: int = 0) -> Processor:
    """A logits processor that caps or extends the scratchpad (Muennighoff et al. 2025).

    Once ``budget`` steps are written, the probability of starting another step
    (``","``) moves to closing the scratchpad (``"]"``); with a budget of 0 the
    scratchpad closes at once. Before ``minimum`` steps, closing moves to ``","``
    instead, the analogue of appending "Wait".

    Examples
    --------
    >>> proc = budget_processor(budget=1)
    >>> z = np.zeros((1, len(VOCAB))); z[0, VOCAB.index(",")] = 5.0
    >>> VOCAB[int(proc(["[7+1+0=8"], z).argmax())]
    ']'
    """
    if budget is not None:
        _validation.integer(budget, "budget", 0)
    _validation.integer(minimum, "minimum", 0)
    comma, close = VOCAB.index(","), VOCAB.index("]")

    def process(texts: list[str], logits: FloatArray) -> FloatArray:
        for i, text in enumerate(texts):
            if not text.startswith("[") or "]" in text:
                continue
            done = text.count(",") + (len(text) > 1)
            z = logits[i]
            if budget is not None and done >= budget:
                if budget == 0:
                    z[:] = -np.inf
                    z[close] = 0.0
                else:
                    z[close], z[comma] = max(z[close], z[comma]), -np.inf
            elif done < minimum:
                z[comma], z[close] = max(z[comma], z[close]), -np.inf
        return logits

    return process


def budget_curve(
    model: neural.TinyGPT,
    problems: Sequence[str],
    budgets: Sequence[int],
    max_new: int = 40,
) -> BudgetCurve:
    """Accuracy and thinking length when the scratchpad is capped at each budget.

    Returns
    -------
    BudgetCurve
        Accuracy and mean scratchpad characters per budget.
    """
    acc, think = [], []
    for b in budgets:
        out = complete(model, problems, max_new=max_new, processor=budget_processor(b))
        acc.append(np.mean([verify(c, p) for c, p in zip(out, problems, strict=True)]))
        think.append(np.mean([c.find("]") + 1 for c in out]))
    return BudgetCurve(np.array(budgets), np.array(acc), np.array(think))
