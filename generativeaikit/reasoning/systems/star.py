"""STaR: a model that bootstraps its reasoning from its own correct rationales.

Zelikman et al. (2022) start from a model prompted with a few rationales, let it
write a rationale for every training problem, keep those whose final answer is correct,
fine-tune the original model on the kept ones, and repeat. Only a checker of final
answers is needed, here ``datasets.verify``; the steps are never labelled.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from generativeaikit import _validation, neural
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.datasets import verify
from generativeaikit.reasoning.core.base import STaRHistory
from generativeaikit.reasoning.systems.formats import examples
from generativeaikit.reasoning.systems.lm import complete, fit
from generativeaikit.reasoning.systems.prompting import accuracy

__all__ = ["star"]


def star(
    model: neural.TinyGPT,
    seed_prompts: Sequence[str],
    seed_completions: Sequence[str],
    problems: Sequence[str],
    test: Sequence[str],
    iterations: int = 3,
    steps: int = 300,
    seed: int = DEFAULT_SEED,
    max_new: int = 40,
) -> STaRHistory:
    """Run STaR from ``model``, which is updated in place.

    Each iteration restores the starting weights and fine-tunes them on the seed
    rationales plus the model's own correct rationales for ``problems``, as in the
    paper. Rationalisation (hinting the answer for failed problems) is omitted.

    Parameters
    ----------
    model
        The starting model; afterwards it holds the last iteration's weights.
    seed_prompts, seed_completions
        The few worked rationales, part of every fine-tuning set.
    problems
        Training problems without rationales.
    test
        Held-out problems for the accuracy.
    iterations
        Number of generate, filter and fine-tune rounds.
    steps
        AdamW updates per iteration.
    seed
        Seed of the minibatches; iteration ``i`` (from 1) uses ``seed + i``.
    max_new
        Most characters written per completion.

    Returns
    -------
    STaRHistory
        Test accuracy before and after each iteration, and rationales kept.
    """
    _validation.integer(iterations, "iterations", 1)
    start = {k: v.copy() for k, v in model.state_dict().items()}
    history = [accuracy(model, test, max_new=max_new)]
    kept = []
    for it in range(iterations):
        out = complete(model, problems, max_new=max_new)
        good = [(p, c) for p, c in zip(problems, out, strict=True) if verify(c, p)]
        kept.append(len(good))
        model.load_state_dict(start)
        data = examples(
            list(seed_prompts) + [p for p, _ in good],
            list(seed_completions) + [c for _, c in good],
        )
        fit(model, data, steps, seed=seed + it + 1)
        history.append(accuracy(model, test, max_new=max_new))
    return STaRHistory(np.array(history), np.array(kept))
