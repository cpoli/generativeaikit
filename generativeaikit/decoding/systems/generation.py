"""Autoregressive generation with pluggable logits processors, and degeneration metrics.

:func:`generate` is the one decoding loop that sampling, watermarking, grammar
constraints and guidance share. A *processor* is a function
``(prompt, generated, logits) -> logits`` applied before the sampler; it sees the
prompt and the tokens generated so far, so it can track a state (an FSM), the previous
token (a watermark) or a second forward pass (guidance).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from generativeaikit import _validation
from generativeaikit.decoding.core.base import FloatArray, Generation, IntArray
from generativeaikit.decoding.systems.models import LanguageModel
from generativeaikit.decoding.systems.sampling import process_logits, sample_categorical
from generativeaikit.decoding.utils import as_rng, log_softmax

__all__ = [
    "Processor",
    "distinct_n",
    "generate",
    "repetition_rate",
]

Processor = Callable[[IntArray, IntArray, FloatArray], FloatArray]
"""``(prompt, generated, logits) -> logits``, applied before truncation and sampling."""


def generate(
    lm: LanguageModel,
    prompt: IntArray,
    steps: int,
    rng: int | np.random.Generator = 0,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    typical_p: float | None = None,
    min_p: float | None = None,
    processors: Sequence[Processor] = (),
    eos: int | None = None,
) -> Generation:
    """Extend ``prompt`` by up to ``steps`` tokens.

    Each step takes ``lm.logits``, applies the ``processors`` in order, then
    temperature and truncation (:func:`~generativeaikit.decoding.process_logits`), and samples;
    ``temperature=0`` is greedy decoding. Generation stops after ``eos``.

    Returns
    -------
    Generation
        The new tokens and their log probabilities under the unprocessed model.

    Raises
    ------
    ValueError
        A processor removes every token.

    Examples
    --------
    >>> from generativeaikit.decoding import random_markov_lm
    >>> g = generate(random_markov_lm(5, seed=0), np.array([0]), 4, temperature=0)
    >>> len(g.tokens)
    4
    """
    _validation.array(prompt, "prompt", ndim=1, kind="iu")
    _validation.integer(steps, "steps")
    gen = as_rng(rng)
    tokens: list[int] = []
    log_probs: list[float] = []
    prompt = prompt.astype(np.int64)
    for _ in range(steps):
        done = np.array(tokens, dtype=np.int64)
        raw = lm.logits(np.concatenate([prompt, done]))
        logits = raw
        for proc in processors:
            logits = proc(prompt, done, logits)
        if not np.any(np.isfinite(logits)):
            raise ValueError("the processors removed every token")
        t = sample_categorical(
            process_logits(logits, temperature, top_k, top_p, typical_p, min_p), gen
        )
        tokens.append(t)
        log_probs.append(float(log_softmax(raw)[t]))
        if t == eos:
            break
    return Generation(np.array(tokens, dtype=np.int64), np.array(log_probs))


def _ngrams(tokens: IntArray, n: int) -> list[tuple[int, ...]]:
    _validation.array(tokens, "tokens", ndim=1, kind="iu")
    _validation.integer(n, "n", minimum=1)
    return [tuple(int(t) for t in tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def distinct_n(tokens: IntArray, n: int) -> float:
    """Distinct n-grams over all n-grams (Li et al., 2016); 1 means no repeats.

    >>> distinct_n(np.array([1, 2, 1, 2, 1]), 2)
    0.5
    """
    grams = _ngrams(tokens, n)
    return len(set(grams)) / len(grams) if grams else 0.0


def repetition_rate(tokens: IntArray, n: int) -> float:
    """Fraction of n-grams that already appeared earlier in ``tokens``.

    Holtzman et al. (2020) measured degeneration this way: greedy and beam
    search fall into loops, so their rate climbs towards 1.

    >>> repetition_rate(np.array([1, 2, 1, 2, 1]), 2)
    0.5
    """
    grams = _ngrams(tokens, n)
    seen: set[tuple[int, ...]] = set()
    repeats = 0
    for g in grams:
        repeats += g in seen
        seen.add(g)
    return repeats / len(grams) if grams else 0.0
