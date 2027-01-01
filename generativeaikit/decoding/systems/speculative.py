"""Speculative sampling: a cheap draft model proposes, the target model verifies.

Leviathan, Kalman and Matias (2023) and Chen et al. (2023) showed that a modified
rejection sampler turns ``gamma`` draft tokens into between one and ``gamma + 1``
tokens whose distribution is *exactly* the target's. :func:`speculative_distribution`
enumerates every random choice of that sampler on a tiny vocabulary, so the claim is
checked to machine precision against :func:`~generativeaikit.decoding.enumerate_sequences`.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.decoding.core.base import FloatArray, IntArray, SpeculativeResult
from generativeaikit.decoding.systems.models import LanguageModel
from generativeaikit.decoding.systems.sampling import sample_categorical
from generativeaikit.decoding.utils import as_rng, softmax

__all__ = [
    "acceptance_probability",
    "expected_tokens_per_round",
    "speculative_decode",
    "speculative_distribution",
]


def _check(target: LanguageModel, draft: LanguageModel, prompt: IntArray, gamma: int) -> IntArray:
    if target.vocab_size != draft.vocab_size:
        raise ValueError("target and draft must share a vocabulary")
    _validation.array(prompt, "prompt", ndim=1, kind="iu")
    _validation.integer(gamma, "gamma", minimum=1)
    return prompt.astype(np.int64)


def _residual(p: FloatArray, q: FloatArray) -> FloatArray:
    out: FloatArray = np.maximum(p - q, 0.0)
    return out


def acceptance_probability(target: LanguageModel, draft: LanguageModel, prefix: IntArray) -> float:
    """:math:`\\alpha = \\sum_x \\min(p(x), q(x)) = 1 - \\mathrm{TV}(p, q)` after ``prefix``.

    The probability that one draft token is accepted (Leviathan et al., 2023, section 3).

    Parameters
    ----------
    target : ~generativeaikit.decoding.systems.models.LanguageModel
        The model to sample from, with next-token distribution :math:`p`.
    draft : ~generativeaikit.decoding.systems.models.LanguageModel
        The cheap proposal model, with next-token distribution :math:`q` over the same vocabulary.
    prefix : numpy.ndarray
        1-D array of the token ids so far.

    Returns
    -------
    float
        The probability, in ``[0, 1]``; 1 when the two models agree.

    Examples
    --------
    >>> from generativeaikit.decoding import random_markov_lm
    >>> lm = random_markov_lm(4, seed=0)
    >>> acceptance_probability(lm, lm, np.array([1]))
    1.0
    """
    p = softmax(target.logits(prefix))
    q = softmax(draft.logits(prefix))
    return float(np.minimum(p, q).sum().round(15))


def expected_tokens_per_round(alpha: float, gamma: int) -> float:
    """:math:`(1 - \\alpha^{\\gamma+1}) / (1 - \\alpha)` tokens per target call.

    Leviathan et al. (2023, equation 1), for a constant acceptance probability
    ``alpha``; ``alpha=1`` gives ``gamma + 1``.

    Parameters
    ----------
    alpha : float
        Probability that a draft token is accepted, in ``[0, 1]``.
    gamma : int
        Draft tokens per round, at least 1.

    Returns
    -------
    float
        Expected tokens per round, from ``1`` to ``gamma + 1``.

    Examples
    --------
    >>> expected_tokens_per_round(0.0, 4)
    1.0
    """
    _validation.probability(alpha, "alpha")
    _validation.integer(gamma, "gamma", minimum=1)
    if alpha == 1:
        return float(gamma + 1)
    return float((1 - alpha ** (gamma + 1)) / (1 - alpha))


def speculative_decode(
    target: LanguageModel,
    draft: LanguageModel,
    prompt: IntArray,
    steps: int,
    gamma: int = 4,
    rng: int | np.random.Generator = 0,
) -> SpeculativeResult:
    """Sample ``steps`` tokens from ``target`` with ``gamma`` draft tokens per round.

    Each round the draft samples :math:`x_1..x_\\gamma \\sim q`. Token :math:`x_i` is
    accepted with probability :math:`\\min(1, p(x_i)/q(x_i))`; at the first rejection
    a replacement is drawn from :math:`\\operatorname{norm}(\\max(0, p - q))` and the
    round ends. If all are accepted, a bonus token is drawn from :math:`p`. The
    output is then distributed exactly as sampling from the target alone.

    Parameters
    ----------
    target : ~generativeaikit.decoding.systems.models.LanguageModel
        The model to sample from.
    draft : ~generativeaikit.decoding.systems.models.LanguageModel
        The cheap proposal model, over the same vocabulary.
    prompt : numpy.ndarray
        1-D array of token ids to continue.
    steps : int
        Number of tokens to generate, at least 1.
    gamma : int
        Draft tokens per round, at least 1.
    rng : int or numpy.random.Generator
        A seed, or a generator to draw from and advance.

    Returns
    -------
    SpeculativeResult
        The ``steps`` new tokens and the number of draft tokens accepted in each round.

    Examples
    --------
    >>> from generativeaikit.decoding import random_markov_lm
    >>> target, draft = random_markov_lm(5, seed=0), random_markov_lm(5, seed=1)
    >>> res = speculative_decode(target, draft, np.array([0]), 20, gamma=3)
    >>> len(res.tokens), 0 <= res.acceptance_rate <= 1
    (20, True)
    """
    prompt = _check(target, draft, prompt, gamma)
    _validation.integer(steps, "steps", minimum=1)
    gen = as_rng(rng)
    out: list[int] = []
    accepted: list[int] = []
    while len(out) < steps:
        ctx = np.concatenate([prompt, np.array(out, dtype=np.int64)])
        drafts: list[int] = []
        qs: list[FloatArray] = []
        for _ in range(gamma):
            q = softmax(draft.logits(np.concatenate([ctx, np.array(drafts, dtype=np.int64)])))
            qs.append(q)
            drafts.append(sample_categorical(np.log(q), gen))
        n_ok = 0
        new: list[int] = []
        for i, x in enumerate(drafts):
            p = softmax(target.logits(np.concatenate([ctx, np.array(new, dtype=np.int64)])))
            if gen.random() * qs[i][x] < p[x]:
                new.append(x)
                n_ok += 1
                continue
            with np.errstate(divide="ignore"):
                new.append(sample_categorical(np.log(_residual(p, qs[i])), gen))
            break
        else:
            p = softmax(target.logits(np.concatenate([ctx, np.array(new, dtype=np.int64)])))
            with np.errstate(divide="ignore"):
                new.append(sample_categorical(np.log(p), gen))
        accepted.append(n_ok)
        out += new
    return SpeculativeResult(
        np.array(out[:steps], dtype=np.int64), np.array(accepted, dtype=np.int64), gamma
    )


def speculative_distribution(
    target: LanguageModel, draft: LanguageModel, prompt: IntArray, length: int, gamma: int
) -> FloatArray:
    """The exact output distribution of :func:`speculative_decode` over ``V**length`` sequences.

    Every draft, every accept or reject and every replacement is enumerated with its
    probability, and outputs are truncated to ``length`` as in the sampler. Sequences
    are in the lexicographic order of :func:`~generativeaikit.decoding.enumerate_sequences`.

    Parameters
    ----------
    target : ~generativeaikit.decoding.systems.models.LanguageModel
        The model to sample from, with ``V`` tokens.
    draft : ~generativeaikit.decoding.systems.models.LanguageModel
        The proposal model, over the same vocabulary.
    prompt : numpy.ndarray
        1-D array of token ids to condition on.
    length : int
        Tokens per output sequence, at least 1. Keep it small: the work is exponential.
    gamma : int
        Draft tokens per round, at least 1.

    Returns
    -------
    numpy.ndarray
        ``(V**length,)`` probabilities that sum to one.

    Examples
    --------
    >>> from generativeaikit.decoding import enumerate_sequences, random_markov_lm
    >>> target, draft = random_markov_lm(3, seed=0), random_markov_lm(3, seed=1)
    >>> spec = speculative_distribution(target, draft, np.array([0]), 3, gamma=2)
    >>> bool(np.allclose(spec, enumerate_sequences(target, np.array([0]), 3)[1]))
    True
    """
    prompt = _check(target, draft, prompt, gamma)
    _validation.integer(length, "length", minimum=1)
    V = target.vocab_size

    def probs(seq: tuple[int, ...], which: LanguageModel) -> FloatArray:
        return softmax(which.logits(np.array(prompt.tolist() + list(seq), dtype=np.int64)))

    def complete(seq: tuple[int, ...]) -> FloatArray:
        r = length - len(seq)
        if r == 0:
            return np.ones(1)
        out = np.zeros(V**r)

        def emit(tokens: tuple[int, ...], weight: float) -> None:
            if weight == 0:
                return
            m = min(len(tokens), r)
            code = 0
            for t in tokens[:m]:
                code = code * V + t
            size = V ** (r - m)
            out[code * size : (code + 1) * size] += weight * complete(seq + tokens[:m])

        def walk(new: tuple[int, ...], drafted: int, weight: float) -> None:
            p = probs(seq + new, target)
            if drafted == gamma:
                for y in range(V):
                    emit(new + (y,), weight * p[y])
                return
            q = probs(seq + new, draft)
            residual = _residual(p, q)
            for y in range(V):
                emit(new + (y,), weight * residual[y])  # rejection mass times norm(residual)
            for x in np.flatnonzero(q > 0):
                walk(new + (int(x),), drafted + 1, weight * min(q[x], p[x]))

        walk((), 0, 1.0)
        return out

    return complete(())
