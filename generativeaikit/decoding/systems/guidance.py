"""Steer decoding with a second forward pass: contrastive decoding and classifier-free guidance.

Both combine two sets of next-token log probabilities. Contrastive decoding subtracts
a weak *amateur* model from a strong *expert* to cancel the failure modes they share;
classifier-free guidance extrapolates from an unconditional pass towards a conditional
one to strengthen the prompt. Each is a
:data:`~generativeaikit.decoding.systems.generation.Processor` for
:func:`~generativeaikit.decoding.generate`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from generativeaikit import _validation
from generativeaikit.decoding.core.base import FloatArray, IntArray
from generativeaikit.decoding.systems.generation import Processor
from generativeaikit.decoding.systems.models import LanguageModel
from generativeaikit.decoding.utils import log_softmax

__all__ = [
    "cfg_logits",
    "cfg_processor",
    "contrastive_logits",
    "contrastive_processor",
]


def _floored(log_p: FloatArray) -> FloatArray:
    """``log_p`` with ``-inf`` raised to a finite floor no higher than any other entry."""
    finite = np.isfinite(log_p)
    floor = min(float(np.log(np.finfo(np.float64).tiny)), float(np.min(log_p[finite])))
    out: FloatArray = np.where(finite, log_p, floor)
    return out


def contrastive_logits(expert: FloatArray, amateur: FloatArray, alpha: float = 0.1) -> FloatArray:
    """Contrastive decoding scores (Li et al., 2023).

    .. math::

       s(x) = \\begin{cases} \\log p_E(x) - \\log p_A(x) & p_E(x) \\ge \\alpha
       \\max_y p_E(y), \\\\ -\\infty & \\text{otherwise.} \\end{cases}

    The plausibility constraint keeps only tokens the expert finds likely, so a token
    both models dislike cannot win by a large ratio. A plausible token that the amateur
    rules out has an infinite ratio; its :math:`\\log p_A` is floored at about ``-708``, the
    log of the smallest normal float, so its score is finite and above the others.

    Parameters
    ----------
    expert : numpy.ndarray
        ``(V,)`` logits of the strong model :math:`p_E`.
    amateur : numpy.ndarray
        ``(V,)`` logits of the weak model :math:`p_A`.
    alpha : float
        Plausibility threshold as a fraction of the expert's largest probability, in ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        ``(V,)`` scores to sample from as logits, ``-inf`` for the implausible tokens.

    Examples
    --------
    >>> e, a = np.log([0.5, 0.4, 0.1]), np.log([0.7, 0.2, 0.1])
    >>> contrastive_logits(e, a, 0.5).round(2).tolist()
    [-0.34, 0.69, -inf]
    """
    _validation.probability(alpha, "alpha")
    log_e, log_a = log_softmax(expert), log_softmax(amateur)
    plausible = log_e >= np.log(alpha) + np.max(log_e) if alpha > 0 else np.isfinite(log_e)
    out: FloatArray = np.where(plausible, log_e - _floored(log_a), -np.inf)
    return out


def contrastive_processor(amateur: LanguageModel, alpha: float = 0.1) -> Processor:
    """A processor replacing the logits by :func:`contrastive_logits` against ``amateur``.

    The model passed to :func:`~generativeaikit.decoding.generate` plays the expert.

    Parameters
    ----------
    amateur : ~generativeaikit.decoding.systems.models.LanguageModel
        The weak model, with the expert's vocabulary. It sees the same prompt and generated tokens.
    alpha : float
        Plausibility threshold as a fraction of the expert's largest probability, in ``[0, 1]``.

    Returns
    -------
    callable
        ``(prompt, generated, logits) -> logits``, for the ``processors`` of
        :func:`~generativeaikit.decoding.generate`.
    """
    _validation.probability(alpha, "alpha")

    def process(prompt: IntArray, generated: IntArray, logits: FloatArray) -> FloatArray:
        return contrastive_logits(
            logits, amateur.logits(np.concatenate([prompt, generated])), alpha
        )

    return process


def cfg_logits(cond: FloatArray, uncond: FloatArray, scale: float) -> FloatArray:
    """Classifier-free guidance (Ho and Salimans, 2022; Sanchez et al., 2023).

    .. math::

       \\log \\tilde p(x) = \\log p(x) + \\gamma\\,(\\log p(x \\mid c) - \\log p(x)),

    with :math:`\\gamma` = ``scale``: 0 is unconditional, 1 the conditional model, and
    larger values sharpen towards tokens the prompt :math:`c` makes more likely.
    Tokens impossible under the conditional model stay impossible. A token possible only
    with the prompt is impossible for ``scale < 1``, keeps :math:`\\log p(x \\mid c)` at 1, and
    above 1, where the formula diverges, uses :math:`\\log p(x)` floored at about ``-708``.

    Parameters
    ----------
    cond : numpy.ndarray
        ``(V,)`` logits given the prompt.
    uncond : numpy.ndarray
        ``(V,)`` logits without the prompt.
    scale : float
        Guidance scale :math:`\\gamma`, at least 0.

    Returns
    -------
    numpy.ndarray
        ``(V,)`` guided log probabilities, not normalised.

    Examples
    --------
    >>> cfg_logits(np.log([0.5, 0.5]), np.log([0.8, 0.2]), 1.0).round(2).tolist()
    [-0.69, -0.69]
    """
    if scale < 0:
        raise ValueError("scale must be non-negative")
    log_c, log_u = log_softmax(cond), log_softmax(uncond)
    possible = np.isfinite(log_c)
    if scale < 1:
        possible &= np.isfinite(log_u)
    floored = _floored(log_u)
    mixed = np.full_like(log_c, -np.inf)
    mixed[possible] = floored[possible] + scale * (log_c[possible] - floored[possible])
    return mixed


def cfg_processor(
    lm: LanguageModel, scale: float, negative_prompt: Sequence[int] = ()
) -> Processor:
    """A processor applying :func:`cfg_logits`.

    The unconditional pass drops the prompt and conditions only on
    ``negative_prompt`` followed by the tokens generated so far, as in Sanchez et al.

    Parameters
    ----------
    lm : ~generativeaikit.decoding.systems.models.LanguageModel
        The model for the unconditional pass, normally the one being sampled.
    scale : float
        Guidance scale :math:`\\gamma`, at least 0; ``1`` leaves the model unchanged.
    negative_prompt : sequence of int
        Token ids to steer away from. With the default empty one, ``lm`` must accept an empty
        prefix.

    Returns
    -------
    callable
        ``(prompt, generated, logits) -> logits``, for the ``processors`` of
        :func:`~generativeaikit.decoding.generate`.
    """
    if scale < 0:
        raise ValueError("scale must be non-negative")
    negative = np.asarray(negative_prompt, dtype=np.int64)

    def process(prompt: IntArray, generated: IntArray, logits: FloatArray) -> FloatArray:
        uncond = lm.logits(np.concatenate([negative, generated]))
        return cfg_logits(logits, uncond, scale)

    return process
