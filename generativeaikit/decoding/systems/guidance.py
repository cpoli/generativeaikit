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


def contrastive_logits(expert: FloatArray, amateur: FloatArray, alpha: float = 0.1) -> FloatArray:
    """Contrastive decoding scores (Li et al., 2023).

    .. math::

       s(x) = \\begin{cases} \\log p_E(x) - \\log p_A(x) & p_E(x) \\ge \\alpha
       \\max_y p_E(y), \\\\ -\\infty & \\text{otherwise.} \\end{cases}

    The plausibility constraint keeps only tokens the expert finds likely, so a token
    both models dislike cannot win by a large ratio.

    >>> e, a = np.log([0.5, 0.4, 0.1]), np.log([0.7, 0.2, 0.1])
    >>> contrastive_logits(e, a, 0.5).round(2).tolist()
    [-0.34, 0.69, -inf]
    """
    _validation.probability(alpha, "alpha")
    log_e, log_a = log_softmax(expert), log_softmax(amateur)
    plausible = log_e >= np.log(alpha) + np.max(log_e) if alpha > 0 else np.isfinite(log_e)
    with np.errstate(invalid="ignore"):
        out: FloatArray = np.where(plausible, log_e - log_a, -np.inf)
    return out


def contrastive_processor(amateur: LanguageModel, alpha: float = 0.1) -> Processor:
    """A processor replacing the logits by :func:`contrastive_logits` against ``amateur``."""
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
    Tokens impossible under the conditional model stay impossible.

    >>> cfg_logits(np.log([0.5, 0.5]), np.log([0.8, 0.2]), 1.0).round(2).tolist()
    [-0.69, -0.69]
    """
    if scale < 0:
        raise ValueError("scale must be non-negative")
    log_c, log_u = log_softmax(cond), log_softmax(uncond)
    with np.errstate(invalid="ignore"):
        mixed = log_u + scale * (log_c - log_u)
    out: FloatArray = np.where(np.isfinite(log_c), mixed, -np.inf)
    return out


def cfg_processor(
    lm: LanguageModel, scale: float, negative_prompt: Sequence[int] = ()
) -> Processor:
    """A processor applying :func:`cfg_logits`.

    The unconditional pass drops the prompt and conditions only on
    ``negative_prompt`` followed by the tokens generated so far, as in Sanchez et al.
    """
    if scale < 0:
        raise ValueError("scale must be non-negative")
    negative = np.asarray(negative_prompt, dtype=np.int64)

    def process(prompt: IntArray, generated: IntArray, logits: FloatArray) -> FloatArray:
        uncond = lm.logits(np.concatenate([negative, generated]))
        return cfg_logits(logits, uncond, scale)

    return process
