"""Control generation with a classifier, by Bayes' rule at every token.

To write text with an attribute :math:`a`, multiply the model's next-token probabilities by
the probability that the text will have it:

.. math::

   P(x_t \\mid x_{<t}, a) \\propto P(x_t \\mid x_{<t})\\, P(a \\mid x_{\\le t})^\\omega,

exact for :math:`\\omega = 1`. FUDGE (Yang and Klein, 2021) trains a classifier of prefixes for
the last factor; GeDi (Krause et al., 2021) gets it for every next token at once from
class-conditional language models. The language model itself is never changed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from generativeaikit import _validation
from generativeaikit.decoding.core.base import FloatArray, IntArray
from generativeaikit.decoding.systems.generation import Processor
from generativeaikit.decoding.systems.models import LanguageModel
from generativeaikit.decoding.utils import log_softmax

__all__ = [
    "Discriminator",
    "attribute_logits",
    "control_processor",
    "fudge_discriminator",
    "gedi_discriminator",
]

Discriminator = Callable[[IntArray], FloatArray]
"""``prefix -> (V,)``: :math:`\\log P(a \\mid \\text{prefix}, x)` for every next token ``x``."""


def _strength(strength: float) -> None:
    if strength < 0:
        raise ValueError("strength must be non-negative")


def attribute_logits(
    logits: FloatArray, log_attribute: FloatArray, strength: float = 1.0
) -> FloatArray:
    """Add ``strength`` times the log attribute probabilities to the log probabilities.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(V,)`` next-token logits of the language model.
    log_attribute : numpy.ndarray
        ``(V,)`` values of :math:`\\log P(a \\mid x_{\\le t})`, one per next token.
    strength : float
        The exponent :math:`\\omega`, at least 0: 0 ignores the attribute, 1 is Bayes' rule and
        larger values overweight it.

    Returns
    -------
    numpy.ndarray
        ``(V,)`` log probabilities, not normalised. Tokens impossible under the model stay so.

    Examples
    --------
    >>> out = attribute_logits(np.log([0.5, 0.5]), np.log([0.9, 0.3]))
    >>> (np.exp(out) / np.exp(out).sum()).round(2).tolist()
    [0.75, 0.25]
    """
    _strength(strength)
    out = log_softmax(logits)
    if strength > 0:
        possible = np.isfinite(out)
        out[possible] += strength * log_attribute[possible]
    return out


def control_processor(discriminator: Discriminator, strength: float = 1.0) -> Processor:
    """A processor applying :func:`attribute_logits` with a discriminator of the text so far.

    Parameters
    ----------
    discriminator : callable
        ``prefix -> (V,)`` log attribute probabilities, from :func:`fudge_discriminator` or
        :func:`gedi_discriminator`. The prefix is the prompt followed by the generated tokens.
    strength : float
        The exponent :math:`\\omega`, at least 0.

    Returns
    -------
    callable
        ``(prompt, generated, logits) -> logits``, for the ``processors`` of
        :func:`~generativeaikit.decoding.generate`.
    """
    _strength(strength)

    def process(prompt: IntArray, generated: IntArray, logits: FloatArray) -> FloatArray:
        prefix = np.concatenate([prompt, generated])
        return attribute_logits(logits, discriminator(prefix), strength)

    return process


def fudge_discriminator(classifier: Callable[[IntArray], float], vocab: int) -> Discriminator:
    """Score every next token by classifying the prefix it makes (Yang and Klein, 2021).

    Parameters
    ----------
    classifier : callable
        ``sequence -> probability`` that a text starting with these tokens has the attribute.
    vocab : int
        Number of tokens to score, at least 1. The classifier runs once for each.

    Returns
    -------
    callable
        ``prefix -> (vocab,)`` log probabilities, for :func:`control_processor`.
    """
    _validation.integer(vocab, "vocab", minimum=1)

    def discriminate(prefix: IntArray) -> FloatArray:
        p = [classifier(np.append(prefix, x)) for x in range(vocab)]
        with np.errstate(divide="ignore"):
            out: FloatArray = np.log(np.array(p, dtype=np.float64))
        return out

    return discriminate


def gedi_discriminator(
    lm: LanguageModel,
    codes: Sequence[IntArray],
    target: int,
    prior: FloatArray | None = None,
) -> Discriminator:
    """Class posteriors from class-conditional language models (Krause et al., 2021).

    .. math::

       P(c \\mid x_{1:t}) = \\frac{P(c) \\prod_{j \\le t} P(x_j \\mid x_{<j}, c)}
       {\\sum_{c'} P(c') \\prod_{j \\le t} P(x_j \\mid x_{<j}, c')}.

    One pass per class gives the posterior after *every* possible next token, where
    :func:`fudge_discriminator` needs one classification per token.

    Parameters
    ----------
    lm : ~generativeaikit.decoding.systems.models.LanguageModel
        The class-conditional model, with ``V`` tokens.
    codes : sequence of numpy.ndarray
        The control code of each class: the ids to put before the text, at least two codes.
    target : int
        Index in ``codes`` of the wanted class.
    prior : numpy.ndarray, optional
        ``(K,)`` positive class probabilities; equal by default.

    Returns
    -------
    callable
        ``prefix -> (V,)`` log probabilities of the target class, for :func:`control_processor`.
        A token that is impossible in every class gets ``-inf``.
    """
    if len(codes) < 2:
        raise ValueError("need at least two classes")
    _validation.integer(target, "target")
    if target >= len(codes):
        raise ValueError("target must index codes")
    p = np.ones(len(codes)) if prior is None else np.asarray(prior, dtype=np.float64)
    if p.shape != (len(codes),) or np.any(p <= 0):
        raise ValueError("prior must hold one positive probability per class")
    log_prior = np.log(p / p.sum())

    def discriminate(prefix: IntArray) -> FloatArray:
        joint = np.empty((len(codes), lm.vocab_size))
        for c, code in enumerate(codes):
            total = log_prior[c]
            for t, x in enumerate(prefix):
                total += log_softmax(lm.logits(np.concatenate([code, prefix[:t]])))[x]
            joint[c] = total + log_softmax(lm.logits(np.concatenate([code, prefix])))
        out = np.full(lm.vocab_size, -np.inf)
        possible = np.any(np.isfinite(joint), axis=0)
        out[possible] = log_softmax(joint[:, possible].T)[:, target]
        return out

    return discriminate
