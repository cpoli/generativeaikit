"""In-context learning as implicit Bayesian inference (Xie et al. 2021).

The pretraining documents are written by a mixture of hidden Markov models, one per latent
concept. A perfect next-token predictor for that mixture must infer the concept of the
document it is reading, so examples placed in a prompt sharpen its posterior over
concepts, and the prediction approaches that of a model told the concept. This module
computes that ideal predictor exactly; no network is trained.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.reasoning.core.base import ImplicitBayes

__all__ = ["ConceptMixture", "concept_mixture", "concept_posterior", "implicit_bayes"]

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    FloatArray = IntArray = np.ndarray


@dataclass(frozen=True)
class ConceptMixture:
    """A uniform mixture of hidden Markov models that share one vocabulary.

    Attributes
    ----------
    start
        ``(C, H)`` distribution of the first hidden state under each concept.
    transition
        ``(C, H, H)`` transition probabilities between hidden states, rows summing to 1.
    emission
        ``(C, H, V)`` token probabilities of each hidden state.
    """

    start: FloatArray
    transition: FloatArray
    emission: FloatArray

    def sample(self, concept: int, length: int, rng: np.random.Generator) -> IntArray:
        """Draw one example from one concept.

        Parameters
        ----------
        concept
            Index of the concept.
        length
            Number of tokens.
        rng
            Random generator, advanced in place.

        Returns
        -------
        numpy.ndarray
            ``(length,)`` token ids.
        """
        states, vocab = self.emission.shape[1:]
        h = rng.choice(states, p=self.start[concept])
        out = np.empty(length, dtype=np.int64)
        for i in range(length):
            out[i] = rng.choice(vocab, p=self.emission[concept, h])
            h = rng.choice(states, p=self.transition[concept, h])
        return out


def concept_mixture(
    concepts: int = 8,
    states: int = 4,
    vocab: int = 12,
    concentration: float = 0.3,
    seed: int = DEFAULT_SEED,
) -> ConceptMixture:
    """Draw a random mixture of hidden Markov models.

    Parameters
    ----------
    concepts, states, vocab
        Number of latent concepts, hidden states per concept and tokens.
    concentration
        Dirichlet parameter of the transition and emission rows; small values make the
        concepts sharper and easier to tell apart.
    seed
        Seed of the draw.

    Returns
    -------
    ConceptMixture
        The mixture. Emissions are mixed with 2% of a uniform distribution, so no token
        has probability zero.

    Examples
    --------
    >>> concept_mixture(3, 2, 5, seed=0).emission.shape
    (3, 2, 5)
    """
    _validation.integer(concepts, "concepts", 1)
    _validation.integer(states, "states", 1)
    _validation.integer(vocab, "vocab", 1)
    _validation.positive(concentration, "concentration")
    rng = np.random.default_rng(seed)
    transition = rng.dirichlet(np.full(states, concentration), (concepts, states))
    emission = rng.dirichlet(np.full(vocab, concentration), (concepts, states))
    return ConceptMixture(
        start=rng.dirichlet(np.ones(states), concepts),
        transition=transition,
        emission=0.98 * emission + 0.02 / vocab,
    )


def _read(
    mix: ConceptMixture, tokens: IntArray, belief: FloatArray, loglik: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Forward algorithm under every concept at once."""
    for t in tokens:
        joint = belief * mix.emission[:, :, t]
        total = joint.sum(axis=1)
        loglik = loglik + np.log(total)
        belief = np.einsum("ch,chk->ck", joint / total[:, None], mix.transition)
    return belief, loglik


def _softmax(x: FloatArray) -> FloatArray:
    e = np.exp(x - np.max(x))
    out: FloatArray = e / np.sum(e)
    return out


def concept_posterior(mix: ConceptMixture, tokens: IntArray) -> FloatArray:
    """Posterior probability of each concept after reading a document.

    Parameters
    ----------
    mix
        The mixture, with a uniform prior over its concepts.
    tokens
        ``(T,)`` token ids, read as one continuous document.

    Returns
    -------
    numpy.ndarray
        ``(C,)`` probabilities, summing to 1.

    Examples
    --------
    >>> mix = concept_mixture(4, seed=0)
    >>> concept_posterior(mix, np.array([], dtype=int)).tolist()
    [0.25, 0.25, 0.25, 0.25]
    """
    _, loglik = _read(mix, tokens, mix.start, np.zeros(len(mix.start)))
    return _softmax(loglik)


def implicit_bayes(
    mix: ConceptMixture,
    shots: Sequence[int],
    length: int = 5,
    trials: int = 300,
    seed: int = DEFAULT_SEED,
) -> ImplicitBayes:
    """Predict the last token of a query example after more and more in-context examples.

    The prompt joins independent examples of one hidden concept. The predictor reads them
    as one document of the mixture, which they are not: a real document would carry its
    hidden state from one example to the next. Xie et al. show that the concept is found
    in spite of that mismatch.

    Parameters
    ----------
    mix
        The pretraining distribution.
    shots
        Numbers of in-context examples, increasing.
    length
        Tokens per example; the query shows ``length - 1`` of them.
    trials
        Number of prompts, each with its own concept.
    seed
        Seed of the prompts.

    Returns
    -------
    ImplicitBayes
        Agreement with the predictor that knows the concept, and the posterior of the
        true concept, for each number of examples.

    Raises
    ------
    ValueError
        ``shots`` that do not increase.

    References
    ----------
    Xie, S. M. et al. (2022). An explanation of in-context learning as implicit Bayesian
    inference. ICLR. arXiv:2111.02080.

    Examples
    --------
    >>> r = implicit_bayes(concept_mixture(seed=0), [0, 16], trials=40, seed=0)
    >>> bool(r.posterior[1] > r.posterior[0])
    True
    """
    _validation.integer(length, "length", 2)
    _validation.integer(trials, "trials", 1)
    if any(b <= a for a, b in zip(shots, shots[1:], strict=False)):
        raise ValueError("shots must increase")
    rng = np.random.default_rng(seed)
    n_concepts = len(mix.start)
    hits, mass = np.zeros((2, len(shots)))
    for _ in range(trials):
        concept = int(rng.integers(n_concepts))
        query = mix.sample(concept, length, rng)[:-1]
        told, _ = _read(mix, query, mix.start, np.zeros(n_concepts))
        target = int((told[concept] @ mix.emission[concept]).argmax())
        belief, loglik, seen = mix.start, np.zeros(n_concepts), 0
        for i, k in enumerate(shots):
            while seen < k:
                belief, loglik = _read(mix, mix.sample(concept, length, rng), belief, loglik)
                seen += 1
            after, total = _read(mix, query, belief, loglik)
            weights = _softmax(total)
            token = np.einsum("c,ch,chv->v", weights, after, mix.emission)
            hits[i] += token.argmax() == target
            mass[i] += weights[concept]
    return ImplicitBayes(np.array(shots), hits / trials, mass / trials)
