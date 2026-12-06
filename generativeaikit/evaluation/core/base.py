"""Frozen result dataclasses shared by :mod:`generativeaikit.evaluation`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

__all__ = [
    "BertScore",
    "BleuScore",
    "BootstrapIntervals",
    "BradleyTerryFit",
    "CharNGramModel",
    "ClozeQuestions",
    "EditAlignment",
    "EloRatings",
    "ErrorRate",
    "FeatureSet",
    "Histograms",
    "IRTData",
    "IRTFit",
    "InceptionScore",
    "JudgeStudy",
    "MauveResult",
    "MultipleChoiceResult",
    "PRDCurve",
    "PairwiseVotes",
    "PassAtKStudy",
    "PositionBiasFit",
    "RandomProjection",
    "ReliabilityDiagram",
    "RougeScore",
    "SyntheticLogits",
    "TemperatureScaling",
    "TinyBenchmarkEstimate",
    "WordEmbeddings",
]

if TYPE_CHECKING:
    IntArray = npt.NDArray[np.int64]
    FloatArray = npt.NDArray[np.float64]
    BoolArray = npt.NDArray[np.bool_]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    IntArray = FloatArray = BoolArray = np.ndarray


@dataclass(frozen=True)
class EditAlignment:
    """A minimum-cost alignment of a hypothesis against a reference.

    Attributes
    ----------
    distance
        Levenshtein distance: ``substitutions + deletions + insertions``.
    substitutions, deletions, insertions
        Edit counts. A deletion is a reference token missing from the hypothesis.
    operations : tuple of str
        One code per aligned position, in order: ``"="`` match, ``"S"``
        substitution, ``"D"`` deletion, ``"I"`` insertion.
    """

    distance: int
    substitutions: int
    deletions: int
    insertions: int
    operations: tuple[str, ...]


@dataclass(frozen=True)
class ErrorRate:
    """A corpus-level word or character error rate.

    Attributes
    ----------
    rate
        ``errors / reference_length``; it can exceed 1 when the hypotheses insert a lot.
    errors
        Total edit distance summed over the corpus.
    reference_length
        Total number of reference tokens.
    substitutions, deletions, insertions
        Edit counts summed over the corpus.
    """

    rate: float
    errors: int
    reference_length: int
    substitutions: int
    deletions: int
    insertions: int


@dataclass(frozen=True)
class CharNGramModel:
    """An interpolated Witten-Bell character n-gram model stored as sorted count tables.

    A context of length ``m`` and the character after it are packed into one
    integer in base ``len(vocab)``. Entry ``n - 1`` of each tuple holds the
    tables for n-grams of order ``n``.

    Attributes
    ----------
    order
        The longest n-gram used.
    vocab
        The characters the model knows, sorted.
    joint_keys, joint_counts
        Sorted packed ``(context, next)`` codes and their counts.
    context_keys, context_counts, context_types
        Sorted packed context codes, how often each occurs, and how many distinct
        characters follow it (Witten-Bell's :math:`T(h)`).
    """

    order: int
    vocab: str
    joint_keys: tuple[IntArray, ...]
    joint_counts: tuple[IntArray, ...]
    context_keys: tuple[IntArray, ...]
    context_counts: tuple[IntArray, ...]
    context_types: tuple[IntArray, ...]


@dataclass(frozen=True)
class PairwiseVotes:
    """Simulated head-to-head votes between players (models).

    Attributes
    ----------
    a, b
        Player indices of each comparison, ``a != b``.
    a_wins
        Whether player ``a`` won the vote.
    skills
        The true Bradley-Terry log-strengths that generated the votes.
    """

    a: IntArray
    b: IntArray
    a_wins: BoolArray
    skills: FloatArray


@dataclass(frozen=True)
class EloRatings:
    """Online Elo ratings after every vote.

    Attributes
    ----------
    ratings
        Final ratings, one per player.
    history
        Ratings before the first vote and after each vote, shape ``(votes + 1, players)``.
    k
        The update step size.
    """

    ratings: FloatArray
    history: FloatArray
    k: float


@dataclass(frozen=True)
class BradleyTerryFit:
    """A maximum-likelihood Bradley-Terry fit.

    Attributes
    ----------
    scores
        Log-strengths :math:`s_i`, centred to mean zero.
    log_likelihood
        Log-likelihood after each MM iteration; it never decreases.
    iterations
        Number of MM iterations run.
    """

    scores: FloatArray
    log_likelihood: FloatArray
    iterations: int

    @property
    def elo(self) -> FloatArray:
        """The scores on Chatbot Arena's Elo-like scale, ``400 s / ln 10 + 1000``."""
        return np.asarray(400.0 * self.scores / np.log(10.0) + 1000.0, dtype=np.float64)


@dataclass(frozen=True)
class BootstrapIntervals:
    """Percentile bootstrap intervals for Bradley-Terry scores.

    Attributes
    ----------
    lower, upper
        The interval ends per player.
    samples
        Bootstrap score vectors, shape ``(rounds, players)``.
    level
        The confidence level, for example ``0.95``.
    """

    lower: FloatArray
    upper: FloatArray
    samples: FloatArray
    level: float


@dataclass(frozen=True)
class BleuScore:
    """Corpus BLEU and its parts.

    Attributes
    ----------
    score
        :math:`\\mathrm{BP} \\cdot \\exp(\\frac{1}{N}\\sum_n \\log p_n)`, in [0, 1].
    precisions
        Modified n-gram precisions :math:`p_1, \\dots, p_N`.
    brevity_penalty
        :math:`\\min(1, e^{1 - r/c})`.
    candidate_length, reference_length
        Total candidate length :math:`c` and effective reference length :math:`r`.
    """

    score: float
    precisions: FloatArray
    brevity_penalty: float
    candidate_length: int
    reference_length: int


@dataclass(frozen=True)
class RougeScore:
    """A ROUGE precision, recall and F-measure.

    Attributes
    ----------
    precision, recall, f
        Overlap divided by the candidate length, by the reference length, and
        their weighted harmonic mean.
    """

    precision: float
    recall: float
    f: float


@dataclass(frozen=True)
class FeatureSet:
    """Samples from a Gaussian mixture in :math:`\\mathbb{R}^d`.

    Attributes
    ----------
    x
        Samples, shape ``(n, d)``.
    labels
        The mixture component of each sample.
    means
        Component means, shape ``(components, d)``.
    scale
        The isotropic standard deviation of every component.
    """

    x: FloatArray
    labels: IntArray
    means: FloatArray
    scale: float


@dataclass(frozen=True)
class RandomProjection:
    """A fixed random feature extractor :math:`\\phi(x) = \\tanh(xW + b)`.

    It stands in for the pool features of a pretrained Inception network.

    Attributes
    ----------
    W
        Weights, shape ``(d_in, d_out)``, entries :math:`\\mathcal{N}(0, 1/d_{in})`.
    b
        Bias, shape ``(d_out,)``.
    """

    W: FloatArray
    b: FloatArray


@dataclass(frozen=True)
class InceptionScore:
    """The Inception Score over one or more splits.

    Attributes
    ----------
    mean, std
        Mean and standard deviation of the per-split scores.
    per_split
        :math:`\\exp(\\mathbb{E}_x \\mathrm{KL}(p(y|x) \\| p(y)))` for each split.
    """

    mean: float
    std: float
    per_split: FloatArray


@dataclass(frozen=True)
class Histograms:
    """Two distributions quantized on a shared set of clusters.

    Attributes
    ----------
    p, q
        Cluster frequencies of the reference and the model samples; each sums to 1.
    centers
        The k-means centres used to quantize both.
    """

    p: FloatArray
    q: FloatArray
    centers: FloatArray


@dataclass(frozen=True)
class PRDCurve:
    """A precision-recall curve for distributions (Sajjadi et al., 2018).

    Attributes
    ----------
    precision, recall
        :math:`\\alpha(\\lambda)` and :math:`\\beta(\\lambda)` on a grid of slopes.
    lambdas
        The slopes :math:`\\lambda = \\tan\\theta`.
    """

    precision: FloatArray
    recall: FloatArray
    lambdas: FloatArray

    def f_beta(self, beta: float) -> float:
        """Largest :math:`F_\\beta` on the curve; ``beta = 8`` weighs recall, ``1/8`` precision."""
        p, r = self.precision, self.recall
        denom = beta**2 * p + r
        f = np.where(denom > 0, (1 + beta**2) * p * r / np.where(denom > 0, denom, 1.0), 0.0)
        return float(f.max())


@dataclass(frozen=True)
class MauveResult:
    """MAUVE: the area under a divergence frontier (Pillutla et al., 2021).

    Attributes
    ----------
    score
        Area under the curve, in (0, 1]; 1 means the two histograms are equal.
    x, y
        The curve points :math:`x = e^{-c\\,\\mathrm{KL}(Q\\|R_\\lambda)}` and
        :math:`y = e^{-c\\,\\mathrm{KL}(P\\|R_\\lambda)}`, endpoints included.
    scaling
        The scaling constant :math:`c`.
    """

    score: float
    x: FloatArray
    y: FloatArray
    scaling: float


@dataclass(frozen=True)
class SyntheticLogits:
    """Logits whose softmax is miscalibrated by a known temperature.

    Attributes
    ----------
    logits
        Reported logits :math:`T^\\star z`, shape ``(n, classes)``.
    labels
        Labels drawn from :math:`\\mathrm{softmax}(z)`, so dividing by :math:`T^\\star`
        recovers calibrated probabilities.
    true_temperature
        :math:`T^\\star`; above 1 the reported probabilities are overconfident.
    """

    logits: FloatArray
    labels: IntArray
    true_temperature: float


@dataclass(frozen=True)
class ReliabilityDiagram:
    """Binned confidence against accuracy.

    Attributes
    ----------
    edges
        Bin edges on [0, 1].
    confidence, accuracy
        Mean top-class confidence and accuracy per bin (NaN for an empty bin).
    counts
        Samples per bin.
    ece, mce
        Expected and maximum calibration error over the non-empty bins.
    """

    edges: FloatArray
    confidence: FloatArray
    accuracy: FloatArray
    counts: IntArray
    ece: float
    mce: float


@dataclass(frozen=True)
class TemperatureScaling:
    """A fitted softmax temperature.

    Attributes
    ----------
    temperature
        The NLL-minimising temperature.
    nll_before, nll_after
        Mean negative log-likelihood at ``T = 1`` and at the fit.
    history
        Temperature after each optimisation step.
    """

    temperature: float
    nll_before: float
    nll_after: float
    history: FloatArray


@dataclass(frozen=True)
class WordEmbeddings:
    """Static word vectors from a PPMI co-occurrence matrix and a truncated SVD.

    Attributes
    ----------
    words : tuple of str
        The vocabulary, most frequent first.
    vectors
        Unit-norm rows, shape ``(len(words), dim)``.
    """

    words: tuple[str, ...]
    vectors: FloatArray

    def index(self) -> dict[str, int]:
        """Map each word to its row."""
        return {w: i for i, w in enumerate(self.words)}


@dataclass(frozen=True)
class BertScore:
    """BERTScore precision, recall and F1 by greedy cosine matching.

    Attributes
    ----------
    precision, recall, f1
        Candidate tokens matched to the reference, reference tokens matched to the
        candidate, and their harmonic mean.
    similarity
        Cosine similarities, shape ``(len(candidate), len(reference))``.
    """

    precision: float
    recall: float
    f1: float
    similarity: FloatArray


@dataclass(frozen=True)
class ClozeQuestions:
    """Multiple-choice continuation questions cut from a text.

    Attributes
    ----------
    contexts : tuple of str
        The question stems.
    choices : tuple of tuple of str
        The candidate continuations of each stem.
    answers
        Index of the true continuation in each row of ``choices``.
    """

    contexts: tuple[str, ...]
    choices: tuple[tuple[str, ...], ...]
    answers: IntArray


@dataclass(frozen=True)
class MultipleChoiceResult:
    """Accuracy of likelihood-scored multiple-choice answers.

    Attributes
    ----------
    accuracy
        Fraction answered correctly.
    standard_error
        Binomial standard error :math:`\\sqrt{a(1-a)/n}`.
    predictions
        The chosen option per question.
    chance
        Accuracy of uniform guessing.
    """

    accuracy: float
    standard_error: float
    predictions: IntArray
    chance: float


@dataclass(frozen=True)
class PassAtKStudy:
    """pass@k estimates over simulated problems.

    Attributes
    ----------
    ks
        The values of :math:`k`.
    true
        The exact :math:`\\mathbb{E}[1 - (1 - p)^k]` from the known success rates.
    unbiased, naive
        Mean of the unbiased estimator and of the plug-in
        :math:`1 - (1 - c/n)^k`, both from ``n`` samples per problem.
    """

    ks: IntArray
    true: FloatArray
    unbiased: FloatArray
    naive: FloatArray


@dataclass(frozen=True)
class JudgeStudy:
    """Verdicts of a simulated judge on answer pairs shown in both orders.

    Attributes
    ----------
    quality
        True qualities, shape ``(n, 2)``: column 0 is answer A, column 1 answer B.
    a_first
        Whether the judge preferred A when A was shown first.
    b_first
        Whether the judge preferred A when B was shown first.
    position_bias
        The judge's true logit bonus for the first position.
    """

    quality: FloatArray
    a_first: BoolArray
    b_first: BoolArray
    position_bias: float


@dataclass(frozen=True)
class PositionBiasFit:
    """A logistic fit :math:`P(\\text{first wins}) = \\sigma(w\\,\\Delta + b)`.

    Attributes
    ----------
    bias
        The intercept :math:`b`, the estimated first-position bonus.
    weight
        The slope :math:`w` on the quality difference.
    nll
        Mean negative log-likelihood at the fit.
    """

    bias: float
    weight: float
    nll: float


@dataclass(frozen=True)
class IRTData:
    """Simulated benchmark results under a two-parameter logistic (2PL) model.

    Attributes
    ----------
    responses
        Correctness, shape ``(models, items)``.
    ability
        True abilities :math:`\\theta_j`.
    discrimination, difficulty
        True item parameters :math:`a_i` and :math:`b_i`.
    """

    responses: BoolArray
    ability: FloatArray
    discrimination: FloatArray
    difficulty: FloatArray


@dataclass(frozen=True)
class IRTFit:
    """A MAP fit of the 2PL model.

    Attributes
    ----------
    ability, discrimination, difficulty
        Fitted :math:`\\theta_j`, :math:`a_i` and :math:`b_i`.
    loss
        Penalised mean negative log-likelihood after each step.
    """

    ability: FloatArray
    discrimination: FloatArray
    difficulty: FloatArray
    loss: FloatArray


@dataclass(frozen=True)
class TinyBenchmarkEstimate:
    """Full-benchmark accuracy predicted from a few anchor items.

    Attributes
    ----------
    anchor
        Cluster-weighted accuracy on the anchors.
    p_irt
        Observed anchor results plus IRT probabilities for every other item.
    ability
        The ability estimated from the anchors.
    """

    anchor: float
    p_irt: float
    ability: float
