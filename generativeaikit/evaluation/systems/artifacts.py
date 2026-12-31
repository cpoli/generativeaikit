"""Annotation artifacts: solving an inference benchmark without its premise.

S. Gururangan et al., "Annotation artifacts in natural language inference data", *NAACL*
(2018), 107.
A. Poliak et al., "Hypothesis only baselines in natural language inference", *\\*SEM*
(2018), 180.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation as v
from generativeaikit.evaluation.core.base import NaiveBayesClassifier, NLIDataset
from generativeaikit.evaluation.utils.text import words

if TYPE_CHECKING:
    from collections.abc import Sequence

    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:
    FloatArray = IntArray = np.ndarray

__all__ = [
    "NLI_LABELS",
    "artifact_pmi",
    "fit_naive_bayes",
    "naive_bayes_scores",
    "nli_dataset",
    "pair_features",
]


#: The three labels, in the order of their integer codes.
NLI_LABELS = ("entailment", "neutral", "contradiction")
_FACTS = {
    "doing": ("reading", "cooking", "painting", "singing", "running"),
    "place": ("in the park", "at home", "on the beach", "at school", "in a cafe"),
    "wearing": ("in a red coat", "in a blue shirt", "in a black hat", "in green shoes"),
}


def nli_dataset(n: int, artifact: float, seed: int) -> NLIDataset:
    """Generate premise-hypothesis pairs, some written with an annotator's habits.

    A premise states two of three facts about someone: what they are doing, where, and
    what they wear. The hypothesis states one fact. It is entailed when the premise says
    so, contradicted when the premise gives another value, and neutral when the premise
    does not mention that kind of fact. Without habits the hypothesis alone says nothing
    about the label.

    With probability ``artifact`` a pair is written with a habit instead. An entailed
    hypothesis speaks of "a person", a neutral one adds a purpose ("for a friend") and
    a contradiction begins with "nobody" and denies a fact of the premise. The labels
    stay correct: only the wording gives them away.

    Parameters
    ----------
    n : int
        Number of pairs.
    artifact : float
        Probability that a pair is written with a habit.
    seed : int
        Seed of the random generator.

    Returns
    -------
    NLIDataset
        The premises, hypotheses and labels.

    Examples
    --------
    >>> data = nli_dataset(2, artifact=0.0, seed=0)
    >>> len(data.premises), len(data.hypotheses), data.labels.shape
    (2, 2, (2,))
    """
    v.integer(n, "n", 1)
    v.probability(artifact, "artifact")
    v.seed(seed)
    rng = np.random.default_rng(seed)
    kinds = list(_FACTS)
    premises, hypotheses, labels = [], [], []
    for _ in range(n):
        fact = {k: _FACTS[k][rng.integers(len(_FACTS[k]))] for k in kinds}
        asked, hidden = (kinds[i] for i in rng.permutation(3)[:2])
        label, habit = int(rng.integers(3)), rng.random() < artifact
        missing = asked if label == 1 else hidden
        premises.append("someone is " + " ".join(fact[k] for k in kinds if k != missing))
        value = fact[asked]
        if label == 2 and not habit:
            others = [x for x in _FACTS[asked] if x != value]
            value = others[rng.integers(len(others))]
        subject = ("a person", "someone", "nobody")[label] if habit else "someone"
        purpose = " for a friend" if habit and label == 1 else ""
        hypotheses.append(f"{subject} is {value}{purpose}")
        labels.append(label)
    return NLIDataset(tuple(premises), tuple(hypotheses), np.array(labels, dtype=np.int64))


def pair_features(premise: str, hypothesis: str) -> list[str]:
    """Hypothesis words plus every pairing of a premise word with a hypothesis word.

    The pairs let a linear classifier compare the two sentences, as in the lexicalized
    baseline of the original SNLI benchmark.

    Parameters
    ----------
    premise : str
        The first sentence.
    hypothesis : str
        The second sentence.

    Returns
    -------
    list of str
        Distinct features; a pair is written ``premise-word|hypothesis-word``.

    Examples
    --------
    >>> pair_features("rain fell", "snow")
    ['fell|snow', 'rain|snow', 'snow']
    """
    hyp = words(hypothesis)
    return sorted({*hyp, *(f"{a}|{b}" for a in words(premise) for b in hyp)})


def fit_naive_bayes(
    features: Sequence[Sequence[str]], labels: IntArray, classes: int, smoothing: float = 1.0
) -> NaiveBayesClassifier:
    """Multinomial naive Bayes: count each feature under each label.

    .. math::

       \\log P(c \\mid x) = \\log P(c) + \\sum_{w \\in x} \\log
       \\frac{n_{cw} + \\alpha}{\\sum_{w'} (n_{cw'} + \\alpha)} + \\text{const}.

    Parameters
    ----------
    features : sequence of sequence of str
        Features of each example, such as the words of the hypothesis alone.
    labels : numpy.ndarray of int
        ``(n,)`` labels from 0 to ``classes - 1``.
    classes : int
        Number of labels.
    smoothing : float, default 1.0
        The count :math:`\\alpha` added to every feature.

    Returns
    -------
    NaiveBayesClassifier
        The feature table and the log-probabilities.

    Examples
    --------
    >>> model = fit_naive_bayes([["not"], ["yes"]], np.array([1, 0]), classes=2)
    >>> naive_bayes_scores(model, [["not"]]).argmax(1)
    array([1])
    """
    v.array(labels, "labels", shape=(len(features),), kind="iu")
    v.integer(classes, "classes", 1)
    v.positive(smoothing, "smoothing")
    index = {w: i for i, w in enumerate(sorted({w for x in features for w in x}))}
    counts = np.full((classes, len(index)), smoothing)
    for x, y in zip(features, labels, strict=True):
        for w in x:
            counts[y, index[w]] += 1
    prior = np.bincount(labels, minlength=classes) + smoothing
    return NaiveBayesClassifier(
        index, np.log(prior / prior.sum()), np.log(counts / counts.sum(1, keepdims=True))
    )


def naive_bayes_scores(
    model: NaiveBayesClassifier, features: Sequence[Sequence[str]]
) -> FloatArray:
    """Unnormalised log-probability of each label; the largest is the prediction.

    Parameters
    ----------
    model : NaiveBayesClassifier
        The classifier from :func:`fit_naive_bayes`.
    features : sequence of sequence of str
        Features of each example. Unseen features are ignored.

    Returns
    -------
    numpy.ndarray
        ``(n, classes)`` scores.
    """
    out = np.repeat(model.log_prior[None], len(features), 0)
    for i, x in enumerate(features):
        known = [model.index[w] for w in x if w in model.index]
        out[i] += model.log_likelihood[:, known].sum(1)
    return out


def artifact_pmi(
    texts: Sequence[str], labels: IntArray, classes: int, smoothing: float = 100.0
) -> dict[str, FloatArray]:
    """Pointwise mutual information between each word and each label.

    .. math::

       \\mathrm{PMI}(w, c) = \\log \\frac{p(w, c)}{p(w)\\, p(c)}

    is large for a word that gives the label away. The heavy smoothing, 100 as in the
    paper, keeps rare words from topping the list.

    Parameters
    ----------
    texts : sequence of str
        The hypotheses. A word counts once per text.
    labels : numpy.ndarray of int
        ``(n,)`` labels from 0 to ``classes - 1``.
    classes : int
        Number of labels.
    smoothing : float, default 100.0
        Count added to every word-label pair.

    Returns
    -------
    dict of str to numpy.ndarray
        ``(classes,)`` values in nats for each word.

    Examples
    --------
    >>> table = artifact_pmi(["nobody sat", "she sat"], np.array([1, 0]), 2, smoothing=1.0)
    >>> table["nobody"].argmax(), table["sat"].round(6) + 0.0
    (np.int64(1), array([0., 0.]))
    """
    v.array(labels, "labels", shape=(len(texts),), kind="iu")
    v.integer(classes, "classes", 1)
    v.positive(smoothing, "smoothing")
    bags = [set(words(t)) for t in texts]
    vocab = sorted(set().union(*bags))
    index = {w: i for i, w in enumerate(vocab)}
    counts = np.full((len(vocab), classes), smoothing)
    for bag, y in zip(bags, labels, strict=True):
        for w in bag:
            counts[index[w], y] += 1
    joint = counts / counts.sum()
    pmi = np.log(joint / (joint.sum(1, keepdims=True) * joint.sum(0, keepdims=True)))
    return dict(zip(vocab, pmi, strict=True))
