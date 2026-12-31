"""Sample-quality metrics for generative models: Inception Score and FID.

The features here are not Inception-v3 activations. Samples come from Gaussian
mixtures in :math:`\\mathbb{R}^d`, a fixed random projection
:math:`\\phi(x) = \\tanh(xW + b)` stands in for the network's pool features, and the
Bayes posterior of the mixture stands in for its classifier.

T. Salimans et al., "Improved techniques for training GANs", *NeurIPS* (2016).
M. Heusel et al., "GANs trained by a two time-scale update rule converge to a local
Nash equilibrium", *NeurIPS* (2017).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation as v
from generativeaikit.evaluation.core.base import FeatureSet, InceptionScore, RandomProjection
from generativeaikit.evaluation.utils.numerics import softmax

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
else:
    FloatArray = np.ndarray

__all__ = [
    "class_posteriors",
    "extract",
    "fid",
    "frechet_distance",
    "gaussian_mixture_features",
    "inception_score",
    "random_projection",
]


def gaussian_mixture_features(
    n: int,
    means: FloatArray,
    scale: float,
    seed: int,
    weights: FloatArray | None = None,
) -> FeatureSet:
    """Draw ``n`` samples from an isotropic Gaussian mixture.

    Parameters
    ----------
    n : int
        Number of samples.
    means : numpy.ndarray
        ``(k, d)`` component means.
    scale : float
        Standard deviation of every component.
    seed : int
        Seed of the random generator.
    weights : numpy.ndarray, optional
        ``(k,)`` component probabilities; equal by default.

    Returns
    -------
    FeatureSet
        Samples ``(n, d)`` and their components ``(n,)``.

    Examples
    --------
    >>> fs = gaussian_mixture_features(6, np.eye(3), 0.1, seed=0)
    >>> fs.x.shape, fs.labels.shape
    ((6, 3), (6,))
    """
    v.integer(n, "n", 1)
    v.array(means, "means", ndim=2, kind="f")
    v.positive(scale, "scale")
    v.seed(seed)
    k = len(means)
    w = np.full(k, 1 / k) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (k,) or (w < 0).any() or abs(w.sum() - 1) > 1e-9:
        raise ValueError("weights must be a probability vector with one entry per mean")
    rng = np.random.default_rng(seed)
    labels = rng.choice(k, size=n, p=w).astype(np.int64)
    x = means[labels] + scale * rng.standard_normal((n, means.shape[1]))
    return FeatureSet(x, labels, means.copy(), float(scale))


def random_projection(d_in: int, d_out: int, seed: int) -> RandomProjection:
    """A frozen random 'feature extractor', the stand-in for Inception pool features.

    Parameters
    ----------
    d_in : int
        Input dimension.
    d_out : int
        Feature dimension.
    seed : int
        Seed of the random generator.

    Returns
    -------
    RandomProjection
        The weights ``(d_in, d_out)`` and bias ``(d_out,)``.
    """
    v.integer(d_in, "d_in", 1)
    v.integer(d_out, "d_out", 1)
    v.seed(seed)
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((d_in, d_out)) / np.sqrt(d_in)
    return RandomProjection(W, 0.1 * rng.standard_normal(d_out))


def extract(proj: RandomProjection, x: FloatArray) -> FloatArray:
    """Features :math:`\\tanh(xW + b)`, shape ``(n, d_out)``.

    Parameters
    ----------
    proj : RandomProjection
        The frozen extractor.
    x : numpy.ndarray
        ``(n, d_in)`` inputs.

    Returns
    -------
    numpy.ndarray
        The features, each between -1 and 1.
    """
    v.array(x, "x", ndim=2, kind="f")
    if x.shape[1] != proj.W.shape[0]:
        raise ValueError("x has the wrong number of columns for this projection")
    out: FloatArray = np.tanh(x @ proj.W + proj.b)
    return out


def class_posteriors(x: FloatArray, means: FloatArray, scale: float) -> FloatArray:
    """Bayes posteriors :math:`p(y|x)` of an equal-weight isotropic mixture.

    This plays the role of the Inception classifier: confident on samples near one
    mean, uncertain between means.

    Parameters
    ----------
    x : numpy.ndarray
        ``(n, d)`` samples.
    means : numpy.ndarray
        ``(k, d)`` component means.
    scale : float
        Standard deviation of every component.

    Returns
    -------
    numpy.ndarray
        ``(n, k)`` posteriors; rows sum to 1.
    """
    v.array(x, "x", ndim=2, kind="f")
    v.positive(scale, "scale")
    d2 = ((x[:, None, :] - means[None, :, :]) ** 2).sum(-1)
    return softmax(-d2 / (2 * scale**2), axis=1)


def inception_score(probs: FloatArray, splits: int = 1) -> InceptionScore:
    """:math:`\\exp(\\mathbb{E}_x\\, \\mathrm{KL}(p(y|x) \\,\\|\\, p(y)))` per split.

    It is high when each sample is classified confidently (sharp :math:`p(y|x)`) and
    the classes are used evenly (flat :math:`p(y)`); it lies in :math:`[1, K]`.

    Parameters
    ----------
    probs : numpy.ndarray
        ``(n, classes)`` class probabilities; rows sum to 1.
    splits : int, default 1
        Number of consecutive parts, each scored on its own.

    Returns
    -------
    InceptionScore
        Mean and standard deviation over the splits, and each score.

    Examples
    --------
    >>> round(inception_score(np.eye(4)).mean, 6)
    4.0
    """
    v.array(probs, "probs", ndim=2, kind="f")
    v.integer(splits, "splits", 1)
    if splits > len(probs):
        raise ValueError("more splits than samples")
    scores = []
    for part in np.array_split(probs, splits):
        marginal = part.mean(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(part > 0, part * (np.log(part) - np.log(marginal)), 0.0)
        scores.append(np.exp(terms.sum(1).mean()))
    s = np.array(scores)
    return InceptionScore(float(s.mean()), float(s.std()), s)


def frechet_distance(mu1: FloatArray, C1: FloatArray, mu2: FloatArray, C2: FloatArray) -> float:
    """Squared 2-Wasserstein distance between two Gaussians.

    .. math::

       \\|\\mu_1 - \\mu_2\\|^2 + \\operatorname{tr}\\bigl(C_1 + C_2
       - 2 (C_1^{1/2} C_2 C_1^{1/2})^{1/2}\\bigr)

    The matrix square roots come from symmetric eigendecompositions.

    Parameters
    ----------
    mu1 : numpy.ndarray
        ``(d,)`` mean of the first Gaussian.
    C1 : numpy.ndarray
        ``(d, d)`` covariance of the first Gaussian.
    mu2 : numpy.ndarray
        ``(d,)`` mean of the second Gaussian.
    C2 : numpy.ndarray
        ``(d, d)`` covariance of the second Gaussian.

    Returns
    -------
    float
        The squared distance.

    Examples
    --------
    >>> frechet_distance(np.zeros(2), np.eye(2), np.ones(2), 4 * np.eye(2))
    4.0
    """
    w1, U1 = np.linalg.eigh(C1)
    root1 = (U1 * np.sqrt(np.maximum(w1, 0))) @ U1.T
    inner = root1 @ C2 @ root1
    cross = np.sqrt(np.maximum(np.linalg.eigvalsh((inner + inner.T) / 2), 0)).sum()
    diff = mu1 - mu2
    return float(diff @ diff + np.trace(C1) + np.trace(C2) - 2 * cross)


def fid(features_a: FloatArray, features_b: FloatArray) -> float:
    """Fréchet distance between Gaussians fitted to two feature sets.

    Parameters
    ----------
    features_a : numpy.ndarray
        ``(n, d)`` features of the first set.
    features_b : numpy.ndarray
        ``(m, d)`` features of the second set.

    Returns
    -------
    float
        The distance; 0 when the means and covariances agree.
    """
    v.array(features_a, "features_a", ndim=2, kind="f")
    v.array(features_b, "features_b", ndim=2, kind="f")
    if min(len(features_a), len(features_b)) < 2:
        raise ValueError("need at least two samples per set")
    return frechet_distance(
        features_a.mean(0),
        np.cov(features_a, rowvar=False, ddof=1).reshape(features_a.shape[1], -1),
        features_b.mean(0),
        np.cov(features_b, rowvar=False, ddof=1).reshape(features_b.shape[1], -1),
    )
