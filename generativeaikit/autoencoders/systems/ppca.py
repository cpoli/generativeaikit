"""Probabilistic PCA (Tipping and Bishop 1999): principal components as a generative model.

The model draws a small Gaussian latent, maps it linearly and adds the same noise to every
feature:

.. math::

    z \\sim \\mathcal N(0, I_k), \\qquad
    x \\mid z \\sim \\mathcal N(W z + \\mu, \\sigma^2 I_d) .

The best :math:`W` spans the top ``k`` principal components, and the best :math:`\\sigma^2` is
the average variance that they leave out. Unlike plain PCA, the result is a density: it can be
sampled, scored on held-out data, and fitted by EM. It is a VAE with a linear decoder whose
exact posterior is known.

References
----------
Tipping, M. E. and Bishop, C. M. (1999). Probabilistic principal component analysis. *Journal
of the Royal Statistical Society: Series B* 61(3), 611-622.
"""

from __future__ import annotations

import numpy as np

from ... import _validation
from ...constants import DEFAULT_SEED
from ..core.base import PPCA, FloatArray
from ..utils.linalg import linear_gaussian_log_likelihood

__all__ = ["fit_ppca", "fit_ppca_em", "ppca_log_likelihood", "ppca_posterior", "ppca_sample"]


def _check(data: FloatArray, latent_dim: int) -> None:
    _validation.array(data, "data", ndim=2, kind="f")
    _validation.integer(latent_dim, "latent_dim", minimum=1)
    if latent_dim >= data.shape[1]:
        raise ValueError("latent_dim must be smaller than the number of features")


def fit_ppca(data: FloatArray, latent_dim: int) -> PPCA:
    """Fit probabilistic PCA by its closed-form maximum likelihood solution.

    With :math:`\\lambda_1 \\ge \\dots \\ge \\lambda_d` the eigenvalues of the covariance and
    :math:`U_k` its top ``k`` eigenvectors,

    .. math::

        \\sigma^2 = \\frac{1}{d - k} \\sum_{j > k} \\lambda_j, \\qquad
        W = U_k (\\Lambda_k - \\sigma^2 I)^{1/2} .

    Parameters
    ----------
    data : numpy.ndarray
        ``(n, d)`` training inputs.
    latent_dim : int
        The number ``k`` of latent variables, below ``d``.

    Returns
    -------
    PPCA
        The fitted model.

    Raises
    ------
    ValueError
        ``latent_dim`` is not below the number of features.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=(20000, 1)) @ [[3.0, 0.0, 0.0]] + 0.5 * rng.normal(size=(20000, 3))
    >>> round(fit_ppca(x, 1).noise_var, 2)
    0.25
    """
    _check(data, latent_dim)
    mean = data.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(data.T, bias=True))
    values, vectors = values[::-1], vectors[:, ::-1]
    noise = float(values[latent_dim:].mean())
    weights = vectors[:, :latent_dim] * np.sqrt(np.maximum(values[:latent_dim] - noise, 0.0))
    return PPCA(weights=weights, mean=mean, noise_var=noise)


def fit_ppca_em(
    data: FloatArray, latent_dim: int, steps: int, seed: int = DEFAULT_SEED
) -> tuple[PPCA, FloatArray]:
    """Fit probabilistic PCA by expectation-maximization.

    Each step computes the exact posterior of the latents and then refits the weights and the
    noise by least squares. The likelihood never falls.

    Parameters
    ----------
    data : numpy.ndarray
        ``(n, d)`` training inputs.
    latent_dim : int
        The number ``k`` of latent variables, below ``d``.
    steps : int
        The number of EM steps.
    seed : int
        The seed of the first weights.

    Returns
    -------
    PPCA
        The model after the last step.
    numpy.ndarray
        ``(steps,)`` mean log-likelihoods of the data in nats, each before its step.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).normal(size=(200, 4)) * [3.0, 2.0, 1.0, 1.0]
    >>> model, curve = fit_ppca_em(x, 2, steps=200)
    >>> bool(np.isclose(model.noise_var, fit_ppca(x, 2).noise_var, rtol=1e-6))
    True
    """
    _check(data, latent_dim)
    _validation.integer(steps, "steps", minimum=1)
    _validation.seed(seed)
    n, d = data.shape
    mean = data.mean(axis=0)
    centred = data - mean
    total = float((centred**2).sum())
    noise = total / (n * d)
    weights: FloatArray = np.random.default_rng(seed).normal(size=(d, latent_dim)) * np.sqrt(noise)
    curve = np.empty(steps)
    for step in range(steps):
        model = PPCA(weights=weights, mean=mean, noise_var=noise)
        curve[step] = ppca_log_likelihood(model, data).mean()
        z, cov = ppca_posterior(model, data)
        second = n * cov + z.T @ z
        cross = centred.T @ z
        weights = np.linalg.solve(second, cross.T).T
        noise = float((total - (weights * cross).sum()) / (n * d))
    return PPCA(weights=weights, mean=mean, noise_var=noise), curve


def ppca_posterior(model: PPCA, x: FloatArray) -> tuple[FloatArray, FloatArray]:
    """The exact posterior of the latents, :math:`\\mathcal N(M^{-1} W^\\top (x - \\mu),
    \\sigma^2 M^{-1})` with :math:`M = W^\\top W + \\sigma^2 I`.

    Parameters
    ----------
    model : PPCA
        A fitted model with ``k`` latents.
    x : numpy.ndarray
        ``(n, d)`` inputs.

    Returns
    -------
    numpy.ndarray
        ``(n, k)`` posterior means.
    numpy.ndarray
        The ``(k, k)`` posterior covariance, the same for every input.

    Examples
    --------
    >>> import numpy as np
    >>> model = PPCA(weights=np.array([[1.0], [0.0]]), mean=np.zeros(2), noise_var=1.0)
    >>> mean, cov = ppca_posterior(model, np.array([[2.0, 5.0]]))
    >>> mean.tolist(), cov.tolist()
    ([[1.0]], [[0.5]])
    """
    _validation.array(x, "x", shape=(None, len(model.mean)), kind="f")
    k = model.weights.shape[1]
    inverse = np.linalg.inv(model.weights.T @ model.weights + model.noise_var * np.eye(k))
    return (x - model.mean) @ model.weights @ inverse, model.noise_var * inverse


def ppca_log_likelihood(model: PPCA, x: FloatArray) -> FloatArray:
    """The exact log density of each input, latents integrated out.

    Parameters
    ----------
    model : PPCA
        A fitted model.
    x : numpy.ndarray
        ``(n, d)`` inputs.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` log-likelihoods in nats.

    Examples
    --------
    >>> import numpy as np
    >>> model = PPCA(weights=np.zeros((2, 1)), mean=np.zeros(2), noise_var=1.0)
    >>> ppca_log_likelihood(model, np.zeros((1, 2))).round(4).tolist()
    [-1.8379]
    """
    return linear_gaussian_log_likelihood(x, model.weights, model.mean, model.noise_var)


def ppca_sample(model: PPCA, n: int, seed: int = DEFAULT_SEED) -> FloatArray:
    """Draw new inputs: a latent, the linear map, then noise.

    Parameters
    ----------
    model : PPCA
        A fitted model.
    n : int
        The number of samples.
    seed : int
        The random seed.

    Returns
    -------
    numpy.ndarray
        ``(n, d)`` samples.

    Examples
    --------
    >>> import numpy as np
    >>> model = PPCA(weights=np.array([[2.0], [0.0]]), mean=np.zeros(2), noise_var=1.0)
    >>> np.allclose(ppca_sample(model, 50000).var(axis=0), [5.0, 1.0], rtol=0.05)
    True
    """
    _validation.integer(n, "n", minimum=1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    d, k = model.weights.shape
    noise = np.sqrt(model.noise_var) * rng.normal(size=(n, d))
    out: FloatArray = rng.normal(size=(n, k)) @ model.weights.T + model.mean + noise
    return out
