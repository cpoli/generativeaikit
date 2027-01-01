"""Variational autoencoders and the importance-weighted bound.

A VAE pairs a decoder :math:`p_\\theta(x \\mid z)` under a standard normal prior with an
encoder :math:`q_\\phi(z \\mid x) = \\mathcal N(\\mu, \\operatorname{diag}\\sigma^2)` and maximises
the evidence lower bound

.. math::

    \\log p(x) \\ge \\mathbb E_q[\\log p(x \\mid z)] - \\mathrm{KL}(q(z \\mid x) \\,\\|\\, p(z)),

differentiating through :math:`z = \\mu + \\sigma \\odot \\epsilon` (the reparameterisation
trick of Kingma and Welling 2014). The importance-weighted bound of Burda, Grosse and
Salakhutdinov (2016) averages ``k`` weights inside the logarithm and tightens as ``k``
grows; it doubles as a Monte-Carlo estimate of :math:`\\log p(x)`.

References
----------
Kingma, D. P. and Welling, M. (2014). Auto-encoding variational Bayes. *ICLR*.
arXiv:1312.6114

Rezende, D. J., Mohamed, S. and Wierstra, D. (2014). Stochastic backpropagation and
approximate inference in deep generative models. *ICML*. arXiv:1401.4082

Burda, Y., Grosse, R. and Salakhutdinov, R. (2016). Importance weighted autoencoders.
*ICLR*. arXiv:1509.00519
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ... import _validation
from ... import neural as nn
from ...constants import DEFAULT_SEED
from ..core.base import FloatArray, VAETraining
from ..utils.losses import bernoulli_nll, gaussian_kl, squared_error

__all__ = [
    "VAE",
    "active_units",
    "elbo",
    "iwae_bound",
    "kl_annealing",
    "reparameterize",
    "train_vae",
]

_LOG_2PI = float(np.log(2 * np.pi))


class VAE(nn.Module):
    """A variational autoencoder with a diagonal Gaussian encoder and an MLP decoder.

    Parameters
    ----------
    data_dim : int
        The input size.
    latent_dim : int
        The size of :math:`z`.
    hidden : sequence of int
        Hidden widths of the encoder (the decoder uses them reversed); ``()`` makes both
        maps affine, the linear-Gaussian VAE.
    activation : str
        The hidden activation (see :class:`~generativeaikit.neural.MLP`).
    likelihood : {"bernoulli", "gaussian"}
        Binary pixels from logits, or real outputs with fixed variance ``noise_var``.
    noise_var : float
        The decoder variance of the Gaussian likelihood.
    rng : int or numpy.random.Generator
        The seed of the initial weights.

    Examples
    --------
    >>> import numpy as np
    >>> vae = VAE(4, 2, hidden=(8,), rng=0)
    >>> mean, log_var = vae.encode(nn.Tensor(np.zeros((3, 4))))
    >>> mean.data.shape, vae.sample(5, seed=0).shape
    ((3, 2), (5, 4))
    """

    def __init__(
        self,
        data_dim: int,
        latent_dim: int,
        hidden: Sequence[int] = (),
        activation: str = "tanh",
        likelihood: str = "bernoulli",
        noise_var: float = 1.0,
        rng: int | np.random.Generator = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        _validation.integer(data_dim, "data_dim", minimum=1)
        _validation.integer(latent_dim, "latent_dim", minimum=1)
        _validation.positive(noise_var, "noise_var")
        if likelihood not in ("bernoulli", "gaussian"):
            raise ValueError("likelihood must be 'bernoulli' or 'gaussian'")
        gen = np.random.default_rng(rng)
        self.latent_dim = latent_dim
        self.likelihood = likelihood
        self.noise_var = float(noise_var)
        widths = [data_dim, *hidden]
        self.encoder = nn.MLP([*widths, 2 * latent_dim], activation=activation, rng=gen)
        self.decoder = nn.MLP([latent_dim, *reversed(widths)], activation=activation, rng=gen)

    def encode(self, x: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        """The mean and log-variance of :math:`q(z \\mid x)` for each input.

        Parameters
        ----------
        x : Tensor
            ``(n, data_dim)`` inputs.

        Returns
        -------
        mean : Tensor
            ``(n, latent_dim)`` posterior means.
        log_var : Tensor
            ``(n, latent_dim)`` posterior log-variances.
        """
        out = self.encoder(x)
        k = self.latent_dim
        return out[:, :k], out[:, k:]

    def decode(self, z: nn.Tensor) -> nn.Tensor:
        """The raw decoder output for a batch of codes.

        Parameters
        ----------
        z : Tensor
            ``(n, latent_dim)`` codes.

        Returns
        -------
        Tensor
            ``(n, data_dim)`` logits (``"bernoulli"``) or means
            (``"gaussian"``).
        """
        out: nn.Tensor = self.decoder(z)
        return out

    def log_likelihood(self, output: nn.Tensor, x: FloatArray) -> nn.Tensor:
        """The log-likelihood :math:`\\log p(x \\mid z)` of each row, given its decoder output.

        Parameters
        ----------
        output : Tensor
            ``(n, data_dim)`` decoder outputs from :meth:`decode`.
        x : numpy.ndarray
            ``(n, data_dim)`` observed inputs.

        Returns
        -------
        Tensor
            ``(n,)`` log-likelihoods in nats.
        """
        if self.likelihood == "bernoulli":
            out: nn.Tensor = -bernoulli_nll(output, x)
            return out
        d = x.shape[-1]
        const = 0.5 * d * (_LOG_2PI + np.log(self.noise_var))
        log_lik: nn.Tensor = -0.5 / self.noise_var * squared_error(output, x) - const
        return log_lik

    def mean(self, z: FloatArray) -> FloatArray:
        """The decoder mean at each code.

        Parameters
        ----------
        z : numpy.ndarray
            ``(n, latent_dim)`` codes.

        Returns
        -------
        numpy.ndarray
            ``(n, data_dim)`` pixel probabilities (``"bernoulli"``) or real
            means (``"gaussian"``).
        """
        with nn.no_grad():
            out: FloatArray = self.decode(nn.Tensor(z)).data
        if self.likelihood == "bernoulli":
            out = 1.0 / (1.0 + np.exp(-out))
        return out

    def posterior_mean(self, x: FloatArray) -> FloatArray:
        """The posterior mean :math:`\\mathbb E_q[z \\mid x]` of each input, its usual code.

        Parameters
        ----------
        x : numpy.ndarray
            ``(n, data_dim)`` inputs.

        Returns
        -------
        numpy.ndarray
            ``(n, latent_dim)`` codes.
        """
        with nn.no_grad():
            out: FloatArray = self.encode(nn.Tensor(x))[0].data
        return out

    def sample(self, n: int, seed: int = DEFAULT_SEED) -> FloatArray:
        """Generate by decoding draws from the prior :math:`\\mathcal N(0, I)`.

        Parameters
        ----------
        n : int
            The number of samples.
        seed : int
            The seed of the prior draws.

        Returns
        -------
        numpy.ndarray
            ``(n, data_dim)`` decoder means; no pixel noise is added.
        """
        z = np.random.default_rng(seed).standard_normal((n, self.latent_dim))
        return self.mean(z)


def reparameterize(mean: nn.Tensor, log_var: nn.Tensor, eps: FloatArray) -> nn.Tensor:
    """The differentiable sample :math:`z = \\mu + e^{\\log\\sigma^2 / 2} \\epsilon`.

    Kingma and Welling (2014), section 2.4.

    Parameters
    ----------
    mean : Tensor
        The means :math:`\\mu`, of any shape.
    log_var : Tensor
        The log-variances :math:`\\log\\sigma^2`, same shape.
    eps : numpy.ndarray
        Standard normal noise of the same shape.

    Returns
    -------
    Tensor
        The samples, same shape; gradients flow to ``mean`` and ``log_var``.

    Examples
    --------
    >>> import numpy as np
    >>> z = reparameterize(nn.Tensor(np.ones(2)), nn.Tensor(np.log([4.0, 1.0])), np.ones(2))
    >>> z.data.tolist()
    [3.0, 2.0]
    """
    out: nn.Tensor = mean + nn.exp(0.5 * log_var) * eps
    return out


def _terms(model: VAE, x: FloatArray, rng: np.random.Generator) -> tuple[nn.Tensor, nn.Tensor]:
    """One-sample per-row reconstruction log-likelihood and analytic KL."""
    mean, log_var = model.encode(nn.Tensor(x))
    z = reparameterize(mean, log_var, rng.standard_normal(mean.data.shape))
    return model.log_likelihood(model.decode(z), x), gaussian_kl(mean, log_var)


def _log_weights(model: VAE, x: FloatArray, k: int, rng: np.random.Generator) -> nn.Tensor:
    """The ``(k, n)`` importance log-weights :math:`\\log p(x, z) - \\log q(z \\mid x)`."""
    n = len(x)
    mean, log_var = model.encode(nn.Tensor(x))
    tiled = np.tile(x, (k, 1))
    mean_k = nn.concat([mean] * k, axis=0)
    log_var_k = nn.concat([log_var] * k, axis=0)
    eps = rng.standard_normal(mean_k.data.shape)
    z = reparameterize(mean_k, log_var_k, eps)
    log_prior = -0.5 * (z**2 + _LOG_2PI).sum(axis=-1)
    log_q = -0.5 * (log_var_k + eps**2 + _LOG_2PI).sum(axis=-1)
    log_w = model.log_likelihood(model.decode(z), tiled) + log_prior - log_q
    return nn.reshape(log_w, (k, n))


def elbo(model: VAE, x: FloatArray, n_samples: int = 1, seed: int = DEFAULT_SEED) -> FloatArray:
    """A Monte-Carlo estimate of the per-row evidence lower bound, in nats.

    The reconstruction term averages ``n_samples`` reparameterised draws; the KL is exact.

    Parameters
    ----------
    model : VAE
        The model.
    x : numpy.ndarray
        ``(n, data_dim)`` inputs.
    n_samples : int
        Posterior draws per input.
    seed : int
        The seed of the draws.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` estimated bounds in nats.

    Examples
    --------
    >>> import numpy as np
    >>> elbo(VAE(4, 2, rng=0), np.ones((3, 4)), n_samples=10).shape
    (3,)
    """
    _validation.array(x, "x", ndim=2, kind="f")
    _validation.integer(n_samples, "n_samples", minimum=1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    with nn.no_grad():
        mean, log_var = model.encode(nn.Tensor(x))
        kl = gaussian_kl(mean, log_var).data
        rec = np.zeros(len(x))
        for _ in range(n_samples):
            z = reparameterize(mean, log_var, rng.standard_normal(mean.data.shape))
            rec += model.log_likelihood(model.decode(z), x).data
    out: FloatArray = rec / n_samples - kl
    return out


def iwae_bound(model: VAE, x: FloatArray, k: int = 50, seed: int = DEFAULT_SEED) -> FloatArray:
    """The per-row importance-weighted bound :math:`\\log \\tfrac1k \\sum_i w_i`, in nats.

    With :math:`w_i = p(x, z_i) / q(z_i \\mid x)` and :math:`z_i \\sim q`, it increases with ``k``
    in expectation and tends to :math:`\\log p(x)` (Burda et al. 2016, theorem 1); a large
    ``k`` is the usual importance-sampling estimate of the log-likelihood.

    Parameters
    ----------
    model : VAE
        The model.
    x : numpy.ndarray
        ``(n, data_dim)`` inputs.
    k : int
        The number of importance samples per input; ``1`` gives a one-sample ELBO.
    seed : int
        The seed of the draws.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` estimated bounds in nats.

    Examples
    --------
    >>> import numpy as np
    >>> iwae_bound(VAE(4, 2, rng=0), np.ones((3, 4)), k=10).shape
    (3,)
    """
    _validation.array(x, "x", ndim=2, kind="f")
    _validation.integer(k, "k", minimum=1)
    _validation.seed(seed)
    with nn.no_grad():
        log_w = _log_weights(model, x, k, np.random.default_rng(seed)).data
    top = log_w.max(axis=0)
    out: FloatArray = top + np.log(np.exp(log_w - top).mean(axis=0))
    return out


def active_units(model: VAE, x: FloatArray, threshold: float = 1e-2) -> int:
    """The number of latent units whose posterior mean varies with the input.

    A unit is active when :math:`\\operatorname{Cov}_x(\\mathbb E_q[z_u \\mid x])` exceeds
    ``threshold`` (Burda et al. 2016, section 5.2); a collapsed unit copies the prior.

    Parameters
    ----------
    model : VAE
        The model.
    x : numpy.ndarray
        ``(n, data_dim)`` inputs over which the variance is taken.
    threshold : float
        The smallest variance that counts as active.

    Returns
    -------
    int
        The number of active units, from 0 to ``latent_dim``.

    Examples
    --------
    >>> import numpy as np
    >>> active_units(VAE(4, 3, rng=0), np.zeros((5, 4)))
    0
    """
    _validation.array(x, "x", ndim=2, kind="f")
    return int((model.posterior_mean(x).var(axis=0) > threshold).sum())


def kl_annealing(step: int, warmup: int) -> float:
    """The linear KL-weight schedule :math:`\\min(1, \\text{step} / \\text{warmup})`.

    Bowman et al. (2016) raise the KL weight from 0 to 1 to keep a text VAE from ignoring
    its code; ``warmup = 0`` means no annealing.

    Parameters
    ----------
    step : int
        The current training step, from 0.
    warmup : int
        The step at which the weight reaches 1.

    Returns
    -------
    float
        The KL weight in ``[0, 1]``.

    Examples
    --------
    >>> kl_annealing(50, 200), kl_annealing(500, 200), kl_annealing(3, 0)
    (0.25, 1.0, 1.0)
    """
    _validation.integer(step, "step", minimum=0)
    _validation.integer(warmup, "warmup", minimum=0)
    return 1.0 if warmup == 0 else min(1.0, step / warmup)


def train_vae(
    model: VAE,
    data: FloatArray,
    steps: int,
    lr: float = 1e-2,
    batch_size: int = 32,
    beta: float | Callable[[int], float] = 1.0,
    objective: str = "elbo",
    k: int = 5,
    seed: int = DEFAULT_SEED,
) -> VAETraining:
    """Train a :class:`VAE` with Adam on the (beta-weighted) ELBO or the IWAE bound.

    Parameters
    ----------
    model : VAE
        Updated in place.
    data : numpy.ndarray
        ``(n, data_dim)`` training inputs.
    steps : int
        Adam steps.
    lr : float
        The Adam learning rate.
    batch_size : int
        Minibatch size (sampled with replacement).
    beta : float or callable
        The KL weight, or a schedule ``beta(step)`` such as :func:`kl_annealing`;
        ``beta > 1`` is the beta-VAE of Higgins et al. (2017).
    objective : {"elbo", "iwae"}
        The one-sample ELBO, or the ``k``-sample importance-weighted bound (``beta`` is
        then ignored).
    k : int
        The number of importance samples of ``"iwae"``.
    seed : int
        The seed of the minibatches and the noise.

    Returns
    -------
    VAETraining
        The loss, both ELBO terms and the KL weight at every step.

    Examples
    --------
    >>> import numpy as np
    >>> x = (np.random.default_rng(0).random((64, 4)) < 0.5).astype(float)
    >>> r = train_vae(VAE(4, 2, rng=0), x, steps=50, lr=0.05)
    >>> r.losses.shape, bool(r.losses[-10:].mean() < r.losses[:10].mean())
    ((50,), True)
    """
    _validation.array(data, "data", ndim=2, kind="f")
    _validation.integer(steps, "steps", minimum=1)
    _validation.positive(lr, "lr")
    _validation.integer(batch_size, "batch_size", minimum=1)
    _validation.integer(k, "k", minimum=1)
    _validation.seed(seed)
    if objective not in ("elbo", "iwae"):
        raise ValueError("objective must be 'elbo' or 'iwae'")
    schedule = beta if callable(beta) else (lambda _step: float(beta))
    rng = np.random.default_rng(seed)
    opt = nn.Adam(model.parameters(), lr=lr)
    curves = np.empty((4, steps))
    for step in range(steps):
        batch = data[rng.integers(0, len(data), size=batch_size)]
        weight = float(schedule(step))
        opt.zero_grad()
        rec, kl = _terms(model, batch, rng)
        if objective == "elbo":
            loss = (kl * weight - rec).mean()
        else:
            log_w = _log_weights(model, batch, k, rng)
            loss = -(nn.logsumexp(log_w, axis=0) - np.log(k)).mean()
        loss.backward()
        opt.step()
        curves[:, step] = (loss.item(), -rec.data.mean(), kl.data.mean(), weight)
    return VAETraining(losses=curves[0], reconstruction=curves[1], kl=curves[2], beta=curves[3])
