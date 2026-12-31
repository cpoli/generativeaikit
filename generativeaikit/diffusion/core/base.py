"""Frozen result dataclasses shared by :mod:`generativeaikit.diffusion`.

Two of them also carry the closed forms that the rest of the subpackage is tested
against: :class:`GaussianMixture`, whose noised marginals, scores and posterior means
are exact, and :class:`NoiseSchedule`, the discrete forward process of DDPM.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

__all__ = [
    "DiscreteDiffusion",
    "Preconditioning",
    "GaussianMixture",
    "NoiseSchedule",
    "Samples",
    "ScoreMatchingFit",
    "VESDE",
    "VPSDE",
    "VariationalBound",
]

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class GaussianMixture:
    """An isotropic Gaussian mixture ``sum_k w_k N(mu_k, std^2 I)``: every score is exact.

    Noising a sample as ``alpha x0 + sigma eps`` gives another mixture
    (:meth:`noised`), so the score of every noised marginal, the noisy classifier
    ``p(k | x_t)`` and the posterior mean ``E[x0 | x_t]`` are all closed forms.

    Attributes
    ----------
    means : numpy.ndarray
        ``(K, d)`` component means.
    weights : numpy.ndarray
        ``(K,)`` mixture weights, summing to 1.
    std : float
        The common standard deviation of every component.

    Examples
    --------
    >>> m = GaussianMixture(np.zeros((1, 2)), np.ones(1), 1.0)
    >>> m.score(np.array([[1.0, -2.0]])).tolist()
    [[-1.0, 2.0]]
    """

    means: FloatArray
    weights: FloatArray
    std: float

    @property
    def dim(self) -> int:
        """The dimension ``d``."""
        return int(self.means.shape[1])

    def noised(self, alpha: float, sigma: float) -> GaussianMixture:
        """The law of ``alpha x0 + sigma eps`` with ``x0`` from this mixture.

        Parameters
        ----------
        alpha : float
            Signal scale, 0 or more.
        sigma : float
            Standard deviation of the added noise, 0 or more.

        Returns
        -------
        GaussianMixture
            Mixture with means ``alpha mu_k``, the same weights and standard deviation
            ``sqrt(alpha^2 std^2 + sigma^2)``.
        """
        std = float(np.sqrt(alpha**2 * self.std**2 + sigma**2))
        return GaussianMixture(alpha * self.means, self.weights, std)

    def _log_components(self, x: FloatArray) -> FloatArray:
        d2 = ((x[:, None, :] - self.means[None]) ** 2).sum(-1)
        var = self.std**2
        out: FloatArray = (
            np.log(self.weights)[None] - 0.5 * d2 / var - 0.5 * self.dim * np.log(2 * np.pi * var)
        )
        return out

    def log_prob(self, x: FloatArray) -> FloatArray:
        """``log p(x)`` for points ``(n, d)``.

        Parameters
        ----------
        x : ndarray
            Points, shape ``(n, d)``.

        Returns
        -------
        ndarray
            Log densities in nats, shape ``(n,)``.
        """
        lc = self._log_components(x)
        top = lc.max(1, keepdims=True)
        out: FloatArray = (top + np.log(np.exp(lc - top).sum(1, keepdims=True)))[:, 0]
        return out

    def responsibilities(self, x: FloatArray) -> FloatArray:
        """``p(k | x)``, shape ``(n, K)``: the exact classifier.

        Parameters
        ----------
        x : ndarray
            Points, shape ``(n, d)``.

        Returns
        -------
        ndarray
            Probability of each component given each point, shape ``(n, K)``; rows sum to 1.
        """
        lc = self._log_components(x)
        r = np.exp(lc - lc.max(1, keepdims=True))
        out: FloatArray = r / r.sum(1, keepdims=True)
        return out

    def score(self, x: FloatArray) -> FloatArray:
        """``grad log p(x)``, shape ``(n, d)``.

        Parameters
        ----------
        x : ndarray
            Points, shape ``(n, d)``.

        Returns
        -------
        ndarray
            Gradient of the log density at each point, shape ``(n, d)``.
        """
        r = self.responsibilities(x)
        out: FloatArray = (r @ self.means - x) / self.std**2
        return out

    def component_score(self, x: FloatArray, k: int) -> FloatArray:
        """``grad log N(x; mu_k, std^2 I)``: the score conditioned on component ``k``.

        Parameters
        ----------
        x : ndarray
            Points, shape ``(n, d)``.
        k : int
            Index of the component, counted from 0.

        Returns
        -------
        ndarray
            Gradient of the component's log density at each point, shape ``(n, d)``.
        """
        out: FloatArray = (self.means[k] - x) / self.std**2
        return out

    def score_divergence(self, x: FloatArray) -> FloatArray:
        """``tr grad^2 log p(x)``, shape ``(n,)``, for likelihoods by the change of variables.

        Parameters
        ----------
        x : ndarray
            Points, shape ``(n, d)``.

        Returns
        -------
        ndarray
            Trace of the Hessian of the log density at each point, shape ``(n,)``.
        """
        r = self.responsibilities(x)
        var = self.std**2
        d2 = ((x[:, None, :] - self.means[None]) ** 2).sum(-1)
        g = self.score(x)
        out: FloatArray = -self.dim / var + (r * d2).sum(1) / var**2 - (g**2).sum(1)
        return out

    def denoise(self, x: FloatArray, alpha: float, sigma: float) -> FloatArray:
        """The posterior mean ``E[x0 | alpha x0 + sigma eps = x]``.

        Equal to Tweedie's formula ``(x + sigma^2 grad log p_t(x)) / alpha``, but written as
        a responsibility-weighted average of per-component posterior means, so it also
        holds at ``alpha = 0``.

        Parameters
        ----------
        x : ndarray
            Noised points, shape ``(n, d)``.
        alpha : float
            Signal scale used to noise the points.
        sigma : float
            Standard deviation of the noise. It may be 0 only if `alpha` and `std` are not.

        Returns
        -------
        ndarray
            Posterior mean of the clean point behind each noised one, shape ``(n, d)``.
        """
        var = alpha**2 * self.std**2 + sigma**2
        r = self.noised(alpha, sigma).responsibilities(x)
        gain = alpha * self.std**2 / var
        post = self.means[None] + gain * (x[:, None, :] - alpha * self.means[None])
        out: FloatArray = (r[..., None] * post).sum(1)
        return out

    def sample(self, n: int, seed: int | np.random.Generator = 0) -> tuple[FloatArray, IntArray]:
        """Draw ``n`` points and their component labels.

        Parameters
        ----------
        n : int
            Number of points.
        seed : int or numpy.random.Generator, default 0
            Seed, or a generator to draw from.

        Returns
        -------
        x : ndarray
            Points, shape ``(n, d)``.
        labels : ndarray
            Component each point came from, integers in ``0 .. K - 1``, shape ``(n,)``.
        """
        rng = np.random.default_rng(seed)
        labels = rng.choice(len(self.weights), size=n, p=self.weights).astype(np.int64)
        x: FloatArray = self.means[labels] + self.std * rng.standard_normal((n, self.dim))
        return x, labels


@dataclass(frozen=True)
class NoiseSchedule:
    """The discrete forward process ``q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I)``.

    Attributes
    ----------
    betas : numpy.ndarray
        ``(T,)``: ``betas[t - 1]`` is ``beta_t`` for ``t = 1 .. T``.
    alpha_bars : numpy.ndarray
        ``(T + 1,)``: ``alpha_bars[t] = prod_{s <= t} (1 - beta_s)``, with ``alpha_bars[0] = 1``.
    timesteps : numpy.ndarray
        ``(T,)``: the timestep of the original process each step stands for, which is what a
        trained network is conditioned on; ``1 .. T`` unless the schedule was respaced.
    """

    betas: FloatArray
    alpha_bars: FloatArray
    timesteps: IntArray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    @property
    def T(self) -> int:
        """The number of steps."""
        return len(self.betas)

    def posterior_variance(self) -> FloatArray:
        """``(T,)``: ``beta~_t = beta_t (1 - abar_{t-1}) / (1 - abar_t)``.

        The variance of ``q(x_{t-1} | x_t, x_0)``. It is 0 at ``t = 1``, where ``x_0`` is known.

        Returns
        -------
        ndarray
            Variances for ``t = 1 .. T``, shape ``(T,)``.
        """
        ab = self.alpha_bars
        out: FloatArray = self.betas * (1 - ab[:-1]) / (1 - ab[1:])
        return out

    def posterior_mean(self, x0: FloatArray, xt: FloatArray, t: int) -> FloatArray:
        """The mean of ``q(x_{t-1} | x_t, x_0)``.

        Parameters
        ----------
        x0 : ndarray
            Clean data, or a prediction of it, shape ``(n, ...)``.
        xt : ndarray
            Noised data at step `t`, same shape as `x0`.
        t : int
            Step of this schedule, from 1 to ``T``.

        Returns
        -------
        ndarray
            Posterior mean, same shape as `x0`.
        """
        ab, beta = self.alpha_bars, self.betas[t - 1]
        c0 = np.sqrt(ab[t - 1]) * beta / (1 - ab[t])
        ct = np.sqrt(1 - beta) * (1 - ab[t - 1]) / (1 - ab[t])
        out: FloatArray = c0 * x0 + ct * xt
        return out


@dataclass(frozen=True)
class VPSDE:
    """Variance preserving SDE ``dx = -beta(t) x / 2 dt + sqrt(beta(t)) dw`` on ``[0, 1]``.

    ``beta(t) = beta_min + t (beta_max - beta_min)``: the continuous limit of DDPM.

    Attributes
    ----------
    beta_min : float
        Noise rate at ``t = 0``.
    beta_max : float
        Noise rate at ``t = 1``.
    """

    beta_min: float = 0.1
    beta_max: float = 20.0

    def beta(self, t: float) -> float:
        """``beta(t)``.

        Parameters
        ----------
        t : float
            Time in ``[0, 1]``.

        Returns
        -------
        float
            Noise rate at `t`.
        """
        return self.beta_min + t * (self.beta_max - self.beta_min)

    def marginal(self, t: float) -> tuple[float, float]:
        """``(alpha, sigma)`` with ``x_t = alpha x_0 + sigma eps``.

        Parameters
        ----------
        t : float
            Time in ``[0, 1]``.

        Returns
        -------
        alpha : float
            Signal scale, 1 at ``t = 0``.
        sigma : float
            Noise standard deviation, ``sqrt(1 - alpha^2)``.
        """
        log_alpha = -0.25 * t**2 * (self.beta_max - self.beta_min) - 0.5 * t * self.beta_min
        alpha = float(np.exp(log_alpha))
        return alpha, float(np.sqrt(1 - alpha**2))

    def drift(self, x: FloatArray, t: float) -> FloatArray:
        """``f(x, t)``.

        Parameters
        ----------
        x : ndarray
            States, shape ``(n, d)``.
        t : float
            Time in ``[0, 1]``.

        Returns
        -------
        ndarray
            Drift at each state, same shape as `x`.
        """
        out: FloatArray = -0.5 * self.beta(t) * x
        return out

    def drift_divergence(self, dim: int, t: float) -> float:
        """``div f``.

        Parameters
        ----------
        dim : int
            Dimension ``d`` of the states.
        t : float
            Time in ``[0, 1]``.

        Returns
        -------
        float
            Divergence of the drift, the same at every state.
        """
        return -0.5 * self.beta(t) * dim

    def diffusion(self, t: float) -> float:
        """``g(t)``.

        Parameters
        ----------
        t : float
            Time in ``[0, 1]``.

        Returns
        -------
        float
            Diffusion coefficient at `t`.
        """
        return float(np.sqrt(self.beta(t)))

    def prior_std(self) -> float:
        """Standard deviation of the prior ``p_1``.

        Returns
        -------
        float
            Always 1: the prior is a standard normal.
        """
        return 1.0


@dataclass(frozen=True)
class VESDE:
    """Variance exploding SDE ``dx = sqrt(d sigma^2 / dt) dw``, ``sigma(t)`` geometric.

    The continuous limit of the noise-conditional score network's noise levels.

    Attributes
    ----------
    sigma_min : float
        Noise standard deviation at ``t = 0``.
    sigma_max : float
        Noise standard deviation at ``t = 1``, larger than the spread of the data.
    """

    sigma_min: float = 0.01
    sigma_max: float = 5.0

    def marginal(self, t: float) -> tuple[float, float]:
        """``(alpha, sigma)`` with ``x_t = x_0 + sigma eps``; for score matching
        ``sigma(t) = sigma_min (sigma_max / sigma_min)^t``.

        Parameters
        ----------
        t : float
            Time in ``[0, 1]``.

        Returns
        -------
        alpha : float
            Signal scale, always 1.
        sigma : float
            Noise standard deviation at `t`.
        """
        return 1.0, float(self.sigma_min * (self.sigma_max / self.sigma_min) ** t)

    def drift(self, x: FloatArray, t: float) -> FloatArray:
        """``f = 0``.

        Parameters
        ----------
        x : ndarray
            States, shape ``(n, d)``.
        t : float
            Time in ``[0, 1]``; unused.

        Returns
        -------
        ndarray
            Zeros, same shape as `x`.
        """
        return np.zeros_like(x)

    def drift_divergence(self, dim: int, t: float) -> float:
        """``div f = 0``.

        Parameters
        ----------
        dim : int
            Dimension ``d`` of the states; unused.
        t : float
            Time in ``[0, 1]``; unused.

        Returns
        -------
        float
            Always 0.
        """
        return 0.0

    def diffusion(self, t: float) -> float:
        """``g(t) = sigma(t) sqrt(2 log(sigma_max / sigma_min))``.

        Parameters
        ----------
        t : float
            Time in ``[0, 1]``.

        Returns
        -------
        float
            Diffusion coefficient at `t`.
        """
        return self.marginal(t)[1] * float(np.sqrt(2 * np.log(self.sigma_max / self.sigma_min)))

    def prior_std(self) -> float:
        """Standard deviation of the prior ``p_1``.

        Returns
        -------
        float
            The largest noise level, `sigma_max`.
        """
        return self.sigma_max


@dataclass(frozen=True)
class DiscreteDiffusion:
    """A D3PM forward process on ``K`` states: ``q(x_t | x_{t-1}) = Q_t[x_{t-1}, x_t]``.

    Attributes
    ----------
    Q : numpy.ndarray
        ``(T, K, K)``: ``Q[t - 1]`` is the row-stochastic one-step matrix ``Q_t``.
    Qbar : numpy.ndarray
        ``(T + 1, K, K)``: ``Qbar[t] = Q_1 ... Q_t``, with ``Qbar[0] = I``.
    kind : str
        ``"uniform"`` or ``"absorbing"``.
    """

    Q: FloatArray
    Qbar: FloatArray
    kind: str

    @property
    def T(self) -> int:
        """The number of steps."""
        return int(self.Q.shape[0])

    @property
    def K(self) -> int:
        """The number of states, including the mask state of an absorbing process."""
        return int(self.Q.shape[1])

    def q_probs(self, x0: IntArray, t: int) -> FloatArray:
        """``q(x_t | x_0)``: shape ``x0.shape + (K,)``.

        Parameters
        ----------
        x0 : ndarray
            Clean states, integers in ``0 .. K - 1``, any shape.
        t : int
            Step, from 0 (no noise) to ``T``.

        Returns
        -------
        ndarray
            Probability of each state at step `t`; the last axis sums to 1.
        """
        out: FloatArray = self.Qbar[t][x0]
        return out

    def posterior_matrix(self, xt: IntArray, t: FloatArray | IntArray | int, k0: int) -> FloatArray:
        """``M[..., j, k] = q(x_{t-1} = k | x_t, x_0 = j)``: shape ``xt.shape + (k0, K)``.

        ``t`` broadcasts against ``xt``; ``t = 1`` gives ``M = I`` on the first ``k0`` states.
        Rows of ``x_0`` values that cannot reach ``x_t`` are zero.

        Parameters
        ----------
        xt : ndarray
            Noised states, integers in ``0 .. K - 1``, any shape.
        t : int or ndarray
            Step of each state, from 1 to ``T``.
        k0 : int
            Number of states ``x_0`` can take, at most ``K``.

        Returns
        -------
        ndarray
            Posterior of ``x_{t-1}`` for each possible ``x_0``.
        """
        tt = np.broadcast_to(np.asarray(t, dtype=np.int64), xt.shape)
        A = self.Qbar[tt - 1][..., :k0, :]
        B = np.swapaxes(self.Q, 1, 2)[tt - 1, xt]
        C = np.swapaxes(self.Qbar, 1, 2)[tt, xt][..., :k0]
        num = A * B[..., None, :]
        out: FloatArray = np.divide(
            num, C[..., None], out=np.zeros_like(num), where=C[..., None] > 0
        )
        return out

    def posterior_probs(self, xt: IntArray, x0_probs: FloatArray, t: int) -> FloatArray:
        """``p(x_{t-1} | x_t) = sum_x0 q(x_{t-1} | x_t, x0) p(x0 | x_t)``.

        ``x0_probs`` has shape ``xt.shape + (K0,)`` over the first ``K0 <= K`` states (an
        absorbing process never has a masked ``x0``). A one-hot ``x0_probs`` gives the
        exact forward posterior.

        Parameters
        ----------
        xt : ndarray
            Noised states, integers in ``0 .. K - 1``, any shape.
        x0_probs : ndarray
            Predicted probabilities of the clean state, shape ``xt.shape + (K0,)``.
        t : int
            Step shared by all states, from 1 to ``T``.

        Returns
        -------
        ndarray
            Probabilities of ``x_{t-1}``, shape ``xt.shape + (K,)``; the last axis sums to 1.
        """
        M = self.posterior_matrix(xt, t, x0_probs.shape[-1])
        out = np.einsum("...j,...jk->...k", x0_probs, M)
        res: FloatArray = out / out.sum(-1, keepdims=True)
        return res


@dataclass(frozen=True)
class Samples:
    """The output of a sampler.

    Attributes
    ----------
    x : numpy.ndarray
        The final samples.
    path : numpy.ndarray
        ``(saved, *x.shape)``: the start, every ``save_every``-th state and the end.
    nfe : int
        Number of network (or score) evaluations.
    """

    x: FloatArray
    path: FloatArray
    nfe: int


@dataclass(frozen=True)
class ScoreMatchingFit:
    """A score model ``s(x) = sum_j theta_j grad T_j(x)`` fitted in closed form.

    Attributes
    ----------
    theta : numpy.ndarray
        ``(m,)`` natural parameters.
    objective : float
        The (implicit or denoising) score matching objective at ``theta``.
    degree : int
        The polynomial degree of the sufficient statistics ``T_j`` (all monomials).
    """

    theta: FloatArray
    objective: float
    degree: int


@dataclass(frozen=True)
class VariationalBound:
    """The diffusion variational bound ``-log p(x0) <= L_T + sum_{t>1} L_{t-1} + L_0``.

    Every term is the mean over the data, in nats per example.

    Attributes
    ----------
    prior : float
        ``L_T = KL(q(x_T | x_0) || p(x_T))``.
    terms : numpy.ndarray
        ``(T - 1,)``: ``L_{t-1} = KL(q(x_{t-1} | x_t, x_0) || p(x_{t-1} | x_t))`` for
        ``t = 2 .. T``.
    reconstruction : float
        ``L_0 = -log p(x_0 | x_1)``.
    """

    prior: float
    terms: FloatArray
    reconstruction: float

    @property
    def total(self) -> float:
        """The bound on the negative log-likelihood."""
        return float(self.prior + self.terms.sum() + self.reconstruction)


@dataclass(frozen=True)
class Preconditioning:
    """EDM's network wrapper ``D(x, sigma) = c_skip x + c_out F(c_in x, c_noise)``.

    Attributes
    ----------
    c_skip : ndarray
        Weight of the noisy input ``x`` in the output, at the given noise level(s).
    c_out : ndarray
        Scale of the network's output.
    c_in : ndarray
        Scale of the network's input.
    c_noise : ndarray
        Noise level as the network receives it.
    """

    c_skip: FloatArray
    c_out: FloatArray
    c_in: FloatArray
    c_noise: FloatArray
