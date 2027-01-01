"""Hierarchical VAEs: the ladder VAE (Sønderby et al. 2016) and its successors.

One layer of latents has a simple Gaussian prior. Stacking a second layer on top makes the
prior of the first one flexible:

.. math::

    p(x, z_1, z_2) = p(x \\mid z_1) \\, p(z_1 \\mid z_2) \\, p(z_2) .

A plain hierarchical VAE infers from the bottom up, :math:`q(z_1 \\mid x) \\, q(z_2 \\mid z_1)`, and
its upper layers often learn little. The ladder VAE infers from the top down instead: it draws
:math:`z_2` first and then combines the bottom-up evidence for :math:`z_1` with the generative
prediction :math:`p(z_1 \\mid z_2)`, each weighted by its precision. Warm-up matters as much:
unless the information costs are phased in, the upper layers can switch off early in training
and stay off. NVAE and the very deep VAE scaled the top-down scheme to dozens of layers.

References
----------
Sønderby, C. K., Raiko, T., Maaløe, L., Sønderby, S. K. and Winther, O. (2016). Ladder
variational autoencoders. arXiv:1602.02282.

Vahdat, A. and Kautz, J. (2020). NVAE: a deep hierarchical variational autoencoder. *NeurIPS*
33, arXiv:2007.03898.

Child, R. (2020). Very deep VAEs generalize autoregressive models and can outperform them on
images. arXiv:2011.10650.
"""

from __future__ import annotations

import numpy as np

from ... import _validation
from ... import neural as nn
from ...constants import DEFAULT_SEED
from ..core.base import FloatArray, LadderTraining
from ..utils.losses import bernoulli_nll, gaussian_kl
from .vae import reparameterize

__all__ = ["LadderVAE", "precision_weighted", "train_ladder_vae"]


def precision_weighted(
    mean_a: nn.Tensor, log_var_a: nn.Tensor, mean_b: nn.Tensor, log_var_b: nn.Tensor
) -> tuple[nn.Tensor, nn.Tensor]:
    """Merge two Gaussian beliefs about the same quantity (their normalized product).

    Parameters
    ----------
    mean_a : Tensor
        The means of the first belief.
    log_var_a : Tensor
        The log-variances of the first belief.
    mean_b : Tensor
        The means of the second belief.
    log_var_b : Tensor
        The log-variances of the second belief.

    Returns
    -------
    Tensor
        The merged means: the average weighted by the precisions :math:`1 / \\sigma^2`.
    Tensor
        The merged log-variances: the precisions add up.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> zero, one = nn.Tensor(np.zeros(1)), nn.Tensor(np.ones(1))
    >>> mean, log_var = precision_weighted(zero, zero, one, zero)
    >>> mean.data.tolist(), np.exp(log_var.data).round(6).tolist()
    ([0.5], [0.5])
    """
    precision_a, precision_b = nn.exp(-log_var_a), nn.exp(-log_var_b)
    total = precision_a + precision_b
    return (mean_a * precision_a + mean_b * precision_b) / total, -nn.log(total)


class LadderVAE(nn.Module):
    """A VAE of binary inputs with several layers of Gaussian latents.

    Parameters
    ----------
    data_dim : int
        The number of binary features.
    latent_dims : tuple of int
        The number of latents in each layer, from :math:`z_1` next to the data up to the top.
        At least two layers.
    hidden : int
        The width of the hidden layer of every network.
    top_down : bool
        If true, infer as in the ladder VAE. If false, use the bottom-up encoder
        :math:`q(z_1 \\mid x) \\, q(z_2 \\mid z_1) \\cdots`. The generative model is the same.
    rng : int or numpy.random.Generator
        The seed of the initial weights.

    Examples
    --------
    >>> import numpy as np
    >>> model = LadderVAE(6, latent_dims=(3, 2), hidden=8, rng=0)
    >>> model.sample(4).shape
    (4, 6)
    """

    def __init__(
        self,
        data_dim: int,
        latent_dims: tuple[int, ...],
        hidden: int = 32,
        top_down: bool = True,
        rng: int | np.random.Generator = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        _validation.integer(data_dim, "data_dim", minimum=1)
        if len(latent_dims) < 2:
            raise ValueError("latent_dims must name at least two layers")
        for d in latent_dims:
            _validation.integer(d, "latent_dims", minimum=1)
        _validation.integer(hidden, "hidden", minimum=1)
        gen = np.random.default_rng(rng)
        self.latent_dims, self.top_down = tuple(latent_dims), top_down
        below = [data_dim, *latent_dims[:-1]]
        if top_down:
            # A deterministic path climbs through features of width ``hidden``.
            widths = [data_dim] + [hidden] * (len(latent_dims) - 1)
            self.climb = [nn.MLP([w, hidden, hidden], "tanh", rng=gen) for w in widths]
            self.read = [nn.Linear(hidden, 2 * d, rng=gen) for d in latent_dims]
        else:
            self.infer = [
                nn.MLP([w, hidden, hidden, 2 * d], "tanh", rng=gen)
                for w, d in zip(below, latent_dims, strict=True)
            ]
        self.priors = [
            nn.MLP([above, hidden, 2 * d], "tanh", rng=gen)
            for d, above in zip(latent_dims[:-1], latent_dims[1:], strict=True)
        ]
        self.decoder = nn.MLP([latent_dims[0], hidden, data_dim], "tanh", rng=gen)

    @staticmethod
    def _split(stats: nn.Tensor) -> tuple[nn.Tensor, nn.Tensor]:
        half = stats.shape[-1] // 2
        # Bounded log-variances keep the precisions finite early in training.
        return stats[:, :half], 5.0 * nn.tanh(stats[:, half:] / 5.0)

    def terms(self, x: FloatArray, rng: np.random.Generator) -> tuple[nn.Tensor, list[nn.Tensor]]:
        """One-sample estimates of the terms of the negative bound.

        Parameters
        ----------
        x : numpy.ndarray
            ``(n, data_dim)`` binary inputs.
        rng : numpy.random.Generator
            The source of the latent noise.

        Returns
        -------
        Tensor
            ``(n,)`` reconstruction losses :math:`-\\log p(x \\mid z_1)`, in nats.
        list of Tensor
            For each layer from the bottom up, the ``(n,)`` information costs
            :math:`\\log q(z_l) - \\log p(z_l \\mid z_{l+1})`.
        """
        depth = len(self.latent_dims)
        noise = [rng.normal(size=(len(x), d)) for d in self.latent_dims]
        q: list[tuple[nn.Tensor, nn.Tensor]] = []
        z: list[nn.Tensor] = []
        h = nn.Tensor(x)
        for level in range(depth):
            if self.top_down:
                h = nn.tanh(self.climb[level](h))
                q.append(self._split(self.read[level](h)))
            else:
                q.append(self._split(self.infer[level](z[-1] if z else h)))
                z.append(reparameterize(*q[-1], noise[level]))
        if self.top_down:
            z = [reparameterize(*q[-1], noise[-1])]
        costs = [gaussian_kl(*q[-1])]
        for level in range(depth - 2, -1, -1):
            prior_mean, prior_log_var = self._split(
                self.priors[level](z[0] if self.top_down else z[level + 1])
            )
            mean, log_var = q[level]
            if self.top_down:
                mean, log_var = precision_weighted(mean, log_var, prior_mean, prior_log_var)
                z.insert(0, reparameterize(mean, log_var, noise[level]))
                here = z[0]
            else:
                here = z[level]
            # The noise is z standardized under q, so log q - log p needs no 2 pi terms.
            gap = (here - prior_mean) ** 2 * nn.exp(-prior_log_var)
            cost = 0.5 * (gap + prior_log_var - log_var - noise[level] ** 2).sum(axis=-1)
            costs.insert(0, cost)
        return bernoulli_nll(self.decoder(z[0]), x), costs

    def bound(self, x: FloatArray, n_samples: int = 1, seed: int = DEFAULT_SEED) -> float:
        """The mean evidence lower bound of a data set.

        Parameters
        ----------
        x : numpy.ndarray
            ``(n, data_dim)`` binary inputs.
        n_samples : int
            The latent samples to average per input.
        seed : int
            The seed of the noise.

        Returns
        -------
        float
            The bound on the mean log-likelihood, in nats.
        """
        _validation.integer(n_samples, "n_samples", minimum=1)
        rng = np.random.default_rng(seed)
        with nn.no_grad():
            draws = [self.terms(x, rng) for _ in range(n_samples)]
        return -float(np.mean([nll.data + sum(c.data for c in costs) for nll, costs in draws]))

    def sample(self, n: int, seed: int = DEFAULT_SEED) -> FloatArray:
        """Generate inputs from the top down.

        Parameters
        ----------
        n : int
            The number of samples.
        seed : int
            The seed of the latents.

        Returns
        -------
        numpy.ndarray
            ``(n, data_dim)`` feature probabilities.
        """
        _validation.integer(n, "n", minimum=1)
        rng = np.random.default_rng(seed)
        with nn.no_grad():
            z = nn.Tensor(rng.normal(size=(n, self.latent_dims[-1])))
            for level in range(len(self.latent_dims) - 2, -1, -1):
                mean, log_var = self._split(self.priors[level](z))
                z = reparameterize(mean, log_var, rng.normal(size=(n, self.latent_dims[level])))
            out: FloatArray = nn.sigmoid(self.decoder(z)).data
        return out


def train_ladder_vae(
    model: LadderVAE,
    data: FloatArray,
    steps: int,
    warmup: int = 0,
    lr: float = 1e-2,
    batch_size: int = 64,
    seed: int = DEFAULT_SEED,
) -> LadderTraining:
    """Train a :class:`LadderVAE` with Adam on the evidence lower bound.

    Parameters
    ----------
    model : LadderVAE
        Updated in place.
    data : numpy.ndarray
        ``(n, data_dim)`` binary training inputs.
    steps : int
        The number of Adam steps.
    warmup : int
        The number of steps over which the weight of the information costs rises linearly from 0 to
        1; 0 keeps it at 1 throughout.
    lr : float
        The Adam learning rate.
    batch_size : int
        The minibatch size (sampled with replacement).
    seed : int
        The seed of the minibatches and the noise.

    Returns
    -------
    LadderTraining
        The terms of the negative bound at every step.

    Examples
    --------
    >>> import numpy as np
    >>> x = (np.random.default_rng(0).random((64, 4)) < 0.2).astype(float)
    >>> r = train_ladder_vae(LadderVAE(4, (2, 1), hidden=8, rng=0), x, steps=100)
    >>> r.reconstruction.shape, bool(r.reconstruction[-10:].mean() < r.reconstruction[0])
    ((100,), True)
    """
    _validation.array(data, "data", ndim=2, kind="f")
    _validation.integer(steps, "steps", minimum=1)
    _validation.integer(warmup, "warmup", minimum=0)
    _validation.positive(lr, "lr")
    _validation.integer(batch_size, "batch_size", minimum=1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    opt = nn.Adam(model.parameters(), lr=lr)
    reconstruction = np.empty(steps)
    kl = np.empty((steps, len(model.latent_dims)))
    for step in range(steps):
        weight = min(1.0, (step + 1) / warmup) if warmup else 1.0
        opt.zero_grad()
        nll, costs = model.terms(data[rng.integers(0, len(data), size=batch_size)], rng)
        loss = nll
        for cost in costs:
            loss = loss + weight * cost
        loss.mean().backward()
        opt.step()
        reconstruction[step] = nll.data.mean()
        kl[step] = [cost.data.mean() for cost in costs]
    return LadderTraining(reconstruction=reconstruction, kl=kl)
