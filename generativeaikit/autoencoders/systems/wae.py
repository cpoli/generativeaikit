"""Adversarial and Wasserstein autoencoders (Makhzani et al. 2015; Tolstikhin et al. 2017).

A VAE pushes the posterior of *every* input towards the prior, so the codes of different inputs
overlap and decodings blur. These models keep a deterministic encoder and only ask that the
codes of the whole data set, taken together, look like samples of the prior:

.. math::

    \\min \\; \\mathbb E \\lVert x - \\mathrm{dec}(\\mathrm{enc}(x)) \\rVert^2
    + \\lambda \\, D(q(z), p(z)), \\qquad q(z) = \\mathbb E_x \\, q(z \\mid x) .

:func:`train_wae` measures the distance :math:`D` either with the maximum mean discrepancy
(:func:`mmd`), or with a critic network trained to tell codes from prior samples, as in a GAN.

References
----------
Makhzani, A., Shlens, J., Jaitly, N., Goodfellow, I. and Frey, B. (2015). Adversarial
autoencoders. arXiv:1511.05644.

Tolstikhin, I., Bousquet, O., Gelly, S. and Schölkopf, B. (2018). Wasserstein auto-encoders.
*ICLR*, arXiv:1711.01558.
"""

from __future__ import annotations

import numpy as np

from ... import _validation
from ... import neural as nn
from ...constants import DEFAULT_SEED
from ..core.base import FloatArray, WAETraining
from ..utils.losses import bernoulli_nll, squared_error
from .autoencoder import Autoencoder

__all__ = ["mmd", "sample_wae", "train_wae"]


def _kernel(a: nn.Tensor, b: nn.Tensor, scale: float) -> nn.Tensor:
    n, m, d = a.shape[0], b.shape[0], a.shape[1]
    gap = nn.reshape(a, (n, 1, d)) - nn.reshape(b, (1, m, d))
    out: nn.Tensor = scale / (scale + (gap**2).sum(axis=-1))
    return out


def mmd(x: nn.Tensor, y: nn.Tensor, scale: float | None = None) -> nn.Tensor:
    """The unbiased squared maximum mean discrepancy between two samples.

    The kernel is the inverse multiquadratic :math:`k(a, b) = C / (C + \\lVert a - b \\rVert^2)`,
    whose heavy tail still attracts codes that lie far from the prior.

    Parameters
    ----------
    x : Tensor
        ``(n, d)`` samples of one distribution, with ``n`` at least 2.
    y : Tensor
        ``(m, d)`` samples of the other, with ``m`` at least 2.
    scale : float, optional
        The kernel scale ``C``. The default ``2 * d`` suits a standard normal prior.

    Returns
    -------
    Tensor
        A scalar: near 0 (and possibly slightly negative) when the distributions agree.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> rng = np.random.default_rng(0)
    >>> a, b = (nn.Tensor(rng.normal(size=(500, 2))) for _ in range(2))
    >>> abs(mmd(a, b).item()) < 0.01, mmd(a, b + 2.0).item() > 0.2
    (True, True)
    """
    n, m = x.shape[0], y.shape[0]
    if min(n, m) < 2:
        raise ValueError("mmd needs at least two samples of each distribution")
    c = 2.0 * x.shape[1] if scale is None else scale
    _validation.positive(c, "scale")
    # The diagonal of each within-sample kernel is 1 and is left out.
    within = (_kernel(x, x, c).sum() - n) / (n * (n - 1)) + (_kernel(y, y, c).sum() - m) / (
        m * (m - 1)
    )
    out: nn.Tensor = within - 2.0 * _kernel(x, y, c).mean()
    return out


def train_wae(
    model: Autoencoder,
    data: FloatArray,
    steps: int,
    penalty: float = 10.0,
    method: str = "mmd",
    critic_hidden: tuple[int, ...] = (32, 32),
    lr: float = 1e-2,
    batch_size: int = 64,
    seed: int = DEFAULT_SEED,
) -> WAETraining:
    """Train an autoencoder whose codes, taken together, follow a standard normal prior.

    Parameters
    ----------
    model : Autoencoder
        Updated in place.
    data : numpy.ndarray
        ``(n, d)`` training inputs.
    steps : int
        The number of Adam steps.
    penalty : float
        The weight :math:`\\lambda` of the prior-matching term; 0 gives a plain autoencoder.
    method : {"mmd", "adversarial"}
        How codes are compared with prior samples: the :func:`mmd`, or a critic network
        trained alongside.
    critic_hidden : tuple of int
        The hidden widths of the critic (``"adversarial"`` only).
    lr : float
        The Adam learning rate of the autoencoder and of the critic.
    batch_size : int
        The minibatch size (sampled with replacement), at least 2.
    seed : int
        The seed of the minibatches, the prior samples and the critic.

    Returns
    -------
    WAETraining
        The reconstruction loss and the prior-matching term at every step.

    Raises
    ------
    ValueError
        ``method`` is unknown or ``penalty`` is negative.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).uniform(-3, 3, size=(300, 2))
    >>> model = Autoencoder((2, 16, 1), rng=0)
    >>> r = train_wae(model, x, steps=300)
    >>> bool(0.7 < model.encode(x).std() < 1.3)
    True
    """
    _validation.array(data, "data", ndim=2, kind="f")
    _validation.integer(steps, "steps", minimum=1)
    _validation.positive(lr, "lr")
    _validation.integer(batch_size, "batch_size", minimum=2)
    _validation.seed(seed)
    if method not in ("mmd", "adversarial"):
        raise ValueError("method must be 'mmd' or 'adversarial'")
    if penalty < 0:
        raise ValueError("penalty must not be negative")
    rng = np.random.default_rng(seed)
    code_dim = model.encode(data[:1]).shape[1]
    opt = nn.Adam(model.parameters(), lr=lr)
    critic = nn.MLP([code_dim, *critic_hidden, 1], activation="tanh", rng=rng)
    critic_opt = nn.Adam(critic.parameters(), lr=lr)
    curves = np.empty((2, steps))
    for step in range(steps):
        x = data[rng.integers(0, len(data), size=batch_size)]
        prior = nn.Tensor(rng.normal(size=(batch_size, code_dim)))
        if method == "adversarial":
            codes = nn.Tensor(model.encode(x))
            critic_opt.zero_grad()
            # Prior samples are "real" (logit up), codes "fake" (logit down).
            (nn.softplus(-critic(prior)) + nn.softplus(critic(codes))).mean().backward()
            critic_opt.step()
        opt.zero_grad()
        z = model.encoder(nn.Tensor(x))
        out = model.decoder(z)
        error = squared_error if model.output == "gaussian" else bernoulli_nll
        reconstruction = error(out, x).mean()
        if method == "mmd":
            match = mmd(z, prior)
        else:
            match = nn.softplus(-critic(z)).mean()
        (reconstruction + penalty * match).backward()
        opt.step()
        curves[:, step] = (reconstruction.item(), match.item())
    return WAETraining(reconstruction=curves[0], prior_matching=curves[1])


def sample_wae(model: Autoencoder, n: int, seed: int = DEFAULT_SEED) -> FloatArray:
    """Generate inputs by decoding samples of the standard normal prior.

    Parameters
    ----------
    model : Autoencoder
        A model trained by :func:`train_wae`.
    n : int
        The number of samples.
    seed : int
        The seed of the codes.

    Returns
    -------
    numpy.ndarray
        ``(n, d)`` decoded samples.

    Examples
    --------
    >>> sample_wae(Autoencoder((4, 2), rng=0), 5).shape
    (5, 4)
    """
    _validation.integer(n, "n", minimum=1)
    _validation.seed(seed)
    code_dim = model.decoder.layers[0].weight.shape[0]
    return model.decode(np.random.default_rng(seed).normal(size=(n, code_dim)))
