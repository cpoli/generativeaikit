"""Autoencoders trained by backpropagation: linear, nonlinear (Kramer) and denoising.

A network trained to reproduce its input through a narrow code layer learns a compressed
representation (Rumelhart, Hinton and Williams 1986). With linear units and squared error
the optimum spans the principal subspace (Bourlard and Kamp 1988; Baldi and Hornik 1989);
with a nonlinear mapping and demapping layer on each side of the bottleneck it performs
nonlinear PCA (Kramer 1991). Trained on corrupted inputs to restore the clean ones it is a
denoising autoencoder (Vincent et al. 2008), whose reconstruction points along the score
of the data density (Alain and Bengio 2014).

References
----------
Bourlard, H. and Kamp, Y. (1988). Auto-association by multilayer perceptrons and singular
value decomposition. *Biological Cybernetics* 59, 291-294. doi:10.1007/BF00332918

Kramer, M. A. (1991). Nonlinear principal component analysis using autoassociative neural
networks. *AIChE Journal* 37, 233-243. doi:10.1002/aic.690370209

Vincent, P., Larochelle, H., Bengio, Y. and Manzagol, P.-A. (2008). Extracting and
composing robust features with denoising autoencoders. *ICML*. doi:10.1145/1390156.1390294

Alain, G. and Bengio, Y. (2014). What regularized auto-encoders learn from the
data-generating distribution. *JMLR* 15, 3563-3593.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ... import _validation
from ... import neural as nn
from ...constants import DEFAULT_SEED
from ..core.base import AutoencoderTraining, FloatArray
from ..utils.losses import bernoulli_nll, squared_error

__all__ = [
    "Autoencoder",
    "corrupt",
    "denoising_score",
    "optimal_linear_denoiser",
    "train_autoencoder",
]


class Autoencoder(nn.Module):
    """An encoder MLP to a code and a mirror-image decoder MLP back.

    Parameters
    ----------
    sizes : sequence of int
        Encoder widths from the input to the code, e.g. ``(2, 16, 1)`` for Kramer's
        mapping-bottleneck net; the decoder uses them reversed. ``(d, k)`` is the linear
        autoencoder.
    activation : str
        The hidden activation of both MLPs (see :class:`~generativeaikit.neural.MLP`).
    output : {"gaussian", "bernoulli"}
        Real outputs with squared error, or logits of binary pixels with cross-entropy.
    rng : int or numpy.random.Generator
        The seed of the initial weights.

    Examples
    --------
    >>> import numpy as np
    >>> ae = Autoencoder((4, 2), rng=0)
    >>> ae.encode(np.ones((3, 4))).shape, ae.reconstruct(np.ones((3, 4))).shape
    ((3, 2), (3, 4))
    """

    def __init__(
        self,
        sizes: Sequence[int],
        activation: str = "tanh",
        output: str = "gaussian",
        rng: int | np.random.Generator = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        if output not in ("gaussian", "bernoulli"):
            raise ValueError("output must be 'gaussian' or 'bernoulli'")
        gen = np.random.default_rng(rng)
        self.output = output
        self.encoder = nn.MLP(list(sizes), activation=activation, rng=gen)
        self.decoder = nn.MLP(list(reversed(sizes)), activation=activation, rng=gen)

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """The decoder output (real values or logits) for a batch of inputs."""
        out: nn.Tensor = self.decoder(self.encoder(x))
        return out

    def loss(self, x: FloatArray, target: FloatArray) -> nn.Tensor:
        """The mean per-example reconstruction loss of ``target`` from ``x``."""
        out = self(nn.Tensor(x))
        err = squared_error(out, target) if self.output == "gaussian" else bernoulli_nll(
            out, target)  # fmt: skip
        result: nn.Tensor = err.mean()
        return result

    def encode(self, x: FloatArray) -> FloatArray:
        """The codes of ``x`` as an array."""
        with nn.no_grad():
            out: FloatArray = self.encoder(nn.Tensor(x)).data
        return out

    def decode(self, code: FloatArray) -> FloatArray:
        """The reconstruction (means, or pixel probabilities) of a batch of codes."""
        with nn.no_grad():
            out: FloatArray = self.decoder(nn.Tensor(code)).data
        if self.output == "bernoulli":
            out = 1.0 / (1.0 + np.exp(-out))
        return out

    def reconstruct(self, x: FloatArray) -> FloatArray:
        """``decode(encode(x))``."""
        return self.decode(self.encode(x))


def corrupt(
    x: FloatArray, level: float, kind: str = "gaussian", seed: int = DEFAULT_SEED
) -> FloatArray:
    """Corrupt inputs for denoising: add Gaussian noise or zero a random fraction.

    Parameters
    ----------
    x : numpy.ndarray
        The clean inputs.
    level : float
        The noise standard deviation (``"gaussian"``) or the fraction of entries set to
        zero (``"masking"``, the corruption of Vincent et al. 2008).
    kind : {"gaussian", "masking"}
    seed : int

    Examples
    --------
    >>> import numpy as np
    >>> float(corrupt(np.ones((100, 100)), 0.25, kind="masking", seed=0).mean())
    0.7476
    """
    _validation.array(x, "x", kind="f")
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    if kind == "gaussian":
        if level < 0:
            raise ValueError("level must be nonnegative")
        out: FloatArray = x + level * rng.standard_normal(x.shape)
        return out
    if kind == "masking":
        _validation.probability(level, "level")
        out = x * (rng.random(x.shape) >= level)
        return out
    raise ValueError("kind must be 'gaussian' or 'masking'")


def train_autoencoder(
    model: Autoencoder,
    data: FloatArray,
    steps: int,
    lr: float = 1e-2,
    batch_size: int = 32,
    noise: float = 0.0,
    corruption: str = "gaussian",
    seed: int = DEFAULT_SEED,
) -> AutoencoderTraining:
    """Train an :class:`Autoencoder` with Adam, optionally as a denoising autoencoder.

    Parameters
    ----------
    model : Autoencoder
        Updated in place.
    data : numpy.ndarray
        ``(n, sizes[0])`` training inputs.
    steps : int
        Adam steps.
    lr : float
        The Adam learning rate.
    batch_size : int
        Minibatch size (sampled with replacement).
    noise : float
        The corruption level of :func:`corrupt`; ``0`` trains a plain autoencoder.
    corruption : {"gaussian", "masking"}
        The kind of corruption.
    seed : int
        The seed of the minibatches and the noise.

    Returns
    -------
    AutoencoderTraining

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).standard_normal((64, 3))
    >>> r = train_autoencoder(Autoencoder((3, 3), rng=0), x, steps=200, lr=0.05)
    >>> bool(r.final_loss < 1e-2 < r.losses[0])
    True
    """
    _validation.array(data, "data", ndim=2, kind="f")
    _validation.integer(steps, "steps", minimum=1)
    _validation.positive(lr, "lr")
    _validation.integer(batch_size, "batch_size", minimum=1)
    if noise < 0:
        raise ValueError("noise must be nonnegative")
    if corruption not in ("gaussian", "masking"):
        raise ValueError("corruption must be 'gaussian' or 'masking'")
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    opt = nn.Adam(model.parameters(), lr=lr)
    losses = np.empty(steps)
    for step in range(steps):
        batch = data[rng.integers(0, len(data), size=batch_size)]
        noisy = batch
        if noise > 0:
            noisy = corrupt(batch, noise, corruption, seed=int(rng.integers(0, 2**31)))
        opt.zero_grad()
        loss = model.loss(noisy, batch)
        loss.backward()
        opt.step()
        losses[step] = loss.item()
    with nn.no_grad():
        final = float(model.loss(data, data).item())
    return AutoencoderTraining(losses=losses, final_loss=final)


def optimal_linear_denoiser(covariance: FloatArray, sigma: float) -> FloatArray:
    """The least-squares linear map from :math:`x + \\sigma\\epsilon` back to zero-mean :math:`x`.

    :math:`R = C (C + \\sigma^2 I)^{-1}`, the Wiener filter; along each principal axis of
    variance :math:`s^2` it shrinks by :math:`s^2 / (s^2 + \\sigma^2)`.

    Examples
    --------
    >>> import numpy as np
    >>> optimal_linear_denoiser(np.diag([4.0, 1.0]), 1.0).diagonal().tolist()
    [0.8, 0.5]
    """
    _validation.array(covariance, "covariance", ndim=2, kind="f")
    _validation.positive(sigma, "sigma")
    d = covariance.shape[0]
    out: FloatArray = np.linalg.solve(covariance + sigma**2 * np.eye(d), covariance).T
    return out


def denoising_score(model: Autoencoder, x: FloatArray, sigma: float) -> FloatArray:
    """The score estimate :math:`(r(x) - x) / \\sigma^2` of a Gaussian denoising autoencoder.

    For the optimal denoiser this is exactly :math:`\\nabla \\log p_\\sigma(x)`, the score of
    the data density smoothed by the training noise (Tweedie's formula; Alain and Bengio
    2014, theorem 1).

    Examples
    --------
    >>> import numpy as np
    >>> denoising_score(Autoencoder((2, 2), rng=0), np.zeros((1, 2)), 0.5).shape
    (1, 2)
    """
    _validation.positive(sigma, "sigma")
    out: FloatArray = (model.reconstruct(x) - x) / sigma**2
    return out
