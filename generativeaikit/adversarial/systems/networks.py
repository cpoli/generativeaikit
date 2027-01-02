"""Small generators and discriminators shared by the adversarial entries.

:class:`Critic` is an MLP discriminator whose input gradient ``d f / d x`` is itself
built from engine operations, so penalties on it (WGAN-GP, R1) can be differentiated
with respect to the parameters. The frozen engine has no double backward
(``create_graph``), so the second pass is written out layer by layer here.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.adversarial.core.base import SpectralNorm
from generativeaikit.adversarial.systems.losses import leaky_relu
from generativeaikit.adversarial.systems.progressive import minibatch_stddev
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.neural import BatchNorm

__all__ = [
    "gradient_penalty",
    "r1_penalty",
    "ACTIVATIONS",
    "BatchNorm",
    "Critic",
    "ConvDiscriminator",
    "ConvGenerator",
    "mlp_generator",
    "power_iteration",
]

Array = npt.NDArray[np.float64]

ACTIVATIONS = ("leaky_relu", "tanh")
"""tuple of str: Hidden activations of a :class:`Critic`."""


def _rng(rng: np.random.Generator | int) -> np.random.Generator:
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


def _unit(v: Array) -> Array:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def power_iteration(
    W: Array, iterations: int = 1, u: Array | None = None, seed: int = 0
) -> SpectralNorm:
    """Estimate the largest singular value of ``W`` by power iteration.

    ``v <- W^T u / |W^T u|``, ``u <- W v / |W v|``, ``sigma = u^T W v`` (Miyato et al.
    2018, Algorithm 1). Spectral normalization runs one iteration per training step
    and carries ``u`` over, so the estimate improves as the weights drift slowly.

    Parameters
    ----------
    W : ndarray
        A ``(m, n)`` float matrix.
    iterations : int
        Number of power steps, at least 1.
    u : ndarray, optional
        Starting left vector of length ``m``; a seeded normal draw by default.
    seed : int
        Seed of the default starting vector.

    Returns
    -------
    SpectralNorm

    Raises
    ------
    ValueError
        ``W`` is not a finite matrix, ``u`` has the wrong length or ``iterations < 1``.

    Examples
    --------
    >>> import numpy as np
    >>> est = power_iteration(np.diag([3.0, 1.0]), iterations=20)
    >>> round(est.sigma, 6)
    3.0
    """
    W = _validation.array(W, "W", ndim=2, kind="f")
    _validation.integer(iterations, "iterations", minimum=1)
    u0: Array
    if u is None:
        u0 = np.random.default_rng(seed).normal(size=(W.shape[0],))
    else:
        u0 = _validation.array(u, "u", shape=(W.shape[0],), kind="f")
    u_vec = _unit(u0)
    history = []
    for _ in range(iterations):
        v_vec = _unit(W.T @ u_vec)
        u_vec = _unit(W @ v_vec)
        history.append(float(u_vec @ W @ v_vec))
    return SpectralNorm(
        sigma=history[-1], u=u_vec, v=v_vec, history=np.asarray(history, dtype=np.float64)
    )


class Critic(nn.Module):
    """An MLP discriminator ``R^d -> R`` with a differentiable input gradient.

    Parameters
    ----------
    sizes : sequence of int
        Layer widths from the input dimension to 1, for example ``[2, 64, 64, 1]``.
    activation : {"leaky_relu", "tanh"}
        Hidden activation.
    spectral_norm : bool
        Divide each weight matrix by a power-iteration estimate of its largest
        singular value (Miyato et al. 2018), so every layer is 1-Lipschitz.
    slope : float
        Negative slope of the leaky ReLU.
    rng : Generator or int
        Initialization seed.

    Attributes
    ----------
    layers : list of ~generativeaikit.neural.Linear
        The affine layers.

    Raises
    ------
    ValueError
        Fewer than two sizes, a last size other than 1, or an unknown activation.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> f = Critic([2, 8, 1], rng=0)
    >>> f(nn.Tensor(np.zeros((3, 2)))).shape
    (3,)
    """

    def __init__(
        self,
        sizes: Sequence[int],
        activation: str = "leaky_relu",
        spectral_norm: bool = False,
        slope: float = 0.2,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        if len(sizes) < 2 or sizes[-1] != 1:
            raise ValueError("sizes must run from the input dimension down to 1")
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}")
        gen = _rng(rng)
        self.layers = [nn.Linear(a, b, rng=gen) for a, b in zip(sizes[:-1], sizes[1:], strict=True)]
        self.activation = activation
        self.slope = slope
        self.spectral_norm = spectral_norm
        self._u = [_unit(gen.normal(size=a)) for a in sizes[:-1]]

    def power_step(self) -> None:
        """Advance every layer's power iteration by one step.

        Updates the stored left vectors ``u`` in place. :meth:`forward` calls it in training mode
        when ``spectral_norm`` is on.
        """
        for i, layer in enumerate(self.layers):
            est = power_iteration(layer.weight.data, 1, u=self._u[i])
            self._u[i] = est.u

    def sigmas(self) -> Array:
        """The current spectral-norm estimate ``u^T W v`` of each raw weight matrix.

        Returns
        -------
        ndarray
            One estimate per layer, from input to output.
        """
        out = []
        for i, layer in enumerate(self.layers):
            W = layer.weight.data
            v = _unit(W.T @ self._u[i])
            out.append(float(self._u[i] @ W @ v))
        return np.asarray(out)

    def weights(self) -> list[nn.Tensor]:
        """The weights used in the forward pass, divided by ``sigma`` with spectral norm.

        ``sigma = u^T W v`` is a tensor of ``W`` with ``u`` and ``v`` held constant, the
        gradient Miyato et al. (2018, eq. 12) use.

        Returns
        -------
        list of ~generativeaikit.neural.Tensor
            One ``(in, out)`` matrix per layer, from input to output.
        """
        if not self.spectral_norm:
            return [layer.weight for layer in self.layers]
        out = []
        for i, layer in enumerate(self.layers):
            W = layer.weight
            v = _unit(W.data.T @ self._u[i])
            sigma = nn.Tensor(self._u[i][None, :]) @ W @ nn.Tensor(v[:, None])
            out.append(W / sigma)
        return out

    def _act(self, h: nn.Tensor) -> nn.Tensor:
        return leaky_relu(h, self.slope) if self.activation == "leaky_relu" else nn.tanh(h)

    def _act_grad(self, h: nn.Tensor) -> nn.Tensor:
        if self.activation == "leaky_relu":
            return nn.Tensor(np.where(h.data > 0, 1.0, self.slope))
        t = nn.tanh(h)
        return 1.0 - t * t

    def _forward(self, x: nn.Tensor) -> tuple[nn.Tensor, list[nn.Tensor], list[nn.Tensor]]:
        Ws = self.weights()
        pre = []
        h = x
        for i, (W, layer) in enumerate(zip(Ws, self.layers, strict=True)):
            h = h @ W + layer.bias
            if i < len(Ws) - 1:
                pre.append(h)
                h = self._act(h)
        return h.reshape(-1), pre, Ws

    def features(self, x: nn.Tensor) -> nn.Tensor:
        """The last hidden activation ``f(x)`` (``x`` itself without hidden layers).

        The layer whose batch mean feature matching aligns (Salimans et al. 2016).

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(B, d)`` inputs.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(B, k)`` activations, with ``k`` the last hidden width.

        Examples
        --------
        >>> import numpy as np
        >>> from generativeaikit import neural as nn
        >>> Critic([2, 8, 4, 1], rng=0).features(nn.Tensor(np.zeros((3, 2)))).shape
        (3, 4)
        """
        h = x
        for W, layer in zip(self.weights()[:-1], self.layers[:-1], strict=True):
            h = self._act(h @ W + layer.bias)
        return h

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Score each input.

        With spectral norm in training mode, one power-iteration step runs first.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(B, d)`` inputs.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(B,)`` unbounded scores, higher for real.
        """
        if self.spectral_norm and self.training:
            self.power_step()
        return self._forward(x)[0]

    def input_gradient(self, x: nn.Tensor) -> nn.Tensor:
        """``d f(x_b) / d x_b`` for each row, as a tensor of the parameters (and ``x``).

        The backward pass written as forward operations,
        ``g <- (g W_l^T) * act'(h_{l-1})``, so a penalty on the result has a gradient
        with respect to the weights: the double backpropagation of Drucker and LeCun
        (1992) that WGAN-GP and R1 need.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(B, d)`` inputs.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(B, d)``, one gradient per row.

        Examples
        --------
        >>> import numpy as np
        >>> from generativeaikit import neural as nn
        >>> f = Critic([2, 1], rng=0)
        >>> g = f.input_gradient(nn.Tensor(np.zeros((1, 2))))
        >>> bool(np.allclose(g.data[0], f.layers[0].weight.data[:, 0]))
        True
        """
        _, pre, Ws = self._forward(x)
        g = nn.Tensor(np.ones((x.shape[0], 1))) @ Ws[-1].transpose()
        for W, h in zip(Ws[-2::-1], pre[::-1], strict=True):
            g = (g * self._act_grad(h)) @ W.transpose()
        return g


def gradient_penalty(
    critic: Critic, real: Array, fake: Array, rng: np.random.Generator
) -> nn.Tensor:
    """The WGAN-GP penalty ``E (|grad_x f(x_hat)| - 1)^2`` (Gulrajani et al. 2017, Alg. 1).

    ``x_hat = w x + (1 - w) x_fake`` with ``w ~ U[0, 1]`` per sample.

    Parameters
    ----------
    critic : Critic
        The critic ``f`` to penalize.
    real, fake : ndarray
        ``(B, d)`` real and generated batches of equal size.
    rng : numpy.random.Generator
        Draws the interpolation weights ``w``.

    Returns
    -------
    ~generativeaikit.neural.Tensor
        The scalar penalty, before its weight (10 in the paper).

    Examples
    --------
    >>> import numpy as np
    >>> f = Critic([2, 1], rng=0)
    >>> f.layers[0].weight.data[:] = [[0.6], [0.8]]  # |grad f| = 1 everywhere
    >>> x = np.ones((4, 2))
    >>> bool(gradient_penalty(f, x, -x, np.random.default_rng(0)).item() < 1e-12)
    True
    """
    w = rng.uniform(size=(len(real), 1))
    g = critic.input_gradient(nn.Tensor(w * real + (1 - w) * fake))
    norm = ((g * g).sum(axis=1) + 1e-12) ** 0.5
    return nn.mean((norm - 1.0) * (norm - 1.0))


def r1_penalty(critic: Critic, real: Array) -> nn.Tensor:
    """The R1 penalty ``E |grad_x D(x)|^2`` on real data (Mescheder et al. 2018, eq. 9).

    Multiply by ``gamma / 2``. On a generated batch the same function is the R2 penalty.

    Parameters
    ----------
    critic : Critic
        The discriminator ``D`` to penalize.
    real : ndarray
        ``(B, d)`` real batch (generated for R2).

    Returns
    -------
    ~generativeaikit.neural.Tensor
        The scalar mean squared gradient norm, without the factor ``gamma / 2``.

    Examples
    --------
    >>> import numpy as np
    >>> f = Critic([2, 1], rng=0)
    >>> f.layers[0].weight.data[:] = [[3.0], [4.0]]
    >>> r1_penalty(f, np.zeros((2, 2))).item()
    25.0
    """
    g = critic.input_gradient(nn.Tensor(real))
    return nn.mean((g * g).sum(axis=1))


def mlp_generator(
    latent_dim: int, data_dim: int = 2, hidden: int = 64, depth: int = 2, rng: int = 0
) -> nn.MLP:
    """A ReLU MLP ``R^latent_dim -> R^data_dim`` with ``depth`` hidden layers of ``hidden``.

    Parameters
    ----------
    latent_dim : int
        Dimension of the latent ``z``.
    data_dim : int
        Output dimension.
    hidden : int
        Width of each hidden layer.
    depth : int
        Number of hidden layers.
    rng : int
        Initialization seed.

    Returns
    -------
    ~generativeaikit.neural.MLP
        The generator, with a linear output layer.

    Examples
    --------
    >>> mlp_generator(2, hidden=16, depth=1).num_parameters()
    82
    """
    sizes = [latent_dim] + [hidden] * depth + [data_dim]
    return nn.MLP(sizes, activation="relu", rng=rng)


class ConvGenerator(nn.Module):
    """A DCGAN generator: project, reshape, then upsample-and-convolve to ``size``.

    ``z -> Linear -> (width, 2, 2) -> [Upsample(2), Conv3x3, BatchNorm, ReLU] ... ->
    Conv3x3 -> sigmoid``. Radford et al. (2016) use strided transposed convolutions;
    nearest upsampling followed by a convolution avoids their checkerboard artefacts
    (Odena et al. 2016).

    Parameters
    ----------
    latent_dim : int
        Input dimension (including any appended condition).
    size : {4, 8, 16}
        Output height and width.
    channels : int
        Output channels.
    width : int
        Feature maps in every hidden layer.
    batch_norm : bool
        Use :class:`BatchNorm` after each hidden convolution.
    rng : Generator or int
        Initialization seed.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> G = ConvGenerator(4, size=8, channels=1, width=8, rng=0)
    >>> G(nn.Tensor(np.zeros((2, 4)))).shape
    (2, 1, 8, 8)
    """

    def __init__(
        self,
        latent_dim: int,
        size: int = 8,
        channels: int = 1,
        width: int = 16,
        batch_norm: bool = True,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        if size not in (4, 8, 16):
            raise ValueError("size must be 4, 8 or 16")
        gen = _rng(rng)
        self.width = width
        self.project = nn.Linear(latent_dim, width * 4, rng=gen)
        n_up = {4: 1, 8: 2, 16: 3}[size]
        self.convs = [nn.Conv2d(width, width, 3, padding=1, rng=gen) for _ in range(n_up)]
        self.norms = [BatchNorm(width) for _ in range(n_up)] if batch_norm else []
        self.to_image = nn.Conv2d(width, channels, 3, padding=1, rng=gen)

    def forward(self, z: nn.Tensor) -> nn.Tensor:
        """Generate one image per latent.

        Parameters
        ----------
        z : ~generativeaikit.neural.Tensor
            ``(B, latent_dim)`` latents.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(B, channels, size, size)`` images with values in ``(0, 1)``.
        """
        h = nn.relu(self.project(z)).reshape(z.shape[0], self.width, 2, 2)
        for i, conv in enumerate(self.convs):
            h = conv(nn.upsample(h, 2))
            if self.norms:
                h = self.norms[i](h)
            h = nn.relu(h)
        return nn.sigmoid(self.to_image(h))


class ConvDiscriminator(nn.Module):
    """A DCGAN discriminator: strided 3x3 convolutions with leaky ReLU, then a linear logit.

    Parameters
    ----------
    size : {4, 8, 16}
        Input height and width.
    channels : int
        Input channels (including any condition maps).
    width : int
        Feature maps per layer.
    minibatch_std : bool
        Append the minibatch standard deviation channel before the last convolution
        (Karras et al. 2018, sec. 3), so the discriminator can see a collapsed batch.
    rng : Generator or int
        Initialization seed.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> D = ConvDiscriminator(size=8, channels=1, width=8, rng=0)
    >>> D(nn.Tensor(np.zeros((2, 1, 8, 8)))).shape
    (2,)
    """

    def __init__(
        self,
        size: int = 8,
        channels: int = 1,
        width: int = 16,
        minibatch_std: bool = False,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        if size not in (4, 8, 16):
            raise ValueError("size must be 4, 8 or 16")
        gen = _rng(rng)
        n_down = {4: 1, 8: 2, 16: 3}[size]
        ins = [channels] + [width] * (n_down - 1)
        self.minibatch_std = minibatch_std
        ins[-1] += int(minibatch_std)
        self.convs = [nn.Conv2d(c, width, 3, stride=2, padding=1, rng=gen) for c in ins]
        self.out = nn.Linear(width * 4, 1, rng=gen)

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Score each image.

        Parameters
        ----------
        x : ~generativeaikit.neural.Tensor
            ``(B, channels, size, size)`` images.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(B,)`` logits, positive for real.
        """
        h = x
        for i, conv in enumerate(self.convs):
            if self.minibatch_std and i == len(self.convs) - 1:
                h = minibatch_stddev(h)
            h = leaky_relu(conv(h))
        logits: nn.Tensor = self.out(h.reshape(x.shape[0], -1))
        return logits.reshape(-1)
