"""StyleGAN2: weight demodulation and path-length regularization (Karras et al. 2020).

AdaIN normalizes every feature map by its *actual* statistics, which erases the relative
size of the maps; the generator escapes by painting a strong spike that dominates the
statistics, seen as droplets in StyleGAN's images. StyleGAN2 moves the style into the
convolution weights and normalizes by the *expected* statistics instead:

.. math::

    w'_{ijk} = s_i w_{ijk}, \\qquad
    w''_{ijk} = w'_{ijk} \\Big/ \\sqrt{\\textstyle\\sum_{i,k} w'^2_{ijk} + \\epsilon},

with ``i`` the input map, ``j`` the output map and ``k`` the position in the kernel.

**Path-length regularization** asks that a step of fixed size in ``w`` change the image by
a fixed amount: with ``J_w = dg/dw`` and random images ``y`` of unit-variance noise it
penalizes ``(|J_w^T y| - a)^2``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.adversarial.systems.losses import leaky_relu
from generativeaikit.adversarial.systems.stylegan import MappingNetwork
from generativeaikit.constants import DEFAULT_SEED

__all__ = ["StyleGenerator2", "modulated_conv2d", "path_length_penalty", "path_lengths"]

Array = npt.NDArray[np.float64]
Synthesis = Callable[[nn.Tensor], nn.Tensor]


def modulated_conv2d(
    x: nn.Tensor,
    weight: nn.Tensor,
    style: nn.Tensor,
    demodulate: bool = True,
    eps: float = 1e-8,
) -> nn.Tensor:
    """Convolve each image with its own style-scaled kernel, at stride 1 and same size.

    The kernel is not formed per image: scaling the kernel's input maps by ``s_i`` is the
    same as scaling the input, and the demodulation factor does not depend on position, so
    it can scale the output.

    Parameters
    ----------
    x : ~generativeaikit.neural.Tensor
        ``(B, C_in, H, W)`` feature maps.
    weight : ~generativeaikit.neural.Tensor
        ``(C_out, C_in, k, k)`` kernel with odd ``k``.
    style : ~generativeaikit.neural.Tensor
        ``(B, C_in)`` scales ``s_i``.
    demodulate : bool
        Divide each output map by the norm of its scaled kernel, so that independent
        inputs of unit variance give outputs of unit variance.
    eps : float
        Added to the squared norm.

    Returns
    -------
    ~generativeaikit.neural.Tensor
        ``(B, C_out, H, W)`` feature maps.

    Raises
    ------
    ValueError
        The kernel size is even, or the shapes of `x`, `weight` and `style` do not match.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> x, w = nn.Tensor(np.ones((2, 3, 4, 4))), nn.Tensor(np.ones((5, 3, 1, 1)))
    >>> y = modulated_conv2d(x, w, nn.Tensor(np.full((2, 3), 7.0)))
    >>> y.shape, bool(np.allclose(y.data, np.sqrt(3)))
    ((2, 5, 4, 4), True)
    """
    b, c_in = x.shape[:2]
    if weight.shape[2] % 2 == 0:
        raise ValueError("the kernel size must be odd")
    if weight.shape[1] != c_in or style.shape != (b, c_in):
        raise ValueError("x, weight and style must agree on the batch size and input channels")
    conv = nn.Conv2d(c_in, weight.shape[0], weight.shape[2], padding=weight.shape[2] // 2, rng=0)
    conv.weight, conv.bias = weight, None
    out: nn.Tensor = conv(x * style.reshape(b, c_in, 1, 1))
    if not demodulate:
        return out
    energy = (weight * weight).sum(axis=(2, 3))  # (C_out, C_in)
    norm = nn.matmul(style * style, energy.transpose(1, 0)) + eps  # (B, C_out)
    out = out * (norm**-0.5).reshape(b, -1, 1, 1)
    return out


class StyleGenerator2(nn.Module):
    """:class:`StyleGenerator` with weight demodulation in place of AdaIN.

    ``const -> [modulated Conv3x3, bias, leaky ReLU]`` at 4x4, then the same after each
    ``Upsample(2)``. Every resolution adds its own output through a modulated 1x1
    convolution without demodulation (the paper's output skips), so no progressive growing is
    needed. Per-pixel noise inputs and equalized learning rates are omitted.

    Parameters
    ----------
    latent_dim : int
        Dimension of ``z``.
    w_dim : int
        Dimension of ``w``.
    size : {4, 8, 16}
        Output height and width.
    channels : int
        Output channels.
    width : int
        Feature maps per layer.
    mapping_layers : int
        Depth of the :class:`MappingNetwork`.
    rng : Generator or int
        Initialization seed.

    Raises
    ------
    ValueError
        ``size`` is not 4, 8 or 16.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> G = StyleGenerator2(4, 4, size=8, width=4, rng=0)
    >>> G(nn.Tensor(np.zeros((2, 4)))).shape
    (2, 1, 8, 8)
    """

    def __init__(
        self,
        latent_dim: int,
        w_dim: int = 8,
        size: int = 8,
        channels: int = 1,
        width: int = 8,
        mapping_layers: int = 2,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        if size not in (4, 8, 16):
            raise ValueError("size must be 4, 8 or 16")
        gen = np.random.default_rng(rng)
        self.w_dim, self.width = w_dim, width
        self.num_styles = {4: 1, 8: 2, 16: 3}[size]
        layers = range(self.num_styles)
        self.mapping = MappingNetwork(latent_dim, w_dim, mapping_layers, rng=gen)
        self.const = nn.Tensor(gen.normal(size=(1, width, 4, 4)), True)
        self.styles = [nn.Linear(w_dim, width, rng=gen) for _ in layers]
        self.weights = [nn.Tensor(gen.normal(size=(width, width, 3, 3)), True) for _ in layers]
        self.biases = [nn.Tensor(np.zeros((1, width, 1, 1)), True) for _ in layers]
        self.image_styles = [nn.Linear(w_dim, width, rng=gen) for _ in layers]
        scale = 1 / np.sqrt(width)
        self.image_weights = [
            nn.Tensor(gen.normal(size=(channels, width, 1, 1)) * scale, True) for _ in layers
        ]

    def synthesize(self, w: nn.Tensor) -> nn.Tensor:
        """Generate images from intermediate latents, skipping the mapping network.

        Parameters
        ----------
        w : ~generativeaikit.neural.Tensor
            ``(B, w_dim)``, one style for all layers, or ``(B, num_styles, w_dim)``, one per layer
            from coarse to fine.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(B, channels, size, size)`` images with values in ``(0, 1)``.
        """
        h = self.const * nn.Tensor(np.ones((w.shape[0], 1, 1, 1)))
        image: nn.Tensor | None = None
        for i in range(self.num_styles):
            w_i = w if w.ndim == 2 else w[:, i]
            if i:
                h = nn.upsample(h, 2)
            h = modulated_conv2d(h, self.weights[i], self.styles[i](w_i) + 1.0)
            h = leaky_relu(h + self.biases[i])
            skip = modulated_conv2d(
                h, self.image_weights[i], self.image_styles[i](w_i) + 1.0, demodulate=False
            )
            image = skip if image is None else nn.upsample(image, 2) + skip
        assert image is not None
        return nn.sigmoid(image)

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
        return self.synthesize(self.mapping(z))


def _pullback(synthesize: Synthesis, w: Array, noise: Array) -> Array:
    """``J_w^T y`` for each row of ``w``."""
    leaf = nn.Tensor(w, requires_grad=True)
    (synthesize(leaf) * nn.Tensor(noise)).sum().backward()
    return np.asarray(leaf.grad, dtype=np.float64)


def _noise(synthesize: Synthesis, w: Array, rng: np.random.Generator) -> Array:
    with nn.no_grad():
        shape = synthesize(nn.Tensor(w)).shape
    return np.asarray(rng.normal(size=shape) / np.sqrt(np.prod(shape[2:])))


def path_lengths(
    synthesize: Synthesis, w: npt.ArrayLike, rng: np.random.Generator | int = DEFAULT_SEED
) -> Array:
    """The lengths ``|J_w^T y|`` for one random image ``y`` per latent.

    Parameters
    ----------
    synthesize : callable
        Maps ``(B, w_dim)`` latents to ``(B, C, H, W)`` images, each from its own row.
    w : array_like
        ``(B, w_dim)`` latents.
    rng : Generator or int
        Source of the normal images ``y``, divided by ``sqrt(H W)`` as in the official code.

    Returns
    -------
    ndarray
        ``(B,)`` lengths.

    Examples
    --------
    >>> G = StyleGenerator2(4, 4, size=4, width=4, rng=0)
    >>> path_lengths(G.synthesize, np.zeros((3, 4)), rng=0).shape
    (3,)
    """
    w = np.asarray(w, dtype=float)
    grad = _pullback(synthesize, w, _noise(synthesize, w, np.random.default_rng(rng)))
    return np.asarray(np.linalg.norm(grad, axis=1))


def path_length_penalty(
    synthesize: Synthesis,
    w: npt.ArrayLike,
    target: float,
    rng: np.random.Generator | int = DEFAULT_SEED,
    eps: float = 1e-4,
) -> tuple[nn.Tensor, Array]:
    """The penalty ``E (|J_w^T y| - a)^2``, differentiable in the generator's parameters.

    The engine has no double backward. But ``|v| = u . v`` with the unit vector
    ``u = v / |v|``, whose own derivative drops out, so the derivative of
    ``|J_w^T y|`` is that of ``y . J_w u``: a directional derivative of the generator, taken
    here as a central difference of two forward passes. The error is ``O(eps^2)``.

    Parameters
    ----------
    synthesize : callable
        Maps ``(B, w_dim)`` latents to ``(B, C, H, W)`` images, each from its own row.
    w : array_like
        ``(B, w_dim)`` latents, held fixed. The official code also sends the gradient to the
        mapping network.
    target : float
        The length ``a``; the paper uses a running mean of the lengths.
    rng : Generator or int
        Source of the images ``y``.
    eps : float
        Step of the central difference.

    Returns
    -------
    penalty : ~generativeaikit.neural.Tensor
        A scalar.
    lengths : ndarray
        ``(B,)`` lengths, to update the running mean.

    Raises
    ------
    ValueError
        ``eps`` is not positive.

    Examples
    --------
    >>> G = StyleGenerator2(4, 4, size=4, width=4, rng=0)
    >>> penalty, lengths = path_length_penalty(G.synthesize, np.zeros((3, 4)), 0.0, rng=0)
    >>> bool(np.isclose(penalty.item(), np.mean(lengths**2), rtol=1e-5))
    True
    """
    _validation.positive(eps, "eps")
    w = np.asarray(w, dtype=float)
    noise = _noise(synthesize, w, np.random.default_rng(rng))
    grad = _pullback(synthesize, w, noise)
    lengths = np.asarray(np.linalg.norm(grad, axis=1))
    unit = grad / np.maximum(lengths, 1e-12)[:, None]
    change = synthesize(nn.Tensor(w + eps * unit)) - synthesize(nn.Tensor(w - eps * unit))
    along = (change * nn.Tensor(noise / (2 * eps))).reshape(len(w), -1).sum(axis=1)
    return nn.mean((along - target) ** 2), lengths
