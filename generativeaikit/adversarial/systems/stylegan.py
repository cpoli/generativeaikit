"""Style-based generators (Karras, Laine and Aila 2019, "StyleGAN").

A mapping network turns ``z`` into an intermediate latent ``w``; the synthesis network
starts from a learned constant and, at every layer, applies *adaptive instance
normalization*

.. math::

    \\mathrm{AdaIN}(x_i, y) = y_{s,i} \\, \\frac{x_i - \\mu(x_i)}{\\sigma(x_i)} + y_{b,i},

with the per-channel style ``(y_s, y_b) = A(w)`` an affine map of ``w``. Because each
layer gets its own copy of ``w``, two latents can be mixed: coarse layers from one,
fine layers from the other (*style mixing*, sec. 3.1).
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _checkpoints, _validation
from generativeaikit import neural as nn
from generativeaikit.adversarial.systems.losses import leaky_relu
from generativeaikit.constants import DEFAULT_SEED

__all__ = [
    "MappingNetwork",
    "StyleGenerator",
    "adain",
    "pixel_norm",
    "style_mix",
    "stylegan_digits",
]


def pixel_norm(z: nn.Tensor, eps: float = 1e-8) -> nn.Tensor:
    """``z / sqrt(mean(z^2) + eps)`` over the last axis (Karras et al. 2018, sec. 4.2).

    Parameters
    ----------
    z : ~generativeaikit.neural.Tensor
        Vectors along the last axis, of any shape.
    eps : float
        Added to the mean square, against division by zero.

    Returns
    -------
    ~generativeaikit.neural.Tensor
        The shape of ``z``, each vector with mean square 1.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> pixel_norm(nn.Tensor([[3.0, 4.0]])).data.round(4).tolist()
    [[0.8485, 1.1314]]
    """
    return z / (nn.mean(z * z, axis=-1, keepdims=True) + eps) ** 0.5


def adain(x: nn.Tensor, scale: nn.Tensor, bias: nn.Tensor, eps: float = 1e-5) -> nn.Tensor:
    """Adaptive instance normalization of ``(B, C, H, W)`` maps by ``(B, C)`` styles.

    Each map is normalized to zero mean and unit variance over ``H, W``, then scaled by
    ``scale`` and shifted by ``bias`` (Huang and Belongie 2017; Karras et al. 2019).

    Parameters
    ----------
    x : ~generativeaikit.neural.Tensor
        ``(B, C, H, W)`` feature maps.
    scale, bias : ~generativeaikit.neural.Tensor
        ``(B, C)`` standard deviation and mean to give each map.
    eps : float
        Added to the variance of each map, against division by zero.

    Returns
    -------
    ~generativeaikit.neural.Tensor
        ``(B, C, H, W)`` restyled maps.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> x = nn.Tensor(np.arange(8.0).reshape(1, 2, 2, 2))
    >>> y = adain(x, nn.Tensor([[2.0, 1.0]]), nn.Tensor([[5.0, -1.0]]))
    >>> y.data.mean(axis=(2, 3)).round(6).tolist()
    [[5.0, -1.0]]
    """
    mu = nn.mean(x, axis=(2, 3), keepdims=True)
    centred = x - mu
    sigma = (nn.mean(centred * centred, axis=(2, 3), keepdims=True) + eps) ** 0.5
    b, c = scale.shape
    return centred / sigma * scale.reshape(b, c, 1, 1) + bias.reshape(b, c, 1, 1)


class MappingNetwork(nn.Module):
    """``z -> w``: pixel norm, then leaky-ReLU linear layers (8 in the paper).

    Parameters
    ----------
    latent_dim : int
        Dimension of ``z``.
    w_dim : int
        Dimension of ``w``.
    layers : int
        Number of linear layers.
    rng : Generator or int
        Initialization seed.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> MappingNetwork(4, 6, layers=2, rng=0)(nn.Tensor(np.ones((3, 4)))).shape
    (3, 6)
    """

    def __init__(
        self,
        latent_dim: int,
        w_dim: int,
        layers: int = 2,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        _validation.integer(layers, "layers", minimum=1)
        gen = np.random.default_rng(rng)
        sizes = [latent_dim] + [w_dim] * layers
        self.layers = [nn.Linear(a, b, rng=gen) for a, b in zip(sizes[:-1], sizes[1:], strict=True)]

    def forward(self, z: nn.Tensor) -> nn.Tensor:
        """Map latents ``z`` to styles ``w``.

        Parameters
        ----------
        z : ~generativeaikit.neural.Tensor
            ``(B, latent_dim)`` latents.

        Returns
        -------
        ~generativeaikit.neural.Tensor
            ``(B, w_dim)`` intermediate latents ``w``.
        """
        h = pixel_norm(z)
        for layer in self.layers:
            h = leaky_relu(layer(h))
        return h


class StyleGenerator(nn.Module):
    """A small StyleGAN: mapping network, learned 4x4 constant, AdaIN before every conv.

    Synthesis: ``const -> [AdaIN, Conv3x3, leaky ReLU]`` at 4x4, then for each doubling
    ``[Upsample(2), AdaIN, Conv3x3, leaky ReLU]``, then a 1x1 convolution and a sigmoid.
    Layer ``i`` takes the style ``A_i(w_i)``; the scale is ``1 + A_i`` so a zero map is
    the identity. Per-pixel noise inputs are omitted.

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

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> G = StyleGenerator(4, 4, size=8, width=4, rng=0)
    >>> G.num_styles, G(nn.Tensor(np.zeros((2, 4)))).shape
    (2, (2, 1, 8, 8))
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
        self.mapping = MappingNetwork(latent_dim, w_dim, mapping_layers, rng=gen)
        self.const = nn.Tensor(gen.normal(size=(1, width, 4, 4)), True)
        self.styles = [nn.Linear(w_dim, 2 * width, rng=gen) for _ in range(self.num_styles)]
        self.convs = [
            nn.Conv2d(width, width, 3, padding=1, rng=gen) for _ in range(self.num_styles)
        ]
        self.to_image = nn.Conv2d(width, channels, 1, rng=gen)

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
        b = w.shape[0]
        h = self.const * nn.Tensor(np.ones((b, 1, 1, 1)))
        for i in range(self.num_styles):
            w_i = w if w.ndim == 2 else w[:, i]
            style = self.styles[i](w_i)
            if i:
                h = nn.upsample(h, 2)
            h = adain(h, style[:, : self.width] + 1.0, style[:, self.width :])
            h = leaky_relu(self.convs[i](h))
        return nn.sigmoid(self.to_image(h))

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


def style_mix(generator: StyleGenerator, z1: nn.Tensor, z2: nn.Tensor, crossover: int) -> nn.Tensor:
    """Images with layers ``< crossover`` styled by ``z1`` and the rest by ``z2``.

    ``crossover = 0`` gives ``G(z2)`` and ``crossover = num_styles`` gives ``G(z1)``;
    coarse layers (low resolution) set layout, fine layers set texture.

    Parameters
    ----------
    generator : StyleGenerator
        The generator that maps and synthesizes.
    z1, z2 : ~generativeaikit.neural.Tensor
        ``(B, latent_dim)`` latents for the coarse and the fine layers.
    crossover : int
        Number of layers styled by ``z1``, from 0 to ``generator.num_styles``.

    Returns
    -------
    ~generativeaikit.neural.Tensor
        ``(B, channels, size, size)`` images with values in ``(0, 1)``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> G = StyleGenerator(4, 4, size=8, width=4, rng=0)
    >>> z1, z2 = nn.Tensor(np.ones((1, 4))), nn.Tensor(-np.ones((1, 4)))
    >>> bool(np.allclose(style_mix(G, z1, z2, 2).data, G(z1).data))
    True
    """
    _validation.integer(crossover, "crossover")
    if crossover > generator.num_styles:
        raise ValueError(f"crossover must be at most num_styles = {generator.num_styles}")
    w1, w2 = generator.mapping(z1), generator.mapping(z2)
    per_layer = [w1 if i < crossover else w2 for i in range(generator.num_styles)]
    return generator.synthesize(nn.stack(per_layer, axis=1))


def stylegan_digits() -> StyleGenerator:
    """The bundled StyleGAN of the truncation example, in eval mode.

    A ``StyleGenerator(8, 8, size=8, width=16)`` trained by :func:`train_gan` for 1000
    steps on 1024 8x8 ``generativeaikit.datasets.digits`` against a
    :class:`ConvDiscriminator` with the minibatch standard deviation channel;
    ``scripts/checkpoints/adversarial.py`` regenerates it. A checkpoint keeps the
    example's numbers the same on every machine: GAN training amplifies the last-bit
    differences between BLAS kernels into different generators.

    Returns
    -------
    StyleGenerator
        The generator: ``(B, 8)`` latents to ``(B, 1, 8, 8)`` images.

    Examples
    --------
    >>> G = stylegan_digits()
    >>> G.num_styles, G.training
    (2, False)
    """
    data = _checkpoints.load("adversarial_stylegan_digits")
    G = StyleGenerator(8, 8, size=8, width=16, rng=0)
    G.load_state_dict(
        {k: np.asarray(v, dtype=np.float64) for k, v in data.items() if not k.startswith("__")}
    )
    G.eval()
    return G
