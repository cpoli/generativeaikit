"""Small denoising networks on :mod:`generativeaikit.neural`: MLPs, a U-Net, a DiT and autoencoders.

Every network takes the noisy input, a noise level ``t`` (a float per example, already
scaled to about ``[0, 1]``) and optionally a class label; the class ``n_classes`` is the
"null" label used for classifier-free guidance.

References
----------
Ronneberger, O., Fischer, P. & Brox, T. (2015). U-Net. MICCAI.
Peebles, W. & Xie, S. (2023). Scalable diffusion models with transformers. ICCV.
Rombach, R. et al. (2022). High-resolution image synthesis with latent diffusion models. CVPR.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.diffusion.core.base import FloatArray, IntArray
from generativeaikit.neural.utils import as_rng

__all__ = [
    "ConvAutoencoder",
    "ConvDenoiser",
    "ScoreMLP",
    "TextVAE",
    "TinyDiT",
    "TokenDenoiser",
    "time_features",
]

Rng = np.random.Generator | int


def _zeros(shape: tuple[int, ...], rng: np.random.Generator) -> FloatArray:
    return np.zeros(shape)


def time_features(t: FloatArray, dim: int = 16) -> FloatArray:
    """Sinusoidal features ``[sin(2 pi f t), cos(2 pi f t)]`` of a noise level, ``(n, dim)``.

    Frequencies are geometric from 1/4 to 32 cycles per unit (Vaswani et al. 2017; Ho et al.
    2020 condition on ``t`` the same way).

    Parameters
    ----------
    t : ndarray
        Noise level of each example, about ``[0, 1]``, shape ``(n,)``.
    dim : int, default 16
        Number of features, even.

    Returns
    -------
    ndarray
        Features, shape ``(n, dim)``: the sines, then the cosines.

    Examples
    --------
    >>> time_features(np.zeros(3), 4).tolist()[0]
    [0.0, 0.0, 1.0, 1.0]
    """
    freqs = 2 * np.pi * np.geomspace(0.25, 32.0, dim // 2)
    ang = np.asarray(t, dtype=np.float64).reshape(-1, 1) * freqs
    out: FloatArray = np.concatenate([np.sin(ang), np.cos(ang)], axis=1)
    return out


class _Conditioning(nn.Module):
    """``MLP(time_features(t)) + Embedding(y)``: one vector per example."""

    def __init__(self, dim: int, n_classes: int, rng: np.random.Generator) -> None:
        super().__init__()
        self.time = nn.MLP([16, dim, dim], activation="silu", rng=rng)
        self.classes = nn.Embedding(n_classes + 1, dim, rng=rng, std=0.1) if n_classes else None
        self.n_classes = n_classes

    def forward(self, t: FloatArray, y: IntArray | None) -> nn.Tensor:
        c: nn.Tensor = self.time(nn.Tensor(time_features(t)))
        if self.classes is not None:
            ids = np.full(len(t), self.n_classes) if y is None else np.asarray(y)
            c = c + self.classes(ids)
        return c


class ScoreMLP(nn.Module):
    """``F(x, t, y)``: an MLP on ``[x, c(t, y)]`` with residual SiLU layers, for vectors.

    Parameters
    ----------
    dim : int
        Input size.
    hidden : int, default 128
        Width.
    depth : int, default 3
        Number of hidden layers.
    n_classes : int, default 0
        Number of labels (0 for unconditional); label ``n_classes`` is the null label.
    out : int, optional
        Output size; defaults to ``dim`` (a score, noise or denoised point). Use
        ``n_classes`` for a noisy classifier.
    rng : numpy.random.Generator or int, optional
        Seed or generator.

    Examples
    --------
    >>> net = ScoreMLP(2, 32, rng=0)
    >>> net(nn.Tensor(np.zeros((5, 2))), np.zeros(5)).shape
    (5, 2)
    """

    def __init__(
        self,
        dim: int,
        hidden: int = 128,
        depth: int = 3,
        n_classes: int = 0,
        out: int | None = None,
        rng: Rng = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        g = as_rng(rng)
        self.cond = _Conditioning(hidden, n_classes, g)
        self.inp = nn.Linear(dim, hidden, rng=g)
        self.layers = [nn.Linear(hidden, hidden, rng=g) for _ in range(depth)]
        self.out = nn.Linear(hidden, dim if out is None else out, rng=g)

    def forward(self, x: nn.Tensor, t: FloatArray, y: IntArray | None = None) -> nn.Tensor:
        """Map ``(n, dim)`` inputs at levels ``t`` to ``(n, out)``.

        Parameters
        ----------
        x : Tensor
            Noised vectors, shape ``(n, dim)``.
        t : ndarray
            Noise level of each example, shape ``(n,)``.
        y : ndarray, optional
            Class labels, integers, shape ``(n,)``. Default: the null label.

        Returns
        -------
        Tensor
            Network output, shape ``(n, out)``.
        """
        h = self.inp(x) + self.cond(t, y)
        for layer in self.layers:
            h = h + layer(nn.silu(h))
        out: nn.Tensor = self.out(nn.silu(h))
        return out


class ConvDenoiser(nn.Module):
    """A two-level U-Net for ``(n, C, 16, 16)`` images, conditioned by per-channel biases.

    ``16 -> 8`` by a stride-2 convolution, a residual block at ``8x8``, nearest upsampling
    and a skip connection back at ``16x16`` (Ronneberger et al. 2015; Ho et al. 2020 use a
    deeper version with attention). About 50k parameters at ``width=24``.

    Parameters
    ----------
    channels : int, default 3
        Number of image channels ``C``.
    width : int, default 24
        Number of feature maps at full resolution; twice as many at half resolution.
    n_classes : int, default 0
        Number of labels (0 for unconditional); label ``n_classes`` is the null label.
    rng : numpy.random.Generator or int, optional
        Seed or generator of the initial weights.

    Examples
    --------
    >>> net = ConvDenoiser(3, 8, n_classes=4, rng=0)
    >>> net(nn.Tensor(np.zeros((2, 3, 16, 16))), np.zeros(2), np.array([0, 4])).shape
    (2, 3, 16, 16)
    """

    def __init__(
        self, channels: int = 3, width: int = 24, n_classes: int = 0, rng: Rng = DEFAULT_SEED
    ) -> None:
        super().__init__()
        g, w = as_rng(rng), width
        self.cond = _Conditioning(2 * w, n_classes, g)
        self.c1 = nn.Conv2d(channels, w, 3, padding=1, rng=g)
        self.c2 = nn.Conv2d(w, 2 * w, 3, stride=2, padding=1, rng=g)
        self.c3 = nn.Conv2d(2 * w, 2 * w, 3, padding=1, rng=g)
        self.c4 = nn.Conv2d(3 * w, w, 3, padding=1, rng=g)
        self.c5 = nn.Conv2d(w, channels, 3, padding=1, rng=g)
        self.width = w

    def forward(self, x: nn.Tensor, t: FloatArray, y: IntArray | None = None) -> nn.Tensor:
        """Predict the noise (or a denoised image) of the same shape as ``x``.

        Parameters
        ----------
        x : Tensor
            Noised images, shape ``(n, C, H, W)``, with even ``H`` and ``W``.
        t : ndarray
            Noise level of each example, shape ``(n,)``.
        y : ndarray, optional
            Class labels, integers, shape ``(n,)``. Default: the null label.

        Returns
        -------
        Tensor
            Prediction, same shape as `x`.
        """
        n, w = x.shape[0], self.width
        c = self.cond(t, y)
        h1 = nn.silu(self.c1(x) + c[:, :w].reshape(n, w, 1, 1))
        h2 = nn.silu(self.c2(h1) + c.reshape(n, 2 * w, 1, 1))
        h2 = h2 + nn.silu(self.c3(h2))
        up = nn.upsample(h2, 2)
        h4 = nn.silu(self.c4(nn.concat([up, h1], axis=1)) + c[:, w:].reshape(n, w, 1, 1))
        out: nn.Tensor = self.c5(h4)
        return out


class _AdaLNBlock(nn.Module):
    """A transformer block whose norms are modulated by ``c``, gates zero at init."""

    def __init__(self, d: int, heads: int, rng: np.random.Generator) -> None:
        super().__init__()
        self.attn = nn.CausalSelfAttention(d, heads, rng=rng, causal=False)
        self.mlp = nn.MLP([d, 2 * d, d], activation="gelu", rng=rng)
        self.ada = nn.Linear(d, 6 * d, rng=rng, init=_zeros)
        self.d = d

    def forward(self, x: nn.Tensor, c: nn.Tensor) -> nn.Tensor:
        n, d = x.shape[0], self.d
        m = self.ada(nn.silu(c)).reshape(n, 6, 1, d)
        s1, b1, g1, s2, b2, g2 = (m[:, i] for i in range(6))
        x = x + g1 * self.attn(nn.layer_norm(x) * (s1 + 1.0) + b1)
        out: nn.Tensor = x + g2 * self.mlp(nn.layer_norm(x) * (s2 + 1.0) + b2)
        return out


class TinyDiT(nn.Module):
    """A diffusion transformer: patchify, adaLN-Zero blocks, unpatchify (Peebles & Xie 2023).

    Each ``patch x patch`` patch is a token; ``c = time + class`` embeddings modulate every
    layer norm, and every residual branch and the output layer start at zero, so the
    network starts as the zero function.

    Parameters
    ----------
    channels : int, default 3
        Number of image channels ``C``.
    size : int, default 16
        Height and width of the images, a multiple of `patch`.
    patch : int, default 4
        Height and width of a patch.
    d : int, default 32
        Width of the token embeddings, a multiple of `heads`.
    layers : int, default 3
        Number of transformer blocks.
    heads : int, default 4
        Number of attention heads.
    n_classes : int, default 0
        Number of labels (0 for unconditional); label ``n_classes`` is the null label.
    rng : numpy.random.Generator or int, optional
        Seed or generator of the initial weights.

    Examples
    --------
    >>> net = TinyDiT(3, 16, patch=4, d=16, layers=1, heads=2, n_classes=4, rng=0)
    >>> out = net(nn.Tensor(np.ones((2, 3, 16, 16))), np.zeros(2), np.array([1, 2]))
    >>> out.shape, float(np.abs(out.data).max())
    ((2, 3, 16, 16), 0.0)
    """

    def __init__(
        self,
        channels: int = 3,
        size: int = 16,
        patch: int = 4,
        d: int = 32,
        layers: int = 3,
        heads: int = 4,
        n_classes: int = 0,
        rng: Rng = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        g = as_rng(rng)
        self.channels, self.size, self.patch = channels, size, patch
        self.tokens = (size // patch) ** 2
        pdim = channels * patch * patch
        self.embed = nn.Linear(pdim, d, rng=g)
        self.pos = nn.Tensor(nn.sinusoidal_positions(self.tokens, d))
        self.cond = _Conditioning(d, n_classes, g)
        self.blocks = [_AdaLNBlock(d, heads, g) for _ in range(layers)]
        self.final_ada = nn.Linear(d, 2 * d, rng=g, init=_zeros)
        self.final = nn.Linear(d, pdim, rng=g, init=_zeros)
        self.d = d

    def forward(self, x: nn.Tensor, t: FloatArray, y: IntArray | None = None) -> nn.Tensor:
        """Predict ``(n, C, H, W)`` from ``(n, C, H, W)``.

        Parameters
        ----------
        x : Tensor
            Noised images, shape ``(n, C, size, size)``.
        t : ndarray
            Noise level of each example, shape ``(n,)``.
        y : ndarray, optional
            Class labels, integers, shape ``(n,)``. Default: the null label.

        Returns
        -------
        Tensor
            Prediction, same shape as `x`.
        """
        n, C, p, k = x.shape[0], self.channels, self.patch, self.size // self.patch
        tok = x.reshape(n, C, k, p, k, p).transpose(0, 2, 4, 1, 3, 5).reshape(n, k * k, -1)
        h = self.embed(tok) + self.pos
        c = self.cond(t, y)
        for block in self.blocks:
            h = block(h, c)
        m = self.final_ada(nn.silu(c)).reshape(n, 2, 1, self.d)
        h = self.final(nn.layer_norm(h) * (m[:, 0] + 1.0) + m[:, 1])
        out: nn.Tensor = (
            h.reshape(n, k, k, C, p, p).transpose(0, 3, 1, 4, 2, 5).reshape(n, C, k * p, k * p)
        )
        return out


class ConvAutoencoder(nn.Module):
    """``(n, 3, 16, 16) -> (n, latent, 4, 4) -> (n, 3, 16, 16)``: the first stage of LDM.

    Two stride-2 convolutions down, two nearest upsamplings up (Rombach et al. 2022 use a
    KL- or VQ-regularized autoencoder; here a small L2 penalty on the latent plays that role).

    Parameters
    ----------
    channels : int, default 3
        Number of image channels ``C``.
    latent : int, default 4
        Number of latent channels.
    width : int, default 16
        Number of feature maps of the first layer; twice as many in the second.
    rng : numpy.random.Generator or int, optional
        Seed or generator of the initial weights.

    Examples
    --------
    >>> ae = ConvAutoencoder(latent=4, rng=0)
    >>> z = ae.encode(nn.Tensor(np.zeros((2, 3, 16, 16))))
    >>> z.shape, ae.decode(z).shape
    ((2, 4, 4, 4), (2, 3, 16, 16))
    """

    def __init__(
        self, channels: int = 3, latent: int = 4, width: int = 16, rng: Rng = DEFAULT_SEED
    ) -> None:
        super().__init__()
        g, w = as_rng(rng), width
        self.e1 = nn.Conv2d(channels, w, 3, stride=2, padding=1, rng=g)
        self.e2 = nn.Conv2d(w, 2 * w, 3, stride=2, padding=1, rng=g)
        self.e3 = nn.Conv2d(2 * w, latent, 1, rng=g)
        self.d1 = nn.Conv2d(latent, 2 * w, 3, padding=1, rng=g)
        self.d2 = nn.Conv2d(2 * w, w, 3, padding=1, rng=g)
        self.d3 = nn.Conv2d(w, channels, 3, padding=1, rng=g)

    def encode(self, x: nn.Tensor) -> nn.Tensor:
        """Image to latent.

        Parameters
        ----------
        x : Tensor
            Images, shape ``(n, C, H, W)``, with ``H`` and ``W`` multiples of 4.

        Returns
        -------
        Tensor
            Latents, shape ``(n, latent, H / 4, W / 4)``.
        """
        out: nn.Tensor = self.e3(nn.silu(self.e2(nn.silu(self.e1(x)))))
        return out

    def decode(self, z: nn.Tensor) -> nn.Tensor:
        """Latent to image.

        Parameters
        ----------
        z : Tensor
            Latents, shape ``(n, latent, h, w)``.

        Returns
        -------
        Tensor
            Images, shape ``(n, C, 4 h, 4 w)``.
        """
        h = nn.upsample(nn.silu(self.d1(z)), 2)
        h = nn.upsample(nn.silu(self.d2(h)), 2)
        out: nn.Tensor = self.d3(h)
        return out

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Reconstruct ``x``.

        Parameters
        ----------
        x : Tensor
            Images, shape ``(n, C, H, W)``, with ``H`` and ``W`` multiples of 4.

        Returns
        -------
        Tensor
            Reconstructions, same shape as `x`.
        """
        return self.decode(self.encode(x))


class TokenDenoiser(nn.Module):
    """A bidirectional transformer over token sequences: ``(n, L)`` ids to ``(n, L, out)`` logits.

    Used as the ``x0``-predictor of D3PM (with a time embedding) and as the mask predictor
    of a masked diffusion language model (without one, as in LLaDA).

    Parameters
    ----------
    vocab : int
        Number of input ids, mask included.
    out : int
        Number of output classes.
    length : int
        Longest sequence.
    d : int, default 32
        Width of the token embeddings, a multiple of `heads`.
    layers : int, default 2
        Number of transformer blocks.
    heads : int, default 4
        Number of attention heads.
    timed : bool, default True
        Whether the network is told the noise level.
    rng : numpy.random.Generator or int, optional
        Seed or generator of the initial weights.

    Examples
    --------
    >>> net = TokenDenoiser(vocab=5, out=4, length=6, d=16, layers=1, heads=2, rng=0)
    >>> net(np.zeros((3, 6), dtype=int), np.ones(3)).shape
    (3, 6, 4)
    """

    def __init__(
        self,
        vocab: int,
        out: int,
        length: int,
        d: int = 32,
        layers: int = 2,
        heads: int = 4,
        timed: bool = True,
        rng: Rng = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        g = as_rng(rng)
        self.tok = nn.Embedding(vocab, d, rng=g, std=0.1)
        self.pos = nn.Embedding(length, d, rng=g, std=0.1)
        self.cond = _Conditioning(d, 0, g) if timed else None
        self.blocks = [
            nn.TransformerBlock(d, heads, rng=g, mlp_ratio=2, causal=False) for _ in range(layers)
        ]
        self.head = nn.Linear(d, out, rng=g)

    def forward(self, ids: IntArray, t: FloatArray | None = None) -> nn.Tensor:
        """Logits over the ``out`` classes at every position.

        Parameters
        ----------
        ids : ndarray
            Token ids, integers, shape ``(n, L)``, with ``L`` at most `length`.
        t : ndarray, optional
            Noise level of each sequence, shape ``(n,)``. Default: 0. Ignored when `timed` is False.

        Returns
        -------
        Tensor
            Logits, shape ``(n, L, out)``.
        """
        n, L = ids.shape
        h = self.tok(ids) + self.pos(np.arange(L))
        if self.cond is not None:
            t = np.zeros(n) if t is None else t
            h = h + self.cond(t, None).reshape(n, 1, -1)
        for block in self.blocks:
            h = block(h)
        out: nn.Tensor = self.head(nn.layer_norm(h))
        return out


class TextVAE(nn.Module):
    """A sequence VAE: ``(n, L)`` tokens to a ``latent``-dimensional Gaussian and back.

    The encoder embeds and flattens the tokens; the decoder maps ``z`` to ``(n, L, vocab)``
    logits that factorize over positions given ``z`` (the text VAE of a continuous latent
    diffusion language model, in miniature).

    Parameters
    ----------
    vocab : int
        Number of token values.
    length : int
        Length ``L`` of every sequence.
    latent : int, default 8
        Size of the latent.
    hidden : int, default 128
        Width of the hidden layers.
    embed : int, default 8
        Width of the token embeddings.
    rng : numpy.random.Generator or int, optional
        Seed or generator of the initial weights.

    Examples
    --------
    >>> vae = TextVAE(vocab=4, length=6, latent=3, rng=0)
    >>> mu, logvar = vae.encode(np.zeros((2, 6), dtype=int))
    >>> mu.shape, vae.decode(mu).shape
    ((2, 3), (2, 6, 4))
    """

    def __init__(
        self,
        vocab: int,
        length: int,
        latent: int = 8,
        hidden: int = 128,
        embed: int = 8,
        rng: Rng = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        g = as_rng(rng)
        self.vocab, self.length, self.latent = vocab, length, latent
        self.tok = nn.Embedding(vocab, embed, rng=g, std=0.3)
        self.enc = nn.MLP([length * embed, hidden, 2 * latent], activation="silu", rng=g)
        self.dec = nn.MLP([latent, hidden, hidden, length * vocab], activation="silu", rng=g)

    def encode(self, ids: IntArray) -> tuple[nn.Tensor, nn.Tensor]:
        """The posterior mean and log-variance, each ``(n, latent)``.

        Parameters
        ----------
        ids : ndarray
            Tokens, integers, shape ``(n, L)``.

        Returns
        -------
        mu : Tensor
            Posterior means, shape ``(n, latent)``.
        logvar : Tensor
            Posterior log-variances, shape ``(n, latent)``.
        """
        n = ids.shape[0]
        h = self.enc(self.tok(ids).reshape(n, -1))
        return h[:, : self.latent], h[:, self.latent :]

    def decode(self, z: nn.Tensor) -> nn.Tensor:
        """Logits ``(n, L, vocab)``.

        Parameters
        ----------
        z : Tensor
            Latents, shape ``(n, latent)``.

        Returns
        -------
        Tensor
            Logits, shape ``(n, L, vocab)``.
        """
        out: nn.Tensor = self.dec(z).reshape(z.shape[0], self.length, self.vocab)
        return out
