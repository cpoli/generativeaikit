"""WaveNet: audio one sample at a time with dilated causal convolutions (van den Oord et
al., 2016), on synthetic tones from ``generativeaikit.datasets.tones``."""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.multimodal.core.base import FloatArray, IntArray

__all__ = ["WaveNet", "mu_law_decode", "mu_law_encode", "receptive_field", "train_wavenet"]


def mu_law_encode(x: FloatArray, levels: int = 256) -> IntArray:
    """Quantise ``x`` in ``[-1, 1]`` to ``levels`` mu-law bins (ITU-T G.711).

    :math:`F(x) = \\mathrm{sign}(x) \\ln(1 + \\mu |x|) / \\ln(1 + \\mu)` with
    :math:`\\mu = \\text{levels} - 1`.

    Examples
    --------
    >>> import numpy as np
    >>> mu_law_encode(np.array([-1.0, 0.0, 1.0]), 16).tolist()
    [0, 8, 15]
    """
    _validation.integer(levels, "levels", 2)
    mu = levels - 1
    v = np.clip(np.asarray(x, dtype=np.float64), -1, 1)
    f = np.sign(v) * np.log1p(mu * np.abs(v)) / np.log1p(mu)
    return np.asarray(np.rint((f + 1) / 2 * mu), dtype=np.int64)


def mu_law_decode(q: IntArray, levels: int = 256) -> FloatArray:
    """Invert :func:`mu_law_encode` to the centre of each bin.

    Examples
    --------
    >>> import numpy as np
    >>> np.round(mu_law_decode(np.array([0, 15]), 16), 12).tolist()
    [-1.0, 1.0]
    """
    _validation.integer(levels, "levels", 2)
    mu = levels - 1
    f = 2 * np.asarray(q, dtype=np.float64) / mu - 1
    return np.asarray(np.sign(f) * np.expm1(np.abs(f) * np.log1p(mu)) / mu, dtype=np.float64)


def receptive_field(dilations: tuple[int, ...]) -> int:
    """Samples a stack of kernel-2 causal convolutions sees: :math:`1 + \\sum_l d_l`.

    Examples
    --------
    >>> receptive_field((1, 2, 4, 8))
    16
    """
    return 1 + sum(dilations)


def _shift(x: nn.Tensor, d: int) -> nn.Tensor:
    """``x`` delayed by ``d`` steps along axis 1, with zeros in front."""
    B, T, C = x.shape
    if d >= T:
        return nn.Tensor(np.zeros((B, T, C)))
    pad = nn.Tensor(np.zeros((B, d, C)))
    return nn.concat([pad, nn.getitem(x, (slice(None), slice(0, T - d)))], axis=1)


class WaveNet(nn.Module):
    """Gated residual layers of kernel-2 dilated causal convolutions with skip connections.

    Layer ``l`` computes :math:`z = \\tanh(W_f * x) \\odot \\sigma(W_g * x)` with a
    convolution of dilation :math:`d_l`, plus an optional global conditioning vector
    (the tone class) added inside both gates.

    Parameters
    ----------
    levels
        Mu-law quantisation levels; the model is a ``levels``-way classifier per sample.
    channels
        Residual channels.
    dilations : tuple of int
        Dilation of each layer.
    n_classes
        Number of global conditioning classes; 0 for none.
    seed
        Initialization seed.

    References
    ----------
    van den Oord, A. et al. (2016). WaveNet: a generative model for raw audio.
    arXiv 1609.03499.

    Examples
    --------
    >>> import numpy as np
    >>> WaveNet(levels=16, channels=8)(np.zeros((2, 20), dtype=np.int64)).shape
    (2, 20, 16)
    """

    def __init__(
        self,
        levels: int = 32,
        channels: int = 16,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
        n_classes: int = 0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        _validation.seed(seed)
        rng = np.random.default_rng(seed)
        self.levels = levels
        self.dilations = tuple(dilations)
        self.embed = nn.Embedding(levels, channels, rng=rng, std=1.0)
        self.now = [nn.Linear(channels, 2 * channels, rng=rng) for _ in dilations]
        self.past = [nn.Linear(channels, 2 * channels, bias=False, rng=rng) for _ in dilations]
        self.cond = (
            [nn.Linear(n_classes, 2 * channels, bias=False, rng=rng) for _ in dilations]
            if n_classes
            else []
        )
        self.n_classes = n_classes
        self.res = [nn.Linear(channels, channels, rng=rng) for _ in dilations]
        self.skip = [nn.Linear(channels, channels, rng=rng) for _ in dilations]
        self.out1 = nn.Linear(channels, channels, rng=rng)
        self.out2 = nn.Linear(channels, levels, rng=rng)

    def forward(self, q: IntArray, labels: IntArray | None = None) -> nn.Tensor:
        """``(B, T, levels)`` logits; position ``t`` predicts sample ``t + 1``."""
        x = self.embed(q)
        C = x.shape[-1]
        h = None
        if self.n_classes:
            if labels is None:
                raise ValueError("this WaveNet is conditioned: pass labels")
            h = nn.Tensor(np.eye(self.n_classes)[np.asarray(labels)][:, None, :])
        skips: nn.Tensor | None = None
        for i, d in enumerate(self.dilations):
            a = self.now[i](x) + self.past[i](_shift(x, d))
            if h is not None:
                a = a + self.cond[i](h)
            f = nn.getitem(a, (Ellipsis, slice(0, C)))
            g = nn.getitem(a, (Ellipsis, slice(C, 2 * C)))
            z = nn.tanh(f) * nn.sigmoid(g)
            x = x + self.res[i](z)
            s = self.skip[i](z)
            skips = s if skips is None else skips + s
        assert skips is not None
        out: nn.Tensor = self.out2(nn.relu(self.out1(nn.relu(skips))))
        return out

    def loss(self, q: IntArray, labels: IntArray | None = None) -> nn.Tensor:
        """Next-sample cross-entropy over ``(B, T)`` quantised audio."""
        return nn.cross_entropy(self(q[:, :-1], labels), q[:, 1:])

    def generate(
        self,
        start: IntArray,
        steps: int,
        labels: IntArray | None = None,
        temperature: float = 1.0,
        seed: int = 0,
    ) -> IntArray:
        """Sample ``steps`` more samples after ``(B, T0)`` ``start``, one at a time."""
        _validation.integer(steps, "steps", 1)
        rng = np.random.default_rng(seed)
        rf = receptive_field(self.dilations)
        q = np.asarray(start, dtype=np.int64)
        with nn.no_grad():
            for _ in range(steps):
                logits = self(q[:, -rf:], labels).data[:, -1]
                nxt = np.array([nn.sample_logits(row, temperature, rng) for row in logits])
                q = np.concatenate([q, nxt[:, None].astype(np.int64)], axis=1)
        return q


def train_wavenet(
    model: WaveNet,
    q: IntArray,
    labels: IntArray | None = None,
    steps: int = 300,
    window: int = 64,
    batch: int = 16,
    lr: float = 1e-2,
    seed: int = 0,
) -> nn.TrainResult:
    """Train on random ``window``-sample crops of the ``(k, samples)`` quantised waves ``q``."""
    k, n = q.shape

    def sample(r: np.random.Generator) -> tuple[IntArray, IntArray | None]:
        rows = r.integers(0, k, batch)
        starts = r.integers(0, n - window, batch)
        crop = q[rows[:, None], starts[:, None] + np.arange(window + 1)]
        return crop, (None if labels is None else np.asarray(labels)[rows])

    def loss_fn(m: nn.Module, b: tuple[IntArray, IntArray | None]) -> nn.Tensor:
        return model.loss(*b)

    opt = nn.Adam(model.parameters(), lr=lr)
    return nn.train(model, sample, loss_fn, opt, steps, seed, log_every=steps)
