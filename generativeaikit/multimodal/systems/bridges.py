"""Bridges from a frozen vision encoder into a frozen language model.

Flamingo (Alayrac et al., 2022), BLIP-2 (Li et al., 2023) and LLaVA (Liu et al., 2023)
keep both pretrained halves fixed and train only the module between them. Here the
vision encoder is a small :class:`~generativeaikit.multimodal.ViT` trained on shape attributes and
the language model is a :class:`generativeaikit.neural.TinyGPT` trained on captions alone, so on
its own it can only guess which shape it is describing.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.multimodal.core.base import FloatArray, ImageText, IntArray
from generativeaikit.multimodal.systems.pairs import BOS, CAPTION_WORDS, decode_captions
from generativeaikit.multimodal.systems.vit import ViT
from generativeaikit.multimodal.utils.lm import freeze, greedy, lm_forward, trainable

__all__ = [
    "BLIP2",
    "LLaVA",
    "CaptionBridge",
    "CrossAttention",
    "Flamingo",
    "GatedCrossAttention",
    "caption_lm",
    "keywords",
    "text_only_captions",
    "train_bridge",
]


def keywords(tokens: IntArray, seed: int = 0) -> IntArray:
    """``(n, 5)`` the size, colour, shape and two position words of each caption, shuffled.

    Examples
    --------
    >>> from generativeaikit.multimodal import CAPTION_WORDS, encode_captions
    >>> ids = keywords(encode_captions(["a small red circle in the top left"]))
    >>> sorted(CAPTION_WORDS[i] for i in ids[0])
    ['circle', 'left', 'red', 'small', 'top']
    """
    t = _validation.array(tokens, "tokens", ndim=2, kind="iu")
    words = t[:, [2, 3, 4, 7, 8]]
    order = np.argsort(np.random.default_rng(seed).random(words.shape), axis=1)
    return np.take_along_axis(words, order, axis=1)


def caption_lm(
    data: ImageText,
    d_model: int = 32,
    n_layers: int = 1,
    steps: int = 300,
    lr: float = 3e-3,
    seed: int = 0,
) -> nn.TinyGPT:
    """A :class:`generativeaikit.neural.TinyGPT` trained on text alone: captions after their
    keywords.

    Each training caption follows its five content words in random order as a prefix
    with no position embeddings (see :func:`~generativeaikit.multimodal.utils.lm.lm_forward`), and
    one batch in four has no prefix. This stands in for the general skill a pretrained
    LM brings to a bridge, copying from its context; it never sees an image.
    """
    lm = nn.TinyGPT(len(CAPTION_WORDS), d_model, n_layers, 2, 16, seed=seed)
    ids = data.tokens

    def loss_fn(m: nn.Module, b: tuple[IntArray, bool]) -> nn.Tensor:
        rows, with_prefix = b
        pre = lm.tok(keywords(ids[rows], int(rows[0]))) if with_prefix else None
        return nn.cross_entropy(lm_forward(lm, ids[rows, :-1], pre), ids[rows, 1:])

    opt = nn.Adam(lm.parameters(), lr=lr)
    nn.train(
        lm,
        lambda r: (r.integers(0, len(ids), 64), bool(r.random() < 0.75)),
        loss_fn,
        opt,
        steps,
        seed,
        log_every=steps,
    )
    return lm


def text_only_captions(lm: nn.TinyGPT, n: int) -> tuple[str, ...]:
    """``n`` greedy captions of the language model with no image to look at."""
    ids = greedy(lm, np.full((n, 1), BOS), 9)
    return decode_captions(ids)


class CrossAttention(nn.Module):
    """Single-head attention from ``(B, T, d)`` queries to ``(B, S, d_kv)`` keys and values.

    Parameters
    ----------
    d : int
        Width of the queries.
    d_kv : int
        Width of the keys and values.
    rng : numpy.random.Generator
        Source of the initial weights.
    """

    def __init__(self, d: int, d_kv: int, rng: np.random.Generator) -> None:
        super().__init__()
        self.q = nn.Linear(d, d, rng=rng)
        self.k = nn.Linear(d_kv, d, rng=rng)
        self.v = nn.Linear(d_kv, d, rng=rng)
        self.out = nn.Linear(d, d, rng=rng)
        self.weights: FloatArray = np.zeros((0, 0, 0))

    def forward(self, x: nn.Tensor, memory: nn.Tensor) -> nn.Tensor:
        """Attend from ``x`` to ``memory``; ``self.weights`` keeps the ``(B, T, S)`` map."""
        q, k = self.q(x), self.k(memory)
        scores = (q @ k.transpose(0, 2, 1)) * (1.0 / np.sqrt(q.shape[-1]))
        self.weights = nn.softmax(scores, axis=-1).data
        out: nn.Tensor = self.out(nn.scaled_dot_product_attention(q, k, self.v(memory)))
        return out


class GatedCrossAttention(nn.Module):
    """Flamingo's ``x + tanh(alpha) * xattn(LN(x), image)`` with ``alpha = 0`` at the start.

    Parameters
    ----------
    d : int
        Width of the queries.
    d_kv : int
        Width of the keys and values.
    rng : numpy.random.Generator
        Source of the initial weights.
    """

    def __init__(self, d: int, d_kv: int, rng: np.random.Generator) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.attn = CrossAttention(d, d_kv, rng)
        self.alpha = nn.Tensor(np.zeros(1), requires_grad=True)

    def forward(self, x: nn.Tensor, memory: nn.Tensor) -> nn.Tensor:
        """The gated residual update of ``x``."""
        update: nn.Tensor = self.attn(self.ln(x), memory)
        return x + nn.tanh(self.alpha) * update


class CaptionBridge(nn.Module):
    """A frozen ViT and a frozen caption LM joined by a trainable bridge.

    Subclasses define :meth:`prefix` (soft tokens before the words) or :meth:`hook`
    (a change to the residual stream before each LM block).
    """

    def __init__(self, vit: ViT, lm: nn.TinyGPT) -> None:
        super().__init__()
        self.vit: ViT = freeze(vit)
        self.lm: nn.TinyGPT = freeze(lm)
        self.d_vision = vit.ln.gain.shape[0]
        self.d_lm = lm.config.d_model

    def features(self, images: FloatArray) -> nn.Tensor:
        """``(B, 1 + P, d_vision)`` frozen ViT tokens, with no tape back into the ViT."""
        with nn.no_grad():
            return nn.Tensor(self.vit.tokens(images).data)

    def prefix(self, memory: nn.Tensor) -> nn.Tensor | None:
        """Soft prefix tokens ``(B, P, d_lm)``; ``None`` for no prefix."""
        return None

    def hook(self, memory: nn.Tensor, i: int, x: nn.Tensor) -> nn.Tensor:
        """The residual stream entering LM block ``i``; unchanged by default."""
        return x

    def forward(self, images: FloatArray, ids: IntArray) -> nn.Tensor:
        """``(B, T, vocab)`` next-word logits at the word positions of ``ids``."""
        memory = self.features(images)
        hook = lambda i, x: self.hook(memory, i, x)  # noqa: E731
        return lm_forward(self.lm, ids, self.prefix(memory), hook)

    def loss(self, images: FloatArray, tokens: IntArray) -> nn.Tensor:
        """Teacher-forced caption cross-entropy."""
        return nn.cross_entropy(self(images, tokens[:, :-1]), tokens[:, 1:])

    def caption(self, images: FloatArray) -> tuple[str, ...]:
        """Greedy captions of ``images``."""
        start = np.full((len(images), 1), BOS)
        return decode_captions(greedy(lambda ids: self(images, ids), start, 9))


class LLaVA(CaptionBridge):
    """Every ViT token mapped by one linear layer into a word-embedding-sized prefix.

    References
    ----------
    Liu, H., Li, C., Wu, Q. and Lee, Y. J. (2023). Visual instruction tuning. NeurIPS
    (arXiv 2304.08485).

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit.multimodal import ViT, image_text
    >>> d = image_text(2, seed=0)
    >>> m = LLaVA(ViT(d_model=8, n_layers=1), nn.TinyGPT(22, 8, 1, 2, 16))
    >>> m(d.images, d.tokens[:, :-1]).shape
    (2, 9, 22)
    """

    def __init__(self, vit: ViT, lm: nn.TinyGPT, seed: int = 0) -> None:
        super().__init__(vit, lm)
        self.project = nn.Linear(self.d_vision, self.d_lm, rng=np.random.default_rng(seed))

    def prefix(self, memory: nn.Tensor) -> nn.Tensor:
        """``(B, 1 + P, d_lm)`` projected ViT tokens."""
        out: nn.Tensor = self.project(memory)
        return out


class BLIP2(CaptionBridge):
    """A Q-Former: learned queries cross-attend to the ViT and become a short prefix.

    Only ``n_queries`` tokens reach the LM, however many patches the image has.

    References
    ----------
    Li, J., Li, D., Savarese, S. and Hoi, S. (2023). BLIP-2: bootstrapping language-image
    pre-training with frozen image encoders and large language models. ICML
    (arXiv 2301.12597).

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit.multimodal import ViT, image_text
    >>> m = BLIP2(ViT(d_model=8, n_layers=1), nn.TinyGPT(22, 8, 1, 2, 16), n_queries=2)
    >>> m.prefix(m.features(image_text(3, seed=0).images)).shape
    (3, 2, 8)
    """

    def __init__(
        self, vit: ViT, lm: nn.TinyGPT, n_queries: int = 2, d_query: int = 16, seed: int = 0
    ) -> None:
        super().__init__(vit, lm)
        _validation.integer(n_queries, "n_queries", 1)
        rng = np.random.default_rng(seed)
        self.queries = nn.Tensor(nn.init_normal((1, n_queries, d_query), rng, 1.0), True)
        self.attn = CrossAttention(d_query, self.d_vision, rng)
        self.ln = nn.LayerNorm(d_query)
        self.mlp = nn.MLP([d_query, 2 * d_query, d_query], rng=rng)
        self.project = nn.Linear(d_query, self.d_lm, rng=rng)

    def prefix(self, memory: nn.Tensor) -> nn.Tensor:
        """``(B, n_queries, d_lm)`` query outputs."""
        q = nn.Tensor(np.ones((memory.shape[0], 1, 1))) * self.queries
        q = q + self.attn(q, memory)
        q = q + self.mlp(self.ln(q))
        out: nn.Tensor = self.project(q)
        return out


class Flamingo(CaptionBridge):
    """Tanh-gated cross-attention layers inserted before every frozen LM block.

    The gates start at zero, so before training the model is exactly the frozen LM.

    References
    ----------
    Alayrac, J.-B. et al. (2022). Flamingo: a visual language model for few-shot
    learning. NeurIPS (arXiv 2204.14198).

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit.multimodal import ViT
    >>> len(Flamingo(ViT(d_model=8, n_layers=1), nn.TinyGPT(22, 8, 2, 2, 16)).gates)
    2
    """

    def __init__(self, vit: ViT, lm: nn.TinyGPT, seed: int = 0) -> None:
        super().__init__(vit, lm)
        rng = np.random.default_rng(seed)
        self.gates = [GatedCrossAttention(self.d_lm, self.d_vision, rng) for _ in lm.blocks]

    def hook(self, memory: nn.Tensor, i: int, x: nn.Tensor) -> nn.Tensor:
        """Apply gated cross-attention layer ``i``."""
        out: nn.Tensor = self.gates[i](x, memory)
        return out


def train_bridge(
    bridge: CaptionBridge,
    data: ImageText,
    steps: int = 300,
    batch: int = 32,
    lr: float = 3e-3,
    seed: int = 0,
) -> nn.TrainResult:
    """Train only the bridge parameters on the caption loss of ``data``."""

    def loss_fn(m: nn.Module, b: IntArray) -> nn.Tensor:
        return bridge.loss(data.images[b], data.tokens[b])

    opt = nn.Adam(trainable(bridge), lr=lr)
    n = len(data.captions)
    return nn.train(
        bridge, lambda r: r.integers(0, n, batch), loss_fn, opt, steps, seed, log_every=steps
    )
