"""Joint image-text embeddings: DeViSE, CLIP and SigLIP.

DeViSE (Frome et al., 2013) maps images into a fixed space of word vectors with a hinge
rank loss. CLIP (Radford et al., 2021) trains an image and a text encoder together with
a symmetric softmax (InfoNCE) loss over a batch; SigLIP (Zhai et al., 2023) replaces it
with an independent sigmoid loss on every image-text pair. All three can name a
(colour, shape) combination never seen in training, because the text side composes it
from words that were.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import datasets as ds
from generativeaikit import neural as nn
from generativeaikit.multimodal.core.base import BoolArray, FloatArray, ImageText, IntArray
from generativeaikit.multimodal.systems.pairs import (
    BOS,
    CAPTION_WORDS,
    EOS,
    PAD,
    caption_of,
    encode_captions,
)

__all__ = [
    "BagOfWords",
    "DeViSE",
    "DualEncoder",
    "ImageEncoder",
    "candidate_tokens",
    "clip_loss",
    "devise_loss",
    "label_vectors",
    "normalize",
    "retrieval_accuracy",
    "siglip_loss",
    "train_dual_encoder",
]


def _rng(seed: int) -> np.random.Generator:
    _validation.seed(seed)
    return np.random.default_rng(seed)


def normalize(x: nn.Tensor) -> nn.Tensor:
    """Scale each row of ``(B, d)`` to unit length.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> normalize(nn.Tensor(np.array([[3.0, 4.0]]))).data
    array([[0.6, 0.8]])
    """
    return x / nn.pow(nn.sum(x * x, axis=-1, keepdims=True) + 1e-12, 0.5)


class ImageEncoder(nn.Module):
    """A two-layer ReLU MLP from flattened pixels to a ``dim``-dimensional embedding.

    Examples
    --------
    >>> import numpy as np
    >>> ImageEncoder(12, 8, 4)(np.zeros((2, 12))).shape
    (2, 4)
    """

    def __init__(self, in_dim: int, hidden: int, dim: int, seed: int = 0) -> None:
        super().__init__()
        self.net = nn.MLP([in_dim, hidden, dim], rng=_rng(seed))

    def forward(self, pixels: FloatArray) -> nn.Tensor:
        """``(B, dim)`` embeddings of ``(B, in_dim)`` pixels."""
        out: nn.Tensor = self.net(nn.Tensor(np.asarray(pixels, dtype=np.float64)))
        return out


class BagOfWords(nn.Module):
    """A text encoder: the mean word embedding of a caption, then a linear map.

    Special tokens (``<pad>``, ``<bos>``, ``<eos>``) are left out of the mean.

    Examples
    --------
    >>> import numpy as np
    >>> BagOfWords(8, 4)(np.array([[1, 3, 4, 2]])).shape
    (1, 4)
    """

    def __init__(self, hidden: int, dim: int, seed: int = 0) -> None:
        super().__init__()
        rng = _rng(seed)
        self.embed = nn.Embedding(len(CAPTION_WORDS), hidden, rng=rng, std=1.0)
        self.proj = nn.Linear(hidden, dim, rng=rng)

    def forward(self, tokens: IntArray) -> nn.Tensor:
        """``(B, dim)`` embeddings of ``(B, T)`` caption ids."""
        ids = _validation.array(tokens, "tokens", ndim=2, kind="iu")
        keep = ~np.isin(ids, (PAD, BOS, EOS))
        w = keep / np.maximum(keep.sum(axis=1, keepdims=True), 1)
        pooled = nn.sum(self.embed(ids) * nn.Tensor(w[:, :, None]), axis=1)
        out: nn.Tensor = self.proj(pooled)
        return out


def clip_loss(images: nn.Tensor, texts: nn.Tensor, scale: nn.Tensor | float) -> nn.Tensor:
    """The symmetric InfoNCE loss of CLIP on unit-norm ``(B, d)`` embeddings.

    Row ``i`` of ``images`` matches row ``i`` of ``texts``; the logits are
    ``scale * images @ texts.T`` and the loss averages the image-to-text and text-to-image
    cross-entropies. With equal logits it is :math:`\\log B`.

    References
    ----------
    Radford, A. et al. (2021). Learning transferable visual models from natural language
    supervision. ICML. (Following van den Oord et al., 2018, InfoNCE.)

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> x = nn.Tensor(np.ones((4, 2)) / np.sqrt(2))
    >>> bool(abs(clip_loss(x, x, 1.0).item() - np.log(4)) < 1e-12)
    True
    """
    logits = (images @ texts.transpose()) * scale
    target = np.arange(images.shape[0])
    return (nn.cross_entropy(logits, target) + nn.cross_entropy(logits.transpose(), target)) * 0.5


def siglip_loss(
    images: nn.Tensor, texts: nn.Tensor, scale: nn.Tensor | float, bias: nn.Tensor | float
) -> nn.Tensor:
    """The pairwise sigmoid loss of SigLIP on unit-norm ``(B, d)`` embeddings.

    .. math::

       L = -\\frac{1}{B} \\sum_{i,j} \\log \\sigma\\big(z_{ij}(t\\, x_i \\cdot y_j + b)\\big),

    with :math:`z_{ij} = 1` on the diagonal and :math:`-1` elsewhere. Every pair is an
    independent binary problem, so no softmax normalises over the batch.

    References
    ----------
    Zhai, X., Mustafa, B., Kolesnikov, A. and Beyer, L. (2023). Sigmoid loss for language
    image pre-training. ICCV.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> x = nn.Tensor(np.eye(2))
    >>> bool(abs(siglip_loss(x, x, 0.0, 0.0).item() - 2 * np.log(2)) < 1e-12)
    True
    """
    B = images.shape[0]
    z = 2.0 * np.eye(B) - 1.0
    u = ((images @ texts.transpose()) * scale + bias) * nn.Tensor(z)
    # -log sigmoid(u) = log(1 + exp(-u)), computed stably as a logsumexp
    zero = nn.Tensor(np.zeros((B, B)))
    nll = nn.logsumexp(nn.stack([zero, -u], axis=0), axis=0)
    return nn.sum(nll) / B


class DualEncoder(nn.Module):
    """An image encoder, a text encoder and the learnable logit scale (and bias).

    Parameters
    ----------
    in_dim
        Flattened image size.
    dim
        Shared embedding width.
    hidden
        Width of both encoders' hidden layer.
    scale, bias
        Initial logit scale and bias: CLIP starts at :math:`1/0.07` and ignores the bias,
        SigLIP at :math:`t = 10, b = -10`.
    seed
        Initialization seed.

    Examples
    --------
    >>> from generativeaikit.multimodal import image_text
    >>> d = image_text(8, seed=0)
    >>> m = DualEncoder(192, 8)
    >>> bool(np.isfinite(m.loss(d.pixels, d.tokens, "siglip").item()))
    True
    """

    def __init__(
        self,
        in_dim: int,
        dim: int,
        hidden: int = 64,
        scale: float = 1 / 0.07,
        bias: float = -10.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        _validation.positive(scale, "scale")
        self.image = ImageEncoder(in_dim, hidden, dim, seed)
        self.text = BagOfWords(hidden, dim, seed + 1)
        self.log_scale = nn.Tensor(np.array(np.log(scale)), requires_grad=True)
        self.bias = nn.Tensor(np.array(float(bias)), requires_grad=True)

    def embed_images(self, pixels: FloatArray) -> nn.Tensor:
        """Unit-norm image embeddings."""
        return normalize(self.image(pixels))

    def embed_texts(self, tokens: IntArray) -> nn.Tensor:
        """Unit-norm caption embeddings."""
        return normalize(self.text(tokens))

    def loss(self, pixels: FloatArray, tokens: IntArray, kind: str = "clip") -> nn.Tensor:
        """The ``"clip"`` or ``"siglip"`` loss of a batch of matching pairs.

        Raises
        ------
        ValueError
            Unknown ``kind``.
        """
        if kind not in ("clip", "siglip"):
            raise ValueError(f'kind must be "clip" or "siglip", not {kind!r}')
        x, y = self.embed_images(pixels), self.embed_texts(tokens)
        scale = nn.exp(self.log_scale)
        if kind == "clip":
            return clip_loss(x, y, scale)
        return siglip_loss(x, y, scale, self.bias)


def train_dual_encoder(
    model: DualEncoder,
    data: ImageText,
    kind: str = "clip",
    steps: int = 300,
    batch: int = 32,
    lr: float = 3e-3,
    seed: int = 0,
) -> nn.TrainResult:
    """Train on the ``data.train`` pairs with Adam, sampling batches of distinct captions.

    Examples
    --------
    >>> from generativeaikit.multimodal import image_text
    >>> d = image_text(64, seed=0)
    >>> r = train_dual_encoder(DualEncoder(192, 8, hidden=16), d, steps=3, batch=8)
    >>> len(r.losses)
    3
    """
    _validation.integer(batch, "batch", 2)
    idx = np.flatnonzero(data.train)
    pixels, tokens = data.pixels, data.tokens

    def sample(rng: np.random.Generator) -> IntArray:
        # distinct captions, so the diagonal holds the only positives
        order = rng.permutation(idx)
        _, first = np.unique(tokens[order], axis=0, return_index=True)
        picked = order[np.sort(first)][:batch]
        return np.asarray(picked, dtype=np.int64)

    def loss_fn(m: nn.Module, b: IntArray) -> nn.Tensor:
        assert isinstance(m, DualEncoder)
        return m.loss(pixels[b], tokens[b], kind)

    opt = nn.Adam(model.parameters(), lr=lr)
    return nn.train(model, sample, loss_fn, opt, steps, seed=seed, log_every=max(steps, 1))


def candidate_tokens(data: ImageText) -> IntArray:
    """``(n, 24, 10)`` caption ids of every (colour, shape) for each image's size and position.

    Candidate ``c * 4 + s`` has colour ``c`` and shape ``s``, so the right answer is
    ``data.combination``.

    Examples
    --------
    >>> from generativeaikit.multimodal import image_text
    >>> d = image_text(3, seed=0)
    >>> c = candidate_tokens(d)
    >>> bool((c[np.arange(3), d.combination] == d.tokens).all())
    True
    """
    k, s = len(ds.COLOURS), len(ds.SHAPES)
    texts = [
        caption_of(data, i, c, h)
        for i in range(len(data.captions))
        for c in range(k)
        for h in range(s)
    ]
    return encode_captions(texts).reshape(len(data.captions), k * s, -1)


def retrieval_accuracy(model: DualEncoder, data: ImageText, mask: BoolArray | None = None) -> float:
    """Fraction of images whose best-scoring candidate caption is their own.

    Each image ranks the 24 captions of :func:`candidate_tokens` (chance is 1/24); ``mask``
    restricts the score to some images, for example ``~data.train``.

    Examples
    --------
    >>> from generativeaikit.multimodal import image_text
    >>> d = image_text(10, seed=0)
    >>> 0.0 <= retrieval_accuracy(DualEncoder(192, 8, hidden=16), d) <= 1.0
    True
    """
    sel = np.ones(len(data.captions), bool) if mask is None else np.asarray(mask, bool)
    cand = candidate_tokens(data)[sel]
    with nn.no_grad():
        x = model.embed_images(data.pixels[sel]).data
        n, m, T = cand.shape
        y = model.embed_texts(cand.reshape(n * m, T)).data.reshape(n, m, -1)
    best = np.argmax(np.einsum("nd,nmd->nm", x, y), axis=1)
    return float(np.mean(best == data.combination[sel]))


def label_vectors(word_vectors: FloatArray) -> FloatArray:
    """``(24, d)`` unit label vectors ``v(colour) + v(shape)`` from ``(10, d)`` word vectors.

    Rows of ``word_vectors`` are the six colours then the four shapes, in the order of
    ``COLOURS`` and ``SHAPES``; label ``c * 4 + s`` is colour ``c`` with shape ``s``.

    Raises
    ------
    ValueError
        ``word_vectors`` does not have 10 rows.

    Examples
    --------
    >>> label_vectors(np.eye(10)).shape
    (24, 10)
    """
    W = _validation.array(word_vectors, "word_vectors", ndim=2, kind="fiu")
    k, s = len(ds.COLOURS), len(ds.SHAPES)
    if W.shape[0] != k + s:
        raise ValueError(f"word_vectors needs {k + s} rows")
    L = (W[:k, None, :] + W[None, k:, :]).reshape(k * s, -1)
    return np.asarray(L / np.linalg.norm(L, axis=1, keepdims=True), dtype=np.float64)


def devise_loss(
    projected: nn.Tensor, labels: FloatArray, targets: IntArray, margin: float = 0.1
) -> nn.Tensor:
    """The hinge rank loss of DeViSE, averaged over the batch.

    .. math::

       L = \\sum_{j \\ne y} \\max\\big(0,\\; m - t_y^\\top M v + t_j^\\top M v\\big),

    where :math:`M v` is the projected image and :math:`t_j` the label vectors.
    ``labels`` is a fixed ``(L, d)`` array (no gradient), as in the paper.

    References
    ----------
    Frome, A. et al. (2013). DeViSE: a deep visual-semantic embedding model. NeurIPS.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> v = nn.Tensor(np.array([[1.0, 0.0]]))
    >>> devise_loss(v, np.eye(2), np.array([0]), margin=0.5).item()
    0.0
    """
    _validation.positive(margin, "margin")
    t = np.asarray(targets, dtype=np.int64)
    scores = projected @ nn.Tensor(np.asarray(labels, dtype=np.float64).T)
    right = nn.getitem(scores, (np.arange(len(t)), t)).reshape(-1, 1)
    others = 1.0 - np.eye(labels.shape[0])[t]
    hinge = nn.relu(scores - right + margin) * nn.Tensor(others)
    return nn.sum(hinge) / len(t)


class DeViSE(nn.Module):
    """An image MLP and a linear projection into fixed label-vector space.

    Examples
    --------
    >>> m = DeViSE(12, 8, 4)
    >>> m.scores(np.zeros((2, 12)), np.eye(4)).shape
    (2, 4)
    """

    def __init__(self, in_dim: int, hidden: int, dim: int, seed: int = 0) -> None:
        super().__init__()
        rng = _rng(seed)
        self.visual = nn.MLP([in_dim, hidden, hidden], rng=rng)
        self.project = nn.Linear(hidden, dim, rng=rng)

    def forward(self, pixels: FloatArray) -> nn.Tensor:
        """``(B, dim)`` projected images :math:`M v`."""
        h = nn.relu(self.visual(nn.Tensor(np.asarray(pixels, dtype=np.float64))))
        out: nn.Tensor = self.project(h)
        return out

    def scores(self, pixels: FloatArray, labels: FloatArray) -> FloatArray:
        """``(B, L)`` similarities :math:`t_j^\\top M v` to every label vector."""
        with nn.no_grad():
            return np.asarray(self(pixels).data @ np.asarray(labels).T, dtype=np.float64)
