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

    Parameters
    ----------
    x : Tensor
        ``(B, d)`` vectors.

    Returns
    -------
    Tensor
        ``(B, d)`` unit vectors; a zero row stays zero.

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

    Parameters
    ----------
    in_dim : int
        Flattened image size, ``H * W * 3``.
    hidden : int
        Width of the hidden layer.
    dim : int
        Width of the embedding.
    seed : int, default 0
        Seed of the initial weights.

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
        """Embed a batch of flattened images.

        Parameters
        ----------
        pixels : numpy.ndarray
            ``(B, in_dim)`` pixels.

        Returns
        -------
        Tensor
            ``(B, dim)`` embeddings, not normalized.
        """
        out: nn.Tensor = self.net(nn.Tensor(np.asarray(pixels, dtype=np.float64)))
        return out


class BagOfWords(nn.Module):
    """A text encoder: the mean word embedding of a caption, then a linear map.

    Special tokens (``<pad>``, ``<bos>``, ``<eos>``) are left out of the mean.

    Parameters
    ----------
    hidden : int
        Width of the word embeddings.
    dim : int
        Width of the caption embedding.
    seed : int, default 0
        Seed of the initial weights.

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
        """Embed a batch of captions.

        Parameters
        ----------
        tokens : numpy.ndarray
            ``(B, T)`` caption ids.

        Returns
        -------
        Tensor
            ``(B, dim)`` embeddings, not normalized. Word order has no effect on them.
        """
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

    Parameters
    ----------
    images : Tensor
        ``(B, d)`` unit-norm image embeddings.
    texts : Tensor
        ``(B, d)`` unit-norm text embeddings, matching ``images`` row by row.
    scale : Tensor or float
        Multiplier of the cosine similarities, an inverse temperature.

    Returns
    -------
    Tensor
        The scalar loss, in nats.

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

    Parameters
    ----------
    images : Tensor
        ``(B, d)`` unit-norm image embeddings.
    texts : Tensor
        ``(B, d)`` unit-norm text embeddings, matching ``images`` row by row.
    scale : Tensor or float
        Multiplier :math:`t` of the cosine similarities.
    bias : Tensor or float
        Offset :math:`b` of every logit. A negative one offsets the many negative pairs.

    Returns
    -------
    Tensor
        The scalar loss, in nats: summed over all pairs and divided by ``B``.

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
    in_dim : int
        Flattened image size, ``H * W * 3``.
    dim : int
        Width of the shared embedding.
    hidden : int, default 64
        Width of both encoders' hidden layer.
    scale : float, optional
        Initial logit scale, positive. The default is CLIP's :math:`1/0.07`; SigLIP starts
        at 10.
    bias : float, default -10.0
        Initial logit bias, SigLIP's value. The CLIP loss ignores it.
    seed : int, default 0
        Seed of the initial weights.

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
        """Embed images in the shared space.

        Parameters
        ----------
        pixels : numpy.ndarray
            ``(B, in_dim)`` flattened images.

        Returns
        -------
        Tensor
            ``(B, dim)`` unit vectors.
        """
        return normalize(self.image(pixels))

    def embed_texts(self, tokens: IntArray) -> nn.Tensor:
        """Embed captions in the shared space.

        Parameters
        ----------
        tokens : numpy.ndarray
            ``(B, T)`` caption ids.

        Returns
        -------
        Tensor
            ``(B, dim)`` unit vectors.
        """
        return normalize(self.text(tokens))

    def loss(self, pixels: FloatArray, tokens: IntArray, kind: str = "clip") -> nn.Tensor:
        """Contrastive loss of a batch of matching pairs.

        Parameters
        ----------
        pixels : numpy.ndarray
            ``(B, in_dim)`` flattened images.
        tokens : numpy.ndarray
            ``(B, T)`` caption ids, matching ``pixels`` row by row.
        kind : {'clip', 'siglip'}, default 'clip'
            Which loss: :func:`clip_loss` or :func:`siglip_loss`.

        Returns
        -------
        Tensor
            The scalar loss.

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
    """Train a dual encoder on the ``data.train`` pairs with Adam.

    The captions within a batch are all different, so each image has exactly one positive.

    Parameters
    ----------
    model : generativeaikit.multimodal.systems.contrastive.DualEncoder
        The model to train, in place.
    data : ImageText
        The pairs. Rows outside the ``train`` mask are never used.
    kind : {'clip', 'siglip'}, default 'clip'
        Which loss to minimize.
    steps : int, default 300
        Adam steps.
    batch : int, default 32
        Pairs per step, at least 2. Batches are smaller when the data has fewer distinct
        captions.
    lr : float, default 0.003
        Learning rate.
    seed : int, default 0
        Seed of the batches.

    Returns
    -------
    TrainResult
        The record of the run.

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
    """Captions naming every colour and shape, at each image's own size and position.

    Candidate ``c * 4 + s`` has colour ``c`` and shape ``s``, so the right answer is
    ``data.combination``.

    Parameters
    ----------
    data : ImageText
        The images to write candidates for.

    Returns
    -------
    numpy.ndarray
        ``(n, 24, 10)`` caption ids.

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

    Each image ranks the 24 captions of :func:`candidate_tokens`, so chance is 1/24.

    Parameters
    ----------
    model : generativeaikit.multimodal.systems.contrastive.DualEncoder
        The model to score.
    data : ImageText
        The images.
    mask : numpy.ndarray, optional
        ``(n,)`` booleans choosing the images to score, for example ``~data.train``; all by
        default.

    Returns
    -------
    float
        Accuracy between 0 and 1.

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
    """Unit label vectors ``v(colour) + v(shape)`` built from word vectors.

    Parameters
    ----------
    word_vectors : numpy.ndarray
        ``(10, d)`` vectors of the six colours then the four shapes, in the order of
        ``COLOURS`` and ``SHAPES``.

    Returns
    -------
    numpy.ndarray
        ``(24, d)`` unit vectors; row ``c * 4 + s`` is colour ``c`` with shape ``s``.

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

    Parameters
    ----------
    projected : Tensor
        ``(B, d)`` projected images :math:`M v`.
    labels : numpy.ndarray
        ``(L, d)`` label vectors :math:`t_j`.
    targets : numpy.ndarray
        ``(B,)`` index of each image's true label.
    margin : float, default 0.1
        Margin :math:`m` by which the true label must win, positive.

    Returns
    -------
    Tensor
        The scalar loss.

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

    Parameters
    ----------
    in_dim : int
        Flattened image size, ``H * W * 3``.
    hidden : int
        Width of the image MLP.
    dim : int
        Width of the label vectors.
    seed : int, default 0
        Seed of the initial weights.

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
        """Project images into the label-vector space.

        Parameters
        ----------
        pixels : numpy.ndarray
            ``(B, in_dim)`` flattened images.

        Returns
        -------
        Tensor
            ``(B, dim)`` projected images :math:`M v`, not normalized.
        """
        h = nn.relu(self.visual(nn.Tensor(np.asarray(pixels, dtype=np.float64))))
        out: nn.Tensor = self.project(h)
        return out

    def scores(self, pixels: FloatArray, labels: FloatArray) -> FloatArray:
        """Similarity :math:`t_j^\\top M v` of each image to every label vector.

        The labels need not have been seen in training, which is what makes zero-shot
        prediction possible.

        Parameters
        ----------
        pixels : numpy.ndarray
            ``(B, in_dim)`` flattened images.
        labels : numpy.ndarray
            ``(L, dim)`` label vectors.

        Returns
        -------
        numpy.ndarray
            ``(B, L)`` similarities; the largest in a row is the predicted label.
        """
        with nn.no_grad():
            return np.asarray(self(pixels).data @ np.asarray(labels).T, dtype=np.float64)
