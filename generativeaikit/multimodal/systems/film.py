"""FiLM: a question modulates every feature map of a CNN by a scale and a shift (Perez et
al., 2018), on yes/no questions about shape images."""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import datasets as ds
from generativeaikit import neural as nn
from generativeaikit.multimodal.core.base import FloatArray, ImageText, IntArray, Questions
from generativeaikit.multimodal.systems.pairs import CAPTION_WORDS, PAD, POSITIONS, SIZES

__all__ = ["CONDITIONINGS", "FiLMNet", "film", "make_questions", "train_vqa", "vqa_accuracy"]

CONDITIONINGS: tuple[str, ...] = ("film", "concat", "none")
"""How :class:`FiLMNet` uses the question: modulate every layer, join it to the pooled
features, or ignore it (the question-blind baseline)."""


def _ids(text: str) -> list[int]:
    words = [CAPTION_WORDS.index(w) for w in text.split()]
    return words + [PAD] * (2 - len(words))


_VALUES: tuple[tuple[str, ...], ...] = (ds.SHAPES, ds.COLOURS, SIZES, POSITIONS)


def make_questions(data: ImageText, per_image: int = 1, seed: int = 0) -> Questions:
    """Balanced yes/no questions about images, of the form "is it ``value``?".

    Each asks about a random attribute. Half ask the true value and the rest a different
    value of the same attribute, so a question-blind model is at chance.

    Parameters
    ----------
    data : ImageText
        The images to ask about.
    per_image : int, default 1
        Questions per image.
    seed : int, default 0
        Seed of the attributes and values asked.

    Returns
    -------
    Questions
        ``n * per_image`` questions, those about one image next to each other.

    Examples
    --------
    >>> from generativeaikit.multimodal import image_text
    >>> q = make_questions(image_text(400, seed=0))
    >>> q.tokens.shape, bool(abs(q.answer.mean() - 0.5) < 0.1)
    ((400, 2), True)
    """
    _validation.integer(per_image, "per_image", 1)
    rng = np.random.default_rng(seed)
    image = np.repeat(np.arange(len(data.captions), dtype=np.int64), per_image)
    n = len(image)
    truth = np.stack([data.shape, data.colour, data.size, data.position], axis=1)[image]
    kind = rng.integers(0, 4, n)
    answer = rng.integers(0, 2, n)
    tokens = np.empty((n, 2), dtype=np.int64)
    for i in range(n):
        values = _VALUES[kind[i]]
        true = int(truth[i, kind[i]])
        v = true if answer[i] else int(rng.choice([j for j in range(len(values)) if j != true]))
        tokens[i] = _ids(values[v])
    return Questions(image, tokens, kind.astype(np.int64), answer)


def film(x: nn.Tensor, gamma: nn.Tensor, beta: nn.Tensor) -> nn.Tensor:
    """Feature-wise linear modulation :math:`\\gamma_{b,c}\\, x_{b,c,h,w} + \\beta_{b,c}`.

    Parameters
    ----------
    x : Tensor
        ``(B, C, H, W)`` feature maps.
    gamma : Tensor
        ``(B, C)`` scales, one per example and channel.
    beta : Tensor
        ``(B, C)`` shifts, one per example and channel.

    Returns
    -------
    Tensor
        ``(B, C, H, W)`` modulated maps.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> x = nn.Tensor(np.arange(8.0).reshape(1, 2, 2, 2))
    >>> one, zero = nn.Tensor(np.ones((1, 2))), nn.Tensor(np.zeros((1, 2)))
    >>> bool(np.array_equal(film(x, one, zero).data, x.data))
    True
    """
    B, C = gamma.shape
    return x * nn.reshape(gamma, (B, C, 1, 1)) + nn.reshape(beta, (B, C, 1, 1))


class FiLMNet(nn.Module):
    """A GRU question encoder and a two-layer CNN with coordinate channels.

    With ``conditioning="film"`` the question predicts :math:`(\\gamma, \\beta)` for each
    conv layer, :math:`\\gamma = 1 + \\Delta\\gamma`, so the untrained net starts close to
    an unmodulated CNN. Features are max-pooled and classified yes/no.

    Parameters
    ----------
    channels : int, default 16
        Channels of both convolutions.
    hidden : int, default 16
        Width of the question encoder.
    conditioning : {'film', 'concat', 'none'}, default 'film'
        How the question is used: to modulate both layers, joined to the pooled features, or
        ignored.
    seed : int, default 0
        Seed of the initial weights.

    Raises
    ------
    ValueError
        Unknown ``conditioning``.

    References
    ----------
    Perez, E., Strub, F., de Vries, H., Dumoulin, V. and Courville, A. (2018). FiLM:
    visual reasoning with a general conditioning layer. AAAI 2018 (arXiv 1709.07871).

    Examples
    --------
    >>> from generativeaikit.multimodal import image_text
    >>> d = image_text(2, seed=0)
    >>> FiLMNet(channels=4)(d.images, make_questions(d).tokens).shape
    (2, 2)
    """

    def __init__(
        self, channels: int = 16, hidden: int = 16, conditioning: str = "film", seed: int = 0
    ) -> None:
        super().__init__()
        if conditioning not in CONDITIONINGS:
            raise ValueError(f"conditioning must be one of {CONDITIONINGS}, not {conditioning!r}")
        _validation.seed(seed)
        rng = np.random.default_rng(seed)
        self.conditioning = conditioning
        self.channels = channels
        self.embed = nn.Embedding(len(CAPTION_WORDS), hidden, rng=rng, std=1.0)
        self.gru = nn.GRUCell(hidden, hidden, rng=rng)
        self.conv1 = nn.Conv2d(5, channels, 3, padding=1, rng=rng)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, rng=rng)
        self.films = [nn.Linear(hidden, 2 * channels, rng=rng) for _ in range(2)]
        extra = hidden if conditioning == "concat" else 0
        self.mlp = nn.Linear(channels + extra, channels, rng=rng)
        self.head = nn.Linear(channels, 2, rng=rng)

    def encode_question(self, tokens: IntArray) -> nn.Tensor:
        """Summary of a question: the last state of the GRU that reads its words.

        Parameters
        ----------
        tokens : numpy.ndarray
            ``(B, 2)`` word ids from :func:`make_questions`.

        Returns
        -------
        Tensor
            ``(B, hidden)`` states.
        """
        e = self.embed(np.asarray(tokens))
        h: nn.Tensor | None = None
        for t in range(e.shape[1]):
            h = self.gru(nn.getitem(e, (slice(None), t)), h)
        assert h is not None
        return h

    def modulation(self, tokens: IntArray, layer: int) -> tuple[nn.Tensor, nn.Tensor]:
        """The scales and shifts a question asks of one convolution.

        Parameters
        ----------
        tokens : numpy.ndarray
            ``(B, 2)`` word ids.
        layer : int
            The convolution, 0 or 1.

        Returns
        -------
        gamma : Tensor
            ``(B, channels)`` scales, near 1 before training.
        beta : Tensor
            ``(B, channels)`` shifts, near 0 before training.
        """
        gb = self.films[layer](self.encode_question(tokens))
        C = self.channels
        gamma = nn.getitem(gb, (slice(None), slice(0, C))) + 1.0
        return gamma, nn.getitem(gb, (slice(None), slice(C, 2 * C)))

    def forward(self, images: FloatArray, tokens: IntArray) -> nn.Tensor:
        """Answer logits for pairs of an image and a question.

        Parameters
        ----------
        images : numpy.ndarray
            ``(B, H, W, 3)`` images in ``[0, 1]``.
        tokens : numpy.ndarray
            ``(B, 2)`` word ids, one question per image.

        Returns
        -------
        Tensor
            ``(B, 2)`` logits of no and yes.
        """
        x = np.asarray(images, dtype=np.float64).transpose(0, 3, 1, 2)
        B, _, H, W = x.shape
        ys, xs = np.mgrid[0:H, 0:W] / np.array(H - 1.0) * 2 - 1
        coords = np.broadcast_to(np.stack([ys, xs]), (B, 2, H, W))
        z: nn.Tensor = nn.Tensor(np.concatenate([x, coords], axis=1))
        q = self.encode_question(tokens) if self.conditioning != "none" else None
        for i, conv in enumerate((self.conv1, self.conv2)):
            z = conv(z)
            if self.conditioning == "film":
                z = film(z, *self.modulation(tokens, i))
            z = nn.relu(z)
        pooled = nn.max(nn.reshape(z, (B, self.channels, H * W)), axis=-1)
        if self.conditioning == "concat":
            assert q is not None
            pooled = nn.concat([pooled, q], axis=1)
        out: nn.Tensor = self.head(nn.relu(self.mlp(pooled)))
        return out


def train_vqa(
    model: FiLMNet,
    data: ImageText,
    qs: Questions,
    steps: int = 300,
    batch: int = 32,
    lr: float = 5e-3,
    seed: int = 0,
) -> nn.TrainResult:
    """Train a question answerer on the yes/no cross-entropy with Adam.

    Parameters
    ----------
    model : FiLMNet
        The model to train, in place.
    data : ImageText
        The images.
    qs : Questions
        Questions about ``data``.
    steps : int, default 300
        Adam steps.
    batch : int, default 32
        Questions per step, drawn with replacement.
    lr : float, default 0.005
        Learning rate.
    seed : int, default 0
        Seed of the batches.

    Returns
    -------
    TrainResult
        The record of the run.
    """

    def sample(r: np.random.Generator) -> IntArray:
        return r.integers(0, len(qs.index), batch)

    def loss_fn(m: nn.Module, rows: IntArray) -> nn.Tensor:
        return nn.cross_entropy(
            model(data.images[qs.index[rows]], qs.tokens[rows]), qs.answer[rows]
        )

    opt = nn.Adam(model.parameters(), lr=lr)
    return nn.train(model, sample, loss_fn, opt, steps, seed, log_every=steps)


def vqa_accuracy(model: FiLMNet, data: ImageText, qs: Questions) -> FloatArray:
    """Fraction of questions answered correctly, overall and by kind.

    Parameters
    ----------
    model : FiLMNet
        The model to score.
    data : ImageText
        The images.
    qs : Questions
        Questions about ``data``.

    Returns
    -------
    numpy.ndarray
        ``(5,)`` accuracy on all questions, then on those about shape, colour, size and
        position. A kind with no questions gives NaN.
    """
    with nn.no_grad():
        pred = np.argmax(model(data.images[qs.index], qs.tokens).data, axis=1)
    hit = pred == qs.answer
    per = [hit[qs.kind == k].mean() if np.any(qs.kind == k) else np.nan for k in range(4)]
    return np.array([hit.mean(), *per])
