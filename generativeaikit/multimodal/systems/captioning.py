"""Neural image captioning: an image vector starts an LSTM (Vinyals et al., 2015), or the
LSTM attends over a grid of image regions at every word (Xu et al., 2015)."""

from __future__ import annotations

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.multimodal.core.base import FloatArray, ImageText, IntArray
from generativeaikit.multimodal.systems.pairs import BOS, CAPTION_WORDS, decode_captions
from generativeaikit.multimodal.systems.vit import patches
from generativeaikit.multimodal.utils.lm import greedy

__all__ = ["ShowAndTell", "ShowAttendTell", "soft_attention", "train_captioner"]

_V = len(CAPTION_WORDS)


def soft_attention(
    annotations: nn.Tensor, h: nn.Tensor, W_a: nn.Tensor, W_h: nn.Tensor, w: nn.Tensor
) -> tuple[nn.Tensor, nn.Tensor]:
    """Deterministic soft attention of Xu et al. (2015), Eqs. 4-6 and 13.

    :math:`e_i = w^\\top \\tanh(W_a a_i + W_h h)`, :math:`\\alpha = \\mathrm{softmax}(e)`
    and the context is :math:`z = \\sum_i \\alpha_i a_i`.

    Parameters
    ----------
    annotations : generativeaikit.neural.Tensor
        ``(B, N, d)`` region vectors :math:`a_i`.
    h : generativeaikit.neural.Tensor
        ``(B, H)`` decoder state.
    W_a, W_h, w : generativeaikit.neural.Tensor
        ``(d, k)``, ``(H, k)`` and ``(k,)`` weights.

    Returns
    -------
    tuple of generativeaikit.neural.Tensor
        The ``(B, d)`` context and the ``(B, N)`` weights.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> z, a = soft_attention(nn.Tensor(np.ones((1, 3, 2))), nn.Tensor(np.zeros((1, 4))),
    ...                       nn.Tensor(np.ones((2, 5))), nn.Tensor(np.ones((4, 5))),
    ...                       nn.Tensor(np.ones(5)))
    >>> np.round(a.data, 3).tolist()
    [[0.333, 0.333, 0.333]]
    """
    B = h.shape[0]
    e = nn.sum(nn.tanh(annotations @ W_a + nn.reshape(h @ W_h, (B, 1, -1))) * w, axis=-1)
    alpha = nn.softmax(e, axis=-1)
    z = nn.sum(annotations * nn.reshape(alpha, (B, -1, 1)), axis=1)
    return z, alpha


class _Captioner(nn.Module):
    """Shared teacher-forced loss and greedy decoding."""

    def loss(self, images: FloatArray, tokens: IntArray) -> nn.Tensor:
        """Mean next-word cross-entropy, with the true previous words as input.

        Parameters
        ----------
        images : numpy.ndarray
            ``(B, H, W, 3)`` images in ``[0, 1]``.
        tokens : numpy.ndarray
            ``(B, 10)`` caption ids.

        Returns
        -------
        Tensor
            Scalar loss in nats per word.
        """
        return nn.cross_entropy(self(images, tokens[:, :-1]), tokens[:, 1:])

    def caption(self, images: FloatArray) -> tuple[str, ...]:
        """Describe images, taking the most likely word at every step.

        Parameters
        ----------
        images : numpy.ndarray
            ``(B, H, W, 3)`` images in ``[0, 1]``.

        Returns
        -------
        tuple of str
            One caption per image.
        """
        start = np.full((len(images), 1), BOS)
        return decode_captions(greedy(lambda ids: self(images, ids), start, 9))


class ShowAndTell(_Captioner):
    """An image vector fed once as the LSTM's first input, then the words.

    The image vector is one linear map of the raw pixels, in place of the paper's pretrained
    convolutional network.

    Parameters
    ----------
    in_dim : int, default 192
        Numbers per flattened image, ``H * W * 3``.
    embed : int, default 16
        Width of the word embeddings and of the image vector.
    hidden : int, default 32
        Width of the LSTM.
    seed : int, default 0
        Seed of the initial weights.

    References
    ----------
    Vinyals, O., Toshev, A., Bengio, S. and Erhan, D. (2015). Show and tell: a neural
    image caption generator. CVPR (arXiv 1411.4555).

    Examples
    --------
    >>> from generativeaikit.multimodal import image_text
    >>> d = image_text(2, seed=0)
    >>> ShowAndTell()(d.images, d.tokens[:, :-1]).shape
    (2, 9, 22)
    """

    def __init__(self, in_dim: int = 192, embed: int = 16, hidden: int = 32, seed: int = 0):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.image = nn.Linear(in_dim, embed, rng=rng)
        self.words = nn.Embedding(_V, embed, rng=rng, std=1.0)
        self.lstm = nn.LSTMCell(embed, hidden, rng)
        self.readout = nn.Linear(hidden, _V, rng=rng)

    def forward(self, images: FloatArray, ids: IntArray) -> nn.Tensor:
        """Next-word logits for images and the words so far.

        Parameters
        ----------
        images : numpy.ndarray
            ``(B, H, W, 3)`` images in ``[0, 1]``.
        ids : numpy.ndarray
            ``(B, T)`` word ids, starting with ``<bos>``.

        Returns
        -------
        Tensor
            ``(B, T, vocab)`` logits after each word of ``ids``.
        """
        x = nn.Tensor(np.asarray(images, dtype=np.float64).reshape(len(images), -1))
        state = self.lstm(self.image(x))
        emb = self.words(ids)
        outs = []
        for t in range(emb.shape[1]):
            state = self.lstm(nn.getitem(emb, (slice(None), t)), state)
            outs.append(state[0])
        out: nn.Tensor = self.readout(nn.stack(outs, axis=1))
        return out


class ShowAttendTell(_Captioner):
    """An LSTM that soft-attends over a grid of image regions before every word.

    The annotation vectors are linear maps of ``patch`` x ``patch`` pixel regions, a
    4 x 4 grid on an 8 x 8 image, in place of the paper's 14 x 14 conv features.

    Parameters
    ----------
    patch : int, default 2
        Side of a region in pixels; it must divide the image side.
    channels : int, default 3
        Image channels.
    annot : int, default 16
        Width of the annotation vectors.
    embed : int, default 16
        Width of the word embeddings.
    hidden : int, default 32
        Width of the LSTM.
    seed : int, default 0
        Seed of the initial weights.

    Attributes
    ----------
    alphas : numpy.ndarray
        ``(B, T, N)`` attention weights of the last forward pass.

    References
    ----------
    Xu, K. et al. (2015). Show, attend and tell: neural image caption generation with
    visual attention. ICML (arXiv 1502.03044).

    Examples
    --------
    >>> from generativeaikit.multimodal import image_text
    >>> d = image_text(2, seed=0)
    >>> m = ShowAttendTell()
    >>> m(d.images, d.tokens[:, :-1]).shape, m.alphas.shape
    ((2, 9, 22), (2, 9, 16))
    """

    def __init__(
        self,
        patch: int = 2,
        channels: int = 3,
        annot: int = 16,
        embed: int = 16,
        hidden: int = 32,
        seed: int = 0,
    ):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.patch = patch
        self.annotate = nn.Linear(patch * patch * channels, annot, rng=rng)
        self.words = nn.Embedding(_V, embed, rng=rng, std=1.0)
        self.init_h = nn.Linear(annot, hidden, rng=rng)
        self.init_c = nn.Linear(annot, hidden, rng=rng)
        self.W_a = nn.Tensor(nn.xavier_uniform((annot, annot), rng), requires_grad=True)
        self.W_h = nn.Tensor(nn.xavier_uniform((hidden, annot), rng), requires_grad=True)
        self.w = nn.Tensor(nn.init_normal((annot,), rng, 0.1), requires_grad=True)
        self.lstm = nn.LSTMCell(embed + annot, hidden, rng)
        self.readout = nn.Linear(hidden + annot, _V, rng=rng)
        self.alphas: FloatArray = np.zeros((0, 0, 0))

    def forward(self, images: FloatArray, ids: IntArray) -> nn.Tensor:
        """Next-word logits for images and the words so far; also records ``self.alphas``.

        Parameters
        ----------
        images : numpy.ndarray
            ``(B, H, W, channels)`` images in ``[0, 1]``.
        ids : numpy.ndarray
            ``(B, T)`` word ids, starting with ``<bos>``.

        Returns
        -------
        Tensor
            ``(B, T, vocab)`` logits after each word of ``ids``.
        """
        a = nn.tanh(self.annotate(nn.Tensor(patches(images, self.patch))))
        mean = nn.mean(a, axis=1)
        state = (nn.tanh(self.init_h(mean)), nn.tanh(self.init_c(mean)))
        emb = self.words(ids)
        outs, alphas = [], []
        for t in range(emb.shape[1]):
            z, alpha = soft_attention(a, state[0], self.W_a, self.W_h, self.w)
            alphas.append(alpha.data)
            state = self.lstm(nn.concat([nn.getitem(emb, (slice(None), t)), z], axis=1), state)
            outs.append(nn.concat([state[0], z], axis=1))
        self.alphas = np.stack(alphas, axis=1)
        out: nn.Tensor = self.readout(nn.stack(outs, axis=1))
        return out


def train_captioner(
    model: ShowAndTell | ShowAttendTell,
    data: ImageText,
    steps: int = 300,
    batch: int = 32,
    lr: float = 1e-2,
    seed: int = 0,
) -> nn.TrainResult:
    """Train a captioner on the next-word loss with Adam.

    Parameters
    ----------
    model : ShowAndTell or ShowAttendTell
        The model to train, in place.
    data : ImageText
        The pairs to learn from. Every row is used; the ``train`` mask is ignored.
    steps : int, default 300
        Adam steps.
    batch : int, default 32
        Pairs per step, drawn with replacement.
    lr : float, default 0.01
        Learning rate.
    seed : int, default 0
        Seed of the batches.

    Returns
    -------
    TrainResult
        The record of the run.
    """

    def loss_fn(m: nn.Module, b: IntArray) -> nn.Tensor:
        return model.loss(data.images[b], data.tokens[b])

    n = len(data.captions)
    opt = nn.Adam(model.parameters(), lr=lr)
    return nn.train(
        model, lambda r: r.integers(0, n, batch), loss_fn, opt, steps, seed, log_every=steps
    )
