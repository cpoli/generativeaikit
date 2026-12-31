"""wav2vec 2.0 (Baevski et al., 2020): learn speech from sound without transcripts, by hiding
stretches of it and picking the true content out of a line-up. A few labelled utterances
are then enough to read the symbols from its frames.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.multimodal.core.base import BoolArray, FloatArray, ToneSpeech

__all__ = ["Wav2Vec", "pretrain_wav2vec", "readout_error", "span_mask"]


def span_mask(n: int, frames: int, start: float = 0.1, length: int = 3, seed: int = 0) -> BoolArray:
    """Choose spans of frames to hide.

    Parameters
    ----------
    n : int
        Number of utterances.
    frames : int
        Frames per utterance.
    start : float, default 0.1
        Probability that a span starts at a given frame.
    length : int, default 3
        Frames per span. Spans may overlap, and are cut at the end.
    seed : int, default 0
        Seed of the choice.

    Returns
    -------
    numpy.ndarray
        ``(n, frames)`` boolean, true where hidden; at least two frames in every row.

    Examples
    --------
    >>> span_mask(2, 40, seed=0).shape
    (2, 40)
    """
    _validation.integer(n, "n", 1)
    _validation.integer(frames, "frames", 3)
    _validation.probability(start, "start")
    _validation.integer(length, "length", 2)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    starts = rng.random((n, frames)) < start
    starts[np.arange(n), rng.integers(0, frames - 1, n)] = True
    mask = starts.copy()
    for k in range(1, length):
        mask[:, k:] |= starts[:, :-k]
    return np.asarray(mask, dtype=np.bool_)


class Wav2Vec(nn.Module):
    """A frame encoder, a quantizer and a bidirectional Transformer over the frames.

    Parameters
    ----------
    n_symbols : int, default 5
        Size of the alphabet that the CTC head writes, without the blank.
    dim : int, default 32
        Width of the latent frames and of the context, a multiple of 4.
    codes : int, default 32
        Entries of the learned codebook.
    n_bins : int, default 24
        Features per input frame.
    seed : int, default 0
        Seed of the initial weights.

    References
    ----------
    Baevski, A., Zhou, H., Mohamed, A. and Auli, M. (2020). wav2vec 2.0: a framework for
    self-supervised learning of speech representations. NeurIPS. arXiv:2006.11477.

    Examples
    --------
    >>> from generativeaikit.multimodal import tone_speech
    >>> Wav2Vec()(tone_speech(2, seed=0).features).shape
    (2, 40, 6)
    """

    def __init__(
        self, n_symbols: int = 5, dim: int = 32, codes: int = 32, n_bins: int = 24, seed: int = 0
    ) -> None:
        super().__init__()
        _validation.integer(n_symbols, "n_symbols", 1)
        _validation.integer(codes, "codes", 2)
        _validation.seed(seed)
        rng = np.random.default_rng(seed)
        self.conv = nn.Conv1d(n_bins, dim, 3, padding=1, rng=rng)
        self.norm = nn.LayerNorm(dim)
        self.mask_vector = nn.Tensor(rng.normal(0, 0.5, dim), requires_grad=True)
        self.block1 = nn.TransformerBlock(dim, 4, rng, causal=False)
        self.block2 = nn.TransformerBlock(dim, 4, rng, causal=False)
        self.code_scores = nn.Linear(dim, codes, rng=rng)
        self.codebook = nn.Tensor(rng.normal(0, 1.0, (codes, dim)), requires_grad=True)
        self.predict = nn.Linear(dim, dim, rng=rng)
        self.head = nn.Linear(dim, n_symbols + 1, rng=rng)

    def encode(self, features: FloatArray) -> nn.Tensor:
        """Latent frames, before any context.

        Parameters
        ----------
        features : numpy.ndarray
            ``(B, T, n_bins)`` spectral frames.

        Returns
        -------
        Tensor
            ``(B, T, dim)`` latent frames.
        """
        x = nn.Tensor(np.asarray(features, dtype=np.float64).transpose(0, 2, 1))
        out: nn.Tensor = self.norm(self.conv(x).transpose(0, 2, 1))
        return out

    def context(self, latent: nn.Tensor, mask: BoolArray | None = None) -> nn.Tensor:
        """Run the Transformer over latent frames, some of them hidden.

        Parameters
        ----------
        latent : Tensor
            ``(B, T, dim)`` output of :meth:`encode`.
        mask : numpy.ndarray, optional
            ``(B, T)`` boolean; true frames are replaced by a learned vector. By default
            nothing is hidden.

        Returns
        -------
        Tensor
            ``(B, T, dim)`` contextual frames.
        """
        x = latent
        if mask is not None:
            hide = nn.Tensor(mask[:, :, None].astype(np.float64))
            x = x * (1.0 - hide) + self.mask_vector * hide
        t, d = x.shape[1:]
        x = x + nn.Tensor(nn.sinusoidal_positions(t, d))
        out: nn.Tensor = self.block2(self.block1(x, None, None), None, None)
        return out

    def forward(self, features: FloatArray) -> nn.Tensor:
        """Score the blank and every symbol at each frame, for CTC.

        Parameters
        ----------
        features : numpy.ndarray
            ``(B, T, n_bins)`` spectral frames.

        Returns
        -------
        Tensor
            ``(B, T, n_symbols + 1)`` logits, the blank first.
        """
        out: nn.Tensor = self.head(self.context(self.encode(features)))
        return out

    def quantize(
        self, latent: nn.Tensor, noise: FloatArray | None = None
    ) -> tuple[nn.Tensor, nn.Tensor]:
        """Replace each latent frame by one entry of the codebook.

        The choice is hard, and its gradient is that of the softmax (straight-through).

        Parameters
        ----------
        latent : Tensor
            ``(B, T, dim)`` latent frames.
        noise : numpy.ndarray, optional
            ``(B, T, codes)`` Gumbel noise added to the scores, so that the choice is a
            sample. By default the best code is taken.

        Returns
        -------
        quantized : Tensor
            ``(B, T, dim)`` codebook entries.
        probabilities : Tensor
            ``(B, T, codes)`` softmax of the scores without noise.
        """
        scores = self.code_scores(latent)
        soft = nn.softmax(scores if noise is None else scores + nn.Tensor(noise))
        hard = np.eye(soft.shape[-1])[np.argmax(soft.data, axis=-1)]
        chosen = soft + nn.Tensor(hard - soft.data)
        return chosen @ self.codebook, nn.softmax(scores)

    def pretraining_loss(
        self,
        features: FloatArray,
        mask: BoolArray,
        rng: np.random.Generator,
        temperature: float = 0.1,
        diversity: float = 0.1,
    ) -> tuple[nn.Tensor, float]:
        """Contrastive loss on the hidden frames, plus the codebook diversity loss.

        At each hidden frame the context vector must be closest, in cosine, to the
        quantized latent of that frame; the distractors are the other hidden frames of the
        same utterance.

        Parameters
        ----------
        features : numpy.ndarray
            ``(B, T, n_bins)`` spectral frames.
        mask : numpy.ndarray
            ``(B, T)`` boolean, true where hidden.
        rng : numpy.random.Generator
            Source of the Gumbel noise.
        temperature : float, default 0.1
            Divides the cosines.
        diversity : float, default 0.1
            Weight of the diversity loss, ``1 - perplexity / codes``.

        Returns
        -------
        loss : Tensor
            The scalar loss.
        accuracy : float
            Fraction of the hidden frames whose own code scores at least as high as every
            distractor.
        """
        latent = self.encode(features)
        gumbel = rng.gumbel(size=(*mask.shape, self.codebook.shape[0]))
        target, probs = self.quantize(latent, gumbel)
        guess = self.predict(self.context(latent, mask))
        guess = guess / ((guess * guess).sum(axis=-1, keepdims=True) + 1e-8) ** 0.5
        target = target / ((target * target).sum(axis=-1, keepdims=True) + 1e-8) ** 0.5
        cosine = guess @ target.transpose(0, 2, 1)
        t = mask.shape[1]
        # a distractor with the same code as the target is no distractor
        same = np.isclose(cosine.data, np.diagonal(cosine.data, axis1=1, axis2=2)[:, :, None])
        drop = ~mask[:, None, :] | (same & ~np.eye(t, dtype=bool))
        logits = nn.masked_fill(cosine / temperature, drop, -1e9)
        rows, cols = np.nonzero(mask)
        picked = logits[rows, cols]
        loss = nn.cross_entropy(picked, cols)
        usage = probs.mean(axis=(0, 1))
        entropy = -(usage * nn.log(usage + 1e-9)).sum()
        spread = 1.0 - nn.exp(entropy) / float(self.codebook.shape[0])
        accuracy = float(np.mean(np.argmax(picked.data, axis=1) == cols))
        return loss + diversity * spread, accuracy


def pretrain_wav2vec(
    model: Wav2Vec,
    features: FloatArray,
    steps: int = 600,
    batch: int = 32,
    lr: float = 3e-3,
    seed: int = 0,
) -> nn.TrainResult:
    """Pre-train on sound alone.

    Parameters
    ----------
    model : Wav2Vec
        Trained in place; its CTC head is not used.
    features : numpy.ndarray
        ``(n, T, n_bins)`` spectral frames.
    steps : int, default 600
        Adam steps.
    batch : int, default 32
        Utterances per step, drawn with replacement.
    lr : float, default 0.003
        Learning rate.
    seed : int, default 0
        Seed of the batches, the masks and the Gumbel noise.

    Returns
    -------
    TrainResult
        The record of the run.
    """
    x = _validation.array(features, "features", ndim=3)
    n, t = x.shape[:2]
    noise = np.random.default_rng(seed)

    def batches(r: np.random.Generator) -> tuple[FloatArray, BoolArray]:
        return x[r.integers(0, n, batch)], span_mask(batch, t, seed=int(r.integers(2**31)))

    def loss_fn(m: nn.Module, b: tuple[FloatArray, BoolArray]) -> nn.Tensor:
        assert isinstance(m, Wav2Vec)
        return m.pretraining_loss(*b, noise)[0]

    opt = nn.Adam(model.parameters(), lr=lr)
    return nn.train(model, batches, loss_fn, opt, steps, seed, log_every=steps, clip=1.0)


def readout_error(
    model: Wav2Vec | None, train: ToneSpeech, test: ToneSpeech, ridge: float = 10.0
) -> float:
    """Freeze the network, fit a linear readout of the symbol at each frame, and test it.

    The readout is a ridge regression onto the one-hot symbol, silence included, from
    standardized inputs. It has few weights, so its error measures what the frozen frames
    already say about the symbols.

    Parameters
    ----------
    model : Wav2Vec, optional
        Its contextual frames are the inputs of the readout. With None the inputs are the
        spectral frames themselves.
    train : ToneSpeech
        The labelled utterances; the readout uses their ``alignment``.
    test : ToneSpeech
        The utterances of the reported error.
    ridge : float, default 10.0
        Penalty on the squared weights.

    Returns
    -------
    float
        Fraction of the test frames given the wrong symbol.
    """
    _validation.positive(ridge, "ridge")

    def frames(data: ToneSpeech) -> FloatArray:
        if model is None:
            x = data.features
        else:
            with nn.no_grad():
                x = model.context(model.encode(data.features)).data
        return x.reshape(-1, x.shape[-1])

    a, b = frames(train), frames(test)
    mean, std = a.mean(axis=0), a.std(axis=0) + 1e-6
    a = np.column_stack([(a - mean) / std, np.ones(len(a))])
    b = np.column_stack([(b - mean) / std, np.ones(len(b))])
    symbols = max(int(np.max(train.alignment)), int(np.max(test.alignment))) + 1
    goal = np.eye(symbols)[train.alignment.ravel()]
    weights = np.linalg.solve(a.T @ a + ridge * np.eye(a.shape[1]), a.T @ goal)
    return float(np.mean(np.argmax(b @ weights, axis=1) != test.alignment.ravel()))
