"""Connectionist temporal classification (Graves et al., 2006): train a network to transcribe
sound from the transcript alone, without being told when each symbol occurs.

The sounds are synthetic "speech": a sequence of decaying tones, one per symbol, of random
length and spoken by "speakers" whose pitch differs.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.evaluation.systems.edit_distance import levenshtein
from generativeaikit.multimodal.core.base import FloatArray, IntArray, ToneSpeech

__all__ = [
    "CTCNet",
    "collapse",
    "ctc_loss",
    "ctc_posterior",
    "label_error_rate",
    "tone_speech",
    "train_ctc",
    "transcribe",
    "uniform_alignment",
]

_SR, _HOP, _BINS = 8000, 80, 24


def tone_speech(
    n: int,
    n_symbols: int = 5,
    frames: int = 40,
    noise: float = 0.3,
    seed: int = 0,
) -> ToneSpeech:
    """Synthetic utterances of three to six symbols, each a decaying tone.

    Symbol ``k`` is a sine at ``200 + 300 k`` Hz whose amplitude decays, so that a symbol
    said twice in a row has two audible onsets. It lasts 4 to 7 frames of 10 ms, sometimes
    after a pause of one or two frames. Each utterance has its own speaker, who multiplies
    every frequency by a factor between 0.92 and 1.08.

    Parameters
    ----------
    n : int
        Number of utterances.
    n_symbols : int, default 5
        Size of the alphabet, at most 6.
    frames : int, default 40
        Frames per utterance, at least 24; shorter utterances end in silence, and an
        utterance has only as many symbols as fit.
    noise : float, default 0.3
        Standard deviation of the noise added to the waveform, whose tones start at
        amplitude 1.
    seed : int, default 0
        Seed of the symbols, durations, speakers and noise.

    Returns
    -------
    ToneSpeech
        The waveforms, their spectral frames and the transcripts.

    Raises
    ------
    ValueError
        More than 6 symbols, which would pass the highest frequency kept.

    Examples
    --------
    >>> d = tone_speech(3, seed=0)
    >>> d.waves.shape, d.features.shape, d.labels.shape
    ((3, 3200), (3, 40, 24), (3, 6))
    """
    _validation.integer(n, "n", 1)
    _validation.integer(n_symbols, "n_symbols", 1)
    _validation.integer(frames, "frames", 24)
    _validation.seed(seed)
    if n_symbols > 6:
        raise ValueError("n_symbols must be at most 6")
    rng = np.random.default_rng(seed)
    waves = np.zeros((n, frames * _HOP))
    labels = np.zeros((n, 6), dtype=np.int64)
    alignment = np.zeros((n, frames), dtype=np.int64)
    for i in range(n):
        speaker = rng.uniform(0.92, 1.08)
        t = 0
        for j in range(int(rng.integers(3, 7))):
            t += int(rng.integers(0, 3)) * int(rng.random() < 0.3)
            length = int(rng.integers(4, 8))
            if t + length > frames:
                break
            k = int(rng.integers(1, n_symbols + 1))
            s = np.arange(length * _HOP)
            tone = np.sin(2 * np.pi * (200 + 300 * k) * speaker * s / _SR)
            waves[i, t * _HOP : (t + length) * _HOP] = tone * np.exp(-1.5 * s / len(s))
            labels[i, j] = k
            alignment[i, t : t + length] = k
            t += length
    waves += noise * rng.standard_normal(waves.shape)
    window = np.hanning(_HOP)
    spectrum = np.abs(np.fft.rfft(waves.reshape(n, frames, _HOP) * window, axis=-1))
    features = np.log1p(spectrum[:, :, 1 : _BINS + 1])
    features = (features - features.mean()) / features.std()
    return ToneSpeech(waves, features, labels, alignment)


def collapse(path: IntArray) -> IntArray:
    """The transcript a frame-by-frame path stands for: merge repeats, then drop blanks.

    Parameters
    ----------
    path : numpy.ndarray
        ``(T,)`` symbol of every frame, 0 for the blank.

    Returns
    -------
    numpy.ndarray
        The remaining symbols, in order.

    Examples
    --------
    >>> collapse(np.array([0, 2, 2, 0, 2, 1, 1, 0]))
    array([2, 2, 1])
    """
    p = _validation.array(path, "path", ndim=1, kind="iu")
    first = np.ones(len(p), dtype=bool)
    first[1:] = p[1:] != p[:-1]
    return np.asarray(p[first & (p != 0)], dtype=np.int64)


def _forward_backward(logp: FloatArray, labels: IntArray) -> tuple[FloatArray, FloatArray]:
    """Log-likelihood ``(B,)`` and per-frame symbol posterior ``(B, T, K + 1)``."""
    B, T, K = logp.shape
    n = (labels > 0).sum(axis=1)
    if labels.shape[0] != B:
        raise ValueError("logits and labels must have the same number of rows")
    if (n == 0).any() or (labels[np.arange(labels.shape[1]) < n[:, None]] == 0).any():
        raise ValueError("labels must have at least one symbol a row, padded with 0 at the end")
    if int(np.max(labels)) >= K:
        raise ValueError(f"labels must be below the {K} classes of the logits")
    repeats = ((labels[:, 1:] == labels[:, :-1]) & (labels[:, 1:] > 0)).sum(axis=1)
    if (n + repeats > T).any():
        raise ValueError(f"a label sequence does not fit in {T} frames")
    S = 2 * labels.shape[1] + 1
    ext = np.zeros((B, S), dtype=np.int64)
    ext[:, 1::2] = labels
    emit = np.take_along_axis(logp, np.repeat(ext[:, None], T, axis=1), axis=2)
    emit = np.where((np.arange(S) <= 2 * n[:, None])[:, None], emit, -np.inf)
    # a blank may be skipped only between two different symbols
    skip = np.zeros((B, S))
    skip[:, :2] = -np.inf
    skip[:, 2:][(ext[:, 2:] == 0) | (ext[:, 2:] == ext[:, :-2])] = -np.inf
    a = np.full((T, B, S), -np.inf)
    b = np.full((T, B, S), -np.inf)
    rows = np.arange(B)
    a[0, :, :2] = emit[:, 0, :2]
    b[-1, rows, 2 * n] = 0.0
    b[-1, rows, 2 * n - 1] = 0.0
    for t in range(1, T):
        reach = a[t - 1].copy()
        reach[:, 1:] = np.logaddexp(reach[:, 1:], a[t - 1][:, :-1])
        reach[:, 2:] = np.logaddexp(reach[:, 2:], a[t - 1][:, :-2] + skip[:, 2:])
        a[t] = reach + emit[:, t]
    for t in range(T - 2, -1, -1):
        ahead = b[t + 1] + emit[:, t + 1]
        b[t] = ahead
        b[t][:, :-1] = np.logaddexp(b[t][:, :-1], ahead[:, 1:])
        b[t][:, :-2] = np.logaddexp(b[t][:, :-2], ahead[:, 2:] + skip[:, 2:])
    ll = np.logaddexp(a[-1, rows, 2 * n], a[-1, rows, 2 * n - 1])
    state = np.exp(a + b - ll[:, None])
    post = np.zeros((B, T, K))
    for s in range(S):
        post[rows, :, ext[:, s]] += state[:, :, s].T
    return ll, post


def _log_softmax(x: FloatArray) -> FloatArray:
    x = x - x.max(axis=-1, keepdims=True)
    return np.asarray(x - np.log(np.exp(x).sum(axis=-1, keepdims=True)), dtype=np.float64)


def ctc_loss(logits: nn.Tensor, labels: IntArray) -> nn.Tensor:
    """Negative log-probability of the transcripts, summed over every alignment.

    .. math::

       L = -\\log \\sum_{\\pi \\,:\\, \\mathcal{B}(\\pi) = y} \\; \\prod_{t=1}^{T} p_t(\\pi_t),

    where :math:`\\mathcal{B}` is :func:`collapse`. The forward-backward recursions do the
    sum in :math:`O(T\\,|y|)`, and give the gradient too: softmax minus
    :func:`ctc_posterior`.

    Parameters
    ----------
    logits : Tensor
        ``(B, T, K + 1)`` scores of the blank (class 0) and of the ``K`` symbols.
    labels : numpy.ndarray
        ``(B, L)`` transcripts of symbols ``1 .. K``, padded with 0 at the end.

    Returns
    -------
    Tensor
        The scalar loss in nats per utterance.

    Raises
    ------
    ValueError
        A transcript is empty, has an unknown symbol, or needs more than ``T`` frames.

    References
    ----------
    Graves, A., Fernández, S., Gomez, F. and Schmidhuber, J. (2006). Connectionist temporal
    classification: labelling unsegmented sequence data with recurrent neural networks.
    ICML, 369-376.

    Examples
    --------
    With two frames and even odds, ``1`` has three alignments out of nine: ``11``, ``01``
    and ``10``.

    >>> from generativeaikit import neural as nn
    >>> loss = ctc_loss(nn.Tensor(np.zeros((1, 2, 3))), np.array([[1]]))
    >>> bool(np.isclose(loss.item(), np.log(3)))
    True
    """
    y = _validation.array(labels, "labels", ndim=2, kind="iu")
    logp = _log_softmax(logits.data)
    ll, post = _forward_backward(logp, y)
    grad = (np.exp(logp) - post) / len(ll)
    return nn.Tensor.from_op(np.array(-ll.mean()), (logits,), lambda g: (g * grad,))


def ctc_posterior(logits: FloatArray, labels: IntArray) -> FloatArray:
    """Probability of each symbol at each frame, given the transcript.

    This is the soft alignment that CTC infers during training.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(B, T, K + 1)`` scores, the blank first.
    labels : numpy.ndarray
        ``(B, L)`` transcripts, padded with 0 at the end.

    Returns
    -------
    numpy.ndarray
        ``(B, T, K + 1)`` probabilities; each frame sums to 1.

    Examples
    --------
    >>> ctc_posterior(np.zeros((1, 2, 2)), np.array([[1]]))[0].round(3)
    array([[0.333, 0.667],
           [0.333, 0.667]])
    """
    y = _validation.array(labels, "labels", ndim=2, kind="iu")
    return _forward_backward(_log_softmax(np.asarray(logits, dtype=np.float64)), y)[1]


def uniform_alignment(labels: IntArray, frames: int) -> IntArray:
    """A frame-by-frame target that gives every symbol of a transcript an equal share.

    This is the guess one has to make without CTC when the timing is unknown.

    Parameters
    ----------
    labels : numpy.ndarray
        ``(B, L)`` transcripts, padded with 0 at the end.
    frames : int
        Number of frames ``T``.

    Returns
    -------
    numpy.ndarray
        ``(B, T)`` symbol of every frame.

    Examples
    --------
    >>> uniform_alignment(np.array([[3, 1, 0]]), 6)
    array([[3, 3, 3, 1, 1, 1]])
    """
    y = _validation.array(labels, "labels", ndim=2, kind="iu")
    _validation.integer(frames, "frames", 1)
    n = (y > 0).sum(axis=1)
    slot = np.arange(frames)[None] * n[:, None] // frames
    return np.asarray(np.take_along_axis(y, slot, axis=1), dtype=np.int64)


class CTCNet(nn.Module):
    """Two convolutions over time and a linear layer: frames in, symbol scores out.

    Each output frame sees seven input frames.

    Parameters
    ----------
    n_symbols : int, default 5
        Size of the alphabet, without the blank.
    hidden : int, default 32
        Channels of both convolutions.
    n_bins : int, default 24
        Features per frame.
    seed : int, default 0
        Seed of the initial weights.

    Examples
    --------
    >>> CTCNet(hidden=8)(tone_speech(2, seed=0).features).shape
    (2, 40, 6)
    """

    def __init__(
        self, n_symbols: int = 5, hidden: int = 32, n_bins: int = _BINS, seed: int = 0
    ) -> None:
        super().__init__()
        _validation.integer(n_symbols, "n_symbols", 1)
        _validation.seed(seed)
        rng = np.random.default_rng(seed)
        self.conv1 = nn.Conv1d(n_bins, hidden, 5, padding=2, rng=rng)
        self.conv2 = nn.Conv1d(hidden, hidden, 3, padding=1, rng=rng)
        self.head = nn.Linear(hidden, n_symbols + 1, rng=rng)

    def forward(self, features: FloatArray) -> nn.Tensor:
        """Score the blank and every symbol at each frame.

        Parameters
        ----------
        features : numpy.ndarray
            ``(B, T, n_bins)`` spectral frames.

        Returns
        -------
        Tensor
            ``(B, T, n_symbols + 1)`` logits, the blank first.
        """
        x = nn.Tensor(np.asarray(features, dtype=np.float64).transpose(0, 2, 1))
        x = nn.relu(self.conv2(nn.relu(self.conv1(x))))
        out: nn.Tensor = self.head(x.transpose(0, 2, 1))
        return out


def train_ctc(
    model: nn.Module,
    data: ToneSpeech,
    alignment: IntArray | None = None,
    steps: int = 300,
    batch: int = 32,
    lr: float = 3e-3,
    seed: int = 0,
) -> nn.TrainResult:
    """Train a transcriber with Adam, on transcripts alone or on given frame targets.

    Parameters
    ----------
    model : Module
        Maps ``(B, T, n_bins)`` features to ``(B, T, K + 1)`` logits, as :class:`CTCNet`
        does. It is trained in place.
    data : ToneSpeech
        The utterances. ``data.alignment`` is not used.
    alignment : numpy.ndarray, optional
        ``(n, T)`` symbol of every frame. With it, the loss is the cross-entropy of each
        frame; by default it is :func:`ctc_loss`.
    steps : int, default 300
        Adam steps.
    batch : int, default 32
        Utterances per step, drawn with replacement.
    lr : float, default 0.003
        Learning rate.
    seed : int, default 0
        Seed of the batches.

    Returns
    -------
    TrainResult
        The record of the run.
    """

    def loss_fn(m: nn.Module, b: IntArray) -> nn.Tensor:
        logits = m(data.features[b])
        if alignment is None:
            return ctc_loss(logits, data.labels[b])
        return nn.cross_entropy(logits, alignment[b])

    opt = nn.Adam(model.parameters(), lr=lr)
    n = len(data.labels)
    return nn.train(
        model, lambda r: r.integers(0, n, batch), loss_fn, opt, steps, seed, log_every=steps
    )


def transcribe(model: nn.Module, features: FloatArray) -> list[IntArray]:
    """Best-path decoding: the most likely symbol of every frame, collapsed.

    Parameters
    ----------
    model : Module
        Maps features to logits, as :class:`CTCNet` does.
    features : numpy.ndarray
        ``(B, T, n_bins)`` spectral frames.

    Returns
    -------
    list of numpy.ndarray
        One transcript per utterance.

    Examples
    --------
    >>> len(transcribe(CTCNet(hidden=4), tone_speech(2, seed=0).features))
    2
    """
    with nn.no_grad():
        best = np.argmax(model(features).data, axis=-1)
    return [collapse(path) for path in best]


def label_error_rate(transcripts: list[IntArray], labels: IntArray) -> float:
    """Insertions, deletions and substitutions per symbol of the true transcripts.

    Parameters
    ----------
    transcripts : list of numpy.ndarray
        One predicted transcript per utterance.
    labels : numpy.ndarray
        ``(B, L)`` true transcripts, padded with 0 at the end.

    Returns
    -------
    float
        The error rate: 0 is perfect, and it can exceed 1.

    Raises
    ------
    ValueError
        The two have different numbers of utterances.

    Examples
    --------
    >>> label_error_rate([np.array([1, 2])], np.array([[1, 2, 2, 3]]))
    0.5
    """
    if len(transcripts) != len(labels):
        raise ValueError("transcripts and labels must have the same length")
    errors = sum(
        levenshtein(y[y > 0].tolist(), got.tolist()).distance
        for got, y in zip(transcripts, labels, strict=True)
    )
    return float(errors / (labels > 0).sum())
