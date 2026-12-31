"""Residual vector quantization, the bitrate-scalable tokenizer of SoundStream (Zeghidour
et al., 2021), on frames of synthetic tones."""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.multimodal.core.base import FloatArray, IntArray, ResidualCodebooks
from generativeaikit.multimodal.utils.cluster import kmeans

__all__ = ["fit_rvq", "frames", "rvq_decode", "rvq_encode", "snr_db"]


def frames(waves: FloatArray, size: int) -> FloatArray:
    """Cut waves into consecutive frames, dropping the samples left over at the end.

    Parameters
    ----------
    waves : numpy.ndarray
        ``(k, samples)`` waves.
    size : int
        Samples per frame.

    Returns
    -------
    numpy.ndarray
        ``(k * (samples // size), size)`` frames, wave after wave.

    Examples
    --------
    >>> import numpy as np
    >>> frames(np.arange(10.0)[None], 4).tolist()
    [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]]
    """
    w = _validation.array(waves, "waves", ndim=2, kind="f")
    _validation.integer(size, "size", 1)
    m = w.shape[1] // size
    return np.asarray(w[:, : m * size].reshape(-1, size), dtype=np.float64)


def _nearest(x: FloatArray, codebook: FloatArray) -> IntArray:
    d = ((x[:, None] - codebook[None]) ** 2).sum(-1)
    return np.asarray(np.argmin(d, axis=1), dtype=np.int64)


def fit_rvq(
    x: FloatArray, stages: int, k: int, steps: int = 20, seed: int = 0
) -> ResidualCodebooks:
    """Fit residual codebooks, each by k-means on what the previous ones left over.

    Stage ``s`` quantizes :math:`r_s = x - \\sum_{j<s} q_j`, so on ``x`` itself the error
    can only shrink as stages are added. Decoding with the first few stages gives a coarser
    signal at a lower bitrate (SoundStream's quantizer dropout trains for exactly that).

    Parameters
    ----------
    x : numpy.ndarray
        ``(n, d)`` frames to fit.
    stages : int
        Number of codebooks ``S``.
    k : int
        Codes per codebook, at most ``n``.
    steps : int, default 20
        Lloyd iterations per codebook.
    seed : int, default 0
        Seed of the first k-means start; stage ``s`` uses ``seed + s``.

    Returns
    -------
    ResidualCodebooks
        The fitted codebooks.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).standard_normal((64, 4))
    >>> fit_rvq(x, stages=3, k=8).bits_per_frame
    9.0
    """
    _validation.integer(stages, "stages", 1)
    r = np.array(x, dtype=np.float64)
    books = []
    for s in range(stages):
        centres, labels = kmeans(r, k, steps=steps, seed=seed + s)
        books.append(centres)
        r = r - centres[labels]
    return ResidualCodebooks(np.stack(books))


def rvq_encode(rvq: ResidualCodebooks, x: FloatArray) -> IntArray:
    """Encode frames greedily, stage by stage.

    Parameters
    ----------
    rvq : ResidualCodebooks
        The codebooks.
    x : numpy.ndarray
        ``(n, d)`` frames.

    Returns
    -------
    numpy.ndarray
        ``(n, S)`` codes, one column per stage.
    """
    r = np.array(x, dtype=np.float64)
    codes = np.empty((len(r), rvq.stages), dtype=np.int64)
    for s, book in enumerate(rvq.codebooks):
        codes[:, s] = _nearest(r, book)
        r = r - book[codes[:, s]]
    return codes


def rvq_decode(rvq: ResidualCodebooks, codes: IntArray, stages: int | None = None) -> FloatArray:
    """Rebuild frames as the sum of their codewords.

    Parameters
    ----------
    rvq : ResidualCodebooks
        The codebooks.
    codes : numpy.ndarray
        ``(n, S)`` codes from :func:`rvq_encode`.
    stages : int, optional
        Number of leading stages to add up; all by default, and 0 gives zeros.

    Returns
    -------
    numpy.ndarray
        ``(n, d)`` frames.

    Raises
    ------
    ValueError
        ``stages`` exceeds the number of codebooks.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(1).standard_normal((32, 2))
    >>> q = fit_rvq(x, 2, 4)
    >>> rvq_decode(q, rvq_encode(q, x), stages=1).shape
    (32, 2)
    """
    use = rvq.stages if stages is None else stages
    _validation.integer(use, "stages", 0)
    if use > rvq.stages:
        raise ValueError(f"stages={use} exceeds the {rvq.stages} codebooks")
    out = np.zeros((len(codes), rvq.codebooks.shape[2]))
    for s in range(use):
        out += rvq.codebooks[s][codes[:, s]]
    return out


def snr_db(x: FloatArray, y: FloatArray) -> float:
    """Signal-to-noise ratio :math:`10 \\log_{10} (\\sum x^2 / \\sum (x - y)^2)` in dB.

    Parameters
    ----------
    x : numpy.ndarray
        The clean signal.
    y : numpy.ndarray
        Its reconstruction, in the same shape.

    Returns
    -------
    float
        The ratio in dB; infinite when the two are equal.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.ones(4)
    >>> round(snr_db(x, 0.9 * x), 6)
    20.0
    """
    err = float(((x - y) ** 2).sum())
    return float("inf") if err == 0 else float(10 * np.log10((x**2).sum() / err))
