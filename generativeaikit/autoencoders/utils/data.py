"""Small synthetic data sets for :mod:`generativeaikit.autoencoders`.

Everything here is a pure function of its arguments and a seed: binary patterns small
enough to enumerate (so partition functions are exact), Hinton's bars problem, blob
"sprites" with known generating factors, and topic sentences for a text VAE.
"""

from __future__ import annotations

import numpy as np

from ... import _validation
from ...constants import DEFAULT_SEED
from ..core.base import BarsDistribution, FloatArray, IntArray, SpriteImages, TopicSentences

__all__ = [
    "TOPIC_WORDS",
    "all_binary_states",
    "bars",
    "bars_and_stripes",
    "bars_distribution",
    "encoder_patterns",
    "render_sprites",
    "sprites",
    "topic_sentences",
]

TOPIC_WORDS: dict[str, tuple[str, ...]] = {
    "weather": ("rain", "wind", "cloud", "sun", "storm", "snow"),
    "sea": ("ship", "wave", "sail", "tide", "port", "fish"),
    "forest": ("tree", "leaf", "fox", "moss", "owl", "fern"),
    "kitchen": ("bread", "salt", "pot", "oven", "soup", "milk"),
}
"""dict: The vocabulary of each topic of :func:`topic_sentences`."""


def all_binary_states(n: int) -> FloatArray:
    """Every binary vector of length ``n``, in counting order (most significant bit first).

    Parameters
    ----------
    n : int
        The number of units, at most 24 so the table stays small.

    Returns
    -------
    numpy.ndarray
        ``(2**n, n)`` float array of zeros and ones.

    Examples
    --------
    >>> all_binary_states(2)
    array([[0., 0.],
           [0., 1.],
           [1., 0.],
           [1., 1.]])
    """
    _validation.integer(n, "n", minimum=0)
    if n > 24:
        raise ValueError("n must be at most 24")
    codes = np.arange(2**n)[:, None]
    shifts = np.arange(n - 1, -1, -1)[None, :]
    return ((codes >> shifts) & 1).astype(np.float64)


def encoder_patterns(n: int = 4) -> FloatArray:
    """The patterns of the ``n``-``log2 n``-``n`` encoder problem.

    Two visible groups of ``n`` units each show the same one-hot code; a Boltzmann machine
    must route that code through a few hidden units (Ackley, Hinton and Sejnowski 1985).

    Parameters
    ----------
    n : int
        The size of each group.

    Returns
    -------
    numpy.ndarray
        ``(n, 2 n)``: row ``i`` has units ``i`` and ``n + i`` on.

    Examples
    --------
    >>> encoder_patterns(2)
    array([[1., 0., 1., 0.],
           [0., 1., 0., 1.]])
    """
    _validation.integer(n, "n", minimum=2)
    eye = np.eye(n)
    return np.concatenate([eye, eye], axis=1)


def bars_and_stripes(size: int = 4) -> FloatArray:
    """Every bars-and-stripes image of side ``size``, flattened.

    Each image fills some subset of its columns (bars) or of its rows (stripes); the blank
    and the full image arise both ways and appear once. There are ``2**(size + 1) - 2``.
    MacKay (2003), *Information Theory, Inference, and Learning Algorithms*, ch. 43.

    Parameters
    ----------
    size : int
        The side length; ``4`` gives 30 images of 16 pixels.

    Returns
    -------
    numpy.ndarray
        ``(2**(size + 1) - 2, size * size)``.

    Examples
    --------
    >>> bars_and_stripes(2).shape
    (6, 4)
    """
    return bars_distribution(size, p=0.5).patterns


def bars_distribution(size: int = 4, p: float = 0.2, p_vertical: float = 0.5) -> BarsDistribution:
    """The exact distribution of the bars problem.

    An image picks vertical bars with probability ``p_vertical`` (horizontal otherwise),
    then turns each of its ``size`` bars on independently with probability ``p``
    (Hinton, Dayan, Frey and Neal 1995, *Science* 268, 1158).

    Parameters
    ----------
    size : int
        The side length.
    p : float
        The probability that each bar is on, in ``(0, 1)``.
    p_vertical : float
        The probability of the vertical orientation, in ``(0, 1)``.

    Returns
    -------
    BarsDistribution
        The support and its probabilities.

    Examples
    --------
    >>> d = bars_distribution(4)
    >>> d.patterns.shape, round(float(d.probabilities.sum()), 12)
    ((30, 16), 1.0)
    """
    _validation.integer(size, "size", minimum=2)
    for value, name in ((p, "p"), (p_vertical, "p_vertical")):
        _validation.probability(value, name)
        if value in (0, 1):
            raise ValueError(f"{name} must be strictly between 0 and 1")
    on = all_binary_states(size)
    k = on.sum(axis=1)
    weight = p**k * (1 - p) ** (size - k)
    vertical = np.repeat(on[:, None, :], size, axis=1).reshape(len(on), -1)
    horizontal = np.repeat(on[:, :, None], size, axis=2).reshape(len(on), -1)
    images = np.concatenate([vertical, horizontal])
    probs = np.concatenate([p_vertical * weight, (1 - p_vertical) * weight])
    patterns, inverse = np.unique(images, axis=0, return_inverse=True)
    merged = np.zeros(len(patterns))
    np.add.at(merged, inverse.ravel(), probs)
    return BarsDistribution(patterns=patterns, probabilities=merged)


def bars(
    n: int,
    size: int = 4,
    p: float = 0.2,
    p_vertical: float = 0.5,
    seed: int = DEFAULT_SEED,
) -> FloatArray:
    """Sample ``n`` flattened images of the bars problem (see :func:`bars_distribution`).

    Parameters
    ----------
    n : int
        The number of images.
    size : int
        The side length in pixels.
    p : float
        The probability that each bar is on, in ``(0, 1)``.
    p_vertical : float
        The probability of the vertical orientation, in ``(0, 1)``.
    seed : int
        The seed of the draw.

    Returns
    -------
    numpy.ndarray
        ``(n, size * size)`` binary images.

    Examples
    --------
    >>> bars(3, seed=0).shape
    (3, 16)
    """
    _validation.integer(n, "n", minimum=1)
    _validation.seed(seed)
    dist = bars_distribution(size, p, p_vertical)
    rng = np.random.default_rng(seed)
    return dist.patterns[rng.choice(len(dist.patterns), size=n, p=dist.probabilities)]


def sprites(
    n: int,
    size: int = 8,
    positions: int = 5,
    scales: tuple[float, ...] = (0.7, 1.0, 1.4),
    seed: int = DEFAULT_SEED,
) -> SpriteImages:
    """Grey images of one Gaussian blob with independent position and scale factors.

    A tiny, face-free stand-in for the dSprites benchmark of Higgins et al. (2017): the
    generating factors are known, so a disentanglement metric can be computed.

    Parameters
    ----------
    n : int
        The number of images.
    size : int
        The side length in pixels.
    positions : int
        The number of levels of each of the column and row factors.
    scales : tuple of float
        The blob widths (standard deviations in pixels), one per scale level.
    seed : int
        The seed of the factor draw.

    Returns
    -------
    SpriteImages
        The images and their factors.

    Examples
    --------
    >>> s = sprites(4, seed=0)
    >>> s.images.shape, s.factors.shape, s.levels
    ((4, 8, 8), (4, 3), (5, 5, 3))
    """
    _validation.integer(n, "n", minimum=1)
    _validation.integer(size, "size", minimum=4)
    _validation.integer(positions, "positions", minimum=2)
    _validation.seed(seed)
    if len(scales) < 1:
        raise ValueError("scales must not be empty")
    for s in scales:
        _validation.positive(s, "scales")
    rng = np.random.default_rng(seed)
    levels = (positions, positions, len(scales))
    factors = np.stack([rng.integers(0, m, size=n) for m in levels], axis=1).astype(np.int64)
    return SpriteImages(images=render_sprites(factors, size, positions, scales), factors=factors,
                   levels=levels)  # fmt: skip


def render_sprites(
    factors: IntArray,
    size: int = 8,
    positions: int = 5,
    scales: tuple[float, ...] = (0.7, 1.0, 1.4),
) -> FloatArray:
    """Draw the blob of each row of factor levels (column, row, scale), as in :func:`sprites`.

    Parameters
    ----------
    factors : numpy.ndarray
        ``(n, 3)`` integer levels of the column, row and scale, each counted from 0.
    size : int
        The side length in pixels.
    positions : int
        The number of levels of each of the column and row factors.
    scales : tuple of float
        The blob widths (standard deviations in pixels), one per scale level.

    Returns
    -------
    numpy.ndarray
        ``(n, size, size)`` images in ``[0, 1]``.

    Examples
    --------
    >>> import numpy as np
    >>> img = render_sprites(np.array([[0, 4, 1]]))
    >>> img.shape, float(img[0, 6, 1].round(3))
    ((1, 8, 8), 0.779)
    """
    _validation.array(factors, "factors", shape=(None, 3), kind="iu")
    centres = np.linspace(1.5, size - 2.5, positions)
    width = np.asarray(scales, dtype=np.float64)
    grid = np.arange(size, dtype=np.float64)
    cx = centres[factors[:, 0]][:, None, None]
    cy = centres[factors[:, 1]][:, None, None]
    w = width[factors[:, 2]][:, None, None]
    d2 = (grid[None, None, :] - cx) ** 2 + (grid[None, :, None] - cy) ** 2
    out: FloatArray = np.exp(-d2 / (2 * w**2))
    return out


def topic_sentences(
    n: int,
    min_words: int = 3,
    max_words: int = 6,
    seed: int = DEFAULT_SEED,
) -> TopicSentences:
    """Synthetic sentences: each picks one topic, then draws all its words from that topic.

    The topic is a global latent variable, which a text VAE can store in its code, yet an
    autoregressive decoder can also infer it from the first word: the setting in which
    Bowman et al. (2016) observed posterior collapse.

    Parameters
    ----------
    n : int
        The number of sentences.
    min_words, max_words : int
        The range of sentence lengths in words.
    seed : int
        The seed of the draw.

    Returns
    -------
    TopicSentences
        Token ids of width ``max_words + 2`` (start and end symbols included).

    Examples
    --------
    >>> t = topic_sentences(2, seed=0)
    >>> t.tokens.shape, len(t.vocab)
    ((2, 8), 27)
    """
    _validation.integer(n, "n", minimum=1)
    _validation.integer(min_words, "min_words", minimum=1)
    _validation.integer(max_words, "max_words", minimum=min_words)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    vocab = ("<pad>", "<s>", "</s>") + tuple(w for ws in TOPIC_WORDS.values() for w in ws)
    per_topic = len(next(iter(TOPIC_WORDS.values())))
    weights = 1.0 / np.arange(1, per_topic + 1)
    weights /= weights.sum()
    topics = rng.integers(0, len(TOPIC_WORDS), size=n).astype(np.int64)
    lengths = rng.integers(min_words, max_words + 1, size=n)
    tokens = np.zeros((n, max_words + 2), dtype=np.int64)
    tokens[:, 0] = 1
    for i in range(n):
        words = 3 + topics[i] * per_topic + rng.choice(per_topic, size=lengths[i], p=weights)
        tokens[i, 1 : lengths[i] + 1] = words
        tokens[i, lengths[i] + 1] = 2
    return TopicSentences(tokens=tokens, topics=topics, vocab=vocab)
