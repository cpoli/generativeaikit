"""Three ways around the quadratic cost of attention: hashing, projection, random features.

Each function takes plain arrays and approximates
:func:`~generativeaikit.attention.utils.heads.probabilities` times the values, so its error
can be measured against exact attention.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.attention.utils.heads import Array, BoolArray, Rng, as_generator
from generativeaikit.constants import DEFAULT_SEED

__all__ = [
    "linformer_attention",
    "lsh_buckets",
    "lsh_mask",
    "orthogonal_gaussians",
    "performer_attention",
    "positive_features",
]


def lsh_buckets(
    x: npt.ArrayLike, n_buckets: int, rounds: int = 1, rng: Rng = DEFAULT_SEED
) -> npt.NDArray[np.int64]:
    """Angular hash buckets: ``argmax([xR; -xR])`` for a random matrix ``R``.

    Vectors at a small angle share a bucket with high probability.

    Parameters
    ----------
    x : array_like
        ``(S, d)`` vectors; only their directions matter.
    n_buckets : int
        The number of buckets, even.
    rounds : int
        The number of independent hashes (default 1).
    rng : numpy.random.Generator or int
        The generator, or the seed, of the rotations.

    Returns
    -------
    numpy.ndarray
        ``(rounds, S)`` bucket ids in ``0 .. n_buckets - 1``.

    Raises
    ------
    ValueError
        ``n_buckets`` is odd.

    References
    ----------
    N. Kitaev, L. Kaiser and A. Levskaya, "Reformer: the efficient transformer", *ICLR*,
    2020, sec. 2.

    Examples
    --------
    >>> b = lsh_buckets([[1.0, 0.0], [2.0, 0.0], [-1.0, 0.0]], 2, rng=0)[0]
    >>> bool(b[0] == b[1]), bool(b[0] == b[2])
    (True, False)
    """
    _validation.integer(n_buckets, "n_buckets", minimum=2)
    _validation.integer(rounds, "rounds", minimum=1)
    if n_buckets % 2:
        raise ValueError(f"n_buckets must be even, not {n_buckets}")
    v = np.asarray(x, dtype=float)
    R = as_generator(rng).normal(size=(rounds, v.shape[-1], n_buckets // 2))
    xr = v @ R
    return np.asarray(np.concatenate([xr, -xr], axis=-1).argmax(-1), dtype=np.int64)


def lsh_mask(buckets: npt.ArrayLike) -> BoolArray:
    """The attention mask of LSH attention: pairs that never share a bucket are blocked.

    Parameters
    ----------
    buckets : array_like
        ``(rounds, S)`` ids from :func:`lsh_buckets`.

    Returns
    -------
    numpy.ndarray
        ``(S, S)``, ``True`` where the two positions differ in every round.

    Examples
    --------
    >>> lsh_mask([[0, 0, 1]]).astype(int).tolist()
    [[0, 0, 1], [0, 0, 1], [1, 1, 0]]
    """
    b = np.asarray(buckets)
    out: BoolArray = (b[:, :, None] != b[:, None, :]).all(0)
    return out


def _softmax(s: Array) -> Array:
    e = np.exp(s - s.max(-1, keepdims=True))
    out: Array = e / e.sum(-1, keepdims=True)
    return out


def linformer_attention(
    q: npt.ArrayLike, k: npt.ArrayLike, v: npt.ArrayLike, e: npt.ArrayLike, f: npt.ArrayLike
) -> Array:
    """Attention over ``m`` mixtures of the keys: ``softmax(Q (E K)^T / sqrt(d)) F V``.

    Parameters
    ----------
    q : array_like
        ``(T, d)`` queries.
    k : array_like
        ``(S, d)`` keys.
    v : array_like
        ``(S, d_v)`` values.
    e, f : array_like
        ``(m, S)`` projections of the keys and of the values along the sequence.

    Returns
    -------
    numpy.ndarray
        ``(T, d_v)`` output, at a cost of ``T m`` scores.

    References
    ----------
    S. Wang et al., "Linformer: self-attention with linear complexity", arXiv:2006.04768,
    2020, eq. 7.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).normal(size=(6, 4))
    >>> linformer_attention(x, x, x, np.ones((2, 6)) / 6, np.ones((2, 6)) / 6).shape
    (6, 4)
    """
    qa, ka, va, ea, fa = (np.asarray(a, dtype=float) for a in (q, k, v, e, f))
    p = _softmax(qa @ (ea @ ka).T / np.sqrt(qa.shape[-1]))
    return np.asarray(p @ (fa @ va))


def orthogonal_gaussians(m: int, d: int, rng: Rng = DEFAULT_SEED) -> Array:
    """``m`` Gaussian directions in ``d`` dimensions, orthogonal within each block of ``d``.

    Each row has the distribution of ``N(0, I_d)``; orthogonality only lowers the variance of
    averages over the rows.

    Parameters
    ----------
    m : int
        The number of directions.
    d : int
        The dimension.
    rng : numpy.random.Generator or int
        The generator, or the seed.

    Returns
    -------
    numpy.ndarray
        ``(m, d)`` directions.

    References
    ----------
    K. Choromanski et al., "Rethinking attention with Performers", *ICLR*, 2021, sec. 2.4.

    Examples
    --------
    >>> import numpy as np
    >>> w = orthogonal_gaussians(4, 4, rng=0)
    >>> gram = w @ w.T
    >>> bool(np.allclose(gram, np.diag(np.diag(gram)), atol=1e-12))
    True
    """
    _validation.integer(m, "m", minimum=1)
    _validation.integer(d, "d", minimum=1)
    gen = as_generator(rng)
    blocks = []
    for _ in range(-(-m // d)):
        g = gen.normal(size=(d, d))
        qr, r = np.linalg.qr(g)
        directions = (qr * np.sign(np.diag(r))).T
        blocks.append(directions * np.linalg.norm(gen.normal(size=(d, d)), axis=1)[:, None])
    return np.concatenate(blocks)[:m]


def positive_features(x: npt.ArrayLike, omega: npt.ArrayLike) -> Array:
    r"""The FAVOR+ features ``exp(w . x - |x|^2 / 2) / sqrt(m)``.

    Their inner products estimate the softmax kernel without bias,
    :math:`\mathbb E[\phi(x) \cdot \phi(y)] = e^{x \cdot y}`, and are never negative.

    Parameters
    ----------
    x : array_like
        ``(S, d)`` vectors.
    omega : array_like
        ``(m, d)`` directions, from :func:`orthogonal_gaussians`.

    Returns
    -------
    numpy.ndarray
        ``(S, m)`` positive features.

    References
    ----------
    K. Choromanski et al., "Rethinking attention with Performers", *ICLR*, 2021, lemma 1.

    Examples
    --------
    >>> import numpy as np
    >>> x, y = np.array([[0.3, 0.1]]), np.array([[0.2, -0.4]])
    >>> w = orthogonal_gaussians(20_000, 2, rng=0)
    >>> estimate = (positive_features(x, w) @ positive_features(y, w).T).item()
    >>> bool(np.isclose(estimate, np.exp((x @ y.T).item()), rtol=0.02))
    True
    """
    a, w = np.asarray(x, dtype=float), np.asarray(omega, dtype=float)
    log_phi = a @ w.T - 0.5 * (a**2).sum(-1, keepdims=True)
    return np.asarray(np.exp(log_phi) / np.sqrt(len(w)))


def performer_attention(
    q: npt.ArrayLike,
    k: npt.ArrayLike,
    v: npt.ArrayLike,
    omega: npt.ArrayLike,
    causal: bool = False,
) -> Array:
    """Softmax attention estimated with :func:`positive_features`, linear in the length.

    Parameters
    ----------
    q : array_like
        ``(T, d)`` queries.
    k : array_like
        ``(S, d)`` keys.
    v : array_like
        ``(S, d_v)`` values.
    omega : array_like
        ``(m, d)`` random directions.
    causal : bool
        Let query ``i`` see keys up to ``i`` only, with running sums (default ``False``).

    Returns
    -------
    numpy.ndarray
        ``(T, d_v)`` output.

    References
    ----------
    K. Choromanski et al., "Rethinking attention with Performers", *ICLR*, 2021.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.random.default_rng(0).normal(size=(6, 4))
    >>> w = orthogonal_gaussians(64, 4, rng=0)
    >>> out = performer_attention(x, x, x, w, causal=True)
    >>> bool(np.allclose(out[0], x[0]))
    True
    """
    qa, ka, va = (np.asarray(a, dtype=float) for a in (q, k, v))
    root = qa.shape[-1] ** 0.25
    fq, fk = positive_features(qa / root, omega), positive_features(ka / root, omega)
    if causal:
        kv = np.cumsum(fk[:, :, None] * va[:, None, :], axis=0)
        norm = np.cumsum(fk, axis=0)
        return np.asarray(np.einsum("tm,tmd->td", fq, kv) / (fq * norm).sum(-1, keepdims=True))
    return np.asarray(fq @ (fk.T @ va) / (fq @ fk.sum(0))[:, None])
