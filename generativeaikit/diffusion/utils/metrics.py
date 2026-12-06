"""Sample-quality metrics for the 2D and token experiments."""

from __future__ import annotations

import numpy as np

from generativeaikit.diffusion.core.base import FloatArray, GaussianMixture, IntArray

__all__ = ["dyck_valid", "mmd", "mode_coverage"]


def dyck_valid(tokens: IntArray) -> np.ndarray:
    """Whether each row is a balanced bracket string (type ``j`` opens ``2j``, closes ``2j+1``).

    Examples
    --------
    >>> dyck_valid(np.array([[0, 2, 3, 1], [0, 3, 2, 1], [0, 0, 1, 1]])).tolist()
    [True, False, True]
    """
    out = np.zeros(len(tokens), dtype=bool)
    for r, row in enumerate(tokens):
        stack: list[int] = []
        ok = True
        for tok in row.tolist():
            if tok % 2 == 0:
                stack.append(tok)
            elif stack and stack[-1] == tok - 1:
                stack.pop()
            else:
                ok = False
                break
        out[r] = ok and not stack
    return out


def mode_coverage(x: FloatArray, mixture: GaussianMixture, radius: float = 3.0) -> FloatArray:
    """The fraction of samples assigned to each component within ``radius`` stds of it.

    Each sample goes to its nearest mean; samples farther than ``radius * std`` from every
    mean count as off-manifold and land in no mode.

    Examples
    --------
    >>> m = GaussianMixture(np.array([[0.0], [5.0]]), np.ones(2), 0.5)
    >>> mode_coverage(np.array([[0.1], [4.9], [5.2], [2.5]]), m).tolist()
    [0.25, 0.5]
    """
    d = np.linalg.norm(x[:, None, :] - mixture.means[None], axis=2)
    near = d.argmin(1)
    hit = d.min(1) <= radius * mixture.std
    out: FloatArray = np.bincount(near[hit], minlength=len(mixture.means)) / len(x)
    return out


def mmd(x: FloatArray, y: FloatArray, bandwidth: float = 0.5) -> float:
    """The (biased) squared maximum mean discrepancy with a Gaussian kernel.

    Zero exactly when the two empirical distributions coincide (Gretton et al. 2012).

    Examples
    --------
    >>> x = np.random.default_rng(0).normal(size=(50, 2))
    >>> mmd(x, x)
    0.0
    """

    def k(a: FloatArray, b: FloatArray) -> float:
        d2 = ((a[:, None, :] - b[None]) ** 2).sum(-1)
        return float(np.exp(-d2 / (2 * bandwidth**2)).mean())

    return max(k(x, x) + k(y, y) - 2 * k(x, y), 0.0)
