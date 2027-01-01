"""Sparse coding (Olshausen and Field 1996): explain each input with a few active features.

Each input is modelled as a sum of dictionary atoms, and the code minimizes

.. math::

    \\tfrac12 \\lVert x - a D \\rVert^2 + \\lambda \\lVert a \\rVert_1 .

There may be more atoms than pixels: the penalty picks out one code among the many that
reconstruct the input. :func:`sparse_codes` solves for the code by proximal gradient steps
(ISTA), and :func:`train_sparse_coding` alternates it with gradient steps on the dictionary.
On whitened image patches the atoms become small localized features, many of them short edges,
whereas principal components spread over the whole patch. The paper compared its atoms with the
receptive fields of simple cells in the visual cortex.

References
----------
Olshausen, B. A. and Field, D. J. (1996). Emergence of simple-cell receptive field properties
by learning a sparse code for natural images. *Nature* 381(6583), 607-609.
"""

from __future__ import annotations

import numpy as np

from ... import _validation
from ...constants import DEFAULT_SEED
from ..core.base import FloatArray, SparseCoding

__all__ = ["dead_leaves_patches", "sparse_codes", "train_sparse_coding", "whiten"]


def dead_leaves_patches(n: int, size: int = 8, seed: int = DEFAULT_SEED) -> FloatArray:
    """Draw patches of "dead leaves" images: discs of random grey that hide each other.

    Occluding objects of every size give edges at all positions and angles, the feature of
    natural images that sparse coding picks up. Radii follow a :math:`r^{-3}` law, which
    makes the statistics nearly the same at every scale.

    Parameters
    ----------
    n : int
        The number of patches.
    size : int
        The side length in pixels.
    seed : int
        The random seed.

    Returns
    -------
    numpy.ndarray
        ``(n, size * size)`` flattened patches with grey levels in ``[0, 1]``.

    Examples
    --------
    >>> x = dead_leaves_patches(5, size=8, seed=0)
    >>> x.shape, bool(x.min() >= 0 and x.max() <= 1)
    ((5, 64), True)
    """
    _validation.integer(n, "n", minimum=1)
    _validation.integer(size, "size", minimum=2)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    # Supersample twofold so that edges are antialiased.
    grid = (np.arange(2 * size) + 0.5) / 2
    y, x = np.meshgrid(grid, grid, indexing="ij")
    small, large = size / 4, 4.0 * size
    fine = np.full((n, 2 * size, 2 * size), 0.5)
    for _ in range(60):
        u = rng.random((n, 1, 1))
        radius = (small**-2 - u * (small**-2 - large**-2)) ** -0.5
        # Centres are uniform over the square that a disc of this radius can touch.
        cy, cx = (rng.random((2, n, 1, 1)) * (size + 2 * radius)) - radius
        inside = (y - cy) ** 2 + (x - cx) ** 2 < radius**2
        fine = np.where(inside, rng.random((n, 1, 1)), fine)
    out: FloatArray = fine.reshape(n, size, 2, size, 2).mean(axis=(2, 4)).reshape(n, -1)
    return out


def whiten(data: FloatArray, ridge: float = 0.01) -> FloatArray:
    """Remove the mean and the pixel correlations (ZCA whitening).

    Neighbouring pixels are strongly correlated, and that would dominate the squared error.

    Parameters
    ----------
    data : numpy.ndarray
        ``(n, d)`` inputs.
    ridge : float
        Added to the covariance eigenvalues, as a fraction of the largest, so that noise in
        directions with almost no variance is not amplified.

    Returns
    -------
    numpy.ndarray
        ``(n, d)`` whitened inputs, still in pixel coordinates.

    Examples
    --------
    >>> import numpy as np
    >>> z = whiten(np.random.default_rng(0).normal(size=(500, 2)) @ [[2.0, 1.0], [0.0, 1.0]], 1e-9)
    >>> np.allclose(z.T @ z / 500, np.eye(2), atol=1e-6)
    True
    """
    _validation.array(data, "data", ndim=2, kind="f")
    _validation.positive(ridge, "ridge")
    centred = data - data.mean(axis=0)
    values, vectors = np.linalg.eigh(centred.T @ centred / len(data))
    scale = 1.0 / np.sqrt(values + ridge * values[-1])
    out: FloatArray = centred @ (vectors * scale) @ vectors.T
    return out


def sparse_codes(
    x: FloatArray, dictionary: FloatArray, penalty: float, steps: int = 100
) -> FloatArray:
    """Find the sparse code of each input by iterative soft thresholding (ISTA).

    Each step is a gradient step on the squared error, followed by shrinking every
    coefficient towards zero, which sets the small ones exactly to zero.

    Parameters
    ----------
    x : numpy.ndarray
        ``(n, d)`` inputs.
    dictionary : numpy.ndarray
        ``(k, d)`` atoms, one per row.
    penalty : float
        The weight :math:`\\lambda` of the L1 penalty.
    steps : int
        The number of iterations.

    Returns
    -------
    numpy.ndarray
        ``(n, k)`` codes.

    Examples
    --------
    With orthonormal atoms the answer is the soft-thresholded projection:

    >>> import numpy as np
    >>> sparse_codes(np.array([[2.0, -0.3]]), np.eye(2), penalty=0.5).round(6).tolist()
    [[1.5, 0.0]]
    """
    _validation.array(dictionary, "dictionary", ndim=2, kind="f")
    _validation.array(x, "x", shape=(None, dictionary.shape[1]), kind="f")
    _validation.positive(penalty, "penalty")
    _validation.integer(steps, "steps", minimum=1)
    gram = dictionary @ dictionary.T
    rate = 1.0 / np.linalg.norm(gram, 2)
    projection = x @ dictionary.T
    codes: FloatArray = np.zeros_like(projection)
    for _ in range(steps):
        moved = codes + rate * (projection - codes @ gram)
        codes = np.maximum(moved - rate * penalty, 0.0) - np.maximum(-moved - rate * penalty, 0.0)
    return codes


def train_sparse_coding(
    data: FloatArray,
    n_atoms: int,
    penalty: float,
    steps: int,
    lr: float = 0.5,
    batch_size: int = 100,
    code_steps: int = 50,
    seed: int = DEFAULT_SEED,
) -> SparseCoding:
    """Learn a dictionary by alternating sparse codes and gradient steps on the atoms.

    Parameters
    ----------
    data : numpy.ndarray
        ``(n, d)`` inputs, usually whitened with :func:`whiten`.
    n_atoms : int
        The number of atoms; more than ``d`` makes the code overcomplete.
    penalty : float
        The weight :math:`\\lambda` of the L1 penalty.
    steps : int
        The number of dictionary updates.
    lr : float
        The step size of an atom, divided by how strongly the atom was used so far.
    batch_size : int
        The number of inputs per update (sampled with replacement).
    code_steps : int
        The ISTA iterations per update.
    seed : int
        The seed of the first atoms and of the minibatches.

    Returns
    -------
    SparseCoding
        The unit-norm atoms and the objective at every step.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> x = rng.laplace(size=(500, 3)) * (rng.random((500, 3)) < 0.3)
    >>> r = train_sparse_coding(x, n_atoms=3, penalty=0.1, steps=200)
    >>> r.dictionary.shape, bool(np.abs(r.dictionary).max(axis=1).min() > 0.95)
    ((3, 3), True)
    """
    _validation.array(data, "data", ndim=2, kind="f")
    _validation.integer(n_atoms, "n_atoms", minimum=1)
    _validation.positive(penalty, "penalty")
    _validation.integer(steps, "steps", minimum=1)
    _validation.positive(lr, "lr")
    _validation.integer(batch_size, "batch_size", minimum=1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    atoms: FloatArray = rng.normal(size=(n_atoms, data.shape[1]))
    atoms /= np.linalg.norm(atoms, axis=1, keepdims=True)
    usage = np.ones(n_atoms)
    losses = np.empty(steps)
    for step in range(steps):
        batch = data[rng.integers(0, len(data), size=batch_size)]
        codes = sparse_codes(batch, atoms, penalty, code_steps)
        residual = batch - codes @ atoms
        losses[step] = (
            0.5 * (residual**2).sum(axis=1) + penalty * np.abs(codes).sum(axis=1)
        ).mean()
        usage = 0.95 * usage + 0.05 * (codes**2).sum(axis=0)
        atoms = atoms + lr * (codes.T @ residual) / (usage[:, None] + 1e-3)
        # Unit norm: otherwise long atoms with tiny codes would escape the penalty.
        atoms /= np.linalg.norm(atoms, axis=1, keepdims=True)
    return SparseCoding(dictionary=atoms, penalty=penalty, losses=losses)
