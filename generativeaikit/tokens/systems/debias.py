"""Measuring and removing a bias direction (Bolukbasi et al., 2016).

Embeddings learn the associations of their corpus, including social ones.
Bolukbasi et al. find a bias direction :math:`g` as the top principal
component of the differences of defining pairs (he/she, man/woman), then

* **neutralize** words that should carry no such component,
  :math:`w \\leftarrow (w - (w\\cdot g) g) / \\lVert\\cdot\\rVert`, and
* **equalize** pairs so they differ only along :math:`g`: with
  :math:`\\mu` the pair mean and :math:`\\nu = \\mu - (\\mu\\cdot g) g`,

.. math::

   w \\leftarrow \\nu + \\sqrt{1 - \\lVert\\nu\\rVert^2}\\,
   \\frac{(w - \\mu)_g}{\\lVert (w - \\mu)_g \\rVert}.

Gonen and Goldberg (2019) showed that bias remains recoverable from the
neighbourhood structure after this projection: it hides the direction, not
the association.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit.tokens.core.base import Embeddings

__all__ = ["bias_direction", "direct_bias", "equalize", "neutralize"]

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    FloatArray = np.ndarray


def bias_direction(emb: Embeddings, pairs: Sequence[tuple[str, str]]) -> FloatArray:
    """Top principal component of the centred unit vectors of each defining pair.

    The sign is chosen so that the first word of the first pair projects positively.

    Parameters
    ----------
    emb
        The word vectors; they are scaled to unit length first.
    pairs
        Word pairs that differ in the attribute, such as ``("he", "she")``.

    Returns
    -------
    numpy.ndarray
        The direction :math:`g`, a unit vector of shape ``(dim,)``.

    Raises
    ------
    ValueError
        ``pairs`` is empty.
    KeyError
        A word is not in the vocabulary.

    Examples
    --------
    >>> import numpy as np
    >>> e = Embeddings(("he", "she", "king", "queen"),
    ...                np.array([[1.0, 1, 0], [-1, 1, 0], [1, 0, 1], [-1, 0, 1]]))
    >>> np.round(bias_direction(e, [("he", "she"), ("king", "queen")]), 6).tolist()
    [1.0, 0.0, 0.0]
    """
    if not pairs:
        raise ValueError("pairs must hold at least one defining pair")
    U = emb.unit()
    rows = []
    for a, b in pairs:
        ua, ub = U[emb.index(a)], U[emb.index(b)]
        mu = (ua + ub) / 2
        rows += [ua - mu, ub - mu]
    _, _, Vt = np.linalg.svd(np.array(rows), full_matrices=False)
    g = Vt[0]
    a0 = pairs[0][0]
    return np.asarray(g * np.sign(U[emb.index(a0)] @ g or 1.0))


def direct_bias(emb: Embeddings, words: Sequence[str], g: FloatArray) -> float:
    """Mean ``|cos(w, g)|`` over ``words``: Bolukbasi et al.'s DirectBias with c = 1.

    Parameters
    ----------
    emb
        The word vectors; they are scaled to unit length first.
    words
        Words that should be neutral, such as occupations.
    g
        Bias direction, shape ``(dim,)``, for example from :func:`bias_direction`; its length does
        not matter.

    Returns
    -------
    float
        Between 0 (no component along ``g``) and 1 (every word parallel to ``g``).

    Raises
    ------
    KeyError
        A word is not in the vocabulary.

    Examples
    --------
    >>> import numpy as np
    >>> e = Embeddings(("a", "b"), np.array([[1.0, 0.0], [0.0, 1.0]]))
    >>> direct_bias(e, ["a", "b"], np.array([1.0, 0.0]))
    0.5
    """
    U = emb.unit()
    gu = g / np.linalg.norm(g)
    return float(np.mean([abs(U[emb.index(w)] @ gu) for w in words]))


def neutralize(emb: Embeddings, words: Sequence[str], g: FloatArray) -> Embeddings:
    """Unit vectors with the ``g`` component removed from ``words`` (others are only normalised).

    Parameters
    ----------
    emb
        The word vectors; they are scaled to unit length first.
    words
        Words to make neutral.
    g
        Bias direction, shape ``(dim,)``, for example from :func:`bias_direction`; its length does
        not matter.

    Returns
    -------
    generativeaikit.tokens.core.base.Embeddings
        New unit vectors for every word; ``emb`` is unchanged.

    Raises
    ------
    KeyError
        A word is not in the vocabulary.

    References
    ----------
    T. Bolukbasi, K.-W. Chang, J. Zou, V. Saligrama and A. Kalai, "Man is to
    computer programmer as woman is to homemaker? Debiasing word
    embeddings", *NeurIPS* 2016, 4349-4357.

    Examples
    --------
    >>> import numpy as np
    >>> e = Embeddings(("nurse",), np.array([[1.0, 1.0]]))
    >>> out = neutralize(e, ["nurse"], np.array([1.0, 0.0]))
    >>> np.round(out.vectors, 6).tolist()
    [[0.0, 1.0]]
    """
    gu = g / np.linalg.norm(g)
    U = emb.unit().copy()
    for w in words:
        k = emb.index(w)
        v = U[k] - (U[k] @ gu) * gu
        n = np.linalg.norm(v)
        U[k] = v / n if n > 0 else v
    return Embeddings(emb.words, U, emb.losses)


def equalize(emb: Embeddings, pairs: Sequence[tuple[str, str]], g: FloatArray) -> Embeddings:
    """Unit vectors in which each pair is symmetric about the subspace orthogonal to ``g``.

    After equalizing, both words of a pair are equidistant from every
    neutralized word.

    Parameters
    ----------
    emb
        The word vectors; they are scaled to unit length first.
    pairs
        Word pairs that differ in the attribute, such as ``("he", "she")``.
    g
        Bias direction, shape ``(dim,)``, for example from :func:`bias_direction`; its length does
        not matter.

    Returns
    -------
    generativeaikit.tokens.core.base.Embeddings
        New unit vectors for every word; those outside ``pairs`` are only normalised.

    Raises
    ------
    KeyError
        A word is not in the vocabulary.

    Examples
    --------
    >>> import numpy as np
    >>> e = Embeddings(("he", "she"), np.array([[1.0, 0.5], [-1.0, 0.1]]))
    >>> out = equalize(e, [("he", "she")], np.array([1.0, 0.0]))
    >>> bool(abs(out.vectors[0, 1] - out.vectors[1, 1]) < 1e-12)
    True
    """
    gu = g / np.linalg.norm(g)
    U = emb.unit().copy()
    for a, b in pairs:
        ia, ib = emb.index(a), emb.index(b)
        mu = (U[ia] + U[ib]) / 2
        nu = mu - (mu @ gu) * gu
        scale = np.sqrt(max(1.0 - nu @ nu, 0.0))
        for k in (ia, ib):
            along = ((U[k] - mu) @ gu) * gu
            n = np.linalg.norm(along)
            U[k] = nu + scale * (along / n if n > 0 else along)
    return Embeddings(emb.words, U, emb.losses)
