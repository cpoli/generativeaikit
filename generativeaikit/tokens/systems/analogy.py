"""Word analogies by vector offsets (Mikolov, Yih and Zweig, 2013).

If embeddings encode relations as directions, then "a is to b as c is to ?"
is answered by the word closest to :math:`b - a + c`. On unit vectors this is
3CosAdd,

.. math::

   d^\\star = \\arg\\max_{d \\notin \\{a, b, c\\}}
   \\cos(d, b) - \\cos(d, a) + \\cos(d, c).

Tiny vectors trained on one play-sized corpus rarely put the answer first,
so the tests and examples report its *rank* among all candidates.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.tokens.core.base import Embeddings

__all__ = ["analogy", "analogy_rank"]


def _scores(emb: Embeddings, a: str, b: str, c: str) -> np.ndarray:
    U = emb.unit()
    s: np.ndarray = U @ (U[emb.index(b)] - U[emb.index(a)] + U[emb.index(c)])
    s[[emb.index(a), emb.index(b), emb.index(c)]] = -np.inf
    return s


def analogy(emb: Embeddings, a: str, b: str, c: str, k: int = 5) -> list[str]:
    """The ``k`` best answers to ``a : b :: c : ?`` by 3CosAdd, the query words excluded.

    Parameters
    ----------
    emb
        The word vectors; they are scaled to unit length first.
    a, b, c
        The query words: ``a`` is to ``b`` as ``c`` is to the answer.
    k
        Number of answers, at most ``len(emb.words) - 3``.

    Returns
    -------
    list of str
        The answers, best first.

    Raises
    ------
    KeyError
        A word is not in the vocabulary.

    References
    ----------
    T. Mikolov, W. Yih and G. Zweig, "Linguistic regularities in continuous
    space word representations", *NAACL-HLT* 2013, 746-751.

    Examples
    --------
    >>> import numpy as np
    >>> e = Embeddings(("man", "king", "woman", "queen", "fish"),
    ...                np.array([[1.0, 0, 0], [1, 1, 0], [0, 0, 1], [0, 1, 1], [1, -1, 1]]))
    >>> analogy(e, "man", "king", "woman", k=1)
    ['queen']
    """
    _validation.integer(k, "k", minimum=1)
    order = np.argsort(-_scores(emb, a, b, c), kind="stable")[:k]
    return [emb.words[i] for i in order]


def analogy_rank(emb: Embeddings, a: str, b: str, c: str, d: str) -> int:
    """Rank of ``d`` (1 = best) among the candidate answers to ``a : b :: c : ?``.

    Parameters
    ----------
    emb
        The word vectors; they are scaled to unit length first.
    a, b, c
        The query words: ``a`` is to ``b`` as ``c`` is to the answer.
    d
        The expected answer, different from the query words.

    Returns
    -------
    int
        One more than the number of candidates that score above ``d``.

    Raises
    ------
    KeyError
        A word is not in the vocabulary.

    Examples
    --------
    >>> import numpy as np
    >>> e = Embeddings(("man", "king", "woman", "queen", "fish"),
    ...                np.array([[1.0, 0, 0], [1, 1, 0], [0, 0, 1], [0, 1, 1], [1, -1, 1]]))
    >>> analogy_rank(e, "man", "king", "woman", "fish")
    2
    """
    s = _scores(emb, a, b, c)
    return int((s > s[emb.index(d)]).sum()) + 1
