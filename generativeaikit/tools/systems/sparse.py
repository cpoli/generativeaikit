"""Sparse retrieval: an inverted index scored by coordination, IDF, TF-IDF and BM25.

References
----------
K. Spärck Jones, "A statistical interpretation of term specificity and its application
in retrieval", *Journal of Documentation* 28(1), 1972.
G. Salton and C. Buckley, "Term-weighting approaches in automatic text retrieval",
*Information Processing & Management* 24(5), 1988.
S. E. Robertson, S. Walker, S. Jones, M. Hancock-Beaulieu and M. Gatford, "Okapi at
TREC-3", *Proceedings of TREC-3*, 1994.
"""

from collections import Counter
from collections.abc import Sequence

import numpy as np

from generativeaikit import _validation
from generativeaikit.tools.core.base import Corpus, FloatArray, IntArray, SearchResult

__all__ = [
    "WEIGHTINGS",
    "InvertedIndex",
    "build_index",
    "lsa",
    "sparse_search",
    "tfidf_matrix",
    "top_k",
]

WEIGHTINGS = ("coordination", "idf", "tf-idf", "bm25")
"""The scoring functions of :meth:`InvertedIndex.scores`, in historical order."""


class InvertedIndex:
    """Postings lists in compressed sparse row form: for each term, its documents and counts.

    Build one with :func:`build_index`.

    Attributes
    ----------
    vocab : dict
        Term to term id.
    indptr : numpy.ndarray
        ``(V + 1,)``: the postings of term ``t`` are ``docs[indptr[t]:indptr[t + 1]]``.
    docs : numpy.ndarray
        Document id of every posting.
    tf : numpy.ndarray
        Term frequency of every posting.
    doc_len : numpy.ndarray
        ``(N,)`` words per document.
    """

    def __init__(
        self,
        vocab: dict[str, int],
        indptr: IntArray,
        docs: IntArray,
        tf: IntArray,
        doc_len: IntArray,
    ) -> None:
        self.vocab, self.indptr, self.docs, self.tf, self.doc_len = (
            vocab,
            indptr,
            docs,
            tf,
            doc_len,
        )
        self.n_docs = len(doc_len)
        self.df: IntArray = np.diff(indptr)
        self.avgdl = float(doc_len.mean()) if self.n_docs else 0.0
        w = self.tf * np.repeat(np.log(self.n_docs / np.maximum(self.df, 1)), self.df)
        self._norms = np.sqrt(np.bincount(self.docs, w**2, minlength=self.n_docs))

    def idf(self, term: str, kind: str = "idf") -> float:
        """Inverse document frequency of ``term``; ``0`` for an unknown term.

        ``"idf"`` is Spärck Jones's :math:`\\log(N / n_t)`; ``"bm25"`` is the
        Robertson-Spärck Jones weight :math:`\\log(1 + (N - n_t + 0.5) / (n_t + 0.5))`,
        kept positive as in Lucene.

        Parameters
        ----------
        term : str
            The word to weigh.
        kind : str, default "idf"
            ``"idf"`` or ``"bm25"``.

        Returns
        -------
        float
            The weight, in nats; ``0`` for a word outside the vocabulary.
        """
        t = self.vocab.get(term)
        if t is None:
            return 0.0
        df = float(self.df[t])
        if kind == "bm25":
            return float(np.log(1 + (self.n_docs - df + 0.5) / (df + 0.5)))
        return float(np.log(self.n_docs / df))

    def scores(
        self,
        query: Sequence[str],
        weighting: str = "bm25",
        k1: float = 1.2,
        b: float = 0.75,
    ) -> tuple[FloatArray, int]:
        """Score every document for one query, touching only the query terms' postings.

        Parameters
        ----------
        query
            Query words; repeated words count once except under ``"tf-idf"``.
        weighting
            ``"coordination"`` (number of query words matched), ``"idf"`` (sum of the
            IDFs of the matched words), ``"tf-idf"`` (cosine between
            :math:`\\mathrm{tf}\\cdot\\mathrm{idf}` vectors) or ``"bm25"``.
        k1, b
            BM25's term-frequency saturation and length normalisation.

        Returns
        -------
        tuple
            ``(N,)`` scores as a :class:`numpy.ndarray`, and how many distinct documents
            the postings contained.
        """
        if weighting not in WEIGHTINGS:
            raise ValueError(f"weighting must be one of {WEIGHTINGS}, not {weighting!r}")
        if k1 < 0:
            raise ValueError("k1 must be non-negative")
        _validation.probability(b, "b")
        out = np.zeros(self.n_docs)
        counts = Counter(query)
        q_norm = 0.0
        touched: list[IntArray] = []
        for term, qtf in counts.items():
            t = self.vocab.get(term)
            if t is None:
                continue
            lo, hi = self.indptr[t], self.indptr[t + 1]
            docs, tf = self.docs[lo:hi], self.tf[lo:hi]
            touched.append(docs)
            if weighting == "coordination":
                out[docs] += 1.0
            elif weighting == "idf":
                out[docs] += self.idf(term)
            elif weighting == "tf-idf":
                w = self.idf(term)
                out[docs] += qtf * w * tf * w
                q_norm += (qtf * w) ** 2
            else:
                norm = k1 * (1 - b + b * self.doc_len[docs] / self.avgdl)
                out[docs] += self.idf(term, "bm25") * tf * (k1 + 1) / (tf + norm)
        if weighting == "tf-idf" and q_norm > 0:
            out /= np.sqrt(q_norm) * np.where(self._norms > 0, self._norms, 1.0)
        n_touched = len(np.unique(np.concatenate(touched))) if touched else 0
        return out, n_touched


def build_index(corpus: Corpus) -> InvertedIndex:
    """Build the inverted index of ``corpus``.

    Parameters
    ----------
    corpus : Corpus
        The passages to index, already split into words; at least one.

    Returns
    -------
    InvertedIndex
        The postings of every distinct word.

    Examples
    --------
    >>> from generativeaikit.tools.core.base import Corpus
    >>> idx = build_index(Corpus(("a", "b"), (("to", "be"), ("not", "to", "to"))))
    >>> idx.df[idx.vocab["to"]], idx.tf[idx.indptr[idx.vocab["to"]] :].tolist()[:2]
    (np.int64(2), [1, 2])
    """
    if not len(corpus):
        raise ValueError("the corpus is empty")
    vocab: dict[str, int] = {}
    rows: list[tuple[int, int, int]] = []
    for d, words in enumerate(corpus.terms):
        for term, count in Counter(words).items():
            rows.append((vocab.setdefault(term, len(vocab)), d, count))
    arr = np.array(rows, dtype=np.int64).reshape(-1, 3)
    arr = arr[np.lexsort((arr[:, 1], arr[:, 0]))]
    indptr = np.zeros(len(vocab) + 1, dtype=np.int64)
    np.cumsum(np.bincount(arr[:, 0], minlength=len(vocab)), out=indptr[1:])
    doc_len = np.array([len(t) for t in corpus.terms], dtype=np.int64)
    return InvertedIndex(vocab, indptr, arr[:, 1].copy(), arr[:, 2].copy(), doc_len)


def top_k(scores: FloatArray, k: int) -> tuple[IntArray, FloatArray]:
    """Indices and values of the ``k`` largest entries of each row, best first.

    Ties go to the lower index, so rankings are reproducible.

    Parameters
    ----------
    scores : ndarray
        Scores, shape ``(Q, N)``, larger is better; shape ``(N,)`` is read as one row.
    k : int
        Entries to keep per row, at least 1; capped at ``N``.

    Returns
    -------
    tuple
        The column indices and their scores, both of shape ``(Q, min(k, N))``.

    Examples
    --------
    >>> top_k(np.array([[0.1, 0.9, 0.5, 0.9]]), 2)[0].tolist()
    [[1, 3]]
    """
    _validation.integer(k, "k", minimum=1)
    scores = np.atleast_2d(scores)
    k = min(k, scores.shape[1])
    ids = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return ids.astype(np.int64), np.take_along_axis(scores, ids, axis=1)


def sparse_search(
    index: InvertedIndex,
    queries: Sequence[Sequence[str]],
    k: int = 10,
    weighting: str = "bm25",
    k1: float = 1.2,
    b: float = 0.75,
) -> SearchResult:
    """Rank the indexed documents for each query.

    Documents that share no word with a query score ``0`` and are never preferred over a
    match; ``n_scored`` counts the documents in the query terms' postings, the work an
    inverted index actually does.

    Parameters
    ----------
    index : InvertedIndex
        The index to search, from :func:`build_index`.
    queries : sequence of sequence of str
        The ``Q`` queries, each a sequence of words.
    k : int, default 10
        Documents to return per query; capped at the number of documents.
    weighting : str, default "bm25"
        One of :data:`WEIGHTINGS`; see :meth:`InvertedIndex.scores`.
    k1 : float, default 1.2
        BM25's term-frequency saturation, non-negative.
    b : float, default 0.75
        BM25's length normalisation, in ``[0, 1]``.

    Returns
    -------
    SearchResult
        Document ids and scores of shape ``(Q, k)``, best first.

    Examples
    --------
    >>> from generativeaikit.tools.utils import shakespeare_passages
    >>> idx = build_index(shakespeare_passages(max_passages=200))
    >>> r = sparse_search(idx, [("caesar", "rome")], k=3)
    >>> r.ids.shape, bool(r.n_scored[0] < 200)
    ((1, 3), True)
    """
    rows, touched = [], []
    for q in queries:
        s, n = index.scores(q, weighting, k1, b)
        rows.append(s)
        touched.append(n)
    ids, scores = top_k(np.array(rows).reshape(len(rows), index.n_docs), k)
    return SearchResult(ids=ids, scores=scores, n_scored=np.array(touched, dtype=np.int64))


def tfidf_matrix(corpus: Corpus, n_terms: int = 2000) -> tuple[FloatArray, tuple[str, ...]]:
    """Dense ``(N, n_terms)`` TF-IDF rows over the most frequent terms, unit length.

    The vector-space model of Salton and Buckley (1988) with
    :math:`w = (1 + \\log \\mathrm{tf}) \\log(N / n_t)`.

    Parameters
    ----------
    corpus : Corpus
        The ``N`` passages.
    n_terms : int, default 2000
        Number of columns: the most frequent terms are kept, fewer if the corpus has fewer.

    Returns
    -------
    tuple
        The rows as a :class:`numpy.ndarray` (all-zero rows stay zero) and the term of
        each column.
    """
    _validation.integer(n_terms, "n_terms", minimum=1)
    freq = Counter(w for t in corpus.terms for w in t)
    terms = tuple(w for w, _ in freq.most_common(n_terms))
    col = {w: j for j, w in enumerate(terms)}
    X = np.zeros((len(corpus), len(terms)))
    for i, words in enumerate(corpus.terms):
        for w, c in Counter(words).items():
            if w in col:
                X[i, col[w]] = 1 + np.log(c)
    df = np.maximum((X > 0).sum(axis=0), 1)
    X *= np.log(len(corpus) / df)
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    out: FloatArray = X / np.where(norm > 0, norm, 1.0)
    return out, terms


def lsa(matrix: FloatArray, dim: int) -> FloatArray:
    """Latent semantic analysis: the rows of ``matrix`` in its top-``dim`` singular subspace.

    The rows of :math:`U_k \\Sigma_k`, re-normalised to unit length, so that inner
    products approximate the cosine similarities of ``matrix`` (Deerwester et al.,
    "Indexing by latent semantic analysis", *JASIS* 41(6), 1990). Used here to turn
    passages into dense vectors for approximate nearest-neighbour search.

    Parameters
    ----------
    matrix : ndarray
        One row per document, shape ``(N, V)``, such as the rows of :func:`tfidf_matrix`.
    dim : int
        Dimensions to keep, from 1 to ``min(N, V)``.

    Returns
    -------
    ndarray
        Unit-length document vectors, shape ``(N, dim)``; an all-zero row stays zero.

    Examples
    --------
    >>> X = np.random.default_rng(0).normal(size=(20, 8))
    >>> X /= np.linalg.norm(X, axis=1, keepdims=True)
    >>> Z = lsa(X, 8)
    >>> bool(np.allclose(Z @ Z.T, X @ X.T))
    True
    """
    _validation.array(matrix, "matrix", ndim=2)
    _validation.integer(dim, "dim", minimum=1)
    if dim > min(matrix.shape):
        raise ValueError(f"dim must be at most {min(matrix.shape)}")
    U, S, _ = np.linalg.svd(matrix, full_matrices=False)
    Z = U[:, :dim] * S[:dim]
    norm = np.linalg.norm(Z, axis=1, keepdims=True)
    out: FloatArray = Z / np.where(norm > 0, norm, 1.0)
    return out
