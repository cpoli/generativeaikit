"""Approximate nearest-neighbour search: random-hyperplane LSH, product quantization, HNSW.

Each index answers ``search(Q, k)`` with a :class:`~generativeaikit.tools.SearchResult` whose
``n_scored`` counts the vectors it compared the query against, so recall can be traded
against work. :func:`exact_search` is the brute-force reference.

References
----------
P. Indyk and R. Motwani, "Approximate nearest neighbors: towards removing the curse of
dimensionality", *STOC*, 1998.
M. S. Charikar, "Similarity estimation techniques from rounding algorithms", *STOC*, 2002.
H. Jégou, M. Douze and C. Schmid, "Product quantization for nearest neighbor search",
*IEEE TPAMI* 33(1), 2011.
Y. A. Malkov and D. A. Yashunin, "Efficient and robust approximate nearest neighbor
search using hierarchical navigable small world graphs", *IEEE TPAMI* 42(4), 2020
(arXiv:1603.09320, 2016).
"""

from __future__ import annotations

import heapq

import numpy as np

from generativeaikit import _validation
from generativeaikit.tools.core.base import FloatArray, IntArray, RankingMetrics, SearchResult
from generativeaikit.tools.systems.sparse import top_k
from generativeaikit.tools.utils import as_rng

__all__ = [
    "HNSW",
    "HyperplaneLSH",
    "ProductQuantizer",
    "exact_search",
    "hnsw_levels",
    "kmeans",
    "recall_at_k",
    "success_at_k",
]


def _vectors(x: FloatArray, name: str) -> FloatArray:
    _validation.array(x, name, ndim=2, kind="f")
    return x


def exact_search(X: FloatArray, Q: FloatArray, k: int = 10, metric: str = "ip") -> SearchResult:
    """Brute-force top-``k`` by inner product (``"ip"``) or Euclidean distance (``"l2"``).

    Scores are inner products, or negated squared distances, so larger is better.

    Parameters
    ----------
    X : ndarray
        Database vectors, shape ``(N, d)``.
    Q : ndarray
        Query vectors, one per row, ``d`` columns.
    k : int, default 10
        Neighbours to return per query; capped at ``N``.
    metric : str, default "ip"
        ``"ip"`` or ``"l2"``.

    Returns
    -------
    SearchResult
        Row indices into ``X`` and their scores, best first; ``n_scored`` is ``N``.

    Examples
    --------
    >>> X = np.eye(3)
    >>> exact_search(X, X[[2]], k=2, metric="l2").ids.tolist()
    [[2, 0]]
    """
    _vectors(X, "X")
    _vectors(Q, "Q")
    if metric == "ip":
        s = Q @ X.T
    elif metric == "l2":
        s = -_sq_dist(Q, X)
    else:
        raise ValueError(f"metric must be 'ip' or 'l2', not {metric!r}")
    ids, scores = top_k(s, k)
    return SearchResult(ids, scores, np.full(len(Q), len(X), dtype=np.int64))


def _sq_dist(A: FloatArray, B: FloatArray) -> FloatArray:
    d: FloatArray = (A**2).sum(1)[:, None] - 2 * A @ B.T + (B**2).sum(1)[None]
    return np.maximum(d, 0.0)


def recall_at_k(result: SearchResult, truth: SearchResult) -> float:
    """Mean fraction of the true top-``k`` that ``result`` also returned.

    Parameters
    ----------
    result : SearchResult
        The approximate search to grade.
    truth : SearchResult
        The exact answer for the same queries, from :func:`exact_search`.

    Returns
    -------
    float
        Recall averaged over the queries, in ``[0, 1]``.

    Examples
    --------
    >>> r = SearchResult(np.array([[0, 1]]), np.zeros((1, 2)), np.array([2]))
    >>> t = SearchResult(np.array([[1, 2]]), np.zeros((1, 2)), np.array([2]))
    >>> recall_at_k(r, t)
    0.5
    """
    k = truth.ids.shape[1]
    hits = [
        len(set(a[:k].tolist()) & set(b.tolist()))
        for a, b in zip(result.ids, truth.ids, strict=False)
    ]
    return float(np.mean(hits) / k)


def success_at_k(
    ranked: IntArray, targets: IntArray, ks: tuple[int, ...] = (1, 5, 10)
) -> RankingMetrics:
    """Top-``k`` accuracy and mean reciprocal rank for one relevant document per query.

    Parameters
    ----------
    ranked : ndarray
        Ranked document ids, one row per query, best first.
    targets : ndarray
        The relevant document of each query, shape ``(Q,)``.
    ks : tuple of int, optional
        Cut-offs to report. Default: ``(1, 5, 10)``.

    Returns
    -------
    RankingMetrics
        Success at each cut-off and the mean reciprocal rank; a target missing from its
        row contributes a reciprocal rank of ``0``.

    Examples
    --------
    >>> m = success_at_k(np.array([[3, 1], [0, 2]]), np.array([1, 5]), ks=(1, 2))
    >>> m.success.tolist(), m.mrr
    ([0.0, 0.5], 0.25)
    """
    _validation.array(ranked, "ranked", ndim=2, kind="iu")
    hit = ranked == np.asarray(targets)[:, None]
    rank = np.where(hit.any(1), hit.argmax(1) + 1, np.inf)
    succ = np.array([float(np.mean(rank <= k)) for k in ks])
    return RankingMetrics(np.array(ks, dtype=np.int64), succ, float(np.mean(1 / rank)))


class HyperplaneLSH:
    """Locality-sensitive hashing for cosine similarity with random hyperplanes.

    A bit is the side of a random hyperplane, so two vectors at angle :math:`\\theta`
    agree on it with probability :math:`1 - \\theta / \\pi` (Charikar 2002). ``n_bits``
    bits form a bucket key; ``n_tables`` independent tables are probed, and the union of
    the query's buckets is re-ranked exactly (Indyk and Motwani 1998).

    Parameters
    ----------
    n_bits : int, default 8
        Hyperplanes per table, from 1 to 62. More bits make smaller buckets.
    n_tables : int, default 4
        Independent hash tables. More tables raise the recall and the cost.
    seed : int, default 0
        Seed of the hyperplanes.

    Examples
    --------
    >>> X = np.random.default_rng(0).normal(size=(500, 16))
    >>> lsh = HyperplaneLSH(n_bits=6, n_tables=4, seed=0).fit(X)
    >>> r = lsh.search(X[:3], k=1)
    >>> r.ids[:, 0].tolist(), bool(r.n_scored.max() < 500)
    ([0, 1, 2], True)
    """

    def __init__(self, n_bits: int = 8, n_tables: int = 4, seed: int = 0) -> None:
        _validation.integer(n_bits, "n_bits", minimum=1)
        _validation.integer(n_tables, "n_tables", minimum=1)
        if n_bits > 62:
            raise ValueError("n_bits must be at most 62")
        self.n_bits, self.n_tables, self.seed = n_bits, n_tables, seed
        self.planes: FloatArray | None = None
        self.X: FloatArray | None = None
        self.tables: list[dict[int, IntArray]] = []

    def hash(self, X: FloatArray) -> IntArray:
        """``(n_tables, N)`` bucket keys of the rows of ``X``.

        Call :meth:`fit` first: it draws the hyperplanes.

        Parameters
        ----------
        X : ndarray
            Vectors, shape ``(N, d)``.

        Returns
        -------
        ndarray
            Integer keys below ``2 ** n_bits``, one row per table.
        """
        if self.planes is None:
            raise RuntimeError("call fit first")
        bits = np.einsum("nd,tbd->tnb", X, self.planes) > 0
        keys: IntArray = (bits * (1 << np.arange(self.n_bits))).sum(-1).astype(np.int64)
        return keys

    def fit(self, X: FloatArray) -> HyperplaneLSH:
        """Draw the hyperplanes and bucket the rows of ``X``.

        Parameters
        ----------
        X : ndarray
            Database vectors, shape ``(N, d)``.

        Returns
        -------
        HyperplaneLSH
            The index itself, so that calls can be chained.
        """
        _vectors(X, "X")
        rng = as_rng(self.seed)
        self.planes = rng.normal(size=(self.n_tables, self.n_bits, X.shape[1]))
        self.X = X
        self.tables = []
        for keys in self.hash(X):
            order = np.argsort(keys, kind="stable")
            uniq, start = np.unique(keys[order], return_index=True)
            groups = np.split(order, start[1:])
            self.tables.append({int(u): g for u, g in zip(uniq, groups, strict=False)})
        return self

    def search(self, Q: FloatArray, k: int = 10) -> SearchResult:
        """Inner-product top-``k`` among the candidates in the query's buckets.

        Queries with fewer than ``k`` candidates are padded with id ``-1`` and score
        ``-inf``.

        Parameters
        ----------
        Q : ndarray
            Query vectors, one per row, ``d`` columns.
        k : int, default 10
            Neighbours to return per query.

        Returns
        -------
        SearchResult
            Row indices and inner products, best first; ``n_scored`` counts the candidates
            of each query.
        """
        _vectors(Q, "Q")
        if self.X is None:
            raise RuntimeError("call fit first")
        keys = self.hash(Q)
        ids = np.full((len(Q), k), -1, dtype=np.int64)
        scores = np.full((len(Q), k), -np.inf)
        n = np.zeros(len(Q), dtype=np.int64)
        empty = np.zeros(0, dtype=np.int64)
        for i in range(len(Q)):
            parts = [self.tables[t].get(int(keys[t, i]), empty) for t in range(self.n_tables)]
            cand = np.unique(np.concatenate(parts))
            n[i] = len(cand)
            if len(cand):
                j, s = top_k(self.X[cand] @ Q[i], k)
                ids[i, : j.shape[1]], scores[i, : j.shape[1]] = cand[j[0]], s[0]
        return SearchResult(ids, scores, n)


def kmeans(
    X: FloatArray, k: int, iters: int = 20, seed: int | np.random.Generator = 0
) -> tuple[FloatArray, IntArray]:
    """Lloyd's k-means from k-means++ seeding.

    Seeding follows Arthur and Vassilvitskii, "k-means++: the advantages of careful
    seeding", *SODA*, 2007. An emptied cluster keeps its previous centroid.

    Parameters
    ----------
    X : ndarray
        Points, shape ``(N, d)``.
    k : int
        Number of clusters, from 1 to ``N``.
    iters : int, default 20
        Number of Lloyd iterations.
    seed : int or numpy.random.Generator, default 0
        Seed of the k-means++ seeding.

    Returns
    -------
    tuple of numpy.ndarray
        ``centroids``, the ``(k, d)`` centroids, and ``assignment``, the ``(N,)`` cluster
        of each row.

    Examples
    --------
    >>> C, a = kmeans(np.array([[0.0], [0.1], [5.0], [5.1]]), 2, seed=0)
    >>> sorted(np.round(C[:, 0], 2).tolist()), int(a[0] == a[1]) + int(a[2] == a[3])
    ([0.05, 5.05], 2)
    """
    _vectors(X, "X")
    _validation.integer(k, "k", minimum=1)
    if k > len(X):
        raise ValueError(f"k must be at most the number of rows {len(X)}")
    rng = as_rng(seed)
    C = [X[rng.integers(len(X))]]
    for _ in range(k - 1):
        d = _sq_dist(X, np.array(C)).min(1)
        p = d / d.sum() if d.sum() > 0 else np.full(len(X), 1 / len(X))
        C.append(X[rng.choice(len(X), p=p)])
    centroids = np.array(C)
    for _ in range(iters):
        assign = _sq_dist(X, centroids).argmin(1)
        for j in range(k):
            members = X[assign == j]
            if len(members):
                centroids[j] = members.mean(0)
    return centroids, _sq_dist(X, centroids).argmin(1).astype(np.int64)


class ProductQuantizer:
    """Product quantization: split vectors into ``m`` blocks, k-means each block.

    A vector is stored as ``m`` centroid ids (``m * log2(k_sub)`` bits). A query is
    compared to every code by asymmetric distance computation: one ``(m, k_sub)`` table of
    squared distances from the query blocks to the centroids, then a table lookup and sum
    per code (Jégou, Douze and Schmid 2011, sec. III).

    Parameters
    ----------
    m : int, default 8
        Number of blocks; it must divide the dimension of the vectors.
    k_sub : int, default 16
        Centroids per block.
    iters : int, default 15
        Iterations of :func:`kmeans` per block.
    seed : int, default 0
        Seed of the k-means runs.

    Examples
    --------
    >>> X = np.random.default_rng(0).normal(size=(300, 8))
    >>> pq = ProductQuantizer(m=4, k_sub=16, seed=0).fit(X)
    >>> pq.encode(X).shape, pq.code_bytes
    ((300, 4), 2.0)
    """

    def __init__(self, m: int = 8, k_sub: int = 16, iters: int = 15, seed: int = 0) -> None:
        _validation.integer(m, "m", minimum=1)
        _validation.integer(k_sub, "k_sub", minimum=1)
        self.m, self.k_sub, self.iters, self.seed = m, k_sub, iters, seed
        self.codebooks: FloatArray | None = None
        self.codes: IntArray | None = None

    @property
    def code_bytes(self) -> float:
        """Bytes per stored vector.

        Returns
        -------
        float
            ``m * log2(k_sub) / 8``: the size of the code alone, without the codebooks.
        """
        return self.m * float(np.log2(self.k_sub)) / 8

    def _blocks(self, X: FloatArray) -> FloatArray:
        _vectors(X, "X")
        if X.shape[1] % self.m:
            raise ValueError(f"dimension {X.shape[1]} is not divisible by m={self.m}")
        return X.reshape(len(X), self.m, -1)

    def fit(self, X: FloatArray) -> ProductQuantizer:
        """Learn one codebook per block and encode ``X`` as the database.

        Parameters
        ----------
        X : ndarray
            Database vectors, shape ``(N, d)`` with ``d`` divisible by ``m``.

        Returns
        -------
        ProductQuantizer
            The index itself, so that calls can be chained.
        """
        B = self._blocks(X)
        rng = as_rng(self.seed)
        self.codebooks = np.stack(
            [kmeans(B[:, j], self.k_sub, self.iters, rng)[0] for j in range(self.m)]
        )
        self.codes = self.encode(X)
        return self

    def _books(self) -> FloatArray:
        if self.codebooks is None:
            raise RuntimeError("call fit first")
        return self.codebooks

    def encode(self, X: FloatArray) -> IntArray:
        """``(N, m)`` nearest-centroid ids of each block.

        Parameters
        ----------
        X : ndarray
            Vectors, shape ``(N, d)``.

        Returns
        -------
        ndarray
            Integer codes below ``k_sub``.
        """
        books, B = self._books(), self._blocks(X)
        codes = [_sq_dist(B[:, j], books[j]).argmin(1) for j in range(self.m)]
        return np.stack(codes, 1).astype(np.int64)

    def decode(self, codes: IntArray) -> FloatArray:
        """The reconstruction: the concatenated centroids of each code.

        Parameters
        ----------
        codes : ndarray
            Codes from :meth:`encode`, shape ``(N, m)``.

        Returns
        -------
        ndarray
            Approximate vectors, shape ``(N, d)``.
        """
        books = self._books()
        out: FloatArray = books[np.arange(self.m), codes].reshape(len(codes), -1)
        return out

    def distances(self, Q: FloatArray) -> FloatArray:
        """``(Q, N)`` asymmetric squared distances from each query to each stored code.

        Parameters
        ----------
        Q : ndarray
            Query vectors, one per row, ``d`` columns.

        Returns
        -------
        ndarray
            Squared distances to the decoded database vectors.
        """
        books, B = self._books(), self._blocks(Q)
        assert self.codes is not None
        tables = ((B[:, :, None, :] - books[None]) ** 2).sum(-1)  # (Q, m, k_sub)
        out: FloatArray = tables[:, np.arange(self.m), self.codes].sum(-1)
        return out

    def search(self, Q: FloatArray, k: int = 10) -> SearchResult:
        """Top-``k`` by asymmetric distance; every code is scored by lookups, none exactly.

        Parameters
        ----------
        Q : ndarray
            Query vectors, one per row, ``d`` columns.
        k : int, default 10
            Neighbours to return per query.

        Returns
        -------
        SearchResult
            Row indices and negated approximate squared distances, best first.
        """
        ids, s = top_k(-self.distances(Q), k)
        assert self.codes is not None
        return SearchResult(ids, s, np.full(len(Q), len(self.codes), dtype=np.int64))


def hnsw_levels(n: int, M: int, seed: int | np.random.Generator = 0) -> IntArray:
    """Top layers of ``n`` inserted elements: :math:`\\lfloor -\\ln U \\cdot m_L \\rfloor`.

    With :math:`m_L = 1 / \\ln M`, a node reaches layer ``l`` with probability
    :math:`M^{-l}` (Malkov and Yashunin, sec. 4).

    Parameters
    ----------
    n : int
        Number of elements, non-negative.
    M : int
        Neighbours per node, at least 2; it sets the decay from layer to layer.
    seed : int or numpy.random.Generator, default 0
        Seed of the uniform draws.

    Returns
    -------
    ndarray
        The top layer of each element, shape ``(n,)``; ``0`` is the bottom layer.

    Examples
    --------
    >>> lv = hnsw_levels(100_000, 8, seed=0)
    >>> bool(abs((lv >= 1).mean() - 1 / 8) < 0.01)
    True
    """
    _validation.integer(n, "n", minimum=0)
    _validation.integer(M, "M", minimum=2)
    u = 1 - as_rng(seed).random(n)
    out: IntArray = np.floor(-np.log(u) / np.log(M)).astype(np.int64)
    return out


class HNSW:
    """Hierarchical navigable small-world graph for Euclidean nearest neighbours.

    Each node joins every layer up to its level (:func:`hnsw_levels`). A search descends
    greedily through the sparse upper layers and finishes with a best-first beam of width
    ``ef`` on layer 0. Insertion runs the same search with ``ef_construction`` and links
    the node to its ``M`` nearest results, pruning neighbours above ``2M`` on layer 0 and
    ``M`` above it.

    The tiny version keeps the closest neighbours instead of the paper's diversity
    heuristic (its Algorithm 3 rather than 4), and is pure Python with NumPy distances.

    Parameters
    ----------
    M : int, default 8
        Links made per inserted node, at least 2.
    ef_construction : int, default 50
        Beam width while inserting; wider builds a better graph more slowly.
    seed : int, default 0
        Seed of the node levels.

    Examples
    --------
    >>> X = np.random.default_rng(0).normal(size=(300, 8))
    >>> h = HNSW(M=8, ef_construction=40, seed=0).add(X)
    >>> r = h.search(X[:5], k=1, ef=20)
    >>> r.ids[:, 0].tolist(), bool(r.n_scored.max() < 300)
    ([0, 1, 2, 3, 4], True)
    """

    def __init__(self, M: int = 8, ef_construction: int = 50, seed: int = 0) -> None:
        _validation.integer(M, "M", minimum=2)
        _validation.integer(ef_construction, "ef_construction", minimum=1)
        self.M, self.ef_construction, self.seed = M, ef_construction, seed
        self.X = np.zeros((0, 0))
        self.levels = np.zeros(0, dtype=np.int64)
        self.graph: list[list[list[int]]] = []  # graph[layer][node] -> neighbours
        self.entry = -1
        self._count = 0

    def _dist(self, q: FloatArray, ids: list[int]) -> FloatArray:
        self._count += len(ids)
        d: FloatArray = ((self.X[ids] - q) ** 2).sum(1)
        return d

    def _search_layer(self, q: FloatArray, entry: list[int], ef: int, layer: int) -> list[int]:
        """Best-first search of one layer; the ``ef`` closest nodes found, closest first."""
        d0 = self._dist(q, entry)
        visited = set(entry)
        cand = [(float(d), e) for d, e in zip(d0, entry, strict=False)]
        heapq.heapify(cand)
        best = [(-float(d), e) for d, e in zip(d0, entry, strict=False)]
        heapq.heapify(best)
        while len(best) > ef:
            heapq.heappop(best)
        while cand:
            d, c = heapq.heappop(cand)
            if d > -best[0][0]:
                break
            new = [n for n in self.graph[layer][c] if n not in visited]
            if not new:
                continue
            visited.update(new)
            for dn, n in zip(self._dist(q, new), new, strict=False):
                if len(best) < ef or dn < -best[0][0]:
                    heapq.heappush(cand, (float(dn), n))
                    heapq.heappush(best, (-float(dn), n))
                    if len(best) > ef:
                        heapq.heappop(best)
        return [e for _, e in sorted(best, reverse=True)]

    def add(self, X: FloatArray) -> HNSW:
        """Insert the rows of ``X`` one by one.

        Parameters
        ----------
        X : ndarray
            Vectors, shape ``(N, d)``; ``d`` must match any vectors already in the index.

        Returns
        -------
        HNSW
            The index itself, so that calls can be chained.
        """
        _vectors(X, "X")
        if len(self.X) and X.shape[1] != self.X.shape[1]:
            raise ValueError("dimension does not match the index")
        rng = as_rng(self.seed + len(self.X))
        new_levels = hnsw_levels(len(X), self.M, rng)
        start = len(self.X)
        self.X = X.copy() if not start else np.concatenate([self.X, X])
        self.levels = np.concatenate([self.levels, new_levels])
        for i, lv in enumerate(new_levels.tolist(), start):
            while len(self.graph) <= lv:
                self.graph.append([[] for _ in range(len(self.X))])
            for g in self.graph:
                g.extend([] for _ in range(len(self.X) - len(g)))
            if self.entry < 0:
                self.entry = i
                continue
            q, ep = self.X[i], [self.entry]
            top = int(self.levels[self.entry])
            for layer in range(top, lv, -1):
                ep = self._search_layer(q, ep, 1, layer)
            for layer in range(min(lv, top), -1, -1):
                found = self._search_layer(q, ep, self.ef_construction, layer)
                cap = 2 * self.M if layer == 0 else self.M
                self.graph[layer][i] = found[: self.M]
                for n in found[: self.M]:
                    nbrs = self.graph[layer][n]
                    nbrs.append(i)
                    if len(nbrs) > cap:
                        d = self._dist(self.X[n], nbrs)
                        self.graph[layer][n] = [nbrs[j] for j in np.argsort(d)[:cap]]
                ep = found
            if lv > top:
                self.entry = i
        return self

    def search(self, Q: FloatArray, k: int = 10, ef: int = 50) -> SearchResult:
        """Approximate top-``k`` by Euclidean distance with beam width ``max(ef, k)``.

        Parameters
        ----------
        Q : ndarray
            Query vectors, one per row, ``d`` columns.
        k : int, default 10
            Neighbours to return per query.
        ef : int, default 50
            Beam width on layer 0; wider raises the recall and the cost.

        Returns
        -------
        SearchResult
            Row indices and negated squared distances, best first; ``n_scored`` counts the
            distances computed for each query.
        """
        _vectors(Q, "Q")
        _validation.integer(k, "k", minimum=1)
        if self.entry < 0:
            raise RuntimeError("the index is empty")
        ids = np.full((len(Q), k), -1, dtype=np.int64)
        scores = np.full((len(Q), k), -np.inf)
        n = np.zeros(len(Q), dtype=np.int64)
        for i, q in enumerate(Q):
            self._count = 0
            ep = [self.entry]
            for layer in range(int(self.levels[self.entry]), 0, -1):
                ep = self._search_layer(q, ep, 1, layer)
            found = self._search_layer(q, ep, max(ef, k), 0)[:k]
            ids[i, : len(found)] = found
            scores[i, : len(found)] = -((self.X[found] - q) ** 2).sum(1)
            n[i] = self._count
        return SearchResult(ids, scores, n)
