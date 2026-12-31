"""Dense retrieval: a dual encoder (DPR) and late interaction (ColBERT).

Both are trained with in-batch negatives on :func:`lexical_gap_pairs`, synthetic
query-passage pairs whose query words are swapped for unseen "synonym" ids. BM25 cannot
match a synonym, so the pairs isolate the vocabulary-mismatch problem dense retrieval was
built to solve. The encoders are bags of word embeddings rather than BERT: the point is
the training objective and the scoring function, not the backbone.

References
----------
V. Karpukhin, B. Oğuz, S. Min, P. Lewis, L. Wu, S. Edunov, D. Chen and W. Yih, "Dense
passage retrieval for open-domain question answering", *EMNLP*, 2020.
O. Khattab and M. Zaharia, "ColBERT: efficient and effective passage search via
contextualized late interaction over BERT", *SIGIR*, 2020.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from generativeaikit import _validation, neural
from generativeaikit.neural import Tensor
from generativeaikit.tools.core.base import Corpus, IntArray, QueryPassagePairs, SearchResult
from generativeaikit.tools.systems.sparse import top_k
from generativeaikit.tools.utils import as_rng

__all__ = [
    "ColBERT",
    "DualEncoder",
    "dense_search",
    "in_batch_loss",
    "lexical_gap_pairs",
    "train_retriever",
]

PAD, UNK = 0, 1


def lexical_gap_pairs(
    corpus: Corpus,
    n: int,
    query_len: int = 4,
    replace: float = 0.5,
    max_vocab: int = 300,
    passage_len: int = 32,
    skip_top: int = 20,
    seed: int | np.random.Generator = 0,
) -> QueryPassagePairs:
    """``n`` known-item queries over distinct passages, with words swapped for synonyms.

    The vocabulary is the ``max_vocab - 2`` most frequent words; rarer words become
    ``UNK``. A query is ``query_len`` distinct words of a passage's first
    ``passage_len`` words, avoiding the ``skip_top`` most frequent (stop) words; each is
    replaced by its synonym id ``w + n_vocab`` with probability ``replace``.

    Parameters
    ----------
    corpus : Corpus
        The passages to draw from.
    n : int
        Number of pairs, at least 1.
    query_len : int, default 4
        Words per query.
    replace : float, default 0.5
        Probability that a query word becomes its synonym, in ``[0, 1]``.
    max_vocab : int, default 300
        Vocabulary size with the pad and ``UNK`` included, at least 3.
    passage_len : int, default 32
        Words kept from the start of each passage.
    skip_top : int, default 20
        Most frequent words never used in a query.
    seed : int or numpy.random.Generator, default 0
        Seed of the passages, the query words and the swaps.

    Returns
    -------
    QueryPassagePairs
        Padded word ids of the ``n`` queries and their passages; query ``i`` belongs to
        passage ``i``.

    Raises
    ------
    ValueError
        Fewer than ``n`` passages have ``query_len`` eligible words.

    Examples
    --------
    >>> from generativeaikit.tools.utils import shakespeare_passages
    >>> p = lexical_gap_pairs(shakespeare_passages(max_passages=300), 50, replace=1.0)
    >>> p.queries.shape, bool((p.queries >= p.n_vocab).all())
    ((50, 4), True)
    >>> p.query_terms[0][0].endswith("~")
    True
    """
    _validation.integer(n, "n", minimum=1)
    _validation.integer(query_len, "query_len", minimum=1)
    _validation.probability(replace, "replace")
    _validation.integer(max_vocab, "max_vocab", minimum=3)
    _validation.integer(passage_len, "passage_len", minimum=1)
    rng = as_rng(seed)
    freq = Counter(w for t in corpus.terms for w in t)
    words = ["<pad>", "<unk>", *(w for w, _ in freq.most_common(max_vocab - 2))]
    vocab = {w: i for i, w in enumerate(words)}
    lo = 2 + skip_top
    rows, pools = [], []
    for terms in corpus.terms:
        ids = [vocab.get(w, UNK) for w in terms[:passage_len]]
        pool = sorted({i for i in ids if i >= lo})
        if len(pool) >= query_len:
            rows.append(ids)
            pools.append(pool)
    if len(rows) < n:
        raise ValueError(f"only {len(rows)} passages have {query_len} eligible words")
    chosen = rng.choice(len(rows), n, replace=False)
    passages = np.zeros((n, passage_len), dtype=np.int64)
    queries = np.zeros((n, query_len), dtype=np.int64)
    terms_out = []
    for r, c in enumerate(chosen):
        passages[r, : len(rows[c])] = rows[c]
        q = rng.choice(pools[c], query_len, replace=False)
        swap = rng.random(query_len) < replace
        queries[r] = np.where(swap, q + len(words), q)
        terms_out.append(
            tuple(words[w] + ("~" if s else "") for w, s in zip(q, swap, strict=False))
        )
    return QueryPassagePairs(queries, passages, tuple(terms_out), len(words))


def _l2_normalize(x: Tensor) -> Tensor:
    return x / neural.pow(neural.sum(x * x, axis=-1, keepdims=True) + 1e-8, 0.5)


class DualEncoder(neural.Module):
    """DPR's bi-encoder: one vector per query and per passage, scored by inner product.

    A shared word embedding (passage words and their synonyms) is mean-pooled over the
    non-pad tokens, then each side has its own linear head, and the vectors are L2
    normalised. Passages can be encoded once, offline, and searched with any index of
    :mod:`generativeaikit.tools.systems.ann`.

    Parameters
    ----------
    n_vocab : int
        ``n_vocab`` of a :class:`~generativeaikit.tools.core.base.QueryPassagePairs`; the
        embedding has ``2 * n_vocab`` rows.
    dim : int, default 16
        Embedding and output width.
    temperature : float, default 0.05
        Divides the cosine scores in :func:`in_batch_loss`; positive.
    seed : int, default 0
        Seed of the initial weights.
    """

    def __init__(self, n_vocab: int, dim: int = 16, temperature: float = 0.05, seed: int = 0):
        super().__init__()
        _validation.positive(temperature, "temperature")
        self.temperature = temperature
        self.emb = neural.Embedding(2 * n_vocab, dim, rng=seed, std=0.1)
        self.q_head = neural.Linear(dim, dim, rng=seed + 1)
        self.p_head = neural.Linear(dim, dim, rng=seed + 2)

    def encode(self, ids: IntArray, side: str = "passage") -> Tensor:
        """``(B, dim)`` unit vectors of padded word ids.

        Parameters
        ----------
        ids : ndarray
            Word ids, shape ``(B, L)``; ``0`` pads.
        side : str, default "passage"
            ``"passage"`` or ``"query"``: which linear head to apply.

        Returns
        -------
        Tensor
            One vector per row.
        """
        mask = (ids != PAD)[..., None].astype(np.float64)
        pooled = neural.sum(self.emb(ids) * mask, axis=1) / np.maximum(mask.sum(1), 1.0)
        head = self.q_head if side == "query" else self.p_head
        return _l2_normalize(head(pooled))

    def score(self, queries: IntArray, passages: IntArray) -> Tensor:
        """``(Q, P)`` cosine similarities.

        Parameters
        ----------
        queries : ndarray
            Query word ids, one query per row.
        passages : ndarray
            Passage word ids, one passage per row.

        Returns
        -------
        Tensor
            Every query scored against every passage, in ``[-1, 1]``.
        """
        q = self.encode(queries, "query")
        return neural.matmul(q, neural.transpose(self.encode(passages)))


class ColBERT(neural.Module):
    """ColBERT's late interaction: every query token finds its best passage token.

    Tokens are embedded and projected to unit vectors; the score is
    :math:`\\sum_i \\max_j q_i \\cdot p_j` over non-pad tokens (MaxSim). Matching stays
    token-level, which a single pooled vector blurs, at the cost of storing one vector
    per passage token.

    Parameters
    ----------
    n_vocab : int
        ``n_vocab`` of a :class:`~generativeaikit.tools.core.base.QueryPassagePairs`; the
        embedding has ``2 * n_vocab`` rows.
    dim : int, default 16
        Embedding and output width.
    temperature : float, default 0.05
        Divides the scores in :func:`in_batch_loss`.
    seed : int, default 0
        Seed of the initial weights.
    """

    def __init__(self, n_vocab: int, dim: int = 16, temperature: float = 0.05, seed: int = 0):
        super().__init__()
        _validation.positive(temperature, "temperature")
        self.temperature = temperature
        self.emb = neural.Embedding(2 * n_vocab, dim, rng=seed, std=0.1)
        self.proj = neural.Linear(dim, dim, rng=seed + 1)

    def encode(self, ids: IntArray) -> Tensor:
        """``(B, L, dim)`` unit token vectors (pads included; :meth:`score` masks them).

        Parameters
        ----------
        ids : ndarray
            Word ids, shape ``(B, L)``; ``0`` pads.

        Returns
        -------
        Tensor
            One vector per token.
        """
        return _l2_normalize(self.proj(self.emb(ids)))

    def score(self, queries: IntArray, passages: IntArray) -> Tensor:
        """``(Q, P)`` MaxSim scores.

        Parameters
        ----------
        queries : ndarray
            Query word ids, one query per row.
        passages : ndarray
            Passage word ids, one passage per row.

        Returns
        -------
        Tensor
            Every query scored against every passage; larger is better.
        """
        q, p = self.encode(queries), self.encode(passages)
        nq, lq, d = q.shape
        npass, lp, _ = p.shape
        sim = neural.matmul(
            neural.reshape(q, (nq, 1, lq, d)),
            neural.transpose(neural.reshape(p, (1, npass, lp, d)), (0, 1, 3, 2)),
        )
        sim = neural.masked_fill(sim, (passages == PAD)[None, :, None, :], -1e9)
        best = neural.max(sim, axis=-1) * (queries != PAD)[:, None, :].astype(np.float64)
        return neural.sum(best, axis=-1)


Retriever = DualEncoder | ColBERT


def in_batch_loss(model: Retriever, queries: IntArray, passages: IntArray) -> Tensor:
    """Cross-entropy of each query against its own passage, the others in the batch as negatives.

    The objective of Karpukhin et al. (2020, sec. 3.2): a batch of ``B`` pairs gives every
    query ``B - 1`` negatives for the cost of one encoding per passage.

    Parameters
    ----------
    model : DualEncoder or ColBERT
        The retriever; its scores are divided by its ``temperature``.
    queries : ndarray
        Word ids of ``B`` queries, one per row.
    passages : ndarray
        Word ids of their ``B`` passages, in the same order.

    Returns
    -------
    Tensor
        The mean loss, a scalar.
    """
    logits = model.score(queries, passages) / model.temperature
    return neural.cross_entropy(logits, np.arange(len(queries)))


def train_retriever(
    model: Retriever,
    pairs: QueryPassagePairs,
    steps: int,
    batch: int = 32,
    lr: float = 1e-2,
    seed: int = 0,
) -> neural.TrainResult:
    """Train ``model`` with :func:`in_batch_loss` and Adam on random batches of ``pairs``.

    Parameters
    ----------
    model : DualEncoder or ColBERT
        The retriever, trained in place.
    pairs : QueryPassagePairs
        Training pairs, from :func:`lexical_gap_pairs`.
    steps : int
        Optimisation steps.
    batch : int, default 32
        Pairs per step, at least 2, so that each query has a negative.
    lr : float, default 1e-2
        Learning rate.
    seed : int, default 0
        Seed of the batches.

    Returns
    -------
    TrainResult
        The loss history.
    """
    _validation.integer(batch, "batch", minimum=2)
    n = len(pairs.queries)

    def batches(rng: np.random.Generator) -> IntArray:
        out: IntArray = rng.choice(n, min(batch, n), replace=False)
        return out

    opt = neural.Adam(model.parameters(), lr=lr)
    result = neural.train(
        model,
        batches,
        lambda m, b: in_batch_loss(model, pairs.queries[b], pairs.passages[b]),
        opt,
        steps=steps,
        seed=seed,
        log_every=max(steps // 10, 1),
    )
    model.eval()
    return result


def dense_search(
    model: Retriever, queries: IntArray, passages: IntArray, k: int = 10, chunk: int = 64
) -> SearchResult:
    """Exhaustive top-``k`` passages by ``model.score``, in query chunks, without gradients.

    Parameters
    ----------
    model : DualEncoder or ColBERT
        The retriever.
    queries : ndarray
        Query word ids, one query per row.
    passages : ndarray
        Passage word ids, one passage per row.
    k : int, default 10
        Passages to return per query.
    chunk : int, default 64
        Queries scored at a time; it bounds the memory and does not change the result.

    Returns
    -------
    SearchResult
        Passage rows and their scores, best first; every passage is scored.

    Examples
    --------
    >>> from generativeaikit.tools.utils import shakespeare_passages
    >>> p = lexical_gap_pairs(shakespeare_passages(max_passages=300), 64)
    >>> r = dense_search(DualEncoder(p.n_vocab), p.queries, p.passages, k=5)
    >>> r.ids.shape, int(r.n_scored[0])
    ((64, 5), 64)
    """
    _validation.integer(chunk, "chunk", minimum=1)
    with neural.no_grad():
        s = np.concatenate(
            [
                model.score(queries[i : i + chunk], passages).data
                for i in range(0, len(queries), chunk)
            ]
        )
    ids, scores = top_k(s, k)
    return SearchResult(ids, scores, np.full(len(queries), len(passages), dtype=np.int64))
