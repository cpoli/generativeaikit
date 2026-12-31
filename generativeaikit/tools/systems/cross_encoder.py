r"""Cross-encoder re-ranking: read the query and each candidate together, then sort again.

A first stage scores every passage from vectors or word counts computed in advance, so it
never sees the query and the passage side by side. A cross-encoder puts both in one input,
``[query; passage]``, and lets attention compare any word of one with any word of the other:

.. math::

   s(q, p) = w^\top\, \operatorname{Encoder}([q; p]) .

Nothing can be computed in advance, so it is run on the first stage's best candidates only.

References
----------
R. Nogueira and K. Cho, "Passage re-ranking with BERT", arXiv:1901.04085, 2019.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation, neural
from generativeaikit.neural import Tensor
from generativeaikit.tools.core.base import Corpus, IntArray, RerankTask, SearchResult
from generativeaikit.tools.utils import as_rng

__all__ = ["CrossEncoder", "match_reports", "rerank", "train_cross_encoder"]

# Orders of the players (winner, loser, winner, loser) in the reports of one group. Only the
# first says that player 0 beat player 1.
_ORDERS = np.array(
    [
        [0, 1, 2, 3], [1, 0, 2, 3], [0, 2, 1, 3], [0, 3, 1, 2],
        [2, 1, 0, 3], [3, 1, 0, 2], [2, 0, 1, 3], [2, 3, 1, 0],
    ]
)  # fmt: skip


def _reports(players: IntArray, rng: np.random.Generator) -> IntArray:
    """Reports ``(n, 8, 4)`` about ``players`` of shape ``(n, 4)``.

    Report 0 of each group is the only one saying that player 0 beat player 1.
    """
    reports: IntArray = players[:, _ORDERS]
    swap = rng.random((len(players), len(_ORDERS))) < 0.5  # which match is reported first
    reports[swap] = reports[swap][:, [2, 3, 0, 1]]
    return reports


def _players(n: int, n_players: int, rng: np.random.Generator) -> IntArray:
    """``(n, 4)`` players per group; the pair (0, 1) of a group is in no other group."""
    asked = np.zeros((n_players, n_players), dtype=np.bool_)  # pairs that a query is about
    together = np.zeros_like(asked)  # pairs that share a group
    groups: list[IntArray] = []
    while len(groups) < n:
        g = rng.permutation(n_players)[:4]
        pairs = np.ix_(g, g)
        if not (together[g[0], g[1]] or asked[pairs].any()):
            together[pairs] = True
            asked[g[0], g[1]] = asked[g[1], g[0]] = True
            groups.append(g)
    return np.array(groups)


def match_reports(
    n_groups: int = 100, n_players: int = 40, seed: int | np.random.Generator = 0
) -> RerankTask:
    """Reports of two matches each, in groups of 8 that share all their words.

    A group is about 4 players. Its query asks which report says that one of them beat
    another, and exactly one report in the whole collection does; the other 7 of the group
    give different results for the same players. A method that ignores word order cannot
    tell them apart.

    Parameters
    ----------
    n_groups : int, default 100
        Number of groups, and of queries, at least 1.
    n_players : int, default 40
        Players in the league, at least 5. More groups need more players, because no two
        groups may answer the same query.
    seed : int or numpy.random.Generator, default 0
        Seed of the matches and of the order of the reports.

    Returns
    -------
    RerankTask
        The reports, shuffled, with the queries and their targets.

    Examples
    --------
    >>> t = match_reports(5)
    >>> len(t.corpus), t.queries.shape
    (40, (5, 2))
    >>> t.corpus.texts[t.targets[0]], t.queries[0].tolist()
    ('n11 beat n27 and n4 beat n24', [11, 27])
    """
    _validation.integer(n_groups, "n_groups", minimum=1)
    _validation.integer(n_players, "n_players", minimum=5)
    if n_groups > n_players * (n_players - 1) // 14:
        raise ValueError("n_groups must be at most n_players * (n_players - 1) / 14")
    rng = as_rng(seed)
    players = _players(n_groups, n_players, rng)
    queries, groups = players[:, :2], _reports(players, rng)
    order = rng.permutation(n_groups * len(_ORDERS))
    passages = groups.reshape(-1, 4)[order]
    targets = np.argsort(order)[:: len(_ORDERS)]
    texts = tuple(f"n{a} beat n{b} and n{c} beat n{d}" for a, b, c, d in passages.tolist())
    corpus = Corpus(texts, tuple(tuple(t.split()) for t in texts))
    return RerankTask(corpus, passages, queries, targets, n_players)


class CrossEncoder(neural.Module):
    """A two-block transformer encoder that scores a query and a report read together.

    Parameters
    ----------
    n_players : int
        Size of the vocabulary: one word per player.
    dim : int, default 32
        Width of the encoder, a multiple of 4.
    seed : int, default 0
        Seed of the initial weights.

    Examples
    --------
    >>> t = match_reports(5)
    >>> CrossEncoder(t.n_players)(t.queries, t.passages[:5]).shape
    (5,)
    """

    def __init__(self, n_players: int, dim: int = 32, seed: int = 0) -> None:
        super().__init__()
        _validation.integer(n_players, "n_players", minimum=1)
        rng = as_rng(seed)
        self.words = neural.Embedding(n_players, dim, rng=rng, std=0.1)
        self.positions = neural.Embedding(6, dim, rng=rng, std=0.1)
        self.block1 = neural.TransformerBlock(dim, 4, rng=rng, causal=False)
        self.block2 = neural.TransformerBlock(dim, 4, rng=rng, causal=False)
        self.head = neural.Linear(dim, 1, rng=rng)

    def forward(self, queries: IntArray, passages: IntArray) -> Tensor:
        """Score each query against the report in the same row.

        Parameters
        ----------
        queries : numpy.ndarray
            Player ids, shape ``(B, 2)``.
        passages : numpy.ndarray
            Player ids, shape ``(B, 4)``.

        Returns
        -------
        Tensor
            Scores, shape ``(B,)``; larger is more relevant.
        """
        ids = np.concatenate([queries, passages], axis=1)
        x = self.words(ids) + self.positions(np.arange(6))
        out: Tensor = self.head(neural.mean(self.block2(self.block1(x)), axis=1))[:, 0]
        return out


def train_cross_encoder(
    n_players: int = 40, steps: int = 400, batch: int = 32, lr: float = 2e-3, seed: int = 0
) -> CrossEncoder:
    """Train a :class:`CrossEncoder` to pick the right report of each group.

    Every step draws new groups, so the model has to learn what the word order means rather
    than the results of particular matches. The loss is the cross-entropy of the answer
    among the 8 reports of its group. The defaults take about 3 seconds on an M4.

    Parameters
    ----------
    n_players : int, default 40
        Players in the league, at least 4.
    steps : int, default 400
        Optimisation steps.
    batch : int, default 32
        Groups per step.
    lr : float, default 2e-3
        Learning rate of Adam.
    seed : int, default 0
        Seed of the initial weights and the groups.

    Returns
    -------
    CrossEncoder
        The trained model.

    Examples
    --------
    >>> train_cross_encoder(steps=1, batch=2).num_parameters() < 30_000
    True
    """
    _validation.integer(n_players, "n_players", minimum=4)
    _validation.integer(batch, "batch", minimum=1)
    model = CrossEncoder(n_players, seed=seed)

    def batches(rng: np.random.Generator) -> tuple[IntArray, IntArray]:
        players = np.array([rng.permutation(n_players)[:4] for _ in range(batch)])
        return players[:, :2], _reports(players, rng)

    def loss(_: neural.Module, data: tuple[IntArray, IntArray]) -> Tensor:
        queries, reports = data
        k = reports.shape[1]
        scores = model(np.repeat(queries, k, axis=0), reports.reshape(-1, 4))
        return neural.cross_entropy(scores.reshape(batch, k), np.zeros(batch, dtype=np.int64))

    opt = neural.Adam(model.parameters(), lr=lr)
    neural.train(model, batches, loss, opt, steps, seed=seed)
    model.eval()
    return model


def rerank(model: CrossEncoder, task: RerankTask, first: SearchResult, depth: int) -> SearchResult:
    """Sort the ``depth`` best candidates of a first stage by the cross-encoder's score.

    Parameters
    ----------
    model : CrossEncoder
        The re-ranker.
    task : RerankTask
        The queries and the reports.
    first : SearchResult
        The first stage's ranking, with at least ``depth`` hits per query.
    depth : int
        Candidates to re-rank. A target below this depth cannot be recovered.

    Returns
    -------
    SearchResult
        The re-ranked candidates, shape ``(Q, depth)``; ``n_scored`` is ``depth``, the
        number of times the encoder runs for each query.

    Examples
    --------
    >>> from generativeaikit.tools import build_index, sparse_search
    >>> t = match_reports(5)
    >>> first = sparse_search(build_index(t.corpus), t.query_terms(), k=10)
    >>> rerank(CrossEncoder(t.n_players), t, first, depth=8).ids.shape
    (5, 8)
    """
    _validation.integer(depth, "depth", minimum=1)
    if depth > first.ids.shape[1] or (first.ids[:, :depth] < 0).any():
        raise ValueError("first must hold at least depth hits per query")
    ids = first.ids[:, :depth]
    with neural.no_grad():
        flat = model(np.repeat(task.queries, depth, axis=0), task.passages[ids.reshape(-1)])
    scores = flat.data.reshape(ids.shape)
    order = np.argsort(-scores, axis=1, kind="stable")
    return SearchResult(
        np.take_along_axis(ids, order, axis=1),
        np.take_along_axis(scores, order, axis=1),
        np.full(len(ids), depth, dtype=np.int64),
    )
