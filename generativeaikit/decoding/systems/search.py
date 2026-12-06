"""Search for likely sequences: Viterbi on an HMM, beam search, GNMT penalties, diverse beams.

The searches are written against a *scorer*, a function from a prefix of ids to the
log probabilities ``(V,)`` of the next id. :func:`lm_scorer` builds one from a
language model and a prompt; :func:`hmm_scorer` builds one whose ids are the hidden
states of an HMM and whose scores add the log emission of each observation, so the
same beam search runs on both and can be checked against the exact Viterbi path.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from generativeaikit import _validation
from generativeaikit.decoding.core.base import (
    HMM,
    BeamSearchResult,
    FloatArray,
    HMMSample,
    IntArray,
    ViterbiPath,
)
from generativeaikit.decoding.systems.models import LanguageModel
from generativeaikit.decoding.utils import log_softmax

__all__ = [
    "Scorer",
    "beam_search",
    "casino_hmm",
    "coverage_penalty",
    "diverse_beam_search",
    "gnmt_score",
    "hmm_scorer",
    "length_penalty",
    "lm_scorer",
    "path_log_prob",
    "sample_hmm",
    "viterbi",
]

Scorer = Callable[[IntArray], FloatArray]
"""``prefix -> (V,)`` log probabilities of the next id."""


def casino_hmm() -> HMM:
    """The occasionally dishonest casino (Durbin et al., 1998, section 3.2).

    State 0 is a fair die, state 1 a loaded one that rolls a six half the time; the
    casino switches dice with probability 0.05 and 0.1. Observations are faces 0..5.
    """
    return HMM(
        start=np.array([0.5, 0.5]),
        transition=np.array([[0.95, 0.05], [0.10, 0.90]]),
        emission=np.array([[1 / 6] * 6, [0.1] * 5 + [0.5]]),
    )


def _check_hmm(hmm: HMM, obs: IntArray) -> None:
    _validation.array(obs, "observations", ndim=1, kind="iu")
    if len(obs) == 0 or np.min(obs) < 0 or np.max(obs) >= hmm.emission.shape[1]:
        raise ValueError("observations must be a non-empty array of symbol ids")


def sample_hmm(hmm: HMM, n: int, seed: int = 0) -> HMMSample:
    """Draw ``n`` hidden states and observations."""
    _validation.integer(n, "n", minimum=1)
    rng = np.random.default_rng(seed)
    states = np.zeros(n, dtype=np.int64)
    obs = np.zeros(n, dtype=np.int64)
    for t in range(n):
        p = hmm.start if t == 0 else hmm.transition[states[t - 1]]
        states[t] = rng.choice(hmm.n_states, p=p)
        obs[t] = rng.choice(hmm.emission.shape[1], p=hmm.emission[states[t]])
    return HMMSample(states, obs)


def path_log_prob(hmm: HMM, states: IntArray, obs: IntArray) -> float:
    """Joint :math:`\\log P(s, o)` of a state path and the observations."""
    _check_hmm(hmm, obs)
    _validation.array(states, "states", shape=(len(obs),), kind="iu")
    with np.errstate(divide="ignore"):
        lp = np.log(hmm.start[states[0]]) + np.log(hmm.emission[states, obs]).sum()
        lp += np.log(hmm.transition[states[:-1], states[1:]]).sum()
    return float(lp)


def viterbi(hmm: HMM, obs: IntArray) -> ViterbiPath:
    """The most probable hidden path by dynamic programming (Viterbi, 1967).

    .. math::

       \\delta_t(j) = \\max_i\\, \\delta_{t-1}(i)\\, a_{ij}\\, b_j(o_t),

    computed in log space with back-pointers, in :math:`O(T S^2)`.

    >>> hmm = casino_hmm()
    >>> viterbi(hmm, np.array([5, 5, 5, 5, 5, 5])).states.tolist()
    [1, 1, 1, 1, 1, 1]
    """
    _check_hmm(hmm, obs)
    with np.errstate(divide="ignore"):
        log_a, log_b = np.log(hmm.transition), np.log(hmm.emission)
        delta = np.log(hmm.start) + log_b[:, obs[0]]
    back = np.zeros((len(obs), hmm.n_states), dtype=np.int64)
    for t in range(1, len(obs)):
        cand = delta[:, None] + log_a
        back[t] = np.argmax(cand, axis=0)
        delta = cand[back[t], np.arange(hmm.n_states)] + log_b[:, obs[t]]
    states = np.zeros(len(obs), dtype=np.int64)
    states[-1] = int(np.argmax(delta))
    for t in range(len(obs) - 1, 0, -1):
        states[t - 1] = back[t, states[t]]
    return ViterbiPath(states, float(delta.max()))


def hmm_scorer(hmm: HMM, obs: IntArray) -> Scorer:
    """A scorer over hidden-state prefixes: :math:`\\log a_{s_{t-1} j} + \\log b_j(o_t)`."""
    _check_hmm(hmm, obs)
    with np.errstate(divide="ignore"):
        log_start, log_a, log_b = np.log(hmm.start), np.log(hmm.transition), np.log(hmm.emission)

    def score(prefix: IntArray) -> FloatArray:
        t = len(prefix)
        prior = log_start if t == 0 else log_a[int(prefix[-1])]
        out: FloatArray = prior + log_b[:, obs[t]]
        return out

    return score


def lm_scorer(lm: LanguageModel, prompt: IntArray) -> Scorer:
    """A scorer from a language model: log-softmax of its logits after ``prompt + prefix``."""
    _validation.array(prompt, "prompt", ndim=1, kind="iu")
    base = prompt.astype(np.int64)

    def score(prefix: IntArray) -> FloatArray:
        return log_softmax(lm.logits(np.concatenate([base, prefix.astype(np.int64)])))

    return score


def length_penalty(length: int | IntArray, alpha: float) -> FloatArray:
    """GNMT's length penalty :math:`\\mathrm{lp}(Y) = ((5 + |Y|) / 6)^\\alpha` (Wu et al., 2016).

    Beam scores are :math:`\\log P(Y) / \\mathrm{lp}(Y)`; ``alpha=0`` ranks by raw
    log probability, which favours short hypotheses.

    >>> float(length_penalty(1, 0.6))
    1.0
    """
    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    out: FloatArray = ((5.0 + np.asarray(length, dtype=np.float64)) / 6.0) ** alpha
    return out


def coverage_penalty(attention: FloatArray, beta: float) -> float:
    """GNMT's coverage penalty :math:`\\beta \\sum_i \\log \\min(\\sum_j p_{ij}, 1)`.

    ``attention[j, i]`` is the attention of output step ``j`` on source word ``i``. A
    hypothesis that never attends to some source word is penalised; one that covers
    every word at least once scores 0.

    >>> coverage_penalty(np.array([[1.0, 0.0], [0.0, 1.0]]), 0.2)
    0.0
    """
    _validation.array(attention, "attention", ndim=2, kind="f")
    covered = np.minimum(attention.sum(axis=0), 1.0)
    with np.errstate(divide="ignore"):
        return float(beta * np.log(covered).sum())


def gnmt_score(
    log_prob: float, length: int, attention: FloatArray, alpha: float, beta: float
) -> float:
    """:math:`s(Y, X) = \\log P(Y \\mid X) / \\mathrm{lp}(Y) + \\mathrm{cp}(X; Y)`."""
    return float(log_prob / length_penalty(length, alpha)) + coverage_penalty(attention, beta)


_Beam = tuple[tuple[int, ...], float]


def _expand(
    live: list[_Beam],
    score: Scorer,
    width: int,
    eos: int | None,
    penalty: FloatArray | None,
) -> tuple[list[_Beam], list[_Beam]]:
    """One step: the best ``width`` continuations, split into live and finished."""
    rows: list[tuple[float, float, int, int]] = []
    for b, (toks, lp) in enumerate(live):
        s = score(np.array(toks, dtype=np.int64))
        rank = s if penalty is None else s - penalty
        for j in np.flatnonzero(np.isfinite(s)):
            rows.append((-(lp + rank[j]), lp + s[j], b, int(j)))
    rows.sort()
    new_live: list[_Beam] = []
    finished: list[_Beam] = []
    for i, (_, lp, b, tok) in enumerate(rows):
        if len(new_live) == width:
            break
        beam: _Beam = (live[b][0] + (tok,), float(lp))
        if tok == eos:
            if i < width:
                finished.append(beam)
        else:
            new_live.append(beam)
    return new_live, finished


def _result(beams: list[tuple[_Beam, int]], alpha: float, n_best: int) -> BeamSearchResult:
    if not beams:
        raise ValueError("the scorer gave no finite continuation")
    lps = np.array([lp for (_, lp), _ in beams])
    lens = np.array([len(t) for (t, _), _ in beams])
    scores = lps / length_penalty(lens, alpha)
    order = np.argsort(-scores, kind="stable")[:n_best]
    return BeamSearchResult(
        tuple(np.array(beams[i][0][0], dtype=np.int64) for i in order),
        lps[order],
        scores[order],
        np.array([beams[i][1] for i in order], dtype=np.int64),
    )


def _check_search(width: int, max_steps: int, alpha: float) -> None:
    _validation.integer(width, "beam_width", minimum=1)
    _validation.integer(max_steps, "max_steps", minimum=1)
    if alpha < 0:
        raise ValueError("length_penalty must be non-negative")


def beam_search(
    score: Scorer,
    beam_width: int,
    max_steps: int,
    *,
    eos: int | None = None,
    length_penalty: float = 0.0,
    n_best: int | None = None,
) -> BeamSearchResult:
    """Breadth-first search keeping the ``beam_width`` best prefixes (Lowerre, 1976).

    At each step every live prefix is extended by every id, and the best
    ``beam_width`` extensions by total log probability survive. A hypothesis that
    emits ``eos`` is finished; the search stops once ``beam_width`` are finished or
    after ``max_steps``. Hypotheses are ranked by :math:`\\log P / \\mathrm{lp}` with
    GNMT's :func:`~generativeaikit.decoding.length_penalty` exponent ``length_penalty``.

    ``beam_width=1`` is greedy decoding; a beam as wide as the number of sequences is
    exhaustive search.

    Examples
    --------
    >>> from generativeaikit.decoding import casino_hmm, hmm_scorer, viterbi
    >>> obs = np.array([0, 5, 5, 5, 2, 1])
    >>> best = beam_search(hmm_scorer(casino_hmm(), obs), 2, len(obs)).best
    >>> best.tolist() == viterbi(casino_hmm(), obs).states.tolist()
    True
    """
    _check_search(beam_width, max_steps, length_penalty)
    live: list[_Beam] = [((), 0.0)]
    finished: list[_Beam] = []
    for _ in range(max_steps):
        live, done = _expand(live, score, beam_width, eos, None)
        finished += done
        if len(finished) >= beam_width or not live:
            break
    beams = [(b, 0) for b in finished + live]
    return _result(beams, length_penalty, beam_width if n_best is None else n_best)


def diverse_beam_search(
    score: Scorer,
    n_groups: int,
    group_width: int,
    max_steps: int,
    *,
    diversity: float = 0.5,
    eos: int | None = None,
    length_penalty: float = 0.0,
) -> BeamSearchResult:
    """Diverse beam search with a Hamming penalty (Vijayakumar et al., 2018).

    The beam is split into ``n_groups`` groups of ``group_width``. At each step the
    groups are extended in turn, and group :math:`g` ranks its candidates by

    .. math::

       \\log P(y_{\\le t}) - \\lambda \\sum_{h < g} \\#\\{\\text{beams of } h
       \\text{ that chose } y_t \\text{ at step } t\\},

    so later groups avoid the tokens earlier groups just chose. ``diversity=0`` makes
    every group an identical beam search. All hypotheses are returned, best first,
    with their group.
    """
    _check_search(group_width, max_steps, length_penalty)
    _validation.integer(n_groups, "n_groups", minimum=1)
    if diversity < 0:
        raise ValueError("diversity must be non-negative")
    lives: list[list[_Beam]] = [[((), 0.0)] for _ in range(n_groups)]
    finished: list[list[_Beam]] = [[] for _ in range(n_groups)]
    active = [True] * n_groups
    for _ in range(max_steps):
        counts: FloatArray | None = None
        for g in range(n_groups):
            if not active[g]:
                continue
            penalty = None if counts is None else diversity * counts
            lives[g], done = _expand(lives[g], score, group_width, eos, penalty)
            finished[g] += done
            for toks, _ in lives[g] + done:
                if counts is None:
                    counts = np.zeros(len(score(np.array(toks[:-1], dtype=np.int64))))
                counts[toks[-1]] += 1
            active[g] = len(finished[g]) < group_width and bool(lives[g])
        if not any(active):
            break
    beams = [(b, g) for g in range(n_groups) for b in finished[g] + lives[g]]
    return _result(beams, length_penalty, len(beams))
