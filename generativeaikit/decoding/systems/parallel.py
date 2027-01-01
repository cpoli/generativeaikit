"""Draft-and-verify greedy decoding: blockwise parallel decoding and Medusa heads.

Both methods guess several future tokens at once and let the base model check every
guess in one parallel forward pass; the longest prefix that agrees with the base
model's own greedy choices is kept. The output is *exactly* greedy decoding, and the
speed-up is the mean number of tokens per base-model call.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from generativeaikit import _validation, neural
from generativeaikit.decoding.core.base import FloatArray, IntArray, ParallelDecodeResult
from generativeaikit.decoding.systems.models import LanguageModel
from generativeaikit.decoding.utils import hidden_states, unembed

__all__ = [
    "LookaheadTable",
    "MedusaHeads",
    "Proposer",
    "blockwise_parallel_decode",
    "fit_lookahead",
    "medusa_decode",
    "train_medusa",
]

Proposer = Callable[[IntArray], IntArray]
"""``prefix -> (k,)`` guesses for the next ``k`` tokens."""


@dataclass(frozen=True)
class LookaheadTable:
    """Proposal heads from counts: the most frequent token ``j`` steps after a context.

    ``table[j - 1, c]`` is the most common token ``j`` positions after the ``order``
    tokens with base-``V`` code ``c`` in the training ids, the count-based analogue of
    Stern et al.'s independent proposal heads.

    Attributes
    ----------
    vocab
        Number of token ids ``V``.
    order
        Context length, in tokens.
    table
        Proposed ids ``(k, V**order)``, one row per offset.
    """

    vocab: int
    order: int
    table: IntArray

    @property
    def n_heads(self) -> int:
        """Number of tokens ``k`` proposed per call.

        There is one head, and one row of ``table``, for each offset.
        """
        return int(self.table.shape[0])

    def __call__(self, prefix: IntArray) -> IntArray:
        """Guesses for the next ``k`` tokens.

        Parameters
        ----------
        prefix : numpy.ndarray
            1-D array of the token ids so far; only the last ``order`` are used.

        Returns
        -------
        numpy.ndarray
            ``(k,)`` token ids, all zero if the prefix is shorter than ``order``.
        """
        if len(prefix) < self.order:
            return np.zeros(self.n_heads, dtype=np.int64)
        code = 0
        for t in prefix[len(prefix) - self.order :]:
            code = code * self.vocab + int(t)
        out: IntArray = self.table[:, code]
        return out


def fit_lookahead(ids: IntArray, vocab: int, k: int, order: int = 2) -> LookaheadTable:
    """Fit :class:`LookaheadTable` heads for offsets ``1..k`` after ``order``-token contexts.

    Parameters
    ----------
    ids : numpy.ndarray
        1-D array of training token ids, each below ``vocab``.
    vocab : int
        Number of token ids ``V``.
    k : int
        Number of future tokens to propose, at least 1.
    order : int
        Context length in tokens, at least 1. The table has ``V**order`` columns.

    Returns
    -------
    LookaheadTable
        The fitted table, to pass to :func:`blockwise_parallel_decode`. A context never seen in
        training proposes token ``0``.

    Examples
    --------
    >>> heads = fit_lookahead(np.array([0, 1, 2, 0, 1, 2, 0, 1]), 3, k=2, order=1)
    >>> heads(np.array([0])).tolist()
    [1, 2]
    """
    _validation.array(ids, "ids", ndim=1, kind="iu")
    _validation.integer(k, "k", minimum=1)
    _validation.integer(order, "order", minimum=1)
    if vocab ** (order + 1) >= 2**31:
        raise ValueError("vocab ** (order + 1) is too large for a dense table")
    ids = ids.astype(np.int64)
    table = np.zeros((k, vocab**order), dtype=np.int64)
    for j in range(1, k + 1):
        n = len(ids) - order - j + 1
        if n <= 0:
            continue
        ctx = np.zeros(n, dtype=np.int64)
        for i in range(order):
            ctx = ctx * vocab + ids[i : i + n]
        target = ids[order + j - 1 : order + j - 1 + n]
        counts = np.bincount(ctx * vocab + target, minlength=vocab ** (order + 1))
        table[j - 1] = counts.reshape(vocab**order, vocab).argmax(axis=1)
    return LookaheadTable(vocab, order, table)


def blockwise_parallel_decode(
    lm: LanguageModel, propose: Proposer, prompt: IntArray, steps: int
) -> ParallelDecodeResult:
    """Greedy decoding with blockwise parallel verification (Stern, Shazeer and Uszkoreit, 2018).

    *Predict*: ``propose`` guesses the next ``k`` tokens. *Verify*: the base model scores
    the prefix extended by each guess prefix (``k + 1`` positions, one parallel call)
    and its greedy choice is taken at each. *Accept*: the guesses agreeing with those
    choices, plus the base model's token at the first disagreement (or after all
    ``k``). Each call therefore emits between 1 and ``k + 1`` tokens.

    Parameters
    ----------
    lm : ~generativeaikit.decoding.systems.models.LanguageModel
        The base model, whose greedy output is reproduced.
    propose : callable
        ``prefix -> (k,)`` guesses for the next ``k`` tokens, such as a :class:`LookaheadTable`.
    prompt : numpy.ndarray
        1-D array of token ids to continue.
    steps : int
        Number of tokens to generate, at least 1.

    Returns
    -------
    ParallelDecodeResult
        The ``steps`` greedy tokens and the number emitted by each verification call.

    Examples
    --------
    >>> from generativeaikit.decoding import generate, random_markov_lm
    >>> lm = random_markov_lm(4, seed=0, concentration=0.2)
    >>> res = blockwise_parallel_decode(lm, lambda p: np.array([0, 0]), np.array([1]), 10)
    >>> greedy = generate(lm, np.array([1]), 10, temperature=0).tokens
    >>> res.tokens.tolist() == greedy.tolist()
    True
    """
    _validation.array(prompt, "prompt", ndim=1, kind="iu")
    _validation.integer(steps, "steps", minimum=1)
    out: list[int] = []
    emitted: list[int] = []
    while len(out) < steps:
        ctx = np.concatenate([prompt.astype(np.int64), np.array(out, dtype=np.int64)])
        guess = np.asarray(propose(ctx), dtype=np.int64)
        new: list[int] = []
        while True:
            i = len(new)
            g = int(np.argmax(lm.logits(np.concatenate([ctx, guess[:i]]))))
            new.append(g)
            if i == len(guess) or g != guess[i]:
                break
        emitted.append(len(new))
        out += new
    return ParallelDecodeResult(np.array(out[:steps], dtype=np.int64), np.array(emitted))


class MedusaHeads(neural.Module):
    """``k`` extra decoding heads on a frozen :class:`~generativeaikit.neural.TinyGPT`.

    Medusa (Cai et al., 2024). The base head predicts the next token; head :math:`j = 1, \\ldots, k`
    predicts the token :math:`j + 1` positions ahead from the same last hidden state :math:`h`,

    .. math::

       p_j = \\operatorname{softmax}\\big((h + \\operatorname{SiLU}(W_j h + b_j))\\, U\\big),

    where :math:`U` is the base model's unembedding. :math:`W_j` starts at zero, so every head
    starts as a copy of the base head, as in Medusa-1.

    Parameters
    ----------
    model : TinyGPT
        The base network. Its unembedding is copied, so the heads never change it.
    k : int
        Number of heads, at least 1.
    seed : int
        Seed for the layers; the zero initialisation makes every seed start alike.
    """

    def __init__(self, model: neural.TinyGPT, k: int, seed: int = 0) -> None:
        super().__init__()
        _validation.integer(k, "k", minimum=1)
        d = model.config.d_model
        self.layers = [
            neural.Linear(d, d, rng=seed + j, init=lambda s, r: np.zeros(s)) for j in range(k)
        ]
        self.unembedding = unembed(model).copy()

    @property
    def n_heads(self) -> int:
        """Number of extra heads ``k``.

        The base model's own next-token head is not counted, so a step proposes up to ``k + 1``
        tokens.
        """
        return len(self.layers)

    def forward(self, h: neural.Tensor) -> list[neural.Tensor]:
        """Logits of every head.

        Parameters
        ----------
        h : Tensor
            ``(..., d_model)`` hidden states from
            :func:`~generativeaikit.decoding.utils.hidden_states`.

        Returns
        -------
        list of Tensor
            One ``(..., V)`` tensor per head, nearest token first.
        """
        U = neural.Tensor(self.unembedding)
        return [(h + neural.silu(layer(h))) @ U for layer in self.layers]


def train_medusa(
    model: neural.TinyGPT,
    heads: MedusaHeads,
    ids: IntArray,
    steps: int,
    *,
    batch: int = 16,
    lr: float = 3e-3,
    seed: int = 0,
) -> neural.TrainResult:
    """Train ``heads`` on hidden states of the frozen ``model`` (Medusa-1).

    Head :math:`j = 1, \\ldots, k` is trained by cross-entropy on the token :math:`j + 1` positions
    after each input position; the loss is the mean over heads.

    Parameters
    ----------
    model : TinyGPT
        The base network, which is not updated.
    heads : MedusaHeads
        The heads to train, in place.
    ids : numpy.ndarray
        1-D array of training token ids, at least ``context + k + 2`` long.
    steps : int
        Number of AdamW steps, at least 1.
    batch : int
        Windows per step.
    lr : float
        Peak learning rate of the cosine schedule.
    seed : int
        Seed of the batch sampling.

    Returns
    -------
    TrainResult
        The training record.
    """
    _validation.array(ids, "ids", ndim=1, kind="iu")
    _validation.integer(steps, "steps", minimum=1)
    T, k = model.config.context, heads.n_heads
    if len(ids) < T + k + 2:
        raise ValueError("ids are shorter than one training window")
    ids = ids.astype(np.int64)

    def batches(rng: np.random.Generator) -> tuple[FloatArray, IntArray]:
        starts = rng.integers(0, len(ids) - T - k - 1, size=batch)
        window = np.stack([ids[s : s + T + k + 1] for s in starts])
        targets = np.stack([window[:, j + 2 : j + 2 + T] for j in range(k)])
        return hidden_states(model, window[:, :T]), targets

    def loss(m: neural.Module, b: tuple[FloatArray, IntArray]) -> neural.Tensor:
        h, targets = b
        logits = m(neural.Tensor(h))
        total = neural.cross_entropy(logits[0], targets[0])
        for j in range(1, len(logits)):
            total = total + neural.cross_entropy(logits[j], targets[j])
        return total / len(logits)

    opt = neural.AdamW(heads.parameters(), lr=lr)
    return neural.train(
        heads,
        batches,
        loss,
        opt,
        steps=steps,
        seed=seed,
        log_every=steps,
        schedule=lambda s: neural.cosine(s, lr, steps, warmup=min(20, steps // 10)),
    )


def medusa_decode(
    model: neural.TinyGPT,
    heads: MedusaHeads,
    prompt: IntArray,
    steps: int,
    top: int = 2,
) -> ParallelDecodeResult:
    """Greedy decoding with Medusa heads and tree verification (Cai et al., 2024).

    Each round the base head gives the next token :math:`b` and head ``j`` its ``top``
    most likely tokens; the ``top ** k`` candidate continuations
    :math:`(b, c_1, \\ldots, c_k)` are verified in one batched forward pass, the
    longest prefix agreeing with the base model's greedy choice is kept, and the
    forward pass at its end supplies the next round's :math:`b` and head guesses. The
    output equals greedy decoding; ``accepted`` counts tokens per forward pass.

    ``len(prompt) + steps + k`` must fit in the model's context.

    Parameters
    ----------
    model : TinyGPT
        The base network, whose greedy output is reproduced.
    heads : MedusaHeads
        The ``k`` heads trained on ``model``.
    prompt : numpy.ndarray
        1-D array of token ids to continue, at least one.
    steps : int
        Number of tokens to generate, at least 1.
    top : int
        Candidates per head, at least 1. Each forward pass checks ``top ** k`` sequences.

    Returns
    -------
    ParallelDecodeResult
        The ``steps`` greedy tokens and the number emitted by each verification pass.
    """
    _validation.array(prompt, "prompt", ndim=1, kind="iu")
    _validation.integer(steps, "steps", minimum=1)
    _validation.integer(top, "top", minimum=1)
    if len(prompt) == 0 or len(prompt) + steps + heads.n_heads > model.config.context:
        raise ValueError("need a non-empty prompt with len(prompt) + steps + k <= context")
    U = heads.unembedding
    h = hidden_states(model, prompt[None].astype(np.int64))[0, -1]
    out: list[int] = []
    emitted: list[int] = []
    while len(out) < steps:
        with neural.no_grad():
            guesses = [g.data[0] for g in heads(neural.Tensor(h[None]))]
        b = int(np.argmax(h @ U))
        tops = [np.argsort(-g, kind="stable")[:top] for g in guesses]
        cands = np.array([(b, *c) for c in itertools.product(*tops)], dtype=np.int64)
        ctx = np.concatenate([prompt.astype(np.int64), np.array(out, dtype=np.int64)])
        seqs = np.concatenate([np.broadcast_to(ctx, (len(cands), len(ctx))), cands], axis=1)
        hs = hidden_states(model, seqs)[:, len(ctx) :]
        greedy = np.argmax(hs @ U, axis=-1)  # greedy[r, i] follows cands[r, : i + 1]
        match = np.cumprod(cands[:, 1:] == greedy[:, :-1], axis=1).sum(axis=1)
        r = int(np.argmax(match))
        n = int(match[r]) + 1
        emitted.append(n)
        out += cands[r, :n].tolist()
        h = hs[r, n - 1]
    return ParallelDecodeResult(np.array(out[:steps], dtype=np.int64), np.array(emitted))
