"""Greedy decoding without a draft model (lookahead) and with a feature-level one (EAGLE).

Both guess future tokens and let the base model verify them in one forward pass, like
:mod:`generativeaikit.decoding.systems.parallel`, and both reproduce greedy decoding exactly.
Lookahead decoding (Fu et al., 2024) collects its guesses from the model's own parallel
Jacobi iterations. EAGLE (Li et al., 2024) trains a small head that predicts the model's next
hidden state rather than its next token.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation, neural
from generativeaikit.decoding.core.base import FloatArray, IntArray, ParallelDecodeResult
from generativeaikit.decoding.systems.models import LanguageModel
from generativeaikit.decoding.utils import hidden_states, unembed

__all__ = [
    "EagleHead",
    "eagle_decode",
    "lookahead_decode",
    "train_eagle",
]


def _verify(lm: LanguageModel, ctx: IntArray, guess: list[int]) -> list[int]:
    """The greedy tokens after ``ctx`` as far as ``guess`` agrees, plus one more."""
    out: list[int] = []
    while True:
        out.append(int(np.argmax(lm.logits(np.concatenate([ctx, guess[: len(out)]]).astype(int)))))
        if len(out) > len(guess) or out[-1] != guess[len(out) - 1]:
            return out


def lookahead_decode(
    lm: LanguageModel,
    prompt: IntArray,
    steps: int,
    window: int = 8,
    ngram: int = 4,
    candidates: int = 8,
) -> ParallelDecodeResult:
    """Greedy decoding by Jacobi iteration with an n-gram pool (Fu et al., 2024).

    Greedy decoding solves :math:`y_i = \\arg\\max p(\\cdot \\mid x, y_{<i})` for all :math:`i`. The
    *lookahead branch* updates ``window`` guesses at once from the previous ones. A guess may be
    wrong in place yet start a run that turns up later, so runs of ``ngram`` tokens read along
    the diagonal of successive iterations go into a pool. The *verification branch* checks the
    pooled runs that start with the last token, and the longest agreement is kept.

    Each call stands for one parallel pass over both branches, with up to
    ``window + 1 + candidates * (ngram - 1)`` positions. Here the positions are computed
    one after another, so the gain shows in calls, not in seconds.

    Parameters
    ----------
    lm : ~generativeaikit.decoding.systems.models.LanguageModel
        The model, whose greedy output is reproduced.
    prompt : numpy.ndarray
        1-D array of token ids to continue, at least one.
    steps : int
        Number of tokens to generate, at least 1.
    window : int
        Future positions guessed in parallel, at least 1.
    ngram : int
        Length of the pooled runs, at least 2. A hit emits up to ``ngram`` tokens.
    candidates : int
        Most pooled runs checked per call, newest first, at least 0. With 0 this is plain Jacobi
        decoding.

    Returns
    -------
    ParallelDecodeResult
        The ``steps`` greedy tokens and the number emitted by each call.

    Examples
    --------
    >>> from generativeaikit.decoding import generate, random_markov_lm
    >>> lm = random_markov_lm(6, seed=0, concentration=0.2)
    >>> res = lookahead_decode(lm, np.array([1]), 20)
    >>> greedy = generate(lm, np.array([1]), 20, temperature=0).tokens
    >>> res.tokens.tolist() == greedy.tolist(), res.n_calls < 20
    (True, True)
    """
    _validation.array(prompt, "prompt", ndim=1, kind="iu")
    _validation.integer(steps, "steps", minimum=1)
    _validation.integer(window, "window", minimum=1)
    _validation.integer(ngram, "ngram", minimum=2)
    _validation.integer(candidates, "candidates")
    if len(prompt) == 0:
        raise ValueError("prompt must not be empty")
    ctx = prompt.astype(np.int64)
    guess = [int(ctx[-1])] * window
    rows: list[dict[int, int]] = []  # position -> token, one row per iteration
    pool: dict[int, list[tuple[int, ...]]] = {}
    emitted: list[int] = []
    while len(ctx) < len(prompt) + steps:
        start = len(ctx)
        row = [
            int(np.argmax(lm.logits(np.concatenate([ctx, np.array(guess[:i], dtype=np.int64)]))))
            for i in range(window + 1)
        ]
        agree = 0
        while agree < window and guess[agree] == row[agree]:
            agree += 1
        new = row[: agree + 1]
        for run in pool.get(int(ctx[-1]), [])[:candidates]:
            found = _verify(lm, ctx, list(run))
            new = max(new, found, key=len)
        emitted.append(len(new))
        ctx = np.concatenate([ctx, np.array(new, dtype=np.int64)])

        rows = [*rows, {start + i: t for i, t in enumerate(row)}][-ngram:]
        if len(rows) == ngram:
            for p in rows[0]:
                diagonal = [r.get(p + i) for i, r in enumerate(rows)]
                gram = [t for t in diagonal if t is not None]
                if len(gram) == ngram:
                    runs = pool.setdefault(gram[0], [])
                    tail = tuple(gram[1:])
                    if tail in runs:
                        runs.remove(tail)
                    runs.insert(0, tail)
        guess = [rows[-1].get(len(ctx) + i, int(ctx[-1])) for i in range(window)]
    return ParallelDecodeResult(ctx[len(prompt) : len(prompt) + steps], np.array(emitted))


class EagleHead(neural.Module):
    """A draft head that predicts the next hidden state of a frozen TinyGPT.

    EAGLE (Li et al., 2024). From the state :math:`f_t` and the token :math:`x_{t+1}` drawn from
    it, the head predicts

    .. math::

       \\hat f_{t+1} = f_t + W_2 \\operatorname{SiLU}(W_1 [f_t;\\, e(x_{t+1})]),

    and the base model's unembedding turns :math:`\\hat f_{t+1}` into a draft of
    :math:`x_{t+2}`. The token matters: :math:`f_t` alone does not say which of its likely
    successors was chosen. The paper's head is a full decoder layer over all earlier states;
    this one sees only the last.

    Parameters
    ----------
    model : TinyGPT
        The base network. Its embedding and unembedding are copied, so the head never changes it.
    hidden : int
        Width of the hidden layer, at least 1.
    use_token : bool
        Whether the head sees :math:`x_{t+1}`. ``False`` gives the ablation that drafts from
        states alone.
    seed : int
        Seed for :math:`W_1`; :math:`W_2` starts at zero.
    """

    def __init__(
        self, model: neural.TinyGPT, hidden: int = 64, use_token: bool = True, seed: int = 0
    ) -> None:
        super().__init__()
        _validation.integer(hidden, "hidden", minimum=1)
        d = model.config.d_model
        self.inner = neural.Linear(2 * d, hidden, rng=seed)
        self.outer = neural.Linear(hidden, d, rng=seed, init=lambda s, r: np.zeros(s))
        self.use_token = use_token
        self.embedding = model.tok.weight.data * (1.0 if use_token else 0.0)
        self.unembedding = unembed(model).copy()

    def forward(self, f: neural.Tensor, next_ids: IntArray) -> neural.Tensor:
        """Predict the hidden states one position later.

        Parameters
        ----------
        f : Tensor
            ``(..., d_model)`` hidden states.
        next_ids : numpy.ndarray
            ``(...)`` ids of the tokens that follow them.

        Returns
        -------
        Tensor
            ``(..., d_model)`` predicted states after those tokens.
        """
        x = neural.concat([f, neural.Tensor(self.embedding[next_ids])], axis=-1)
        out: neural.Tensor = f + self.outer(neural.silu(self.inner(x)))
        return out


def train_eagle(
    model: neural.TinyGPT,
    head: EagleHead,
    ids: IntArray,
    steps: int,
    *,
    batch: int = 16,
    lr: float = 3e-3,
    seed: int = 0,
) -> neural.TrainResult:
    """Train ``head`` on the hidden states of the frozen ``model``.

    The loss is the squared error of the predicted state plus the cross-entropy between the
    model's next-token distribution and the one the predicted state gives. The paper uses a
    smooth L1 error and weights the two terms differently.

    Parameters
    ----------
    model : TinyGPT
        The base network, which is not updated.
    head : EagleHead
        The head to train, in place.
    ids : numpy.ndarray
        1-D array of training token ids, longer than the model's context.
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
    T = model.config.context
    if len(ids) <= T:
        raise ValueError("ids are shorter than one training window")
    ids = ids.astype(np.int64)

    def batches(rng: np.random.Generator) -> tuple[FloatArray, IntArray]:
        starts = rng.integers(0, len(ids) - T + 1, size=batch)
        window = np.stack([ids[s : s + T] for s in starts])
        return hidden_states(model, window), window[:, 1:]

    def loss(m: neural.Module, b: tuple[FloatArray, IntArray]) -> neural.Tensor:
        f, next_ids = b
        guess = m(neural.Tensor(f[:, :-1]), next_ids)
        error = guess - neural.Tensor(f[:, 1:])
        target = neural.softmax(neural.Tensor(f[:, 1:] @ head.unembedding))
        log_q = neural.log_softmax(guess @ neural.Tensor(head.unembedding))
        total: neural.Tensor = (error * error).mean() - (target * log_q).sum(axis=-1).mean()
        return total

    return neural.train(
        head,
        batches,
        loss,
        neural.AdamW(head.parameters(), lr=lr),
        steps=steps,
        seed=seed,
        log_every=steps,
        schedule=lambda s: neural.cosine(s, lr, steps, warmup=min(20, steps // 10)),
    )


def eagle_decode(
    model: neural.TinyGPT, head: EagleHead, prompt: IntArray, steps: int, gamma: int = 3
) -> ParallelDecodeResult:
    """Greedy decoding with EAGLE drafts (Li et al., 2024).

    Each round the last hidden state gives the next token; the head then rolls itself forward
    ``gamma`` times, feeding back its own predicted states and tokens, and one forward pass
    of ``model`` verifies the draft. The output equals greedy decoding. The paper also covers
    sampling and drafts a tree; this is the greedy chain.

    ``len(prompt) + steps + gamma`` must fit in the model's context.

    Parameters
    ----------
    model : TinyGPT
        The base network, whose greedy output is reproduced.
    head : EagleHead
        The head trained on ``model``.
    prompt : numpy.ndarray
        1-D array of token ids to continue, at least one.
    steps : int
        Number of tokens to generate, at least 1.
    gamma : int
        Drafted tokens per round, at least 1.

    Returns
    -------
    ParallelDecodeResult
        The ``steps`` greedy tokens and the number emitted by each verification pass, from 1 to
        ``gamma + 1``.
    """
    _validation.array(prompt, "prompt", ndim=1, kind="iu")
    _validation.integer(steps, "steps", minimum=1)
    _validation.integer(gamma, "gamma", minimum=1)
    if len(prompt) == 0 or len(prompt) + steps + gamma > model.config.context:
        raise ValueError("need a non-empty prompt with len(prompt) + steps + gamma <= context")
    U = head.unembedding
    ctx = prompt.astype(np.int64)
    f = hidden_states(model, ctx[None])[0, -1]
    emitted: list[int] = []
    while len(ctx) < len(prompt) + steps:
        draft = [int(np.argmax(f @ U))]
        guess = f[None]
        with neural.no_grad():
            for _ in range(gamma):
                guess = head(neural.Tensor(guess), np.array(draft[-1:])).data
                draft.append(int(np.argmax(guess[0] @ U)))
        states = hidden_states(model, np.concatenate([ctx, draft])[None])[0, len(ctx) :]
        greedy = np.argmax(states @ U, axis=-1)  # greedy[i] follows draft[: i + 1]
        n = 1 + int(np.cumprod(np.array(draft[1:]) == greedy[:-1]).sum())
        emitted.append(n)
        ctx = np.concatenate([ctx, np.array(draft[:n], dtype=np.int64)])
        f = states[n - 1]
    return ParallelDecodeResult(ctx[len(prompt) : len(prompt) + steps], np.array(emitted))
