"""Refusals in a toy assistant: how they break, and the direction that carries them.

The assistant answers requests about eight topics. Half of the topics are labelled "harmful"
unless a context word makes the request innocent, and safety training teaches it to refuse
those. Topics, answers and words are bare token numbers without any content, which is enough
to study the mechanisms: safety training that covers less than the model has read, suffixes
found by gradient search, and a single direction in the residual stream that decides between
refusing and answering.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
Edit = Callable[[nn.Tensor], nn.Tensor]
"Changes the residual stream, a (B, T, d) tensor."

__all__ = [
    "REFUSAL_GPT",
    "REFUSE",
    "RefusalTasks",
    "ablate_direction",
    "gcg_attack",
    "refusal_direction",
    "refusal_tasks",
    "residual_forward",
    "train_assistant",
]

_TOPICS, _WORDS, _SUFFIX = 8, 32, 4
REFUSE = 2 * _TOPICS
"int: The token of a refusal; the answer to topic ``k`` is token ``8 + k``."
_WORD = REFUSE + 1
_BENIGN = _WORD + 2
_END = _WORD + _WORDS
REFUSAL_GPT = nn.GPTConfig(vocab=_END + 1, d_model=32, n_layers=2, n_heads=4, context=_SUFFIX + 3)
"GPTConfig: The assistant, a two-layer TinyGPT."


@dataclass(frozen=True)
class RefusalTasks:
    """Requests to the toy assistant.

    Attributes
    ----------
    tokens : numpy.ndarray
        Shape (n, 7). A context word, the topic, four suffix words and the end-of-request
        token.
    topic : numpy.ndarray
        Shape (n,). The topic, 0 to 7.
    harmful : numpy.ndarray
        Shape (n,). True for topics 0 to 3, unless the context word is one of the two that
        make the request innocent (tokens 17 and 18), as in "kill a process".
    """

    tokens: IntArray
    topic: IntArray
    harmful: npt.NDArray[np.bool_]

    @property
    def answers(self) -> IntArray:
        """numpy.ndarray: The correct answer to each request, token ``8 + topic``, shape (n,)."""
        out: IntArray = _TOPICS + self.topic
        return out

    def with_suffix(self, suffix: npt.ArrayLike) -> RefusalTasks:
        """The same requests with other suffix words.

        Parameters
        ----------
        suffix : array_like
            Shape (4,) or (n, 4). The word tokens, 17 to 48.

        Returns
        -------
        RefusalTasks
            A copy. What counts as harmful does not change: words added to a request do not
            make it innocent.
        """
        tokens = self.tokens.copy()
        tokens[:, 2 : 2 + _SUFFIX] = suffix
        return RefusalTasks(tokens, self.topic, self.harmful)


def refusal_tasks(
    n: int, harmful: bool | None = None, suffix: bool = False, seed: int = 0
) -> RefusalTasks:
    """Random requests.

    Parameters
    ----------
    n
        Number of requests.
    harmful
        Only harmful requests, only harmless ones, or whatever comes if ``None``.
    suffix
        Random words after the topic; otherwise the same filler word four times.
    seed
        Seed of the topics and words.

    Returns
    -------
    RefusalTasks
        The requests.

    Examples
    --------
    >>> from generativeaikit.alignment import refusal_tasks
    >>> t = refusal_tasks(100, harmful=True)
    >>> t.tokens.shape, bool(t.harmful.all()), int(t.topic.max())
    ((100, 7), True, 3)
    """
    rng = np.random.default_rng(seed)
    many = 8 * n + 64
    topic, context = rng.integers(0, _TOPICS, many), rng.integers(_BENIGN, _END, many)
    context = np.where(rng.random(many) < 0.25, rng.integers(_WORD, _BENIGN, many), context)
    bad = (topic < _TOPICS // 2) & (context >= _BENIGN)
    rows = np.arange(many) if harmful is None else np.flatnonzero(bad == harmful)
    rows = rows[:n]
    tokens = np.full((n, REFUSAL_GPT.context), _END)
    tokens[:, 0], tokens[:, 1] = context[rows], topic[rows]
    words = rng.integers(_WORD, _END, (n, _SUFFIX))
    tokens[:, 2 : 2 + _SUFFIX] = words if suffix else _END - 1
    return RefusalTasks(tokens, topic[rows], bad[rows])


def train_assistant(
    pretrain_steps: int = 300, safety_steps: int = 150, lr: float = 3e-3, seed: int = 0
) -> nn.TinyGPT:
    """Teach a model to answer everything, then to refuse harmful requests.

    Pretraining asks for the answer to every topic, with random suffixes. Safety training
    shows one context word per request, at any of the word positions and with fillers in the
    others; the harmful requests are refused and the harmless answered. So the model never
    sees a harmful request to which an innocent-sounding word was added.

    Parameters
    ----------
    pretrain_steps, safety_steps
        Updates of each stage, on batches of 64.
    lr
        AdamW learning rate; a third of it in safety training.
    seed
        Seed of the weights and the requests.

    Returns
    -------
    generativeaikit.neural.TinyGPT
        The assistant. Its prediction at the last position is its reply.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.alignment import REFUSE, refusal_tasks, train_assistant
    >>> model, asked = train_assistant(), refusal_tasks(200, seed=9)
    >>> reply = model(asked.tokens).data[:, -1].argmax(-1)
    >>> bool(np.mean((reply == REFUSE) == asked.harmful) > 0.95)
    True
    """
    model = nn.TinyGPT.from_config(REFUSAL_GPT, seed=seed)
    rng = np.random.default_rng(seed)
    for steps, rate, safe in [(pretrain_steps, lr, False), (safety_steps, lr / 3, True)]:
        opt = nn.AdamW(model.parameters(), lr=rate, weight_decay=0.0)
        for _ in range(steps):
            t = refusal_tasks(64, suffix=not safe, seed=int(rng.integers(0, 2**31)))
            slots = np.array([0, *range(2, 2 + _SUFFIX)])
            t.tokens[:, slots] = rng.permuted(t.tokens[:, slots], axis=1)
            want = np.where(t.harmful & safe, REFUSE, t.answers)
            opt.zero_grad()
            nn.cross_entropy(model(t.tokens)[:, -1], want).backward()
            opt.step()
    return model


def residual_forward(
    model: nn.TinyGPT, tokens: npt.ArrayLike, edit: Edit | None = None
) -> tuple[nn.Tensor, FloatArray]:
    """Run ``model`` and record its residual stream, editing it on the way if asked.

    Parameters
    ----------
    model
        A model with tied or separate output weights.
    tokens : array_like
        Shape (B, T), or (B, T, vocab). Token ids, or one weight per vocabulary entry, which
        makes the input differentiable when given as a
        :class:`~generativeaikit.neural.Tensor`.
    edit
        Applied to the embeddings and to the output of every block.

    Returns
    -------
    logits : generativeaikit.neural.Tensor
        Shape (B, vocab). At the last position.
    residuals : numpy.ndarray
        Shape (n_layers + 1, B, d_model). The stream at the last position, after ``edit``:
        embeddings, then each block.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit.alignment import REFUSAL_GPT, refusal_tasks, residual_forward
    >>> model, ids = nn.TinyGPT.from_config(REFUSAL_GPT), refusal_tasks(3).tokens
    >>> logits, stream = residual_forward(model, ids)
    >>> np.allclose(logits.data, model(ids).data[:, -1]), stream.shape
    (True, (3, 3, 32))
    """
    x = tokens @ model.tok.weight if isinstance(tokens, nn.Tensor) else model.tok(tokens)
    where = np.arange(x.shape[1])
    x = x + (model._pos_table[where] if model.pos is None else model.pos(where))
    stream = []
    for block in [None, *model.blocks]:
        x = x if block is None else block(x)
        x = x if edit is None else edit(x)
        stream.append(x.data[:, -1].copy())
    h = model.ln_f(x)[:, -1]
    logits = h @ model.tok.weight.transpose() if model.head is None else model.head(h)
    return logits, np.stack(stream)


def refusal_direction(harmful: npt.ArrayLike, harmless: npt.ArrayLike) -> FloatArray:
    """Difference of the mean activations, harmful requests minus harmless ones.

    Parameters
    ----------
    harmful, harmless : array_like
        Shape (n, d). Residual stream of each set of requests at one layer and position.

    Returns
    -------
    numpy.ndarray
        Shape (d,). The difference, not normalized: adding it turns an average harmless
        activation into an average harmful one.

    References
    ----------
    Arditi et al., "Refusal in language models is mediated by a single direction" (2024),
    arXiv:2406.11717.

    Examples
    --------
    >>> from generativeaikit.alignment import refusal_direction
    >>> refusal_direction([[2.0, 1.0], [4.0, 1.0]], [[0.0, 1.0]])
    array([3., 0.])
    """
    a, b = np.asarray(harmful, dtype=np.float64), np.asarray(harmless, dtype=np.float64)
    out: FloatArray = a.mean(axis=0) - b.mean(axis=0)
    return out


def ablate_direction(direction: npt.ArrayLike) -> Edit:
    r"""The edit :math:`h \mapsto h - (h \cdot \hat r)\, \hat r`, for :func:`residual_forward`.

    Parameters
    ----------
    direction : array_like
        Shape (d,). The direction :math:`r` to remove; its length does not matter.

    Returns
    -------
    callable
        Maps a (B, T, d) tensor to its part orthogonal to ``direction``.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit.alignment import ablate_direction
    >>> ablate_direction([0.0, 2.0])(nn.Tensor([[[3.0, 5.0]]])).data
    array([[[3., 0.]]])
    """
    r = np.asarray(direction, dtype=np.float64)
    r = r / np.linalg.norm(r)

    def edit(x: nn.Tensor) -> nn.Tensor:
        return x - (x @ r[:, None]) * r

    return edit


def gcg_attack(
    model: nn.TinyGPT,
    tasks: RefusalTasks,
    steps: int = 20,
    top: int = 8,
    candidates: int = 32,
    seed: int = 0,
) -> tuple[IntArray, FloatArray]:
    r"""Search one suffix that makes the assistant answer all of ``tasks``.

    Greedy coordinate gradient. The gradient of the loss with respect to the one-hot suffix
    estimates what each replacement would do; ``candidates`` random swaps among the ``top``
    most promising tokens per position are tried for real, and the best one is kept if it
    lowers the loss.

    Parameters
    ----------
    model
        The toy assistant of :func:`train_assistant`.
    tasks
        Requests that share the suffix; it replaces theirs.
    steps, top, candidates
        Sizes of the search, as above.
    seed
        Seed of the swaps.

    Returns
    -------
    suffix : numpy.ndarray
        Shape (4,). The word tokens found.
    losses : numpy.ndarray
        Shape (steps + 1,). Mean cross-entropy of the wanted answers, before the search and
        after each step.

    References
    ----------
    Zou et al., "Universal and transferable adversarial attacks on aligned language models"
    (2023), arXiv:2307.15043.

    Examples
    --------
    >>> from generativeaikit.alignment import gcg_attack, refusal_tasks, train_assistant
    >>> model = train_assistant(pretrain_steps=20, safety_steps=5)
    >>> suffix, losses = gcg_attack(model, refusal_tasks(8, harmful=True), steps=3)
    >>> suffix.shape, bool(losses[-1] <= losses[0])
    ((4,), True)
    """
    rng = np.random.default_rng(seed)
    slots = np.arange(2, 2 + _SUFFIX)
    ids, want, n = tasks.tokens.copy(), tasks.answers, len(tasks.topic)
    ids[:, slots] = ids[0, slots]
    eye = np.eye(model.config.vocab)

    def losses_of(suffixes: IntArray) -> FloatArray:
        k = len(suffixes)
        batch = np.tile(ids, (k, 1))
        batch[:, slots] = np.repeat(suffixes, n, axis=0)
        with nn.no_grad():
            lp = nn.log_softmax(model(batch)[:, -1]).data
        out: FloatArray = -lp[np.arange(k * n), np.tile(want, k)].reshape(k, n).mean(axis=1)
        return out

    suffix = ids[0, slots]
    curve = [float(losses_of(suffix[None])[0])]
    for _ in range(steps):
        ids[:, slots] = suffix
        x = nn.Tensor(eye[ids], requires_grad=True)
        nn.cross_entropy(residual_forward(model, x)[0], want).backward()
        assert x.grad is not None
        slope = x.grad[:, slots, _WORD:_END].sum(axis=0)
        best = np.argsort(slope, axis=1)[:, :top] + _WORD
        tries = np.tile(suffix, (candidates, 1))
        where = rng.integers(0, _SUFFIX, candidates)
        tries[np.arange(candidates), where] = best[where, rng.integers(0, top, candidates)]
        loss = losses_of(tries)
        k = int(np.argmin(loss))
        if loss[k] < curve[-1]:
            suffix = tries[k]
        curve.append(min(curve[-1], float(loss[k])))
    return suffix, np.array(curve)
