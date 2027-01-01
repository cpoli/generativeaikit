r"""A neural probabilistic language model (Bengio, Ducharme, Vincent and Jauvin, 2003).

Bengio et al. replaced counts by a learned embedding :math:`C(w)` for every
word and a small network over the concatenated embeddings of the context,

.. math::

   y = b + W x + U \tanh(d + H x), \qquad
   P(w_t \mid w_{t-n+1}^{t-1}) = \frac{e^{y_{w_t}}}{\sum_i e^{y_i}},

trained by gradient descent on the log-likelihood. Similar words get similar
embeddings, so the model generalizes to contexts it never saw. The forward
and backward passes here are written out by hand.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.ngrams.core.base import NPLM, FloatArray, IntArray, NPLMTraining, _softmax
from generativeaikit.ngrams.systems.counts import windows

__all__ = ["init_nplm", "nplm_gradients", "nplm_loss", "train_nplm"]


def init_nplm(
    vocab_size: int,
    order: int,
    embedding_dim: int,
    hidden: int,
    direct: bool = True,
    seed: int = DEFAULT_SEED,
) -> NPLM:
    """Small random weights (uniform, scaled by fan-in) and zero biases.

    Parameters
    ----------
    vocab_size
        Vocabulary size ``V``.
    order
        The model's n, at least 2: the network reads ``order - 1`` words.
    embedding_dim
        Length of each word's feature vector.
    hidden
        Number of tanh units.
    direct
        Whether to include ``W``, the direct connections from the embeddings to
        the scores.
    seed
        Seed of the random weights.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.NPLM
        The untrained network.

    Examples
    --------
    >>> init_nplm(100, 3, 8, 16).n_params  # C + H + d + U + b + W
    4372
    """
    for value, name in ((vocab_size, "vocab_size"), (embedding_dim, "embedding_dim")):
        _validation.integer(value, name, 1)
    _validation.integer(order, "order", 2)
    _validation.integer(hidden, "hidden", 1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    fan = (order - 1) * embedding_dim

    def u(shape: tuple[int, int], scale: float) -> FloatArray:
        return rng.uniform(-scale, scale, shape)

    return NPLM(
        C=u((vocab_size, embedding_dim), 0.1),
        H=u((hidden, fan), 1 / np.sqrt(fan)),
        d=np.zeros(hidden),
        U=u((vocab_size, hidden), 1 / np.sqrt(hidden)),
        b=np.zeros(vocab_size),
        W=u((vocab_size, fan), 1 / np.sqrt(fan)) if direct else None,
    )


def nplm_loss(model: NPLM, contexts: IntArray, targets: IntArray) -> float:
    """Mean cross-entropy (nats) of ``targets`` after ``contexts`` of shape ``(B, n - 1)``.

    Parameters
    ----------
    model
        The network.
    contexts
        The ids of the previous ``n - 1`` words, one history per row, oldest
        first.
    targets
        The next-word ids, shape ``(B,)``.

    Returns
    -------
    float
        The mean loss in nats; its exponential is the perplexity.
    """
    p = _softmax(model.logits(contexts))
    return float(-np.log(p[np.arange(len(targets)), targets]).mean())


def nplm_gradients(model: NPLM, contexts: IntArray, targets: IntArray) -> tuple[float, NPLM]:
    r"""The loss of :func:`nplm_loss` and its gradient for every parameter, by hand.

    With :math:`p = \operatorname{softmax}(y)` and one-hot targets :math:`t`,
    :math:`\partial L / \partial y = (p - t) / B`; back through
    :math:`z = \tanh(a)` uses :math:`1 - z^2`, and the embedding gradient adds
    up over every position where a word appears.

    Parameters
    ----------
    model
        The network.
    contexts
        The ids of the previous ``n - 1`` words, one history per row, oldest
        first.
    targets
        The next-word ids, shape ``(B,)``.

    Returns
    -------
    tuple
        ``(loss, grads)``, ``grads`` an :class:`~generativeaikit.ngrams.core.base.NPLM`
        holding the gradient of each parameter.

    References
    ----------
    Y. Bengio, R. Ducharme, P. Vincent and C. Jauvin, "A neural probabilistic
    language model", *JMLR* 3, 1137-1155 (2003).

    Examples
    --------
    >>> model = init_nplm(5, 2, 2, 3)
    >>> loss, grads = nplm_gradients(model, np.array([[1], [2]]), np.array([3, 4]))
    >>> round(loss, 4), grads.C.shape, bool(abs(grads.b.sum()) < 1e-12)  # softmax shift
    (1.6077, (5, 2), True)
    """
    ctx = np.asarray(contexts, dtype=np.int64)
    B, k = ctx.shape
    x = model.C[ctx].reshape(B, -1)
    z = np.tanh(model.d + x @ model.H.T)
    y = model.b + z @ model.U.T + (x @ model.W.T if model.W is not None else 0.0)
    p = _softmax(y)
    rows = np.arange(B)
    loss = float(-np.log(p[rows, targets]).mean())
    dy = p
    dy[rows, targets] -= 1
    dy /= B
    dz = dy @ model.U
    da = dz * (1 - z**2)
    dx = da @ model.H + (dy @ model.W if model.W is not None else 0.0)
    dC = np.zeros_like(model.C)
    np.add.at(dC, ctx.reshape(-1), dx.reshape(B * k, -1))
    grads = NPLM(
        C=dC,
        H=da.T @ x,
        d=da.sum(0),
        U=dy.T @ z,
        b=dy.sum(0),
        W=dy.T @ x if model.W is not None else None,
    )
    return loss, grads


def train_nplm(
    ids: IntArray,
    model: NPLM,
    steps: int,
    batch_size: int = 64,
    lr: float = 0.5,
    decay: float = 1e-3,
    weight_decay: float = 1e-5,
    seed: int = DEFAULT_SEED,
) -> NPLMTraining:
    r"""Minibatch SGD with Bengio et al.'s rate :math:`\epsilon_t = \epsilon_0 / (1 + r t)`.

    Weight decay applies to the weight matrices, not to biases or embeddings.

    Parameters
    ----------
    ids
        The training token ids, each in ``[0, vocab_size)``.
    model
        The starting weights, from :func:`init_nplm`; they are copied, not changed.
    steps
        Number of minibatch updates.
    batch_size
        Histories per update, drawn at random from ``ids``.
    lr
        The initial rate :math:`\epsilon_0`.
    decay
        The rate's decay :math:`r` per step.
    weight_decay
        L2 penalty on ``H``, ``U`` and ``W``.
    seed
        Seed of the minibatch draws.

    Returns
    -------
    ~generativeaikit.ngrams.core.base.NPLMTraining
        The trained network and its training record.

    Examples
    --------
    >>> ids = np.array([0, 1, 2, 3] * 20)
    >>> run = train_nplm(ids, init_nplm(4, 2, 4, 8), steps=200, batch_size=16, lr=1.0)
    >>> bool(run.losses[-1] < 0.1 < run.losses[0])
    True
    """
    _validation.integer(steps, "steps", 0)
    _validation.integer(batch_size, "batch_size", 1)
    _validation.positive(lr, "lr")
    _validation.seed(seed)
    rows = windows(np.asarray(ids, dtype=np.int64), model.order)
    if len(rows) == 0:
        raise ValueError("ids must hold at least `order` tokens")
    rng = np.random.default_rng(seed)
    params = {k: v.copy() for k, v in vars(model).items() if v is not None}
    losses = np.empty(steps)
    for t in range(steps):
        batch = rows[rng.integers(0, len(rows), batch_size)]
        loss, grads = nplm_gradients(NPLM(**params), batch[:, :-1], batch[:, -1])
        rate = lr / (1 + decay * t)
        for name, value in params.items():
            g = getattr(grads, name)
            if name in ("H", "U", "W"):
                g = g + weight_decay * value
            value -= rate * g
        losses[t] = loss
    return NPLMTraining(NPLM(**params), losses)
