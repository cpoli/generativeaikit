"""Helpers for :mod:`generativeaikit.decoding`."""

from __future__ import annotations

import math

import numpy as np

from generativeaikit import _validation, datasets, neural
from generativeaikit.decoding.core.base import FloatArray, IntArray
from generativeaikit.neural import as_rng

__all__ = [
    "as_rng",
    "chi2_sf",
    "hidden_states",
    "log_softmax",
    "shakespeare_ids",
    "softmax",
    "train_char_gpt",
    "unembed",
]


def log_softmax(logits: FloatArray) -> FloatArray:
    """Normalised log probabilities along the last axis; ``-inf`` logits stay ``-inf``.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(..., V)`` logits, with at least one finite entry in each row.

    Returns
    -------
    numpy.ndarray
        ``(..., V)`` log probabilities, in nats.

    Examples
    --------
    >>> np.exp(log_softmax(np.array([0.0, np.log(3.0)]))).round(2)
    array([0.25, 0.75])
    """
    m = np.max(logits, axis=-1, keepdims=True)
    if not np.all(np.isfinite(m)):
        raise ValueError("logits need at least one finite entry")
    z = logits - m
    out: FloatArray = z - np.log(np.sum(np.exp(z), axis=-1, keepdims=True))
    return out


def softmax(logits: FloatArray) -> FloatArray:
    """Probabilities along the last axis.

    Computed from :func:`log_softmax`, so large logits do not overflow.

    Parameters
    ----------
    logits : numpy.ndarray
        ``(..., V)`` logits, with at least one finite entry in each row.

    Returns
    -------
    numpy.ndarray
        ``(..., V)`` probabilities that sum to one in each row.

    Examples
    --------
    >>> softmax(np.array([0.0, -np.inf])).tolist()
    [1.0, 0.0]
    """
    out: FloatArray = np.exp(log_softmax(logits))
    return out


def chi2_sf(x: float, dof: int) -> float:
    """Upper tail :math:`P(\\chi^2_k > x)` of the chi-square distribution.

    The regularised upper incomplete gamma function :math:`Q(k/2, x/2)` by its series
    for small arguments and its continued fraction otherwise (Press et al., *Numerical
    Recipes*, 3rd ed., 2007, section 6.2).

    Parameters
    ----------
    x : float
        The statistic; the tail is 1 for ``x <= 0``.
    dof : int
        Degrees of freedom :math:`k`, at least 1.

    Returns
    -------
    float
        The probability, in ``[0, 1]``.

    Examples
    --------
    >>> bool(abs(chi2_sf(3.0, 2) - np.exp(-1.5)) < 1e-12)
    True
    """
    _validation.integer(dof, "dof", minimum=1)
    if x <= 0:
        return 1.0
    a, z = dof / 2, x / 2
    log_prefix = a * math.log(z) - z - math.lgamma(a)
    if z < a + 1:
        term = total = 1 / a
        n = a
        while abs(term) > abs(total) * 1e-16:
            n += 1
            term *= z / n
            total += term
        return max(0.0, 1 - total * math.exp(log_prefix))
    tiny = 1e-300
    b = z + 1 - a
    c, d = 1 / tiny, 1 / b
    h = d
    i = 1
    while True:
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-16:
            return h * math.exp(log_prefix)
        i += 1


def hidden_states(model: neural.TinyGPT, ids: IntArray) -> FloatArray:
    """Final-layer hidden states ``(B, T, d_model)`` of ``model``, after the last LayerNorm.

    The same computation as :meth:`generativeaikit.neural.TinyGPT.forward` without the output
    projection, under :class:`~generativeaikit.neural.no_grad`; :func:`unembed` finishes it.

    Parameters
    ----------
    model : TinyGPT
        The network to run.
    ids : numpy.ndarray
        ``(B, T)`` token ids, with ``T`` at most the model's context.

    Returns
    -------
    numpy.ndarray
        ``(B, T, d_model)`` hidden states.
    """
    _validation.array(ids, "ids", ndim=2, kind="iu")
    with neural.no_grad():
        where = np.arange(ids.shape[1])
        x = model.tok(ids)
        x = x + (model._pos_table[where] if model.pos is None else model.pos(where))
        for block in model.blocks:
            x = block(x, None, None)
        out: FloatArray = model.ln_f(x).data
    return out


def unembed(model: neural.TinyGPT) -> FloatArray:
    """The output projection of ``model``, whether it is tied to the token embedding or separate.

    Parameters
    ----------
    model : TinyGPT
        The network to read.

    Returns
    -------
    numpy.ndarray
        ``(d_model, V)`` weights, so that ``hidden_states(model, ids) @ unembed(model)`` are the
        logits. This is the live array, not a copy.
    """
    if model.head is None:
        w: FloatArray = model.tok.weight.data.T
        return w
    head: FloatArray = model.head.weight.data
    return head


def shakespeare_ids() -> tuple[datasets.CharTokenizer, IntArray, IntArray]:
    """The Shakespeare character tokenizer and the encoded train and validation splits.

    Returns
    -------
    tuple
        ``(tokenizer, train, val)``: the :class:`~generativeaikit.datasets.CharTokenizer` built from
        both splits, and the two 1-D arrays of token ids.
    """
    train, val = datasets.shakespeare("train"), datasets.shakespeare("val")
    tok = datasets.CharTokenizer.from_text(train + val)
    return tok, np.asarray(tok.encode(train)), np.asarray(tok.encode(val))


def train_char_gpt(
    ids: IntArray,
    vocab: int,
    steps: int,
    *,
    d_model: int = 32,
    n_layers: int = 2,
    n_heads: int = 4,
    context: int = 64,
    batch: int = 16,
    lr: float = 3e-3,
    seed: int = 0,
) -> neural.TinyGPT:
    """Train a :class:`~generativeaikit.neural.TinyGPT` on ``ids`` with AdamW and a cosine schedule.

    The defaults give about 30k parameters and 5 ms per step on an M4.

    Parameters
    ----------
    ids : numpy.ndarray
        1-D array of training token ids, each below ``vocab``.
    vocab : int
        Number of token ids ``V``.
    steps : int
        Number of AdamW steps.
    d_model : int
        Width of the hidden states.
    n_layers : int
        Number of transformer blocks.
    n_heads : int
        Attention heads per block.
    context : int
        Window length, in tokens.
    batch : int
        Windows per step.
    lr : float
        Peak learning rate of the cosine schedule.
    seed : int
        Seed for both the initial weights and the batches.

    Returns
    -------
    TinyGPT
        The trained network, in evaluation mode.
    """
    model = neural.TinyGPT(vocab, d_model, n_layers, n_heads, context, seed=seed)
    opt = neural.AdamW(model.parameters(), lr=lr)
    neural.train(
        model,
        datasets.batches(ids, context, batch, seed=seed),
        lambda m, b: model.loss(b.x, b.y),
        opt,
        steps=steps,
        seed=seed,
        log_every=max(steps, 1),
        schedule=lambda s: neural.cosine(s, lr, steps, warmup=min(50, steps // 10)),
    )
    model.eval()
    return model
