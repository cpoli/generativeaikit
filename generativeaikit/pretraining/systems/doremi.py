"""DoReMi: learn data-mixture weights with a small proxy model and Group DRO."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.pretraining.core.base import DoReMiResult, FloatArray, IntArray

__all__ = ["doremi", "doremi_update", "mixture_sampler", "token_losses"]


def doremi_update(
    weights: FloatArray, excess: FloatArray, step_size: float = 1.0, smoothing: float = 1e-3
) -> FloatArray:
    """One exponentiated-gradient step on the domain weights.

    .. math::

       \\alpha' \\propto \\alpha \\odot \\exp(\\eta \\lambda), \\qquad
       \\alpha \\leftarrow (1 - c)\\,\\alpha' + c\\,u,

    with :math:`\\lambda` the per-domain excess loss and :math:`u` uniform.

    Parameters
    ----------
    weights
        ``(k,)`` current domain weights, all positive.
    excess
        ``(k,)`` excess loss of each domain, in nats.
    step_size
        Step size ``eta``; larger values move the weights faster.
    smoothing
        Share ``c`` of the uniform distribution mixed in, which keeps every weight positive.

    Returns
    -------
    numpy.ndarray
        ``(k,)`` new weights, summing to 1.

    References
    ----------
    S. M. Xie et al., "DoReMi: optimizing data mixtures speeds up language model
    pretraining", *NeurIPS*, 2023, algorithm 1.

    Examples
    --------
    >>> excess = np.array([np.log(3), 0.0])
    >>> w = generativeaikit.pretraining.doremi_update(np.full(2, 0.5), excess, 1.0, 0)
    >>> w.round(3).tolist()
    [0.75, 0.25]
    """
    _validation.array(weights, "weights", ndim=1, kind="f", finite=True)
    _validation.array(excess, "excess", shape=weights.shape, kind="f", finite=True)
    _validation.positive(step_size, "step_size")
    _validation.probability(smoothing, "smoothing")
    logits = np.log(weights) + step_size * excess
    w = np.exp(logits - np.max(logits))
    w /= w.sum()
    return np.asarray((1 - smoothing) * w + smoothing / len(w))


def token_losses(model: nn.Module, ids: IntArray) -> nn.Tensor:
    """Next-token losses ``(B, T - 1)`` of ``model`` on windows ``ids`` ``(B, T)``.

    Parameters
    ----------
    model
        Maps ids ``(B, T - 1)`` to logits ``(B, T - 1, vocab)``.
    ids
        ``(B, T)`` token ids.

    Returns
    -------
    generativeaikit.neural.Tensor
        ``(B, T - 1)`` cross-entropy of each token after the first, in nats.

    Examples
    --------
    >>> pt = generativeaikit.pretraining
    >>> m = pt.TinyTransformer(5, 8, 1, 2, 6, seed=0)
    >>> loss = pt.token_losses(m, np.zeros((2, 6), dtype=int))
    >>> loss.shape, bool(abs(loss.data.mean() - np.log(5)) < 0.05)
    ((2, 5), True)
    """
    _validation.array(ids, "ids", ndim=2, kind="iu")
    logp = nn.log_softmax(model(ids[:, :-1]))
    onehot = np.eye(logp.shape[-1])[ids[:, 1:]]
    out: nn.Tensor = -(logp * onehot).sum(axis=-1)
    return out


def mixture_sampler(
    domains: Sequence[IntArray], weights: FloatArray, batch: int, length: int
) -> Callable[[np.random.Generator], IntArray]:
    """``rng -> (batch, length)`` windows, each from a domain drawn with ``weights``.

    Parameters
    ----------
    domains
        One 1-D array of token ids per domain, each at least ``length`` long.
    weights
        ``(k,)`` domain weights; they are normalized to sum to 1.
    batch
        Windows per draw.
    length
        Tokens per window.

    Returns
    -------
    callable
        Draws an array of ids ``(batch, length)`` from a :class:`numpy.random.Generator`. It
        raises ``ValueError`` when it picks a domain shorter than ``length``.

    Examples
    --------
    >>> draw = generativeaikit.pretraining.mixture_sampler(
    ...     [np.zeros(20, int), np.ones(20, int)], np.array([1.0, 0.0]), 3, 4)
    >>> draw(np.random.default_rng(0)).tolist()
    [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    """
    _validation.array(weights, "weights", shape=(len(domains),), kind="f")
    _validation.integer(batch, "batch", minimum=1)
    _validation.integer(length, "length", minimum=1)
    p = weights / weights.sum()

    def draw(rng: np.random.Generator) -> IntArray:
        which = rng.choice(len(domains), size=batch, p=p)
        rows = []
        for d in which.tolist():
            start = rng.integers(0, len(domains[d]) - length + 1)
            rows.append(domains[d][start : start + length])
        return np.stack(rows)

    return draw


def doremi(
    proxy: nn.Module,
    reference: nn.Module,
    domains: Sequence[IntArray],
    names: Sequence[str],
    steps: int,
    batch: int = 4,
    length: int = 33,
    lr: float = 3e-3,
    step_size: float = 1.0,
    smoothing: float = 1e-3,
    seed: int = DEFAULT_SEED,
) -> DoReMiResult:
    """Train ``proxy`` with Group DRO against a trained ``reference``; return the weights.

    Each step draws ``batch`` windows from every domain, measures the per-domain excess
    loss :math:`\\lambda_i = \\overline{\\max(\\ell_\\theta - \\ell_{ref}, 0)}` over its
    tokens, updates the weights with :func:`doremi_update`, and takes an AdamW step on
    :math:`\\sum_i \\alpha_i \\bar\\ell_{\\theta,i}`. The mixture for the final model
    is the average of the weights over all steps.

    Parameters
    ----------
    proxy
        Small language model to train, in place.
    reference
        Language model already trained on a baseline mixture; it is not changed.
    domains
        One 1-D array of token ids per domain.
    names
        Name of each domain, in the order of ``domains``.
    steps
        Number of training steps.
    batch
        Windows drawn from each domain at each step.
    length
        Tokens per window, the last one being only a target: both models need a context of
        at least ``length - 1``.
    lr
        AdamW learning rate of the proxy.
    step_size
        Step size ``eta`` of :func:`doremi_update`; larger values move the weights faster.
    smoothing
        Share of the uniform distribution mixed into the weights at each step.
    seed
        Seed of the window draws.

    Returns
    -------
    generativeaikit.pretraining.core.base.DoReMiResult
        The weights after every step, their average and the excess losses.

    Raises
    ------
    ValueError
        There are no domains, or not one name for each.

    References
    ----------
    S. M. Xie et al., "DoReMi: optimizing data mixtures speeds up language model
    pretraining", *NeurIPS*, 2023, sec. 2.

    Examples
    --------
    >>> pt = generativeaikit.pretraining
    >>> ref, proxy = pt.TinyTransformer(4, 8, 1, 2, 8, seed=0), pt.TinyTransformer(4, 8, 1, 2, 8)
    >>> data = [np.arange(40) % 4, np.random.default_rng(0).integers(0, 4, 40)]
    >>> out = pt.doremi(proxy, ref, data, ["cycle", "noise"], steps=3, length=9)
    >>> out.weights.shape, bool(abs(out.average.sum() - 1) < 1e-10)
    ((3, 2), True)
    """
    if len(domains) != len(names) or not domains:
        raise ValueError("need one name per domain, and at least one domain")
    _validation.integer(steps, "steps", minimum=1)
    _validation.seed(seed)
    rng = np.random.default_rng(seed)
    k = len(domains)
    alpha = np.full(k, 1.0 / k)
    history, excesses = np.empty((steps, k)), np.empty((steps, k))
    opt = nn.AdamW(proxy.parameters(), lr=lr)
    draws = [mixture_sampler([d], np.ones(1), batch, length) for d in domains]
    for step in range(steps):
        losses, lam = [], np.empty(k)
        for i, draw in enumerate(draws):
            ids = draw(rng)
            with nn.no_grad():
                ref = token_losses(reference, ids).data
            mine = token_losses(proxy, ids)
            lam[i] = np.maximum(mine.data - ref, 0.0).mean()
            losses.append(mine.mean())
        alpha = doremi_update(alpha, lam, step_size, smoothing)
        history[step], excesses[step] = alpha, lam
        opt.zero_grad()
        total = losses[0] * alpha[0]
        for i in range(1, k):
            total = total + losses[i] * alpha[i]
        total.backward()
        opt.step()
    return DoReMiResult(tuple(names), history, history.mean(axis=0), excesses)
