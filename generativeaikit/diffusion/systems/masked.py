"""Masked diffusion language models (LLaDA): mask with probability ``t``, predict, remask.

References
----------
Nie, S., Zhu, F., You, Z., Zhang, X., Ou, J., Hu, J., Zhou, J., Lin, Y., Wen, J.-R. & Li, C.
(2025). Large language diffusion models. NeurIPS. arXiv:2502.09992.
Sahoo, S. S. et al. (2024). Simple and effective masked diffusion language models.
NeurIPS. arXiv:2406.07524.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.diffusion.core.base import FloatArray, IntArray
from generativeaikit.diffusion.systems.d3pm import categorical

LogitsFn = Callable[[IntArray], FloatArray]
"""A token predictor, giving logits ``(n, L, vocab)`` from ids ``(n, L)``."""

__all__ = ["LogitsFn", "llada_sample", "masked_loss", "model_logits"]


def masked_loss(
    model: nn.Module,
    x0: IntArray,
    mask_id: int,
    rng: np.random.Generator,
    prompt_len: int = 0,
    eps: float = 1e-3,
) -> nn.Tensor:
    """``-E_t [1/t sum_i 1[x_t^i = M] log p(x_0^i | x_t)] / L`` (Nie et al. 2025, eq. 3).

    One ``t ~ U(eps, 1)`` per sequence masks each response token independently with
    probability ``t``; the first ``prompt_len`` tokens are never masked (eq. 5, SFT). It
    upper-bounds the negative log-likelihood.

    Parameters
    ----------
    model : Module
        Network that maps ids ``(n, L)`` to logits ``(n, L, vocab)``.
    x0 : ndarray
        Batch of clean tokens, integers, shape ``(n, L)``.
    mask_id : int
        Id of the mask token.
    rng : numpy.random.Generator
        Source of the masking probabilities and the masks.
    prompt_len : int, default 0
        Number of leading tokens that are never masked.
    eps : float, default 1e-3
        Smallest masking probability, which bounds the weight ``1 / t``.

    Returns
    -------
    Tensor
        Scalar loss in nats, averaged over all ``n L`` tokens, prompt included.

    Examples
    --------
    >>> uniform = lambda ids: nn.Tensor(np.zeros(ids.shape + (5,)))
    >>> x0 = np.random.default_rng(0).integers(0, 5, (4000, 1))
    >>> loss = masked_loss(uniform, x0, 5, np.random.default_rng(1))
    >>> bool(np.isclose(loss.item(), np.log(5), rtol=1e-6, atol=0.1))
    True
    """
    n, L = x0.shape
    t: FloatArray = eps + (1 - eps) * rng.random((n,))
    masked = rng.random((n, L)) < t[:, None]
    masked[:, :prompt_len] = False
    xt = np.where(masked, mask_id, x0)
    b, i = np.nonzero(masked)
    logp = nn.log_softmax(model(xt))[b, i, x0[b, i]]
    out: nn.Tensor = -(logp * (1 / t[b])).sum() / (n * L)
    return out


def model_logits(model: nn.Module) -> LogitsFn:
    """Wrap a bidirectional token network as ``ids -> logits`` (no gradients).

    Parameters
    ----------
    model : Module
        Network trained with :func:`masked_loss`.

    Returns
    -------
    callable
        Function from ids ``(n, L)`` to logits ``(n, L, vocab)``.
    """

    def logits(ids: IntArray) -> FloatArray:
        with nn.no_grad():
            out: FloatArray = model(ids).data
        return out

    return logits


def llada_sample(
    logits_fn: LogitsFn,
    prompt: IntArray,
    length: int,
    mask_id: int,
    steps: int,
    rng: np.random.Generator,
    remasking: str = "low_confidence",
    temperature: float = 0.0,
) -> IntArray:
    """Reverse process from a fully masked response (Nie et al. 2025, section 2.4).

    At each of ``steps`` steps every masked token is predicted (greedy at
    ``temperature = 0``), then ``length * s`` of them are masked again for the next time
    ``s``: the least confident (``"low_confidence"``) or a random subset (``"random"``).

    Parameters
    ----------
    logits_fn : callable
        Function from ids ``(n, L)`` to logits, from :func:`model_logits`. Logits at `mask_id` and
        above are ignored.
    prompt : ndarray
        Prompt tokens, integers, shape ``(n, P)``. ``P`` can be 0.
    length : int
        Number of tokens to generate.
    mask_id : int
        Id of the mask token, above every ordinary token.
    steps : int
        Number of network evaluations.
    rng : numpy.random.Generator
        Source of the draws and of random remasking.
    remasking : str, default "low_confidence"
        Which tokens to mask again: ``"low_confidence"`` or ``"random"``.
    temperature : float, default 0.0
        Sampling temperature; 0 takes the most probable token.

    Returns
    -------
    ndarray
        Prompt and response, integers, shape ``(n, P + length)``.

    Examples
    --------
    >>> target = np.array([3, 1, 4, 1, 5])
    >>> oracle = lambda ids: 10.0 * np.eye(6)[np.broadcast_to(target, ids.shape)]
    >>> out = llada_sample(oracle, np.array([[3, 1]]), 3, 6, 3, np.random.default_rng(0))
    >>> out.tolist()
    [[3, 1, 4, 1, 5]]
    """
    if remasking not in ("low_confidence", "random"):
        raise ValueError(f"remasking must be 'low_confidence' or 'random', not {remasking!r}")
    n, P = prompt.shape
    x = np.concatenate([prompt, np.full((n, length), mask_id, dtype=np.int64)], axis=1)
    for step in range(1, steps + 1):
        masked = x == mask_id
        logits = logits_fn(x)[..., :mask_id]
        if temperature > 0:
            z = logits / temperature
            probs = np.exp(z - z.max(-1, keepdims=True))
            pred = categorical(probs / probs.sum(-1, keepdims=True), rng)
        else:
            pred = logits.argmax(-1)
        z = logits - logits.max(-1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(-1, keepdims=True)
        conf = np.take_along_axis(p, pred[..., None], -1)[..., 0]
        if remasking == "random":
            conf = rng.random(conf.shape)
        x = np.where(masked, pred, x)
        keep = int(length * (1 - step / steps))
        conf = np.where(masked, conf, np.inf)
        order = np.argsort(conf, axis=1)[:, :keep]
        np.put_along_axis(x, order, mask_id, axis=1)
    return x
