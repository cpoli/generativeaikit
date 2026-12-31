"""Score entropy and masked diffusion for text: SEDD and MDLM.

For the absorbing (masking) process a token is masked with probability ``t`` in ``(0, 1]``. The
discrete counterpart of the score is the ratio ``p_t(y) / p_t(x)`` for ``y`` one token away.

References
----------
Lou, A., Meng, C. & Ermon, S. (2024). Discrete diffusion modeling by estimating the ratios of the
data distribution. ICML. arXiv:2310.16834.
Sahoo, S. S. et al. (2024). Simple and effective masked diffusion language models. NeurIPS.
arXiv:2406.07524.
"""

from __future__ import annotations

import numpy as np

from generativeaikit.diffusion.core.base import FloatArray, IntArray
from generativeaikit.diffusion.systems.d3pm import categorical
from generativeaikit.diffusion.systems.masked import LogitsFn

__all__ = ["absorbing_ratios", "exact_logits", "mdlm_sample", "score_entropy"]


def exact_logits(sequences: IntArray, weights: FloatArray, vocab: int, mask_id: int) -> LogitsFn:
    """The ideal masked language model of a finite set of sequences, by enumeration.

    Parameters
    ----------
    sequences : ndarray
        Every sequence with nonzero probability, integers, shape ``(S, L)``.
    weights : ndarray
        Probability of each sequence, shape ``(S,)``.
    vocab : int
        Number of ordinary tokens.
    mask_id : int
        Id of the mask token.

    Returns
    -------
    callable
        ``logits(ids)``: ids ``(n, L)`` in, ``log p(x_i = v | unmasked tokens)`` of shape
        ``(n, L, vocab)`` out, floored at -700. A row that no sequence matches is uniform.

    Examples
    --------
    >>> logits = exact_logits(np.array([[0, 0], [1, 1]]), np.array([0.25, 0.75]), 2, 2)
    >>> np.exp(logits(np.array([[2, 2], [0, 2]]))).round(2)[:, 1].tolist()
    [[0.25, 0.75], [1.0, 0.0]]
    """
    onehot = np.eye(vocab)[sequences]

    def logits(ids: IntArray) -> FloatArray:
        match = ((ids[:, None] == sequences) | (ids[:, None] == mask_id)).all(2) * weights
        p = np.einsum("ns,slv->nlv", match, onehot)
        total = p.sum(2, keepdims=True)
        p = np.divide(p, total, out=np.full_like(p, 1 / vocab), where=total > 0)
        out: FloatArray = np.log(np.maximum(p, np.exp(-700.0)))
        return out

    return logits


def absorbing_ratios(token_probs: FloatArray, t: float) -> FloatArray:
    """Ratios ``p_t(x with token v) / p_t(x)`` at a masked position (Sahoo et al. 2024).

    ``s_v = (1 - t) / t * p(x_i = v | unmasked tokens)``: a masked language model and a ratio
    model are the same network up to a known factor.

    Parameters
    ----------
    token_probs : ndarray
        Probabilities of the clean token, shape ``(..., vocab)``.
    t : float
        Masking probability, in ``(0, 1]``.

    Returns
    -------
    ndarray
        Ratios, with the shape of `token_probs`.
    """
    out: FloatArray = (1 - t) / t * token_probs
    return out


def score_entropy(s: FloatArray, r: FloatArray) -> FloatArray:
    """The score entropy ``sum_y s_y - r_y - r_y log(s_y / r_y)`` (Lou et al. 2024).

    It is non-negative and zero only at ``s = r``, and it keeps the ratios positive, which a
    squared error does not.

    Parameters
    ----------
    s : ndarray
        Predicted ratios, positive, shape ``(..., K)``.
    r : ndarray
        True ratios, non-negative, broadcastable to `s`.

    Returns
    -------
    ndarray
        Loss of each row, shape ``(...)``.

    Examples
    --------
    >>> score_entropy(np.array([0.5, 2.0]), np.array([0.5, 2.0])).item()
    0.0
    >>> score_entropy(np.array([1.0, 2.0]), np.array([0.0, 2.0])).item()
    1.0
    """
    ratio = np.divide(r, s)
    log = np.log(np.where(ratio > 0, ratio, 1.0))
    out: FloatArray = (s - r + r * log).sum(-1)
    return out


def mdlm_sample(
    logits_fn: LogitsFn, n: int, length: int, mask_id: int, steps: int, rng: np.random.Generator
) -> IntArray:
    """Ancestral sampling of masked diffusion (Sahoo et al. 2024).

    From time ``t`` to ``s``, each masked position is revealed with probability ``(t - s) / t``,
    with a token drawn from the model, and then never changes. Unlike
    :func:`~generativeaikit.diffusion.systems.masked.llada_sample`, positions are chosen at
    random, not by confidence.

    Parameters
    ----------
    logits_fn : callable
        Map from ids ``(n, L)`` to logits ``(n, L, vocab)``.
    n : int
        Number of sequences.
    length : int
        Tokens per sequence.
    mask_id : int
        Id of the mask token.
    steps : int
        Number of equal time steps. Tokens revealed in the same step are drawn independently,
        so few steps lose the correlations between them.
    rng : numpy.random.Generator
        Source of the randomness.

    Returns
    -------
    ndarray
        Sampled tokens, integers, shape ``(n, length)``.
    """
    x = np.full((n, length), mask_id, dtype=np.int64)
    for k in range(steps, 0, -1):
        logits = logits_fn(x)
        p = np.exp(logits - logits.max(-1, keepdims=True))
        draw = categorical(p / p.sum(-1, keepdims=True), rng)
        x = np.where((x == mask_id) & (rng.random(x.shape) < 1 / k), draw, x)
    return x
