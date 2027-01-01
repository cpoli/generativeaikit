"""The rollout and log-probability utility shared by every policy update.

PPO, GRPO, REINFORCE, RLVR and the self-distilled variant all sample with
:func:`sample` and differentiate through :func:`token_logprobs`; DPO, IPO and KTO score
fixed responses with :func:`sequence_logprobs`. One code path, so a method differs from
another only in its loss.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.alignment.core.base import Rollout
from generativeaikit.alignment.utils.text import STOP, response_text

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]

__all__ = ["gather_logprobs", "sample", "sequence_logprobs", "token_logprobs"]


def gather_logprobs(logits: nn.Tensor, targets: npt.ArrayLike) -> nn.Tensor:
    """``log softmax(logits)[..., targets]``: the log-probability of each target.

    Parameters
    ----------
    logits
        ``(..., V)``.
    targets
        Integer ids of shape ``logits.shape[:-1]``.

    Returns
    -------
    generativeaikit.neural.Tensor
        Log-probabilities in nats, shape ``logits.shape[:-1]``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> lp = gather_logprobs(nn.Tensor(np.zeros((1, 2))), np.array([1]))
    >>> bool(abs(lp.item() - np.log(0.5)) < 1e-12)
    True
    """
    t = np.asarray(targets)
    onehot = np.eye(logits.shape[-1])[t]
    out: nn.Tensor = (nn.log_softmax(logits) * onehot).sum(axis=-1)
    return out


def token_logprobs(model: nn.Module, tokens: npt.ArrayLike) -> nn.Tensor:
    """``(B, T)`` log-probabilities of every token given the ones before it.

    Column 0 has no prediction and is zero, so the result lines up with ``tokens`` and a
    response ``mask`` of the same shape.

    Parameters
    ----------
    model
        A language model mapping ``(B, T)`` ids to ``(B, T, V)`` logits.
    tokens
        ``(B, T)`` prompt and response ids.

    Returns
    -------
    generativeaikit.neural.Tensor
        ``(B, T)`` log-probabilities in nats; gradients flow to ``model``.
    """
    ids = np.asarray(tokens)
    lp = gather_logprobs(model(ids[:, :-1]), ids[:, 1:])
    return nn.concat([nn.Tensor(np.zeros((ids.shape[0], 1))), lp], axis=1)


def sequence_logprobs(model: nn.Module, tokens: npt.ArrayLike, mask: npt.ArrayLike) -> nn.Tensor:
    """Total log-probability of the response tokens of each row.

    Parameters
    ----------
    model
        A language model mapping ``(B, T)`` ids to ``(B, T, V)`` logits.
    tokens
        ``(B, T)`` prompt and response ids.
    mask
        ``(B, T)``, true on response tokens.

    Returns
    -------
    generativeaikit.neural.Tensor
        ``(B,)`` log-probabilities in nats; gradients flow to ``model``.
    """
    m = np.asarray(mask, dtype=np.float64)
    return (token_logprobs(model, tokens) * m).sum(axis=1)


def sample(
    model: nn.TinyGPT,
    prompts: npt.ArrayLike,
    max_new: int,
    rng: np.random.Generator,
    temperature: float = 1.0,
) -> Rollout:
    """Sample a response to every prompt row at once, through the KV cache.

    A row stops at its first ``"."``; later positions hold ``"."`` and are masked out.

    Parameters
    ----------
    model
        The policy.
    prompts
        ``(B, P)`` ids, all of the same length.
    max_new
        The most response tokens.
    rng
        Source of the samples.
    temperature
        Softmax temperature; the stored ``logprobs`` are those of the tempered policy.

    Returns
    -------
    generativeaikit.alignment.core.base.Rollout
        The ``B`` responses with their masks and log-probabilities.

    Raises
    ------
    ValueError
        ``max_new`` or ``temperature`` is not positive, or the rows overflow the context.
    """
    ids = np.asarray(prompts, dtype=np.int64)
    if max_new < 1:
        raise ValueError(f"max_new must be positive, not {max_new!r}")
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, not {temperature!r}")
    B, P = ids.shape
    if P + max_new > model.config.context:
        raise ValueError(f"{P} + {max_new} tokens exceed the context {model.config.context}")
    out = np.full((B, P + max_new), STOP, dtype=np.int64)
    out[:, :P] = ids
    mask = np.zeros(out.shape, dtype=bool)
    logprobs = np.zeros(out.shape)
    alive = np.ones(B, dtype=bool)
    cache = model.new_cache()
    feed = ids
    with nn.no_grad():
        for t in range(P, P + max_new):
            logits = model(feed, cache).data[:, -1] / temperature
            logits = logits - logits.max(axis=1, keepdims=True)
            logp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
            u = rng.random((B, 1))
            pick = (np.cumsum(np.exp(logp), axis=1) < u).sum(axis=1)
            pick = np.minimum(pick, logp.shape[1] - 1)
            out[alive, t] = pick[alive]
            mask[:, t] = alive
            logprobs[alive, t] = logp[alive, pick[alive]]
            alive &= pick != STOP
            if not alive.any():
                break
            feed = out[:, t : t + 1]
    responses = tuple(response_text(row[P:]) for row in out)
    return Rollout(out, mask, logprobs, P, responses)
