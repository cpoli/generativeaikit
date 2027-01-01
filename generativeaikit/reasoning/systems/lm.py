"""Small character language models for reasoning: masked training and batched decoding.

Every reasoning experiment that writes text uses a :class:`~generativeaikit.neural.TinyGPT` over
:data:`~generativeaikit.reasoning.systems.formats.VOCAB`, trained on the completion only and decoded
by :func:`complete`. A ``processor`` hook may rewrite the next-token logits, which is how
budget forcing (Muennighoff et al. 2025) caps or extends the thinking.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation, neural
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.reasoning.systems.formats import IGNORE, VOCAB, Examples, encode, examples

__all__ = ["Processor", "complete", "fit", "lm_loss", "make_lm", "sequence_logprob"]

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    FloatArray = np.ndarray
Processor = Callable[[list[str], FloatArray], FloatArray]
"""Rewrite ``(B, V)`` next-token logits given the completions written so far."""

_STOP = VOCAB.index(".")


def make_lm(
    d_model: int = 32,
    n_layers: int = 2,
    n_heads: int = 4,
    context: int = 48,
    seed: int = DEFAULT_SEED,
) -> neural.TinyGPT:
    """A :class:`~generativeaikit.neural.TinyGPT` over the reasoning vocabulary.

    The defaults have 25,472 non-embedding parameters, the shape of ``TINY_25K``.

    Parameters
    ----------
    d_model, n_layers, n_heads
        Width, depth and number of attention heads.
    context
        Longest sequence, prompt and completion together, in characters.
    seed
        Seed of the initial weights.

    Returns
    -------
    generativeaikit.neural.TinyGPT
        An untrained model.

    Examples
    --------
    >>> make_lm(seed=0).non_embedding_parameters()
    25472
    """
    return neural.TinyGPT(len(VOCAB), d_model, n_layers, n_heads, context, seed=seed)


def lm_loss(
    model: neural.Module, batch: tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]
) -> neural.Tensor:
    """Mean cross-entropy over the completion targets of ``batch = (tokens, targets)``.

    Parameters
    ----------
    model
        Maps ``(B, T)`` ids to ``(B, T, V)`` logits.
    batch
        ``(B, T)`` token ids and ``(B, T)`` targets, as in
        :class:`~generativeaikit.reasoning.systems.formats.Examples`. Targets equal to
        ``IGNORE`` do not count.

    Returns
    -------
    generativeaikit.neural.Tensor
        Scalar loss in nats per target character.
    """
    x, y = batch
    logits = model(x)
    vocab = logits.shape[-1]
    return neural.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1), ignore_index=IGNORE)


def fit(
    model: neural.TinyGPT,
    data: Examples,
    steps: int,
    batch: int = 64,
    lr: float = 3e-3,
    seed: int = DEFAULT_SEED,
    log_every: int = 50,
) -> neural.TrainResult:
    """Train ``model`` on random minibatches of ``data`` with AdamW and a cosine schedule.

    Parameters
    ----------
    model
        The language model, updated in place.
    data
        Prompt/completion pairs from :func:`~generativeaikit.reasoning.systems.formats.examples`.
    steps, batch, lr, seed, log_every
        Optimisation settings; ``seed`` draws the minibatches.

    Returns
    -------
    generativeaikit.neural.TrainResult
        The loss curve.
    """
    _validation.integer(batch, "batch", 1)
    _validation.positive(lr, "lr")
    width = int(np.max(np.nonzero(data.targets != IGNORE)[1])) + 1

    def draw(rng: np.random.Generator) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        rows = rng.integers(0, len(data), size=batch)
        return data.tokens[rows, :width], data.targets[rows, :width]

    opt = neural.AdamW(model.parameters(), lr=lr)
    return neural.train(
        model,
        draw,
        lm_loss,
        opt,
        steps,
        seed=seed,
        log_every=min(log_every, steps),
        schedule=lambda t: neural.cosine(t, lr, steps, warmup=min(50, steps // 10)),
        clip=1.0,
    )


def _sample(
    logits: FloatArray, temperature: float, rng: np.random.Generator
) -> npt.NDArray[np.int64]:
    if temperature == 0:
        return np.argmax(logits, axis=-1).astype(np.int64)
    z = logits / temperature
    z = z - z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=-1, keepdims=True)
    u = rng.random((len(p), 1))
    ids: npt.NDArray[np.int64] = np.minimum(
        (p.cumsum(axis=-1) < u).sum(axis=-1), p.shape[-1] - 1
    ).astype(np.int64)
    return ids


def complete(
    model: neural.TinyGPT,
    prompts: Sequence[str],
    max_new: int | None = 40,
    temperature: float = 0.0,
    seed: int = DEFAULT_SEED,
    processor: Processor | None = None,
) -> tuple[str, ...]:
    """Continue each prompt until it writes ``"."`` or ``max_new`` characters.

    Prompts of equal length are decoded together through the KV cache, so a batch of
    problems costs one forward pass per generated character.

    Parameters
    ----------
    model
        A language model over :data:`~generativeaikit.reasoning.systems.formats.VOCAB`.
    prompts
        The prompts; each must fit the model's context with ``max_new`` more characters.
    max_new
        Most characters written per prompt; ``None`` lets each prompt fill the context.
    temperature
        ``0`` decodes greedily; otherwise softmax sampling at this temperature.
    seed
        Seed of the sampler.
    processor
        Optional hook ``processor(completions, logits) -> logits`` applied before sampling.

    Returns
    -------
    tuple of str
        The completions, each ending at its first ``"."`` (kept) if it wrote one.

    Raises
    ------
    ValueError
        An empty prompt, a prompt plus ``max_new`` beyond the context, or a negative
        ``temperature``.
    """
    if max_new is not None:
        _validation.integer(max_new, "max_new", 1)
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    rng = np.random.default_rng(seed)
    out = [""] * len(prompts)
    groups: dict[int, list[int]] = {}
    for i, p in enumerate(prompts):
        if not p:
            raise ValueError("prompts must be non-empty")
        if len(p) + (max_new or 0) > model.config.context:
            raise ValueError(f"prompt {p!r} plus {max_new or 0} characters exceeds the context")
        groups.setdefault(len(p), []).append(i)
    was_training = model.training
    model.eval()
    with neural.no_grad():
        for length in sorted(groups):
            rows = groups[length]
            cache = model.new_cache()
            ids = np.stack([encode(prompts[i]) for i in rows])
            texts = [""] * len(rows)
            done = np.zeros(len(rows), dtype=bool)
            logits = model(ids, cache).data[:, -1]
            room = model.config.context - length if max_new is None else max_new
            for step in range(room):
                if processor is not None:
                    logits = processor(texts, logits.copy())
                nxt = _sample(logits, temperature, rng)
                for j, t in enumerate(nxt):
                    if not done[j]:
                        texts[j] += VOCAB[int(t)]
                        done[j] = t == _STOP
                if done.all() or step == room - 1:
                    break
                logits = model(nxt[:, None], cache).data[:, -1]
            for j, i in enumerate(rows):
                out[i] = texts[j]
    model.train(was_training)
    return tuple(out)


def sequence_logprob(
    model: neural.TinyGPT, prompts: Sequence[str], completions: Sequence[str]
) -> FloatArray:
    """Total log-probability of each completion given its prompt.

    Parameters
    ----------
    model
        The language model.
    prompts
        Non-empty strings; they are not scored.
    completions
        One completion per prompt, scored up to and including its last character.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` log-probabilities in nats, summed over characters.

    Examples
    --------
    >>> lm = make_lm(seed=0)
    >>> lp = sequence_logprob(lm, ["1+2="], ["3."])
    >>> bool(lp[0] < 0)
    True
    """
    data = examples(prompts, completions)
    with neural.no_grad():
        logp = neural.log_softmax(model(data.tokens)).data
    mask = data.targets != IGNORE
    picked = np.take_along_axis(logp, np.where(mask, data.targets, 0)[..., None], axis=-1)[..., 0]
    return np.where(mask, picked, 0.0).sum(axis=1)
