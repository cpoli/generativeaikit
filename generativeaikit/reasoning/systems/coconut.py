"""Coconut: reasoning in a continuous latent space (Hao et al. 2024).

Instead of writing a step as tokens, the model feeds its last hidden state back in as
the next input embedding, a "continuous thought". Training follows a curriculum: stage
``s`` replaces the first ``s`` written steps of the scratchpad by ``s`` latent thoughts,
and the loss covers only the tokens after them, so the thoughts are learned through the
answer they lead to (gradients flow back through every fed-back state).

Problems here use zero-padded operands (``"047+051="``) so that a batch shares one
prompt length.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation, neural
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.reasoning.systems.backbone import Backbone
from generativeaikit.reasoning.systems.formats import IGNORE, VOCAB, encode, true_steps

__all__ = ["LatentBatch", "LatentLM", "latent_accuracy", "latent_batch", "train_coconut"]

if TYPE_CHECKING:
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    IntArray = np.ndarray


@dataclass(frozen=True)
class LatentBatch:
    """Problems split around ``latent`` continuous thoughts.

    Attributes
    ----------
    prompts
        ``(B, P)`` ids of ``"047+051=["``.
    suffix
        ``(B, S)`` ids of the remaining steps, ``"]"`` and the answer, padded with ``"."``.
    targets
        ``(B, S)`` next-token targets for the suffix, ``IGNORE`` after the answer.
    latent
        Number of continuous thoughts between prompt and suffix.
    answers
        The true sums.
    """

    prompts: IntArray
    suffix: IntArray
    targets: IntArray
    latent: int
    answers: IntArray


def latent_batch(operands: IntArray, digits: int, latent: int) -> LatentBatch:
    """Training texts for curriculum stage ``latent``.

    Parameters
    ----------
    operands
        ``(B, 2)`` non-negative integers to add, each below ``10**digits``.
    digits
        Width to which the operands are zero-padded; also the number of scratchpad steps.
    latent
        Number of leading steps replaced by continuous thoughts, 0 to ``digits``.

    Returns
    -------
    LatentBatch
        The prompts, the remaining text and its targets.

    Raises
    ------
    ValueError
        ``latent`` exceeds ``digits``.

    Examples
    --------
    >>> from generativeaikit.reasoning.systems.formats import decode
    >>> b = latent_batch(np.array([[47, 51]]), 2, latent=1)
    >>> decode(b.prompts[0]), decode(b.suffix[0])
    ('47+51=[', '4+5+0=9]98.')
    """
    _validation.integer(latent, "latent", 0)
    if latent > digits:
        raise ValueError("latent cannot exceed the number of steps")
    prompts, suffixes = [], []
    for a, b in operands.tolist():
        problem = f"{a:0{digits}d}+{b:0{digits}d}="
        rest = ",".join(true_steps(problem)[latent:])
        prompts.append(problem + "[")
        suffixes.append(f"{rest}]{a + b}.")
    width = max(map(len, suffixes))
    suffix = np.full((len(suffixes), width), VOCAB.index("."), dtype=np.int64)
    targets = np.full((len(suffixes), width), IGNORE, dtype=np.int64)
    for i, s in enumerate(suffixes):
        suffix[i, : len(s)] = encode(s)
        targets[i, : len(s)] = encode(s)
    return LatentBatch(
        np.stack([encode(p) for p in prompts]),
        suffix,
        targets,
        latent,
        operands.sum(axis=1).astype(np.int64),
    )


class LatentLM(neural.Module):
    """A causal language model that can insert continuous thoughts.

    Parameters
    ----------
    d_model, n_layers, n_heads
        Width, depth and number of attention heads.
    context
        Longest sequence, counting prompt characters, thoughts and suffix.
    seed
        Seed of the initial weights.

    Examples
    --------
    >>> lm = LatentLM(d_model=16, n_layers=1, n_heads=2, context=24, seed=0)
    >>> b = latent_batch(np.array([[47, 51]]), 2, latent=2)
    >>> lm(b.prompts, b.latent, b.suffix).shape
    (1, 4, 20)
    """

    def __init__(
        self,
        d_model: int = 32,
        n_layers: int = 2,
        n_heads: int = 4,
        context: int = 48,
        seed: int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        self.tok = neural.Embedding(len(VOCAB), d_model, rng=rng)
        self.backbone = Backbone(d_model, n_layers, n_heads, context, seed=seed + 1)
        self.head = neural.Linear(d_model, len(VOCAB), rng=rng)

    def forward(self, prompts: IntArray, latent: int, suffix: IntArray) -> neural.Tensor:
        """Logits ``(B, S, V)``: position ``t`` predicts suffix token ``t``.

        The last prompt position predicts the first suffix token when ``latent`` is 0;
        otherwise the last thought does.

        Parameters
        ----------
        prompts
            ``(B, P)`` token ids.
        latent
            Number of continuous thoughts fed back after the prompt.
        suffix
            ``(B, S)`` token ids after the thoughts. The last column is never read, only
            predicted.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(B, S, V)`` next-token logits.
        """
        h = self.tok(prompts)
        for _ in range(latent):
            h = neural.concat([h, self.backbone(h)[:, -1:]], axis=1)
        if suffix.shape[1] > 1:
            h = neural.concat([h, self.tok(suffix[:, :-1])], axis=1)
        start = prompts.shape[1] + latent - 1
        out: neural.Tensor = self.head(self.backbone(h)[:, start:])
        return out


def _loss(model: neural.Module, batch: LatentBatch) -> neural.Tensor:
    logits = model(batch.prompts, batch.latent, batch.suffix)
    return neural.cross_entropy(
        logits.reshape(-1, len(VOCAB)), batch.targets.reshape(-1), ignore_index=IGNORE
    )


def train_coconut(
    model: LatentLM,
    digits: int,
    stages: Sequence[int],
    steps: int,
    batch: int = 64,
    lr: float = 3e-3,
    seed: int = DEFAULT_SEED,
) -> list[neural.TrainResult]:
    """Train through the curriculum ``stages`` (latent thoughts per stage), ``steps`` each.

    ``stages=[0]`` trains ordinary chain of thought; ``[0, 1, ..., digits]`` is Coconut.

    Parameters
    ----------
    model
        The model, updated in place.
    digits
        Digits per operand of the addition problems, drawn afresh each step.
    stages
        Number of latent thoughts in each stage, in training order.
    steps
        AdamW updates per stage; the optimiser restarts with each stage.
    batch
        Examples per minibatch.
    lr
        Peak learning rate of each stage's warmup and cosine schedule.
    seed
        Seed of the problems; stage ``k`` uses ``seed + k``.

    Returns
    -------
    list of generativeaikit.neural.TrainResult
        One loss curve per stage.
    """
    _validation.integer(steps, "steps", 1)
    results = []
    for k, latent in enumerate(stages):

        def draw(rng: np.random.Generator, latent: int = latent) -> LatentBatch:
            ops = rng.integers(0, 10**digits, size=(batch, 2))
            return latent_batch(ops, digits, latent)

        opt = neural.AdamW(model.parameters(), lr=lr)
        results.append(
            neural.train(
                model,
                draw,
                _loss,
                opt,
                steps,
                seed=seed + k,
                log_every=min(50, steps),
                schedule=lambda t: neural.cosine(t, lr, steps, warmup=min(50, steps // 10)),
                clip=1.0,
            )
        )
    return results


def latent_accuracy(
    model: LatentLM, operands: IntArray, digits: int, latent: int, max_new: int = 32
) -> float:
    """Greedy accuracy with ``latent`` thoughts before the remaining written steps.

    Parameters
    ----------
    model
        The model to evaluate.
    operands
        ``(n, 2)`` integers to add, each below ``10**digits``.
    digits
        Width to which the operands are zero-padded.
    latent
        Number of continuous thoughts, 0 to ``digits``.
    max_new
        Most characters written per completion.

    Returns
    -------
    float
        Fraction of problems whose final answer is the true sum.

    Examples
    --------
    >>> lm = LatentLM(d_model=16, n_layers=1, n_heads=2, context=24, seed=0)
    >>> 0.0 <= latent_accuracy(lm, np.array([[1, 2]]), 1, latent=1, max_new=4) <= 1.0
    True
    """
    batch = latent_batch(operands, digits, latent)
    suffix = np.zeros((len(operands), 1), dtype=np.int64)
    texts = [""] * len(operands)
    was_training = model.training
    model.eval()
    with neural.no_grad():
        for _ in range(max_new):
            nxt = model(batch.prompts, latent, suffix).data[:, -1].argmax(axis=-1)
            texts = [
                s if s.endswith(".") else s + VOCAB[int(t)] for s, t in zip(texts, nxt, strict=True)
            ]
            if all(t.endswith(".") for t in texts):
                break
            suffix = np.concatenate([suffix[:, :-1], nxt[:, None], suffix[:, -1:]], axis=1)
    model.train(was_training)
    answers = [t.rsplit("]", 1)[-1].split(".", 1)[0] for t in texts]
    return float(np.mean([a == str(s) for a, s in zip(answers, batch.answers, strict=True)]))
