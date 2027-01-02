"""What the demonstrations in a prompt teach (Min et al. 2022).

Min et al. replace the labels of few-shot examples by random ones and find that accuracy
barely moves, while changing the inputs or the set of labels hurts. The tiny version
plants the explanation: a :class:`DemonstrationWorld` holds several classification tasks,
each with its own inputs, its own pair of labels and its own labelling rule, all seen in
pretraining. A prompt then only has to say *which* task it is, and the inputs and the
label space say that without any label being right.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation, neural
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.reasoning.core.base import AccuracyTable
from generativeaikit.reasoning.systems.formats import IGNORE

__all__ = [
    "DEMONSTRATION_KINDS",
    "DemonstrationWorld",
    "demonstration_table",
    "demonstration_world",
    "train_demonstrations",
]

if TYPE_CHECKING:
    FloatArray = npt.NDArray[np.float64]
    IntArray = npt.NDArray[np.int64]
else:  # Sphinx renders the annotations as numpy.ndarray, which intersphinx resolves.
    FloatArray = IntArray = np.ndarray

DEMONSTRATION_KINDS = ("gold", "random labels", "random inputs", "wrong label space")
"""tuple of str: Ways of writing the demonstrations of a prompt."""

_LABELS = 4


@dataclass(frozen=True)
class DemonstrationWorld:
    """Classification tasks that share one set of inputs and two label pairs.

    Attributes
    ----------
    inputs
        ``(T, X)`` how often each task shows each input, rows summing to 1.
    labels
        ``(T, X)`` the right label, 0 or 1 for even tasks and 2 or 3 for odd ones.
    """

    inputs: FloatArray
    labels: IntArray

    @property
    def vocab(self) -> int:
        """Vocabulary size, counting the inputs first and then the four labels."""
        return int(self.inputs.shape[1]) + _LABELS

    def prompts(
        self, n: int, shots: int, kind: str, rng: np.random.Generator, noise: float = 0.0
    ) -> tuple[IntArray, IntArray]:
        """Write prompts of labelled demonstrations followed by a query.

        Parameters
        ----------
        n
            Number of prompts, each with its own task.
        shots
            Demonstrations before the query.
        kind
            ``"gold"``; ``"random labels"`` draws each label from the task's own pair;
            ``"random inputs"`` keeps those random labels and draws inputs uniformly;
            ``"wrong label space"`` draws labels from the other pair.
        rng
            Random generator, advanced in place.
        noise
            Probability that a gold label is redrawn from the task's pair.

        Returns
        -------
        tokens : numpy.ndarray
            ``(n, 2 * shots + 2)`` alternating inputs and label tokens. The last token is
            the right label of the query, unless ``noise`` redrew it.
        answers : numpy.ndarray
            ``(n,)`` the right label token of the query.

        Raises
        ------
        ValueError
            Unknown ``kind``.
        """
        if kind not in DEMONSTRATION_KINDS:
            raise ValueError(f"kind must be one of {DEMONSTRATION_KINDS}, not {kind!r}")
        tasks, n_inputs = self.inputs.shape
        task = rng.integers(0, tasks, n)
        cdf = np.cumsum(self.inputs, axis=1)[task]
        u = rng.random((n, shots + 1))
        x = np.minimum((u[:, :, None] > cdf[:, None, :]).sum(axis=2), n_inputs - 1)
        x[:, -1] = rng.integers(0, n_inputs, n)
        if kind == "random inputs":
            x[:, :-1] = rng.integers(0, n_inputs, (n, shots))
        gold = self.labels[task[:, None], x]
        first = 2 * (task % 2)[:, None]
        drawn = rng.integers(0, 2, x.shape)
        if kind == "gold":
            y = np.where(rng.random(x.shape) < noise, first + drawn, gold)
        else:
            y = (2 - first if kind == "wrong label space" else first) + drawn
            y[:, -1] = gold[:, -1]
        tokens = np.empty((n, 2 * shots + 2), dtype=np.int64)
        tokens[:, ::2], tokens[:, 1::2] = x, n_inputs + y
        return tokens, n_inputs + gold[:, -1]


def demonstration_world(
    tasks: int = 8, inputs: int = 12, seed: int = DEFAULT_SEED
) -> DemonstrationWorld:
    """Draw a random set of tasks.

    Parameters
    ----------
    tasks, inputs
        Number of tasks and of distinct inputs.
    seed
        Seed of the draw.

    Returns
    -------
    DemonstrationWorld
        The tasks. Each favours a few inputs and gives every input at least 0.1 divided
        by ``inputs`` of its probability.

    Examples
    --------
    >>> demonstration_world(4, 6, seed=0).vocab
    10
    """
    _validation.integer(tasks, "tasks", 2)
    _validation.integer(inputs, "inputs", 2)
    rng = np.random.default_rng(seed)
    probs = 0.9 * rng.dirichlet(np.full(inputs, 0.3), tasks) + 0.1 / inputs
    labels = rng.integers(0, 2, (tasks, inputs)) + 2 * (np.arange(tasks) % 2)[:, None]
    return DemonstrationWorld(probs, labels)


def train_demonstrations(
    world: DemonstrationWorld,
    shots: int = 6,
    steps: int = 1000,
    noise: float = 0.2,
    n_train: int = 20_000,
    seed: int = DEFAULT_SEED,
) -> neural.TinyGPT:
    """Pretrain a transformer on documents of labelled examples, one task each.

    Parameters
    ----------
    world
        The tasks.
    shots
        Demonstrations per document; the model can read no more than that later.
    steps
        Training steps of 64 documents, with a cosine schedule.
    noise
        Probability that a label in a document is redrawn from the task's pair.
    n_train
        Number of documents.
    seed
        Seed of the documents, the weights and the batches.

    Returns
    -------
    TinyGPT
        A model that predicts every label of a document from what precedes it.

    Examples
    --------
    >>> world = demonstration_world(4, 6, seed=0)
    >>> model = train_demonstrations(world, shots=2, steps=1, n_train=8, seed=0)
    >>> model(np.zeros((1, 5), dtype=int)).shape
    (1, 5, 10)
    """
    _validation.probability(noise, "noise")
    docs, _ = world.prompts(n_train, shots, "gold", np.random.default_rng(seed), noise)
    vocab = world.vocab
    model = neural.TinyGPT(vocab, 32, 2, 4, 2 * shots + 2, seed=seed)

    def batch(rng: np.random.Generator) -> tuple[IntArray, IntArray]:
        rows = docs[rng.integers(0, n_train, 64)]
        targets = rows[:, 1:].copy()
        targets[:, 1::2] = IGNORE  # only labels are predicted
        return rows[:, :-1], targets

    def loss(m: neural.Module, pair: tuple[IntArray, IntArray]) -> neural.Tensor:
        logits = m(pair[0])
        return neural.cross_entropy(
            logits.reshape(-1, vocab), pair[1].reshape(-1), ignore_index=IGNORE
        )

    neural.train(
        model,
        batch,
        loss,
        neural.AdamW(model.parameters(), lr=3e-3),
        steps,
        seed=seed,
        schedule=lambda s: neural.cosine(s, 3e-3, steps, warmup=min(50, steps - 1)),
        clip=1.0,
    )
    return model


def demonstration_table(
    model: neural.TinyGPT,
    world: DemonstrationWorld,
    shots: Sequence[int] = (0, 1, 2, 4, 6),
    n: int = 1000,
    seed: int = 99,
) -> AccuracyTable:
    """Accuracy on the query for every kind of demonstration.

    Parameters
    ----------
    model
        A model from :func:`train_demonstrations`.
    world
        The tasks it was trained on.
    shots
        Numbers of demonstrations.
    n
        Prompts per cell. Queries are drawn uniformly over the inputs.
    seed
        Seed of the prompts, the same for every cell.

    Returns
    -------
    AccuracyTable
        One row per entry of :data:`DEMONSTRATION_KINDS`, one column per number of shots.
        The model chooses among all four labels, so guessing scores 0.25.

    References
    ----------
    Min, S. et al. (2022). Rethinking the role of demonstrations: what makes in-context
    learning work? EMNLP. arXiv:2202.12837.

    Examples
    --------
    >>> world = demonstration_world(4, 6, seed=0)
    >>> model = train_demonstrations(world, shots=2, steps=1, n_train=8, seed=0)
    >>> demonstration_table(model, world, (0, 2), n=10).accuracy["gold"].shape
    (2,)
    """
    _validation.integer(n, "n", 1)
    first_label = world.vocab - _LABELS
    rows: dict[str, FloatArray] = {}
    for kind in DEMONSTRATION_KINDS:
        scores = []
        for k in shots:
            tokens, answers = world.prompts(n, k, kind, np.random.default_rng(seed))
            with neural.no_grad():
                logits = model(tokens[:, :-1]).data[:, -1, first_label:]
            scores.append(float(np.mean(first_label + logits.argmax(axis=1) == answers)))
        rows[kind] = np.array(scores)
    return AccuracyTable(np.array(shots), rows)
