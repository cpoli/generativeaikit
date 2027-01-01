"""Instruction tuning: one model, many tasks, told apart only by an instruction.

FLAN (Wei et al. 2021) fine-tuned a language model on a mixture of tasks phrased as
instructions. Here the tasks are copy, reverse and sort of
``generativeaikit.datasets.sequence_task``, the instruction is one token in front, and a
model trained without it can only guess which task is wanted.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit.alignment.core.base import InstructionTasks, SequenceData

FloatArray = npt.NDArray[np.float64]

__all__ = ["TASKS", "instruction_config", "instruction_data", "instruction_tasks", "task_accuracy"]

TASKS = ("copy", "reverse", "sort")
"""tuple of str: The tasks :func:`instruction_tasks` mixes."""


def instruction_tasks(
    n: int,
    length: int = 4,
    vocab_size: int = 6,
    tasks: Sequence[str] = TASKS,
    instructed: bool = True,
    seed: int = 0,
) -> InstructionTasks:
    """``n`` rows ``[instruction, x, "|", f(x)]`` with ``f`` drawn uniformly from ``tasks``.

    Parameters
    ----------
    n, length, vocab_size
        Rows, input length and number of symbols.
    tasks
        Kinds of ``generativeaikit.datasets.sequence_task``.
    instructed
        With ``False`` every row starts with the uninformative token ``"?"`` instead.
    seed
        Seed of the inputs and the task draw.

    Returns
    -------
    generativeaikit.alignment.core.base.InstructionTasks
        The ``n`` rows, each ``2 length + 2`` tokens long, with the task of each.

    Raises
    ------
    ValueError
        No tasks, or a check of ``generativeaikit.datasets.sequence_task``.

    Examples
    --------
    >>> t = instruction_tasks(1, seed=0)
    >>> " ".join(t.vocab[i] for i in t.tokens[0]), t.tasks[t.task[0]]
    ('sort 2 3 4 5 | 2 3 4 5', 'sort')
    """
    names = tuple(tasks)
    if not names:
        raise ValueError("need at least one task")
    rng = np.random.default_rng(seed)
    task = rng.integers(0, len(names), n)
    parts = [datasets.sequence_task(k, n, length, vocab_size, seed + 1) for k in names]  # type: ignore[arg-type]
    rows = np.arange(n)
    body = np.stack([p.tokens for p in parts])[task, rows]
    mask = np.stack([p.mask for p in parts])[task, rows]
    first = vocab_size + 1 + (task if instructed else np.full(n, len(names)))
    tokens = np.concatenate([first[:, None], body], axis=1).astype(np.int64)
    mask = np.concatenate([np.zeros((n, 1), dtype=bool), mask], axis=1)
    vocab = (*parts[0].vocab, *names, "?")
    return InstructionTasks(tokens, mask, task, names, vocab)


def instruction_config(tasks: InstructionTasks, d_model: int = 32) -> nn.GPTConfig:
    """A two-layer :class:`~generativeaikit.neural.GPTConfig` that fits ``tasks``' rows.

    Parameters
    ----------
    tasks
        The data the model will be trained on.
    d_model
        Embedding width, a multiple of the 4 attention heads.

    Returns
    -------
    generativeaikit.neural.GPTConfig
        Its vocabulary and context are those of ``tasks``.
    """
    return nn.GPTConfig(
        vocab=len(tasks.vocab),
        d_model=d_model,
        n_layers=2,
        n_heads=4,
        context=tasks.tokens.shape[1],
    )


def instruction_data(tasks: InstructionTasks) -> SequenceData:
    """Convert ``tasks`` to the format :func:`~generativeaikit.alignment.pretrain` takes.

    Parameters
    ----------
    tasks
        The rows to convert.

    Returns
    -------
    generativeaikit.alignment.core.base.SequenceData
        The same tokens and mask, with each row's symbols joined by spaces as text.
    """
    texts = tuple(" ".join(tasks.vocab[i] for i in row) for row in tasks.tokens)
    return SequenceData(tasks.tokens, tasks.mask, texts)


def task_accuracy(model: nn.TinyGPT, tasks: InstructionTasks) -> FloatArray:
    """Exact-match accuracy of greedy outputs, one value per task in ``tasks.tasks``.

    The output is decoded token by token from the instruction, input and separator.
    A task with no rows scores ``nan``.

    Parameters
    ----------
    model
        A model trained on rows of the same vocabulary and length.
    tasks
        The rows to score.

    Returns
    -------
    numpy.ndarray
        ``(len(tasks.tasks),)`` fractions in ``[0, 1]``; NaN for a task without rows.
    """
    start = int(np.argmax(tasks.mask[0]))
    ids = tasks.tokens[:, :start].copy()
    with nn.no_grad():
        for _ in range(tasks.tokens.shape[1] - start):
            nxt = model(ids).data[:, -1].argmax(axis=-1)
            ids = np.concatenate([ids, nxt[:, None]], axis=1)
    right = (ids[:, start:] == tasks.tokens[:, start:]).all(axis=1)
    out: FloatArray = np.array(
        [
            float(right[tasks.task == k].mean()) if (tasks.task == k).any() else np.nan
            for k in range(len(tasks.tasks))
        ]
    )
    return out
