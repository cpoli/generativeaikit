"""The Shakespeare language-model setting shared by the compression experiments."""

from __future__ import annotations

import copy
import functools
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt

from generativeaikit import _checkpoints, _validation, datasets
from generativeaikit import neural as nn

__all__ = [
    "GPT_STEPS",
    "copy_model",
    "corpus",
    "load_gpt",
    "perplexity",
    "tokenizer",
    "train_lm",
]

Array = npt.NDArray[Any]
M = TypeVar("M", bound=nn.Module)

#: Training steps of the bundled ``efficiency_gpt`` checkpoint.
GPT_STEPS = 4000


@functools.lru_cache(maxsize=1)
def tokenizer() -> datasets.CharTokenizer:
    """The 84-character tokenizer of the bundled Shakespeare corpus.

    Returns
    -------
    generativeaikit.datasets.CharTokenizer
        One token per character of the training and validation texts; cached, so every
        call returns the same object.

    Examples
    --------
    >>> from generativeaikit import efficiency as ef
    >>> ef.tokenizer().vocab_size
    84
    """
    return datasets.CharTokenizer.from_text(
        datasets.shakespeare("train") + datasets.shakespeare("val")
    )


@functools.lru_cache(maxsize=2)
def _corpus(split: str) -> Array:
    ids = np.asarray(tokenizer().encode(datasets.shakespeare(split)), dtype=np.int64)
    ids.setflags(write=False)
    return ids


def corpus(split: str = "train") -> Array:
    """The bundled Shakespeare text as token ids.

    Parameters
    ----------
    split : {"train", "val"}
        Which part of the corpus.

    Returns
    -------
    numpy.ndarray
        ``(n,)`` int64 ids of :func:`tokenizer`, cached and read-only.

    Examples
    --------
    >>> from generativeaikit import efficiency as ef
    >>> ids = ef.corpus("val")
    >>> bool(ids.flags.writeable), int(ids.max()) < ef.tokenizer().vocab_size
    (False, True)
    """
    if split not in ("train", "val"):
        raise ValueError(f'split must be "train" or "val", not {split!r}')
    return _corpus(split)


def perplexity(model: nn.TinyGPT, ids: Array, windows: int = 256, start: int = 0) -> float:
    """``exp`` of the mean next-token cross-entropy over consecutive context windows.

    The windows ``ids[start + i(T + 1) : start + (i + 1)(T + 1)]`` for ``i < windows``
    and context ``T`` are fixed, so every compressed model is scored on the same tokens.

    Parameters
    ----------
    model : generativeaikit.neural.TinyGPT
        The language model.
    ids : numpy.ndarray
        ``(n,)`` token ids, with ``n >= start + windows (T + 1)``.
    windows : int
        Number of windows scored.
    start : int
        Index in ``ids`` of the first window.

    Returns
    -------
    float
        The perplexity: 1 for perfect prediction, the vocabulary size for a uniform guess.

    Raises
    ------
    ValueError
        ``ids`` is too short for the windows.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> model = nn.TinyGPT(vocab=5, d_model=8, n_layers=1, n_heads=2, context=4, seed=0)
    >>> 4.5 < ef.perplexity(model, np.arange(50) % 5, windows=8) < 5.5  # near uniform
    True
    """
    _validation.integer(windows, "windows", minimum=1)
    _validation.integer(start, "start")
    T = model.config.context
    span = ids[start : start + windows * (T + 1)]
    if span.size < windows * (T + 1):
        raise ValueError(f"{ids.size} ids cannot hold {windows} windows of {T + 1}")
    rows = span.reshape(windows, T + 1)
    with nn.no_grad():
        loss = model.loss(rows[:, :-1], rows[:, 1:]).item()
    return float(np.exp(loss))


def train_lm(
    model: nn.Module,
    ids: Array,
    steps: int,
    batch: int = 32,
    lr: float = 3e-3,
    seed: int = 0,
    params: list[nn.Tensor] | None = None,
) -> nn.TrainResult:
    """Train a language model in place with AdamW on random windows of ``ids``.

    The learning rate warms up over the first ``min(100, steps // 10)`` steps, then follows
    a cosine decay. Gradients are clipped to norm 1 and there is no weight decay.

    Parameters
    ----------
    model : generativeaikit.neural.Module
        A :class:`~generativeaikit.neural.TinyGPT`, possibly with layers swapped by
        :func:`~generativeaikit.efficiency.apply_lora` or
        :func:`~generativeaikit.efficiency.bitnet`.
    ids : numpy.ndarray
        ``(n,)`` training token ids.
    steps : int
        Optimizer steps.
    batch : int
        Windows per step, each of the model's context length.
    lr : float
        Peak learning rate.
    seed : int
        Seed of the window sampling.
    params : list of generativeaikit.neural.Tensor, optional
        Parameters to update, such as the adapters from
        :func:`~generativeaikit.efficiency.trainable_parameters`; by default all of them.

    Returns
    -------
    generativeaikit.neural.TrainResult
        The training record, with the loss at every step.
    """
    gpt = model
    assert isinstance(gpt, nn.TinyGPT)
    data = datasets.batches(ids, gpt.config.context, batch, seed)

    def loss(m: nn.Module, b: datasets.Batch) -> nn.Tensor:
        assert isinstance(m, nn.TinyGPT)
        return m.loss(b.x, b.y)

    opt = nn.AdamW(model.parameters() if params is None else params, lr=lr, weight_decay=0.0)
    warm = min(100, steps // 10)

    def sched(step: int) -> float:
        return nn.cosine(step, lr, steps, warmup=warm)

    return nn.train(model, data, loss, opt, steps, seed=seed, schedule=sched, clip=1.0)


def load_gpt() -> nn.TinyGPT:
    """The bundled ``TINY_25K`` :class:`~generativeaikit.neural.TinyGPT` trained on Shakespeare.

    Produced by ``scripts/checkpoints/efficiency.py`` (:data:`GPT_STEPS` steps of
    :func:`train_lm`); every quantization and pruning experiment compresses it.

    Returns
    -------
    generativeaikit.neural.TinyGPT
        A new float64 model at every call, over the vocabulary of :func:`tokenizer`.

    Examples
    --------
    >>> from generativeaikit import efficiency as ef
    >>> ef.perplexity(ef.load_gpt(), ef.corpus("val")) < 10
    True
    """
    model = nn.TinyGPT.from_config(nn.TINY_25K, seed=0)
    state = _checkpoints.load("efficiency_gpt")
    model.load_state_dict(
        {k: np.asarray(v, dtype=np.float64) for k, v in state.items() if not k.startswith("__")}
    )
    return model


def copy_model(model: M) -> M:
    """An independent deep copy of ``model``, so compression never touches the original.

    Parameters
    ----------
    model : generativeaikit.neural.Module
        The model to copy.

    Returns
    -------
    generativeaikit.neural.Module
        A copy of the same class that shares no arrays with ``model``.
    """
    return copy.deepcopy(model)
