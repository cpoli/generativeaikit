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
    """The ``"train"`` or ``"val"`` Shakespeare text as read-only token ids.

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
    """AdamW with warmup and cosine decay on random windows of ``ids``.

    ``model`` is a :class:`~generativeaikit.neural.TinyGPT`, possibly with layers swapped by
    :func:`~generativeaikit.efficiency.apply_lora` or :func:`~generativeaikit.efficiency.bitnet`;
    ``params`` restricts the update to some parameters (the adapters).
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
    """An independent deep copy of ``model``, so compression never touches the original."""
    return copy.deepcopy(model)
