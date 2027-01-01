"""Training tiny language models for sweeps: corpora, one run, and grids of runs.

Every run is a :class:`~generativeaikit.neural.TinyGPT` trained by
:func:`generativeaikit.neural.train` with AdamW, gradient clipping and a cosine schedule whose
length matches the run, which Hoffmann et al. (2022) found matters for compute-optimal fits.
Validation loss is the mean cross-entropy over a fixed set of windows, so runs are compared on the
same tokens.

The sweeps behind the gallery run once in ``scripts/checkpoints/scaling.py``; the tests
here run three-point mini-sweeps.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit._validation import integer, positive
from generativeaikit._validation import seed as check_seed
from generativeaikit.scaling.core.base import Corpus, IntArray, LMRun, Sweep

__all__ = [
    "image_corpus",
    "isoflop_plan",
    "make_model",
    "math_corpus",
    "reversed_corpus",
    "run_sweep",
    "text_corpus",
    "train_lm",
]


def text_corpus() -> Corpus:
    """Tiny Shakespeare as characters (:func:`generativeaikit.datasets.shakespeare`).

    Returns
    -------
    generativeaikit.scaling.core.base.Corpus
        Training and validation token streams.

    Examples
    --------
    >>> c = text_corpus()
    >>> c.name, c.vocab_size, c.train.size > 800_000
    ('text', 84, True)
    """
    train, val = datasets.shakespeare("train"), datasets.shakespeare("val")
    tok = datasets.CharTokenizer.from_text(train + val)
    return Corpus(
        "text",
        np.asarray(tok.encode(train), dtype=np.int64),
        np.asarray(tok.encode(val), dtype=np.int64),
        tok.vocab_size,
    )


def image_corpus(n: int = 4000, *, levels: int = 8, seed: int = 0) -> Corpus:
    """8x8 shapes (``generativeaikit.datasets.shapes``) as pixel sequences.

    Each image is turned to grey, quantized to ``levels`` intensities and read in raster
    order, followed by a separator token ``levels``: 65 tokens per image, the image-GPT
    recipe at toy scale. The last tenth of the images is the validation set.

    Parameters
    ----------
    n : int
        Number of images, at least 10.
    levels : int
        Grey levels per pixel, at least 2.
    seed : int
        Seed of the images.

    Returns
    -------
    generativeaikit.scaling.core.base.Corpus
        Token streams over ``levels + 1`` symbols.

    Examples
    --------
    >>> c = image_corpus(20)
    >>> c.vocab_size, c.train.size, c.val.size
    (9, 1170, 130)
    """
    integer(n, "n", minimum=10)
    integer(levels, "levels", minimum=2)
    grey = datasets.shapes(n, seed=seed).images.mean(axis=-1).reshape(n, -1)
    q = np.minimum((grey * levels).astype(np.int64), levels - 1)
    rows = np.hstack([q, np.full((n, 1), levels, dtype=np.int64)])
    cut = n - n // 10
    return Corpus("image", rows[:cut].ravel(), rows[cut:].ravel(), levels + 1)


def math_corpus(n: int = 8000, *, digits: int = 2, seed: int = 0) -> Corpus:
    """Addition problems (``generativeaikit.datasets.arithmetic``) written one after another.

    Each problem is ``85+30=115.`` padded with ``.`` to the longest problem's width. The
    last tenth is the validation set.

    Parameters
    ----------
    n : int
        Number of problems, at least 10.
    digits : int
        Digits of each operand.
    seed : int
        Seed of the problems.

    Returns
    -------
    generativeaikit.scaling.core.base.Corpus
        Training and validation character streams.

    Examples
    --------
    >>> c = math_corpus(20, digits=1)
    >>> c.vocab_size, c.train.size
    (17, 126)
    """
    integer(n, "n", minimum=10)
    tokens = datasets.arithmetic(n, digits, "+", seed=seed).tokens.astype(np.int64)
    cut = n - n // 10
    return Corpus(
        "math", tokens[:cut].ravel(), tokens[cut:].ravel(), len(datasets.ARITHMETIC_CHARS)
    )


def reversed_corpus(corpus: Corpus) -> Corpus:
    """``corpus`` read backwards: the same symbols and unigram statistics, a new language.

    Hernandez et al. (2021) measured transfer between distributions that share
    structure but differ in their sequences (English text to Python code). Reversed
    text keeps the alphabet, the words and their frequencies and changes every
    conditional distribution, so what pretraining on forward text transfers is the
    shared structure, not the task.

    Parameters
    ----------
    corpus : generativeaikit.scaling.core.base.Corpus
        Corpus to reverse; it is not modified.

    Returns
    -------
    generativeaikit.scaling.core.base.Corpus
        Both streams reversed, over the same vocabulary.

    Examples
    --------
    >>> c = math_corpus(20, digits=1)
    >>> r = reversed_corpus(c)
    >>> r.name, bool(np.all(r.train == c.train[::-1]))
    ('reversed', True)
    """
    return Corpus("reversed", corpus.train[::-1].copy(), corpus.val[::-1].copy(), corpus.vocab_size)


def make_model(
    vocab_size: int,
    d_model: int,
    *,
    n_layers: int = 2,
    n_heads: int = 2,
    context: int = 32,
    seed: int = 0,
) -> nn.TinyGPT:
    """Return the sweep's model: a tied-embedding :class:`~generativeaikit.neural.TinyGPT`.

    Parameters
    ----------
    vocab_size : int
        Number of token symbols ``V``.
    d_model : int
        Width of the model, a multiple of ``n_heads``.
    n_layers : int
        Number of transformer blocks.
    n_heads : int
        Attention heads per block.
    context : int
        Longest input, in tokens.
    seed : int
        Seed of the initial weights.

    Returns
    -------
    TinyGPT
        Untrained model.

    Examples
    --------
    >>> make_model(84, 16).non_embedding_parameters()
    6592
    """
    return nn.TinyGPT(vocab_size, d_model, n_layers, n_heads, context, seed=seed)


def _windows(ids: IntArray, context: int, count: int) -> tuple[IntArray, IntArray]:
    starts = np.linspace(0, ids.size - context - 1, count).astype(np.int64)
    idx = starts[:, None] + np.arange(context + 1)[None, :]
    w = ids[idx]
    return w[:, :-1], w[:, 1:]


def _evaluate(model: nn.TinyGPT, x: IntArray, y: IntArray) -> float:
    with nn.no_grad():
        total = 0.0
        for i in range(0, x.shape[0], 64):
            total += model.loss(x[i : i + 64], y[i : i + 64]).item() * x[i : i + 64].shape[0]
    return float(total / x.shape[0])


def train_lm(
    corpus: Corpus,
    d_model: int,
    steps: int,
    *,
    n_layers: int = 2,
    n_heads: int = 2,
    context: int = 32,
    batch: int = 16,
    lr: float = 3e-3,
    unique_tokens: int | None = None,
    init: nn.TinyGPT | None = None,
    eval_windows: int = 128,
    seed: int = 0,
) -> LMRun:
    """Train one model on ``corpus`` for ``steps`` steps and measure its validation loss.

    Parameters
    ----------
    corpus
        Training and validation tokens.
    d_model, n_layers, n_heads, context
        The :func:`make_model` shape.
    steps
        Optimizer steps; the model sees ``steps * batch * context`` tokens.
    batch
        Windows per step.
    lr
        Peak learning rate of the cosine schedule (warmup is a tenth of the run, at most
        100 steps; the floor is a tenth of the peak).
    unique_tokens
        Train on only the first ``unique_tokens`` of the training stream, repeating it as
        often as the steps require (Muennighoff et al. 2023).
    init
        A model of the same shape whose weights start the run: fine-tuning instead of
        training from scratch (Hernandez et al. 2021).
    eval_windows
        Number of fixed validation windows.
    seed
        Seed of the initialization and the batches.

    Returns
    -------
    LMRun
        The model, its training curve and the numbers a sweep stores.

    Examples
    --------
    >>> run = train_lm(math_corpus(200, digits=1), 8, 20, context=8, eval_windows=8)
    >>> run.tokens, run.params, bool(run.val_loss < run.train_loss[0])
    (2560, 1760, True)
    """
    integer(steps, "steps", minimum=1)
    integer(batch, "batch", minimum=1)
    integer(eval_windows, "eval_windows", minimum=1)
    positive(lr, "lr")
    check_seed(seed)
    model = make_model(
        corpus.vocab_size, d_model, n_layers=n_layers, n_heads=n_heads, context=context, seed=seed
    )
    if init is not None:
        model.load_state_dict(init.state_dict())
    ids = corpus.train
    if unique_tokens is not None:
        integer(unique_tokens, "unique_tokens", minimum=context + 2)
        ids = ids[:unique_tokens]
    stream = datasets.batches(ids, context, batch, seed)
    opt = nn.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    warmup = min(100, steps // 10)

    def schedule(step: int) -> float:
        return nn.cosine(step, lr, steps, warmup=warmup, min_lr=lr / 10)

    result = nn.train(
        model,
        stream,
        lambda _, b: model.loss(b.x, b.y),
        opt,
        steps,
        seed=seed,
        log_every=steps,
        schedule=schedule,
        clip=1.0,
    )
    x, y = _windows(corpus.val, context, eval_windows)
    return LMRun(
        model,
        np.asarray(result.losses),
        _evaluate(model, x, y),
        model.non_embedding_parameters(),
        d_model * corpus.vocab_size,
        steps * batch * context,
    )


def isoflop_plan(
    sizes: Sequence[int],
    budgets: Sequence[float],
    vocab_size: int,
    *,
    n_layers: int = 2,
    context: int = 32,
    batch: int = 16,
    min_steps: int = 16,
    max_steps: int = 20000,
) -> list[tuple[int, int, float]]:
    """Plan an isoFLOP grid: for each budget ``C``, train each size for ``C / (6 N)`` tokens.

    Runs whose step count falls outside ``[min_steps, max_steps]`` are dropped.

    Parameters
    ----------
    sizes : sequence of int
        Widths ``d_model`` to train at every budget.
    budgets : sequence of float
        Training compute budgets ``C`` in FLOPs.
    vocab_size : int
        Number of token symbols.
    n_layers : int
        Number of transformer blocks.
    context : int
        Window length in tokens.
    batch : int
        Windows per step, so that a step trains on ``batch * context`` tokens.
    min_steps, max_steps : int
        Range of step counts to keep.

    Returns
    -------
    list
        ``(d_model, steps, budget)`` triples.

    Examples
    --------
    >>> isoflop_plan([8, 16], [1e8], 84)
    [(8, 18, 100000000.0)]
    """
    tokens_per_step = batch * context
    plan = []
    for C in budgets:
        for d in sizes:
            N = make_model(
                vocab_size, d, n_layers=n_layers, context=context
            ).non_embedding_parameters()
            steps = round(C / (6 * N * tokens_per_step))
            if min_steps <= steps <= max_steps:
                plan.append((int(d), int(steps), float(C)))
    return plan


def run_sweep(
    corpus: Corpus,
    plan: Sequence[tuple[int, int, float]],
    *,
    log: Callable[[str], None] | None = None,
    **train_kwargs: object,
) -> Sweep:
    """Train every ``(d_model, steps, budget)`` of ``plan`` and tabulate the losses.

    ``train_kwargs`` go to :func:`train_lm`; ``log`` receives one line per run.

    Parameters
    ----------
    corpus : generativeaikit.scaling.core.base.Corpus
        Corpus every run trains on.
    plan : sequence of tuple
        ``(d_model, steps, budget)`` triples, as returned by :func:`isoflop_plan`.
    log : callable, optional
        Called with one line of text after each run, for example ``print``.
    **train_kwargs
        Keyword arguments of :func:`train_lm`, the same for every run.

    Returns
    -------
    Sweep
        One row per run, in the order of ``plan``.

    Examples
    --------
    >>> c = math_corpus(200, digits=1)
    >>> s = run_sweep(c, [(8, 10, 1.0), (8, 20, 1.0), (12, 10, 1.0)], context=8,
    ...               eval_windows=8)
    >>> len(s), s.tokens.tolist()
    (3, [1280.0, 2560.0, 1280.0])
    """
    rows: list[tuple[float, float, float, float, float]] = []
    for d, steps, C in plan:
        run = train_lm(corpus, d, steps, **train_kwargs)  # type: ignore[arg-type]
        rows.append((run.params, run.tokens, run.val_loss, C, run.head_params))
        if log is not None:
            log(f"d_model={d} steps={steps} N={run.params} D={run.tokens} L={run.val_loss:.4f}")
    t = np.array(rows, dtype=np.float64).reshape(-1, 5)
    return Sweep(t[:, 0], t[:, 1], t[:, 2], t[:, 3], t[:, 4])
