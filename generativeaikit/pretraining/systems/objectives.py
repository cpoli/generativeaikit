"""Pretraining objectives: each is a data collator plus a loss on a shared Transformer.

A collator turns windows of token ids ``(B, L)`` into an :class:`ObjectiveBatch` of model
inputs and per-position targets; :func:`objective_loss` is the cross-entropy over the
targets that are not :data:`~generativeaikit.pretraining.core.base.IGNORE`. ELECTRA and
multi-token prediction need their own losses, :func:`electra_loss` and :func:`multi_token_loss`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.pretraining.core.base import (
    IGNORE,
    IntArray,
    ObjectiveBatch,
    SpecialTokens,
)
from generativeaikit.pretraining.systems.model import TinyTransformer

__all__ = [
    "UL2_MODES",
    "mixture_of_denoisers",
    "prefix_lm",
    "text_infilling",
    "ElectraLoss",
    "causal_lm",
    "electra_loss",
    "fill_in_the_middle",
    "mask_tokens",
    "multi_token_loss",
    "multi_token_targets",
    "objective_loss",
    "random_spans",
    "span_corruption",
]


def _windows(ids: IntArray, minimum: int = 2) -> IntArray:
    _validation.array(ids, "ids", ndim=2, kind="iu")
    if ids.shape[1] < minimum:
        raise ValueError(f"windows need at least {minimum} tokens, not {ids.shape[1]}")
    return ids


def causal_lm(ids: IntArray) -> ObjectiveBatch:
    """Next-token prediction: inputs ``ids[:, :-1]``, targets ``ids[:, 1:]``.

    Parameters
    ----------
    ids
        ``(B, L)`` token ids, one window per row, with ``L`` at least 2.

    Returns
    -------
    generativeaikit.pretraining.core.base.ObjectiveBatch
        Inputs and targets, both ``(B, L - 1)``.

    References
    ----------
    A. Radford, K. Narasimhan, T. Salimans and I. Sutskever, "Improving language
    understanding by generative pre-training", OpenAI, 2018, eq. 1.

    Examples
    --------
    >>> b = generativeaikit.pretraining.causal_lm(np.array([[1, 2, 3]]))
    >>> b.inputs.tolist(), b.targets.tolist()
    ([[1, 2]], [[2, 3]])
    """
    _windows(ids)
    return ObjectiveBatch(ids[:, :-1].copy(), ids[:, 1:].copy())


def mask_tokens(
    ids: IntArray,
    specials: SpecialTokens,
    rate: float = 0.15,
    seed: int | np.random.Generator = 0,
) -> ObjectiveBatch:
    """BERT's masked language model: choose ``rate`` of the positions to predict.

    Of the chosen positions 80% become ``[MASK]``, 10% a random base token and 10% stay
    unchanged; only chosen positions carry a target. At least one position per row is
    chosen.

    Parameters
    ----------
    ids
        ``(B, L)`` token ids, one window per row.
    specials
        Ids of the special tokens, from :func:`special_tokens`.
    rate
        Fraction of each row to predict, rounded to a whole number of positions.
    seed
        Seed, or a generator to draw from.

    Returns
    -------
    generativeaikit.pretraining.core.base.ObjectiveBatch
        Inputs and targets, both ``(B, L)``.

    References
    ----------
    J. Devlin, M.-W. Chang, K. Lee and K. Toutanova, "BERT: pre-training of deep
    bidirectional transformers for language understanding", *NAACL*, 2019, sec. 3.1.

    Examples
    --------
    >>> pt = generativeaikit.pretraining
    >>> b = pt.mask_tokens(np.arange(40).reshape(2, 20), pt.special_tokens(40), seed=0)
    >>> int((b.targets != pt.IGNORE).sum()), b.inputs.shape
    (6, (2, 20))
    """
    _windows(ids, 1)
    _validation.probability(rate, "rate")
    rng = np.random.default_rng(seed)
    B, L = ids.shape
    k = max(1, round(rate * L))
    order = np.argsort(rng.random((B, L)), axis=1)
    chosen = np.zeros((B, L), dtype=bool)
    np.put_along_axis(chosen, order[:, :k], True, axis=1)
    u = rng.random((B, L))
    inputs = ids.copy()
    inputs[chosen & (u < 0.8)] = specials.mask
    swap = chosen & (u >= 0.8) & (u < 0.9)
    inputs[swap] = rng.integers(0, specials.base, size=int(swap.sum()))
    targets = np.where(chosen, ids, IGNORE)
    return ObjectiveBatch(inputs, targets)


def random_spans(length: int, noise: int, n_spans: int, rng: np.random.Generator) -> IntArray:
    """T5's span layout: ``n_spans`` alternating clean and noise runs over ``length``.

    Exactly ``noise`` positions are marked, in ``n_spans`` contiguous runs, each after a
    clean run of at least one token; run lengths are uniform random compositions
    (Raffel et al. 2020, ``random_spans_noise_mask``).

    Parameters
    ----------
    length
        Number of positions.
    noise
        Number of positions to mark as noise.
    n_spans
        Number of noise runs.
    rng
        Generator to draw from.

    Returns
    -------
    numpy.ndarray
        ``(length,)`` integers, 1 on noise and 0 on clean positions.

    Raises
    ------
    ValueError
        There are fewer than ``n_spans`` noise or clean positions.

    Examples
    --------
    >>> m = generativeaikit.pretraining.random_spans(20, 6, 2, np.random.default_rng(0))
    >>> int(m.sum()), int((np.diff(m) == 1).sum())
    (6, 2)
    """
    for value, name in [(length, "length"), (noise, "noise"), (n_spans, "n_spans")]:
        _validation.integer(value, name, minimum=1)
    if noise < n_spans or length - noise < n_spans:
        raise ValueError("need at least one noise and one clean token per span")

    def compose(total: int) -> IntArray:
        cuts = np.sort(rng.choice(np.arange(1, total), n_spans - 1, replace=False))
        return np.diff(np.concatenate([[0], cuts, [total]]))

    mask = np.zeros(length, dtype=np.int64)
    at = 0
    for clean, noisy in zip(compose(length - noise), compose(noise), strict=True):
        at += int(clean)
        mask[at : at + int(noisy)] = 1
        at += int(noisy)
    return mask


def span_corruption(
    ids: IntArray,
    specials: SpecialTokens,
    rate: float = 0.15,
    mean_span: int = 3,
    seed: int | np.random.Generator = 0,
) -> ObjectiveBatch:
    """T5's span corruption, written for a decoder-only model as a prefix LM.

    About ``rate`` of each window is cut into spans of mean length ``mean_span``. Each
    span is replaced in the input by one sentinel; the target lists each sentinel with
    the span it hides. The model reads ``corrupted + target`` causally and is scored
    only on the target part, so every row has length ``L + 2 n_spans - 1``.

    Parameters
    ----------
    ids
        ``(B, L)`` token ids, one window per row.
    specials
        Ids of the special tokens, from :func:`special_tokens`. It needs one sentinel per
        span.
    rate
        Fraction of each window to hide.
    mean_span
        Mean length of a hidden span, in tokens.
    seed
        Seed, or a generator to draw from.

    Returns
    -------
    generativeaikit.pretraining.core.base.ObjectiveBatch
        Inputs and targets, both ``(B, L + 2 n_spans - 1)``; the model's context must be at
        least that long.

    Raises
    ------
    ValueError
        There are more spans than sentinels, or too few tokens left between the spans.

    References
    ----------
    C. Raffel et al., "Exploring the limits of transfer learning with a unified
    text-to-text transformer", *JMLR* 21, 2020, sec. 3.1.4 and 3.3.4.

    Examples
    --------
    >>> pt = generativeaikit.pretraining
    >>> s = pt.special_tokens(10, 4)
    >>> b = pt.span_corruption(np.arange(10).reshape(1, 10) % 10, s, 0.3, 3, seed=1)
    >>> b.inputs.shape, int((b.targets != pt.IGNORE).sum())
    ((1, 11), 4)
    """
    _windows(ids)
    _validation.probability(rate, "rate")
    _validation.integer(mean_span, "mean_span", minimum=1)
    rng = np.random.default_rng(seed)
    B, L = ids.shape
    noise = max(1, round(rate * L))
    n_spans = max(1, round(noise / mean_span))
    if n_spans > len(specials.sentinels):
        raise ValueError(f"{n_spans} spans need more than {len(specials.sentinels)} sentinels")
    rows, prefix_len = [], L - noise + n_spans
    for row in ids:
        mask = random_spans(L, noise, n_spans, rng).astype(bool)
        starts = np.flatnonzero(mask & ~np.concatenate([[False], mask[:-1]]))
        corrupted, target = [], []
        span = -1
        for t in range(L):
            if t in starts:
                span += 1
                corrupted.append(specials.sentinels[span])
                target.append(specials.sentinels[span])
            (target if mask[t] else corrupted).append(int(row[t]))
        rows.append(corrupted + target)
    seq = np.array(rows, dtype=np.int64)
    targets = seq[:, 1:].copy()
    targets[:, : prefix_len - 1] = IGNORE
    return ObjectiveBatch(seq[:, :-1], targets)


def fill_in_the_middle(
    ids: IntArray,
    specials: SpecialTokens,
    rate: float = 0.5,
    seed: int | np.random.Generator = 0,
) -> ObjectiveBatch:
    """Fill-in-the-middle: rearrange a ``rate`` of the rows as prefix, suffix, middle.

    A transformed row takes the document ``d = ids[:L-3]``, cuts it at two uniform
    points into ``(p, m, s)`` and becomes ``[PRE] p [SUF] s [MID] m`` (the PSM order);
    the other rows stay ordinary left-to-right text. Both are then trained as a causal
    LM on every token.

    Parameters
    ----------
    ids
        ``(B, L)`` token ids, one window per row, with ``L`` at least 5.
    specials
        Ids of the special tokens, from :func:`special_tokens`.
    rate
        Probability of transforming each row. A transformed row loses its last 3 tokens to
        make room for the special ones.
    seed
        Seed, or a generator to draw from.

    Returns
    -------
    generativeaikit.pretraining.core.base.ObjectiveBatch
        Inputs and targets, both ``(B, L - 1)``.

    References
    ----------
    M. Bavarian et al., "Efficient training of language models to fill in the middle",
    arXiv:2207.14255, 2022, sec. 3.

    Examples
    --------
    >>> pt = generativeaikit.pretraining
    >>> s = pt.special_tokens(10)
    >>> b = pt.fill_in_the_middle(np.arange(8).reshape(1, 8), s, rate=1.0, seed=0)
    >>> b.inputs.shape, bool(s.prefix == b.inputs[0, 0])
    ((1, 7), True)
    """
    _windows(ids, 5)
    _validation.probability(rate, "rate")
    rng = np.random.default_rng(seed)
    seq = ids.copy()
    L = ids.shape[1]
    for i in np.flatnonzero(rng.random(len(ids)) < rate):
        doc = ids[i, : L - 3]
        a, b = np.sort(rng.integers(0, len(doc) + 1, size=2))
        seq[i] = np.concatenate(
            [[specials.prefix], doc[:a], [specials.suffix], doc[b:], [specials.middle], doc[a:b]]
        )
    return causal_lm(seq)


def prefix_lm(
    ids: IntArray,
    min_prefix: float = 0.25,
    max_prefix: float = 0.75,
    seed: int | np.random.Generator = 0,
) -> ObjectiveBatch:
    """Predict the end of each window from its beginning, scoring only the end.

    UniLM's sequence-to-sequence objective and UL2's S-denoiser, for a causal model: each
    row draws a split point, and the targets before it are ignored.

    Parameters
    ----------
    ids
        ``(B, L)`` token ids, one window per row.
    min_prefix, max_prefix
        Range of the prefix length, as fractions of the window. Every row keeps at least one
        prefix token and one target.
    seed
        Seed, or a generator to draw from.

    Returns
    -------
    generativeaikit.pretraining.core.base.ObjectiveBatch
        Inputs and targets, both ``(B, L - 1)``.

    Raises
    ------
    ValueError
        ``min_prefix`` exceeds ``max_prefix``.

    Notes
    -----
    UniLM also lets the prefix tokens attend to each other in both directions. Here
    attention stays causal throughout.

    References
    ----------
    L. Dong et al., "Unified language model pre-training for natural language understanding
    and generation", *NeurIPS*, 2019.

    Examples
    --------
    >>> pt = generativeaikit.pretraining
    >>> pt.prefix_lm(np.arange(8).reshape(1, 8), 0.5, 0.5).targets.tolist()
    [[-1, -1, -1, 4, 5, 6, 7]]
    """
    _windows(ids)
    _validation.probability(min_prefix, "min_prefix")
    _validation.probability(max_prefix, "max_prefix")
    if min_prefix > max_prefix:
        raise ValueError(f"min_prefix {min_prefix} exceeds max_prefix {max_prefix}")
    rng = np.random.default_rng(seed)
    B, L = ids.shape
    low, high = (min(L - 1, max(1, round(f * L))) for f in (min_prefix, max_prefix))
    cut = rng.integers(low, high + 1, size=(B, 1))
    targets = ids[:, 1:].astype(np.int64)
    targets[np.arange(1, L) < cut] = IGNORE
    return ObjectiveBatch(ids[:, :-1].astype(np.int64), targets)


def text_infilling(
    ids: IntArray,
    specials: SpecialTokens,
    rate: float = 0.3,
    mean_span: float = 3.0,
    seed: int | np.random.Generator = 0,
) -> ObjectiveBatch:
    """BART's text infilling: rebuild the whole window from a copy with spans masked out.

    Spans with Poisson lengths are each replaced by *one* mask, so the model must also work
    out how many tokens are missing. A span of length zero inserts a mask where nothing was
    removed. The model reads ``corrupted + separator + original`` causally and is scored on
    the original.

    Parameters
    ----------
    ids
        ``(B, L)`` token ids, one window per row.
    specials
        Ids of the special tokens, from :func:`special_tokens`. ``middle`` is the separator.
    rate
        Fraction of each window to hide.
    mean_span
        Mean :math:`\\lambda` of the Poisson distribution of span lengths.
    seed
        Seed, or a generator to draw from.

    Returns
    -------
    generativeaikit.pretraining.core.base.ObjectiveBatch
        Inputs and targets, both ``(B, M)``. Rows are padded on the right to the longest,
        with ignored targets, and ``M`` varies from batch to batch.

    References
    ----------
    M. Lewis et al., "BART: denoising sequence-to-sequence pre-training for natural language
    generation, translation, and comprehension", *ACL*, 2020, 7871-7880, sec. 2.2.

    Examples
    --------
    >>> pt = generativeaikit.pretraining
    >>> s = pt.special_tokens(10, 4)
    >>> b = pt.text_infilling(np.arange(10).reshape(1, 10), s, 0.3, seed=1)
    >>> b.targets[b.targets != pt.IGNORE].tolist()
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    """
    _windows(ids)
    _validation.probability(rate, "rate")
    _validation.positive(mean_span, "mean_span")
    rng = np.random.default_rng(seed)
    L = ids.shape[1]
    noise = round(rate * L)
    rows = []
    for row in ids:
        lengths: list[int] = []
        while sum(lengths) < noise:
            lengths.append(min(int(rng.poisson(mean_span)), noise - sum(lengths)))
        # Shuffle the kept tokens and the spans as units: -1 keeps a token, n >= 0 is a span.
        units = rng.permutation(np.array([-1] * (L - noise) + lengths, dtype=np.int64))
        corrupted, t = [], 0
        for unit in units:
            if unit < 0:
                corrupted.append(int(row[t]))
                t += 1
            else:
                corrupted.append(specials.mask)
                t += int(unit)
        rows.append([*corrupted, specials.middle])
    width = max(map(len, rows)) + L
    inputs = np.full((len(rows), width - 1), specials.mask, dtype=np.int64)
    targets = np.full((len(rows), width - 1), IGNORE, dtype=np.int64)
    for b, (head, row) in enumerate(zip(rows, ids, strict=True)):
        n = len(head)
        inputs[b, : n + L - 1] = [*head, *row[:-1]]
        targets[b, n - 1 : n - 1 + L] = row
    return ObjectiveBatch(inputs, targets)


UL2_MODES = ("R", "S", "X")
"""UL2's three denoisers, in the order of their mode tokens."""


def mixture_of_denoisers(
    ids: IntArray, specials: SpecialTokens, mode: str, seed: int | np.random.Generator = 0
) -> ObjectiveBatch:
    """One of UL2's three denoisers, with a mode token in front of every row.

    ``"R"`` (regular) is T5's span corruption: 15% hidden in spans of mean 3. ``"S"``
    (sequential) is :func:`prefix_lm`. ``"X"`` (extreme) hides 50% in spans of mean 8.
    Draw a mode per batch to train on the mixture; give the mode token when using the model
    to choose its behaviour.

    Parameters
    ----------
    ids
        ``(B, L)`` token ids, one window per row.
    specials
        Ids of the special tokens, from :func:`special_tokens`. The last three sentinels are
        the mode tokens of ``R``, ``S`` and ``X``; the others mark spans.
    mode
        ``"R"``, ``"S"`` or ``"X"``.
    seed
        Seed, or a generator to draw from.

    Returns
    -------
    generativeaikit.pretraining.core.base.ObjectiveBatch
        Inputs and targets. ``"S"`` has ``L`` columns and the others ``L + 2 n_spans``.

    Raises
    ------
    ValueError
        ``mode`` is unknown, or there are too few sentinels.

    References
    ----------
    Y. Tay et al., "UL2: unifying language learning paradigms", arXiv:2205.05131, 2022,
    sec. 3.1.

    Examples
    --------
    >>> pt = generativeaikit.pretraining
    >>> s = pt.special_tokens(40, 8)
    >>> ids = np.arange(32).reshape(1, 32)
    >>> for mode in "RSX":
    ...     b = pt.mixture_of_denoisers(ids, s, mode)
    ...     print(mode, int(b.inputs[0, 0]) == s.sentinels["RSX".index(mode) - 3], b.inputs.shape)
    R True (1, 36)
    S True (1, 32)
    X True (1, 36)
    """
    if mode not in UL2_MODES:
        raise ValueError(f"mode must be one of {UL2_MODES}, not {mode!r}")
    if len(specials.sentinels) < 4:
        raise ValueError("need at least four sentinels: three modes and one span")
    if mode == "S":
        batch = prefix_lm(ids, seed=seed)
    else:
        spans = replace(specials, sentinels=specials.sentinels[:-3])
        rate, mean_span = (0.15, 3) if mode == "R" else (0.5, 8)
        batch = span_corruption(ids, spans, rate, mean_span, seed)
    token = specials.sentinels[UL2_MODES.index(mode) - 3]
    B = len(ids)
    return ObjectiveBatch(
        np.concatenate([np.full((B, 1), token), batch.inputs], axis=1),
        np.concatenate([np.full((B, 1), IGNORE), batch.targets], axis=1),
    )


def multi_token_targets(ids: IntArray, k: int) -> ObjectiveBatch:
    """Targets ``(B, T, k)`` for ``k``-token prediction; column ``j`` is ``j+1`` ahead.

    Inputs are ``ids[:, :-k]`` so every target exists.

    Parameters
    ----------
    ids
        ``(B, L)`` token ids, one window per row, with ``L`` at least ``k + 1``.
    k
        Number of future tokens to predict at each position.

    Returns
    -------
    generativeaikit.pretraining.core.base.ObjectiveBatch
        Inputs ``(B, L - k)`` and targets ``(B, L - k, k)``.

    References
    ----------
    F. Gloeckle, B. Youbi Idrissi, B. Rozière, D. Lopez-Paz and G. Synnaeve, "Better &
    faster large language models via multi-token prediction", *ICML*, 2024, eq. 2.

    Examples
    --------
    >>> b = generativeaikit.pretraining.multi_token_targets(np.array([[1, 2, 3, 4]]), 2)
    >>> b.inputs.tolist(), b.targets.tolist()
    ([[1, 2]], [[[2, 3], [3, 4]]])
    """
    _validation.integer(k, "k", minimum=1)
    _windows(ids, k + 1)
    T = ids.shape[1] - k
    targets = np.stack([ids[:, j + 1 : j + 1 + T] for j in range(k)], axis=-1)
    return ObjectiveBatch(ids[:, :T].copy(), targets)


def objective_loss(model: nn.Module, batch: ObjectiveBatch) -> nn.Tensor:
    """Mean cross-entropy of ``model(batch.inputs)`` over the targets not ``IGNORE``.

    Parameters
    ----------
    model
        Maps ids ``(B, T)`` to logits ``(B, T, vocab)``.
    batch
        Inputs and ``(B, T)`` targets, from any of the collators except
        :func:`multi_token_targets`.

    Returns
    -------
    generativeaikit.neural.Tensor
        Scalar loss, in nats.

    Examples
    --------
    >>> pt = generativeaikit.pretraining
    >>> m = pt.TinyTransformer(5, 8, 1, 2, 4, seed=0)
    >>> loss = pt.objective_loss(m, pt.causal_lm(np.array([[1, 2, 3, 4]])))
    >>> bool(abs(loss.item() - np.log(5)) < 0.05)
    True
    """
    logits = model(batch.inputs)
    return nn.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), batch.targets.reshape(-1), ignore_index=IGNORE
    )


def multi_token_loss(model: TinyTransformer, batch: ObjectiveBatch) -> list[nn.Tensor]:
    """The cross-entropy of each head against its column of ``batch.targets``.

    Train on their sum; the first is the ordinary next-token loss.

    Parameters
    ----------
    model
        Model with at least ``k`` heads.
    batch
        Inputs and ``(B, T, k)`` targets, from :func:`multi_token_targets`.

    Returns
    -------
    list of generativeaikit.neural.Tensor
        ``k`` scalar losses, in nats.

    Raises
    ------
    ValueError
        The model has fewer heads than the targets have columns.
    """
    k = batch.targets.shape[-1]
    if len(model.heads) < k:
        raise ValueError(f"the model has {len(model.heads)} heads, the targets {k}")
    out = []
    for j, logits in enumerate(model.all_heads(batch.inputs)[:k]):
        out.append(
            nn.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch.targets[..., j].ravel())
        )
    return out


@dataclass(frozen=True)
class ElectraLoss:
    """ELECTRA's combined loss, ``total = mlm + weight * detection``, and its parts.

    Attributes
    ----------
    total : generativeaikit.neural.Tensor
        Scalar loss to call ``backward()`` on.
    mlm : float
        The generator's masked-LM loss, in nats.
    detection : float
        The discriminator's binary cross-entropy, in nats, averaged over all positions.
    replaced : float
        Fraction of positions where the generator's sample differs from the original.
    detection_accuracy : float
        Discriminator's accuracy over all positions.
    """

    total: nn.Tensor
    mlm: float
    detection: float
    replaced: float
    detection_accuracy: float


def electra_loss(
    generator: TinyTransformer,
    discriminator: TinyTransformer,
    ids: IntArray,
    specials: SpecialTokens,
    rate: float = 0.15,
    weight: float = 50.0,
    seed: int | np.random.Generator = 0,
) -> ElectraLoss:
    """Replaced-token detection: a small MLM generator fills the masks, and a
    discriminator says, at every position, whether the token is the original.

    The detection loss is averaged over the positions, so ``weight`` does not depend on
    their number. The sampled tokens are constants, so no gradient flows from the
    discriminator into the generator (as in the paper). A sample equal to the original
    counts as original.

    .. math::

       \\mathcal{L} = \\mathcal{L}_{\\text{MLM}}(\\theta_G)
       + \\frac{\\lambda}{T} \\sum_{t=1}^{T}
       \\mathrm{BCE}\\bigl(D(\\tilde x)_t,\\ [\\tilde x_t \\neq x_t]\\bigr)

    Parameters
    ----------
    generator
        Masked language model whose vocabulary includes the special tokens; normally built
        with ``causal=False``.
    discriminator
        Model with ``out=1``, giving one logit per position; normally built with
        ``causal=False``.
    ids
        ``(B, L)`` token ids, one window per row.
    specials
        Ids of the special tokens, from :func:`special_tokens`.
    rate
        Fraction of each row to mask.
    weight
        Weight ``lambda`` of the detection loss.
    seed
        Seed, or a generator, for the masks and the generator's samples.

    Returns
    -------
    generativeaikit.pretraining.systems.objectives.ElectraLoss
        The total to call ``backward()`` on, and its parts.

    References
    ----------
    K. Clark, M.-T. Luong, Q. V. Le and C. D. Manning, "ELECTRA: pre-training text
    encoders as discriminators rather than generators", *ICLR*, 2020, eq. 1.

    Raises
    ------
    ValueError
        The discriminator does not have one output.
    """
    if discriminator.out != 1:
        raise ValueError("the discriminator needs out=1")
    _validation.positive(weight, "weight")
    rng = np.random.default_rng(seed)
    batch = mask_tokens(ids, specials, rate, rng)
    chosen = batch.targets != IGNORE
    logits = generator(batch.inputs)
    mlm = nn.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), batch.targets.reshape(-1), ignore_index=IGNORE
    )
    probs = np.exp(
        logits.data[..., : specials.base] - logits.data[..., : specials.base].max(-1, keepdims=True)
    )
    probs /= probs.sum(-1, keepdims=True)
    cum = probs[chosen].cumsum(-1)
    samples = (cum < rng.random((len(cum), 1))).sum(-1).clip(0, specials.base - 1)
    corrupted = ids.copy()
    corrupted[chosen] = samples
    replaced = (corrupted != ids).astype(np.float64)
    d = discriminator(corrupted).reshape(ids.shape)
    detection = -(nn.log(nn.sigmoid(d)) * replaced + nn.log(nn.sigmoid(-d)) * (1 - replaced)).mean()
    total = mlm + weight * detection
    accuracy = float(np.mean((d.data > 0) == (replaced > 0)))
    return ElectraLoss(total, mlm.item(), detection.item(), float(replaced.mean()), accuracy)
