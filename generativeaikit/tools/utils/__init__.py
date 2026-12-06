"""Helpers for :mod:`generativeaikit.tools`: corpora, word tokens and a small character model."""

from __future__ import annotations

import re

import numpy as np

from generativeaikit import _validation, datasets, neural
from generativeaikit.tools.core.base import Corpus, FloatArray, IntArray

__all__ = [
    "as_rng",
    "hash_embed",
    "hidden_states",
    "known_item_queries",
    "shakespeare_ids",
    "shakespeare_passages",
    "tokenize",
    "train_char_gpt",
]

_WORD = re.compile(r"[a-z]+(?:['’][a-z]+)?")
_SPEAKER = re.compile(r"^[A-Z][A-Z ’'\-]*\.$")


def as_rng(rng: int | np.random.Generator) -> np.random.Generator:
    """Return ``rng`` if it is a ``Generator``, else ``default_rng(rng)``.

    >>> int(as_rng(0).integers(10)) == int(as_rng(np.random.default_rng(0)).integers(10))
    True
    """
    if isinstance(rng, np.random.Generator):
        return rng
    _validation.seed(rng)
    return np.random.default_rng(rng)


def tokenize(text: str) -> tuple[str, ...]:
    """Lowercased words of ``text``, keeping inner apostrophes.

    >>> tokenize("O Romeo, Romeo! wherefore art thou Romeo? 'Tis")
    ('o', 'romeo', 'romeo', 'wherefore', 'art', 'thou', 'romeo', 'tis')
    """
    return tuple(_WORD.findall(text.lower()))


def shakespeare_passages(
    split: str = "train", min_words: int = 20, max_passages: int | None = None
) -> Corpus:
    """Speeches of the bundled Shakespeare as a retrieval corpus.

    A passage is one blank-line-separated block that opens with a speaker line such as
    ``BRUTUS.``; the speaker line is dropped and the verse joined into one line.

    Parameters
    ----------
    split
        ``"train"`` or ``"val"`` (see :func:`generativeaikit.datasets.shakespeare`).
    min_words
        Drop speeches with fewer words.
    max_passages
        Keep only the first passages.

    Examples
    --------
    >>> c = shakespeare_passages(min_words=40, max_passages=3)
    >>> len(c), all(len(t) >= 40 for t in c.terms)
    (3, True)
    """
    _validation.integer(min_words, "min_words", minimum=1)
    if max_passages is not None:
        _validation.integer(max_passages, "max_passages", minimum=1)
    texts, terms = [], []
    for block in datasets.shakespeare(split).split("\n\n"):
        lines = [ln.strip() for ln in block.strip().split("\n")]
        if len(lines) < 2 or not _SPEAKER.match(lines[0]):
            continue
        text = " ".join(lines[1:])
        words = tokenize(text)
        if len(words) >= min_words:
            texts.append(text)
            terms.append(words)
            if len(texts) == max_passages:
                break
    return Corpus(texts=tuple(texts), terms=tuple(terms))


def known_item_queries(
    corpus: Corpus, n: int, length: int, seed: int | np.random.Generator = 0
) -> tuple[tuple[tuple[str, ...], ...], IntArray]:
    """Known-item queries: ``length`` distinct words drawn from a random passage.

    The passage a query was drawn from is its only relevant document, the usual
    simulated-query protocol for evaluating ranking functions without judgements
    (Azzopardi, de Rijke and Balog, "Building simulated queries for known-item topics",
    *SIGIR*, 2007).

    Returns
    -------
    tuple
        The query words and a :class:`numpy.ndarray` of each query's passage index.

    Examples
    --------
    >>> corpus = shakespeare_passages(max_passages=50)
    >>> q, t = known_item_queries(corpus, 2, 3)
    >>> [len(x) for x in q], bool(set(q[0]) <= set(corpus.terms[t[0]]))
    ([3, 3], True)
    """
    _validation.integer(n, "n", minimum=1)
    _validation.integer(length, "length", minimum=1)
    rng = as_rng(seed)
    eligible = [i for i, t in enumerate(corpus.terms) if len(set(t)) >= length]
    if not eligible:
        raise ValueError(f"no passage has {length} distinct words")
    targets = rng.choice(eligible, size=n)
    queries = []
    for i in targets:
        words = sorted(set(corpus.terms[i]))
        queries.append(tuple(words[j] for j in rng.choice(len(words), length, replace=False)))
    return tuple(queries), targets.astype(np.int64)


def hash_embed(texts: list[str] | tuple[str, ...], dim: int = 256) -> FloatArray:
    """Unit-norm bag-of-words vectors by the hashing trick with signed buckets.

    Each word adds ``±1`` to bucket ``h(word) mod dim``, with the sign from another bit of
    the hash, so inner products are unbiased estimates of word-count overlaps
    (Weinberger et al., "Feature hashing for large scale multitask learning", *ICML*, 2009).
    The hash is a fixed polynomial over the characters, so vectors are reproducible.

    >>> v = hash_embed(["the king", "the king", "a horse"], dim=64)
    >>> bool(abs(v[0] @ v[1] - 1) < 1e-12), v.shape
    (True, (3, 64))
    """
    _validation.integer(dim, "dim", minimum=1)
    out = np.zeros((len(texts), dim))
    for row, text in enumerate(texts):
        for w in tokenize(text):
            h = 0
            for ch in w:
                h = (h * 1_000_003 + ord(ch)) % 2_147_483_647
            out[row, h % dim] += 1.0 if (h // dim) % 2 else -1.0
    norm = np.linalg.norm(out, axis=1, keepdims=True)
    result: FloatArray = out / np.where(norm > 0, norm, 1.0)
    return result


def shakespeare_ids() -> tuple[datasets.CharTokenizer, IntArray, IntArray]:
    """The Shakespeare character tokenizer and the encoded train and validation splits."""
    train, val = datasets.shakespeare("train"), datasets.shakespeare("val")
    tok = datasets.CharTokenizer.from_text(train + val)
    return tok, np.asarray(tok.encode(train)), np.asarray(tok.encode(val))


def train_char_gpt(
    ids: IntArray,
    vocab: int,
    steps: int,
    *,
    d_model: int = 32,
    n_layers: int = 2,
    n_heads: int = 4,
    context: int = 64,
    batch: int = 16,
    lr: float = 3e-3,
    seed: int = 0,
) -> neural.TinyGPT:
    """Train a :class:`~generativeaikit.neural.TinyGPT` on ``ids`` with AdamW and a cosine schedule.

    The defaults give about 30k parameters and 5 ms per step on an M4.
    """
    model = neural.TinyGPT(vocab, d_model, n_layers, n_heads, context, seed=seed)
    opt = neural.AdamW(model.parameters(), lr=lr)
    neural.train(
        model,
        datasets.batches(ids, context, batch, seed=seed),
        lambda m, b: model.loss(b.x, b.y),
        opt,
        steps=steps,
        seed=seed,
        log_every=max(steps, 1),
        schedule=lambda s: neural.cosine(s, lr, steps, warmup=min(50, steps // 10)),
    )
    model.eval()
    return model


def hidden_states(model: neural.TinyGPT, ids: IntArray) -> FloatArray:
    """Final-layer hidden states ``(B, T, d_model)`` of ``model``, after the last LayerNorm.

    The computation of :meth:`generativeaikit.neural.TinyGPT.forward` without the output
    projection, under :class:`~generativeaikit.neural.no_grad`.
    """
    _validation.array(ids, "ids", ndim=2, kind="iu")
    with neural.no_grad():
        where = np.arange(ids.shape[1])
        x = model.tok(ids)
        x = x + (model._pos_table[where] if model.pos is None else model.pos(where))
        for block in model.blocks:
            x = block(x, None, None)
        out: FloatArray = model.ln_f(x).data
    return out
