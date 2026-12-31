"""Retrieval-augmented language models: kNN-LM, RAG and RETRO on character Shakespeare.

All three put a datastore of training text next to a small language model and measure
the perplexity change on ``shakespeare('val')``:

* **kNN-LM** keeps the model fixed and mixes its next-token distribution with one read
  off the nearest training contexts in hidden-state space.
* **RAG** retrieves passages with a separate retriever, conditions the generator on each,
  and marginalises over them per sequence or per token.
* **RETRO** splits the input into chunks; every chunk attends, through chunked
  cross-attention, to the encoded neighbours retrieved for the chunk before it.

Retrieval for RAG and RETRO uses hashed character trigrams (:func:`chunk_embed`), a
frozen retriever like RETRO's frozen BERT. Training queries never retrieve their own
neighbourhood (``exclude``), or the model would learn to copy the answer it can only see
by leakage; RETRO's analysis of train/test overlap is the reason to measure that case
separately.

References
----------
U. Khandelwal, O. Levy, D. Jurafsky, L. Zettlemoyer and M. Lewis, "Generalization through
memorization: nearest neighbor language models", *ICLR*, 2020 (arXiv:1911.00172, 2019).
P. Lewis, E. Perez, A. Piktus, F. Petroni, V. Karpukhin, N. Goyal, H. Küttler, M. Lewis,
W. Yih, T. Rocktäschel, S. Riedel and D. Kiela, "Retrieval-augmented generation for
knowledge-intensive NLP tasks", *NeurIPS*, 2020.
S. Borgeaud et al., "Improving language models by retrieving from trillions of tokens",
*ICML*, 2022 (arXiv:2112.04426, 2021).
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation, neural
from generativeaikit.neural import Tensor
from generativeaikit.tools.core.base import (
    ChunkIndex,
    Datastore,
    FloatArray,
    IntArray,
    InterpolationCurve,
)
from generativeaikit.tools.utils import as_rng, hidden_states

__all__ = [
    "RETRO",
    "ChunkedCrossAttention",
    "build_chunk_index",
    "build_datastore",
    "chunk_embed",
    "interpolation_curve",
    "knn_probs",
    "next_token_states",
    "rag_inputs",
    "rag_marginal",
    "retrieve_chunks",
    "target_logprobs",
    "train_masked_lm",
    "windows",
]


def windows(ids: IntArray, length: int, stride: int, max_windows: int | None = None) -> IntArray:
    """``(M, length)`` windows of ``ids`` starting every ``stride`` tokens.

    Parameters
    ----------
    ids : ndarray
        Token ids, shape ``(T,)``.
    length : int
        Tokens per window, at least 1.
    stride : int
        Tokens between the starts of two windows, at least 1.
    max_windows : int, optional
        Keep only the first windows. Default: all of them.

    Returns
    -------
    ndarray
        The windows, one per row; a tail shorter than ``length`` is dropped.

    Examples
    --------
    >>> windows(np.arange(10), 4, 3).tolist()
    [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]]
    """
    _validation.integer(length, "length", minimum=1)
    _validation.integer(stride, "stride", minimum=1)
    starts = np.arange(0, len(ids) - length + 1, stride)[:max_windows]
    out: IntArray = np.asarray(ids)[starts[:, None] + np.arange(length)]
    return out


# ---------------------------------------------------------------------------- kNN-LM


def next_token_states(
    model: neural.TinyGPT, ids: IntArray, context: int, max_windows: int | None = None
) -> tuple[FloatArray, FloatArray, IntArray]:
    """Hidden states, next-token distributions and targets on non-overlapping windows.

    ``model`` must tie its output layer to the token embedding (the default).

    Parameters
    ----------
    model : TinyGPT
        The language model.
    ids : ndarray
        Token ids, shape ``(T,)``.
    context : int
        Tokens the model reads per window; at most its own context.
    max_windows : int, optional
        Keep only the first windows. Default: all of them.

    Returns
    -------
    tuple of numpy.ndarray
        ``states``, ``probs`` and ``targets``: ``(M, d)``, ``(M, V)`` and ``(M,)``
        over every position of the windows.
    """
    w = windows(ids, context + 1, context, max_windows)
    h = hidden_states(model, w[:, :-1])
    logits = h @ model.tok.weight.data.T
    logits = logits - logits.max(-1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(-1, keepdims=True)
    d = h.shape[-1]
    return h.reshape(-1, d), p.reshape(-1, p.shape[-1]), w[:, 1:].reshape(-1)


def build_datastore(
    model: neural.TinyGPT, ids: IntArray, context: int, max_windows: int | None = None
) -> Datastore:
    """Key every position of ``ids`` by the model's hidden state; value: the next token.

    Parameters
    ----------
    model : TinyGPT
        The language model.
    ids : ndarray
        The text to memorise as token ids, shape ``(T,)``.
    context : int
        Tokens the model reads per window; at most its own context.
    max_windows : int, optional
        Keep only the first windows. Default: all of them.

    Returns
    -------
    Datastore
        ``context`` entries per window.

    Examples
    --------
    >>> from generativeaikit.tools.utils import shakespeare_ids, train_char_gpt
    >>> tok, train, _ = shakespeare_ids()
    >>> model = train_char_gpt(train, tok.vocab_size, 1, d_model=8, n_layers=1, context=8)
    >>> len(build_datastore(model, train, 8, max_windows=10))
    80
    """
    h, _, y = next_token_states(model, ids, context, max_windows)
    return Datastore(h, y)


def knn_probs(
    store: Datastore,
    queries: FloatArray,
    vocab: int,
    k: int = 16,
    temperature: float = 1.0,
    chunk: int = 1024,
) -> FloatArray:
    """The kNN distribution :math:`p(y) \\propto \\sum_{i \\in N_k, v_i = y} e^{-d_i / T}`.

    ``d_i`` is the squared Euclidean distance from the query to key ``i`` (Khandelwal et
    al., eq. 2).

    Parameters
    ----------
    store : Datastore
        The keys and next tokens to search.
    queries : ndarray
        Hidden states, shape ``(M, d)``.
    vocab : int
        Vocabulary size ``V``.
    k : int, default 16
        Neighbours per query, at least 1.
    temperature : float, default 1.0
        The temperature ``T``, positive; larger flattens the weights of the neighbours.
    chunk : int, default 1024
        Queries searched at a time; it bounds the memory and does not change the result.

    Returns
    -------
    ndarray
        One distribution per query, shape ``(M, V)``.

    Examples
    --------
    >>> store = Datastore(np.array([[0.0], [1.0], [5.0]]), np.array([2, 2, 0]))
    >>> knn_probs(store, np.array([[0.2]]), vocab=3, k=2).round(2).tolist()
    [[0.0, 0.0, 1.0]]
    """
    _validation.integer(k, "k", minimum=1)
    _validation.positive(temperature, "temperature")
    k = min(k, len(store))
    out = np.zeros((len(queries), vocab))
    kk = (store.keys**2).sum(1)
    for lo in range(0, len(queries), chunk):
        q = queries[lo : lo + chunk]
        d = (q**2).sum(1)[:, None] - 2 * q @ store.keys.T + kk[None]
        idx = np.argpartition(d, k - 1, axis=1)[:, :k]
        neg = -np.take_along_axis(d, idx, axis=1)
        w = np.exp((neg - neg.max(1, keepdims=True)) / temperature)
        w /= w.sum(1, keepdims=True)
        rows = np.repeat(np.arange(len(q)), k)
        np.add.at(out[lo : lo + chunk], (rows, store.values[idx].ravel()), w.ravel())
    return out


def interpolation_curve(
    p_lm: FloatArray, p_other: FloatArray, targets: IntArray, lambdas: FloatArray
) -> InterpolationCurve:
    """Perplexity of :math:`(1 - \\lambda) p_{LM} + \\lambda p_{other}` for each ``lambda``.

    Parameters
    ----------
    p_lm : ndarray
        Next-token distributions of the language model, shape ``(M, V)``.
    p_other : ndarray
        The distributions to mix in, such as :func:`knn_probs`, shape ``(M, V)``.
    targets : ndarray
        The true next tokens, shape ``(M,)``.
    lambdas : ndarray
        Mixture weights to try, in ``[0, 1]``.

    Returns
    -------
    InterpolationCurve
        The perplexity at each weight.

    Examples
    --------
    >>> p = np.array([[0.5, 0.5]])
    >>> curve = interpolation_curve(p, np.array([[1.0, 0.0]]), np.array([0]), np.array([0.0, 1.0]))
    >>> curve.perplexity
    array([2., 1.])
    """
    rows = np.arange(len(targets))
    a, b = p_lm[rows, targets], p_other[rows, targets]
    ppl = [float(np.exp(-np.mean(np.log((1 - lam) * a + lam * b + 1e-300)))) for lam in lambdas]
    return InterpolationCurve(np.asarray(lambdas, dtype=np.float64), np.array(ppl))


# ------------------------------------------------------------------ chunk retrieval


def chunk_embed(chunks: IntArray, dim: int = 256) -> FloatArray:
    """Unit-norm signed-hash counts of the character trigrams of each row.

    Parameters
    ----------
    chunks : ndarray
        Integer token ids, shape ``(n, C)``.
    dim : int, default 256
        Number of hash buckets.

    Returns
    -------
    ndarray
        One vector per chunk, shape ``(n, dim)``.

    Examples
    --------
    >>> v = chunk_embed(np.array([[1, 2, 3, 4], [1, 2, 3, 4], [9, 9, 9, 9]]), dim=32)
    >>> bool(abs(v[0] @ v[1] - 1) < 1e-12), bool(abs(v[0] @ v[2]) < 1)
    (True, True)
    """
    _validation.array(chunks, "chunks", ndim=2, kind="iu")
    _validation.integer(dim, "dim", minimum=1)
    c = chunks.astype(np.int64)
    code = (c[:, :-2] * 1_000_003 + c[:, 1:-1]) * 1_000_003 + c[:, 2:]
    h = (code * 2_654_435_761) % (1 << 32)
    sign = np.where((h // dim) % 2 == 0, 1.0, -1.0)
    out = np.zeros((len(c), dim))
    np.add.at(out, (np.repeat(np.arange(len(c)), h.shape[1]), (h % dim).ravel()), sign.ravel())
    norm = np.linalg.norm(out, axis=1, keepdims=True)
    result: FloatArray = out / np.where(norm > 0, norm, 1.0)
    return result


def build_chunk_index(ids: IntArray, chunk: int = 16, dim: int = 256) -> ChunkIndex:
    """Index every chunk of ``ids`` that has a full continuation after it.

    Parameters
    ----------
    ids : ndarray
        The text to index as token ids, shape ``(T,)``; at least two chunks long.
    chunk : int, default 16
        Tokens per chunk ``C``, at least 3.
    dim : int, default 256
        Width of the :func:`chunk_embed` keys.

    Returns
    -------
    ChunkIndex
        The keys, with the text they point into.

    Examples
    --------
    >>> idx = build_chunk_index(np.arange(100) % 7, chunk=10)
    >>> len(idx), idx.neighbours([0]).shape
    (9, (1, 20))
    """
    _validation.integer(chunk, "chunk", minimum=3)
    n = len(ids) // chunk - 1
    if n < 1:
        raise ValueError("ids must hold at least two chunks")
    tokens = np.asarray(ids, dtype=np.int64)[: (n + 1) * chunk]
    return ChunkIndex(chunk_embed(tokens[: n * chunk].reshape(n, chunk), dim), tokens, chunk)


def retrieve_chunks(
    index: ChunkIndex,
    queries: IntArray,
    k: int = 2,
    exclude: IntArray | None = None,
) -> tuple[IntArray, FloatArray]:
    """Top-``k`` index chunks for each ``(n, C)`` query chunk by trigram cosine.

    Parameters
    ----------
    index : ChunkIndex
        The index to search, from :func:`build_chunk_index`.
    queries : ndarray
        Token ids, shape ``(n, C)``.
    k : int, default 2
        Chunks per query; at most the size of the index.
    exclude : ndarray, optional
        The index chunk each query *is*, shape ``(n,)``, when the queries come from the
        indexed text: chunks within one of it (itself, and the two whose ``2C`` tokens
        overlap it) score ``-inf``. Default: every chunk may be returned.

    Returns
    -------
    tuple of numpy.ndarray
        ``chunk_ids`` and ``scores``, each ``(n, k)``; pass ``chunk_ids`` to
        :meth:`ChunkIndex.neighbours`.
    """
    s = chunk_embed(queries, index.keys.shape[1]) @ index.keys.T
    if exclude is not None:
        near = np.abs(np.arange(len(index))[None] - np.asarray(exclude)[:, None]) <= 1
        s = np.where(near, -np.inf, s)
    k = min(k, s.shape[1])
    part = np.argpartition(-s, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(s, part, axis=1), axis=1, kind="stable")
    ids = np.take_along_axis(part, order, axis=1)
    return ids, np.take_along_axis(s, ids, axis=1)


# ------------------------------------------------------------------------------ RAG


def rag_inputs(neighbours: IntArray | None, x: IntArray, t: IntArray) -> tuple[IntArray, IntArray]:
    """Generator input ``[z][x][t]`` and targets that score only the ``t`` tokens.

    ``neighbours`` is ``(n, 2C)`` (one neighbour per row) or ``None`` for the
    no-retrieval baseline ``[x][t]``. Targets are ``-1`` (ignored) except where the next
    token belongs to ``t``.

    Parameters
    ----------
    neighbours : ndarray or None
        Token ids of the retrieved text ``z``.
    x : ndarray
        Prompt token ids, one row per example.
    t : ndarray
        Token ids to generate, one row per example.

    Returns
    -------
    tuple of numpy.ndarray
        ``inputs`` and ``targets``, of the same shape; the targets are the inputs shifted
        by one token.

    Examples
    --------
    >>> inp, tgt = rag_inputs(None, np.array([[1, 2]]), np.array([[3, 4]]))
    >>> inp.tolist(), tgt.tolist()
    ([[1, 2, 3]], [[-1, 3, 4]])
    """
    parts = [x, t] if neighbours is None else [neighbours, x, t]
    seq = np.concatenate(parts, axis=1)
    targets = np.full((len(seq), seq.shape[1] - 1), -1, dtype=np.int64)
    targets[:, -t.shape[1] :] = t
    out: IntArray = seq[:, :-1]
    return out, targets


def train_masked_lm(
    inputs: IntArray,
    targets: IntArray,
    vocab: int,
    steps: int,
    *,
    d_model: int = 32,
    n_layers: int = 2,
    n_heads: int = 4,
    batch: int = 32,
    lr: float = 3e-3,
    seed: int = 0,
    model: neural.TinyGPT | None = None,
) -> neural.TinyGPT:
    """Train a :class:`~generativeaikit.neural.TinyGPT` on fixed rows; ``-1`` targets are ignored.

    Pass ``model`` to fine-tune it in place instead of starting from a fresh one (the
    architecture arguments are then ignored).

    Parameters
    ----------
    inputs : ndarray
        Token ids, shape ``(n, T)``.
    targets : ndarray
        Next-token ids, shape ``(n, T)``.
    vocab : int
        Vocabulary size.
    steps : int
        Optimisation steps, with AdamW and a cosine schedule.
    d_model : int, default 32
        Model width.
    n_layers : int, default 2
        Transformer blocks.
    n_heads : int, default 4
        Attention heads.
    batch : int, default 32
        Rows per step.
    lr : float, default 3e-3
        Peak learning rate.
    seed : int, default 0
        Seed of the initial weights and of the batches.
    model : TinyGPT, optional
        The model to fine-tune. Default: a new one with context ``T``.

    Returns
    -------
    TinyGPT
        The trained model, in eval mode.
    """
    if model is None:
        model = neural.TinyGPT(vocab, d_model, n_layers, n_heads, inputs.shape[1], seed=seed)
    model.train()
    n = len(inputs)

    def loss(m: neural.Module, b: IntArray) -> Tensor:
        return neural.cross_entropy(model(inputs[b]), targets[b], ignore_index=-1)

    neural.train(
        model,
        lambda rng: rng.integers(n, size=batch),
        loss,
        neural.AdamW(model.parameters(), lr=lr),
        steps=steps,
        seed=seed,
        log_every=max(steps, 1),
        schedule=lambda s: neural.cosine(s, lr, steps, warmup=min(50, steps // 10)),
    )
    model.eval()
    return model


def target_logprobs(
    model: neural.TinyGPT, inputs: IntArray, targets: IntArray, chunk: int = 256
) -> FloatArray:
    """``(n, C)`` log-probabilities of the non-ignored targets of each row, in order.

    Parameters
    ----------
    model : TinyGPT
        The language model.
    inputs : ndarray
        Token ids, shape ``(n, T)``.
    targets : ndarray
        Next-token ids, shape ``(n, T)``, ``-1`` where ignored; every row must keep the
        same number ``C`` of targets.
    chunk : int, default 256
        Rows evaluated at a time; it bounds the memory and does not change the result.

    Returns
    -------
    ndarray
        Log-probabilities in nats.
    """
    out = []
    with neural.no_grad():
        for lo in range(0, len(inputs), chunk):
            lp = neural.log_softmax(model(inputs[lo : lo + chunk]), axis=-1).data
            tg = targets[lo : lo + chunk]
            keep = tg >= 0
            picked = np.take_along_axis(lp, np.maximum(tg, 0)[..., None], -1)[..., 0]
            out.append(picked[keep].reshape(len(tg), -1))
    return np.concatenate(out)


def rag_marginal(logprobs: FloatArray, log_prior: FloatArray, mode: str = "sequence") -> FloatArray:
    """Log-likelihood of each target, marginalised over its ``k`` retrieved documents.

    ``logprobs`` is ``(n, k, C)``: :math:`\\log p(y_i \\mid x, z, y_{<i})` under each
    document ``z``; ``log_prior`` is ``(n, k)``: :math:`\\log p(z \\mid x)`.

    * ``"sequence"``: :math:`\\log \\sum_z p(z \\mid x) \\prod_i p(y_i \\mid x, z, y_{<i})`
    * ``"token"``: :math:`\\sum_i \\log \\sum_z p(z \\mid x) p(y_i \\mid x, z, y_{<i})`

    (Lewis et al. 2020, sec. 2.1). They coincide for one document.

    Parameters
    ----------
    logprobs : ndarray
        Token log-probabilities under each document, shape ``(n, k, C)``.
    log_prior : ndarray
        Log-probabilities of the documents, shape ``(n, k)``.
    mode : str, default "sequence"
        ``"sequence"`` or ``"token"``.

    Returns
    -------
    ndarray
        Log-likelihoods in nats, shape ``(n,)``.

    Examples
    --------
    >>> lp = np.log(np.array([[[1.0, 1e-9], [1e-9, 1.0]]]))
    >>> prior = np.log(np.array([[0.5, 0.5]]))
    >>> rag_marginal(lp, prior, "sequence").round(2), rag_marginal(lp, prior, "token").round(2)
    (array([-20.72]), array([-1.39]))
    """
    if mode == "sequence":
        a = log_prior + logprobs.sum(-1)
        m = a.max(-1, keepdims=True)
        out: FloatArray = (m + np.log(np.exp(a - m).sum(-1, keepdims=True)))[:, 0]
        return out
    if mode == "token":
        a = log_prior[..., None] + logprobs
        m = a.max(1, keepdims=True)
        tok: FloatArray = (m + np.log(np.exp(a - m).sum(1, keepdims=True)))[:, 0].sum(-1)
        return tok
    raise ValueError(f"mode must be 'sequence' or 'token', not {mode!r}")


# ---------------------------------------------------------------------------- RETRO


class ChunkedCrossAttention(neural.Module):
    """RETRO's chunked cross-attention, single-headed, with a learned null memory slot.

    The tokens of chunk ``u`` attend to the encoded neighbours of chunk ``u - 1``, so a
    token never sees a neighbour retrieved with tokens after it; chunk 0 (and any chunk
    without neighbours) attends only to the null slot.

    Parameters
    ----------
    d_model : int
        Width of the tokens and of the memory.
    chunk : int
        Tokens per chunk.
    seed : int, default 0
        Seed of the initial weights.
    """

    def __init__(self, d_model: int, chunk: int, seed: int = 0) -> None:
        super().__init__()
        self.chunk = chunk
        self.ln = neural.LayerNorm(d_model)
        self.q = neural.Linear(d_model, d_model, bias=False, rng=seed)
        self.k = neural.Linear(d_model, d_model, bias=False, rng=seed + 1)
        self.v = neural.Linear(d_model, d_model, bias=False, rng=seed + 2)
        self.o = neural.Linear(d_model, d_model, bias=False, rng=seed + 3)
        self.null = Tensor(as_rng(seed).normal(0, 0.02, (1, 1, 1, d_model)), requires_grad=True)

    def forward(self, x: Tensor, memory: Tensor | None) -> Tensor:
        """``x`` is ``(B, T, d)``, ``memory`` ``(B, U, M, d)`` per chunk (or ``None``).

        Parameters
        ----------
        x : Tensor
            Decoder states; ``T`` is a multiple of ``chunk``.
        memory : Tensor or None
            ``M`` encoded neighbour tokens for each of the ``U`` chunks; ``None`` leaves only
            the null slot.

        Returns
        -------
        Tensor
            The attention output, the shape of ``x``.
        """
        b, t, d = x.shape
        u = t // self.chunk
        q = neural.reshape(self.q(self.ln(x)), (b, u, self.chunk, d))
        null = self.null * np.ones((b, u, 1, d))
        if memory is None:
            mem, mask = null, None
        else:
            m = memory.shape[2]
            shifted = neural.concat([neural.Tensor(np.zeros((b, 1, m, d))), memory[:, :-1]], axis=1)
            mem = neural.concat([null, shifted], axis=2)
            mask = np.zeros((1, u, 1, m + 1), dtype=bool)
            mask[:, 0, :, 1:] = True
        out = neural.scaled_dot_product_attention(q, self.k(mem), self.v(mem), mask)
        y: Tensor = x + self.o(neural.reshape(out, (b, t, d)))
        return y


class RETRO(neural.Module):
    """A tiny retrieval-enhanced transformer.

    A causal decoder (:class:`~generativeaikit.neural.TransformerBlock`) with
    :class:`ChunkedCrossAttention` after the blocks in ``cca_layers``. Neighbours (``k``
    per chunk, ``2C`` tokens each) are embedded with the decoder's token table plus their
    own positions and passed through one residual MLP: the paper's bidirectional encoder,
    cut down. The output layer is tied to the token embedding.

    Parameters
    ----------
    vocab : int
        Vocabulary size.
    d_model : int, default 32
        Model width.
    n_layers : int, default 2
        Decoder blocks.
    n_heads : int, default 4
        Self-attention heads per block.
    context : int, default 64
        Longest sequence; a multiple of ``chunk``.
    chunk : int, default 16
        Tokens per chunk ``C``.
    cca_layers : tuple of int, optional
        Indices of the blocks followed by cross-attention. Default: ``(1,)``.
    seed : int, default 0
        Seed of the initial weights.
    """

    def __init__(
        self,
        vocab: int,
        d_model: int = 32,
        n_layers: int = 2,
        n_heads: int = 4,
        context: int = 64,
        chunk: int = 16,
        cca_layers: tuple[int, ...] = (1,),
        seed: int = 0,
    ) -> None:
        super().__init__()
        if context % chunk:
            raise ValueError("context must be a multiple of chunk")
        self.context, self.chunk, self.cca_layers = context, chunk, cca_layers
        self.tok = neural.Embedding(vocab, d_model, rng=seed)
        self.pos = neural.Embedding(context, d_model, rng=seed + 1)
        self.nbr_pos = neural.Embedding(2 * chunk, d_model, rng=seed + 2)
        self.enc_ln = neural.LayerNorm(d_model)
        self.encoder = neural.MLP([d_model, 2 * d_model, d_model], rng=seed + 3)
        self.blocks = [
            neural.TransformerBlock(d_model, n_heads, rng=seed + 10 + i) for i in range(n_layers)
        ]
        self.cca = [ChunkedCrossAttention(d_model, chunk, seed + 20 + i) for i in cca_layers]
        self.ln_f = neural.LayerNorm(d_model)

    def encode(self, neighbours: IntArray) -> Tensor:
        """``(B, U, k * 2C, d)`` neighbour encodings from ``(B, U, k, 2C)`` token ids.

        Parameters
        ----------
        neighbours : ndarray
            Token ids of ``k`` neighbours for each of the ``U`` chunks.

        Returns
        -------
        Tensor
            The memory that :class:`ChunkedCrossAttention` reads.
        """
        b, u, k, n = neighbours.shape
        h = self.tok(neighbours) + self.nbr_pos(np.arange(n))
        h = h + self.encoder(self.enc_ln(h))
        return neural.reshape(h, (b, u, k * n, h.shape[-1]))

    def forward(self, ids: IntArray, neighbours: IntArray | None = None) -> Tensor:
        """``(B, T, V)`` logits; ``neighbours[:, u]`` were retrieved with chunk ``u``.

        Parameters
        ----------
        ids : ndarray
            Token ids, shape ``(B, T)``; ``T`` is a multiple of ``chunk``.
        neighbours : ndarray, optional
            Neighbour token ids, shape ``(B, U, k, 2C)``. Default: no retrieval.

        Returns
        -------
        Tensor
            Next-token logits.
        """
        t = ids.shape[1]
        if t % self.chunk:
            raise ValueError("sequence length must be a multiple of chunk")
        memory = None if neighbours is None else self.encode(neighbours)
        x = self.tok(ids) + self.pos(np.arange(t))
        for i, block in enumerate(self.blocks):
            x = block(x, None, None)
            if i in self.cca_layers:
                x = self.cca[self.cca_layers.index(i)](x, memory)
        x = self.ln_f(x)
        return neural.matmul(x, neural.transpose(self.tok.weight))
