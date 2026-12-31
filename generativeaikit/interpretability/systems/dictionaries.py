"""Sparse dictionaries on activations: sparse autoencoders, transcoders and attribution graphs.

A sparse autoencoder (Cunningham et al. 2023; Bricken et al. 2023) rewrites an
activation ``x`` as a sparse, non-negative combination of many learned directions,
``x ~ relu(x W_enc + b_enc) W_dec + b_dec``, with an L1 penalty on the codes; on a model
in superposition it recovers the hidden features. A transcoder (Dunefsky et al. 2024)
has the same form but predicts an MLP's *output* from its input, so it can replace the
MLP. With every MLP replaced, the attention patterns and norm scales frozen, and the
leftover error kept as a constant, the model is linear in its feature activations: the
attribution graph (Ameisen et al. 2025) is then the exact direct effect of every node on
every later one.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.interpretability.core.base import (
    AttributionGraph,
    DictionaryStats,
    FloatArray,
    IntArray,
)
from generativeaikit.interpretability.systems.hooks import run_with_cache
from generativeaikit.interpretability.systems.transformer import HookedTransformer, head_weights

__all__ = [
    "SparseDictionary",
    "attribution_graph",
    "dictionary_stats",
    "graph_influence",
    "max_cosine",
    "train_dictionary",
]


class SparseDictionary(nn.Module):
    """``y ~ relu(x W_enc + b_enc) W_dec + b_dec`` with unit-norm decoder rows.

    A sparse autoencoder when trained with ``y = x``, a transcoder when ``y`` is an MLP's
    output and ``x`` its input. The decoder rows are normalized inside the forward pass,
    so the L1 penalty cannot be dodged by shrinking codes and growing directions.

    Parameters
    ----------
    d_in : int
        Size of the input activations.
    n_latents : int
        Number of dictionary directions; more than ``d_out`` for an overcomplete one.
    d_out : int, optional
        Size of the reconstructed activations; ``d_in`` by default.
    seed : int, default 0
        Seed of the initial weights.

    Examples
    --------
    >>> import numpy as np
    >>> sae = SparseDictionary(4, 8, seed=0)
    >>> sae(nn.Tensor(np.ones((2, 4)))).shape, sae.decoder().shape
    ((2, 4), (8, 4))
    """

    def __init__(self, d_in: int, n_latents: int, d_out: int | None = None, seed: int = 0):
        super().__init__()
        _validation.integer(d_in, "d_in", minimum=1)
        _validation.integer(n_latents, "n_latents", minimum=1)
        d_out = d_in if d_out is None else d_out
        rng = np.random.default_rng(seed)
        W = rng.normal(size=(n_latents, d_out))
        W /= np.linalg.norm(W, axis=1, keepdims=True)
        self.W_dec = nn.Tensor(W, requires_grad=True)
        self.W_enc = nn.Tensor(
            W.T.copy()
            if d_out == d_in
            else rng.normal(0.0, 1.0 / np.sqrt(d_in), (d_in, n_latents)),
            requires_grad=True,
        )
        self.b_enc = nn.Tensor(np.zeros(n_latents), requires_grad=True)
        self.b_dec = nn.Tensor(np.zeros(d_out), requires_grad=True)

    def encode(self, x: nn.Tensor) -> nn.Tensor:
        """The non-negative codes ``relu(x W_enc + b_enc)``.

        Parameters
        ----------
        x : Tensor
            ``(n, d_in)`` activations.

        Returns
        -------
        Tensor
            ``(n, n_latents)`` codes.
        """
        return nn.relu(x @ self.W_enc + self.b_enc)

    def _unit(self) -> nn.Tensor:
        norm = ((self.W_dec * self.W_dec).sum(axis=1, keepdims=True) + 1e-12) ** 0.5
        return self.W_dec / norm

    def decode(self, codes: nn.Tensor) -> nn.Tensor:
        """The reconstruction ``codes @ unit(W_dec) + b_dec``.

        Parameters
        ----------
        codes : Tensor
            ``(n, n_latents)`` codes.

        Returns
        -------
        Tensor
            ``(n, d_out)`` activations.
        """
        return codes @ self._unit() + self.b_dec

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """Encode ``x``, then decode it.

        Parameters
        ----------
        x : Tensor
            ``(n, d_in)`` activations.

        Returns
        -------
        Tensor
            ``(n, d_out)`` reconstruction.
        """
        return self.decode(self.encode(x))

    def decoder(self) -> FloatArray:
        """The decoder directions, normalized to unit length.

        Returns
        -------
        numpy.ndarray
            ``(n_latents, d_out)`` directions, one per row.
        """
        out: FloatArray = self._unit().data
        return out


def train_dictionary(
    inputs: FloatArray,
    targets: FloatArray | None = None,
    n_latents: int = 32,
    l1: float = 1e-2,
    steps: int = 1000,
    batch: int = 256,
    lr: float = 3e-3,
    seed: int = 0,
) -> SparseDictionary:
    """Train a sparse dictionary on cached activations with an L1 penalty on the codes.

    The loss is ``|y - y'|^2 + l1 * |codes|_1``, summed over dimensions and latents and
    averaged over the batch, minimized with Adam.

    Parameters
    ----------
    inputs : numpy.ndarray
        ``(n, d_in)`` activations to encode.
    targets : numpy.ndarray, optional
        ``(n, d_out)`` activations to reconstruct: ``inputs`` for an SAE (the default), the MLP
        outputs for a transcoder.
    n_latents : int, default 32
        Number of dictionary directions.
    l1 : float, default 0.01
        Sparsity penalty; larger values give fewer active latents.
    steps : int, default 1000
        Optimizer steps.
    batch : int, default 256
        Rows per step, drawn with replacement.
    lr : float, default 0.003
        Learning rate.
    seed : int, default 0
        Seed of the initial weights and the batches.

    Returns
    -------
    SparseDictionary
        The trained dictionary.

    Raises
    ------
    ValueError
        If ``inputs`` and ``targets`` differ in length.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.eye(3)[np.random.default_rng(0).integers(0, 3, 200)]
    >>> sae = train_dictionary(x, n_latents=3, l1=1e-3, steps=300, lr=1e-2)
    >>> bool(dictionary_stats(sae, x).explained_variance > 0.9)
    True
    """
    x = _validation.array(np.asarray(inputs, dtype=float), "inputs", ndim=2)
    y = (
        x
        if targets is None
        else _validation.array(np.asarray(targets, dtype=float), "targets", ndim=2)
    )
    if len(y) != len(x):
        raise ValueError(f"{len(x)} inputs but {len(y)} targets")
    _validation.integer(steps, "steps", minimum=1)
    model = SparseDictionary(x.shape[1], n_latents, y.shape[1], seed=seed)
    with nn.no_grad():
        model.b_dec.data = y.mean(axis=0)
    opt = nn.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        idx = rng.integers(0, len(x), min(batch, len(x)))
        codes = model.encode(nn.Tensor(x[idx]))
        err = model.decode(codes) - nn.Tensor(y[idx])
        loss = (err * err).sum(axis=1).mean() + l1 * codes.sum(axis=1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def dictionary_stats(
    model: SparseDictionary, inputs: FloatArray, targets: FloatArray | None = None
) -> DictionaryStats:
    """Reconstruction error, sparsity and dead latents of ``model`` on the data.

    Parameters
    ----------
    model : SparseDictionary
        The dictionary to evaluate.
    inputs : numpy.ndarray
        ``(n, d_in)`` activations to encode.
    targets : numpy.ndarray, optional
        ``(n, d_out)`` activations to reconstruct; ``inputs`` by default.

    Returns
    -------
    DictionaryStats
        Averages over the ``n`` rows.
    """
    x = np.asarray(inputs, dtype=float)
    y = x if targets is None else np.asarray(targets, dtype=float)
    with nn.no_grad():
        codes = model.encode(nn.Tensor(x))
        recon = model.decode(codes).data
    mse = float(np.mean((recon - y) ** 2))
    active = codes.data > 0
    return DictionaryStats(
        mse=mse,
        l0=float(active.sum(axis=1).mean()),
        explained_variance=1.0 - mse / float(np.mean((y - y.mean(axis=0)) ** 2)),
        dead_fraction=float((~active.any(axis=0)).mean()),
    )


def max_cosine(learned: FloatArray, true: FloatArray) -> FloatArray:
    """For each true direction, its best cosine similarity with a learned one.

    Parameters
    ----------
    learned : numpy.ndarray
        ``(k, d)`` learned directions, of any length.
    true : numpy.ndarray
        ``(n_true, d)`` directions to recover, of any length.

    Returns
    -------
    numpy.ndarray
        ``(n_true,)`` similarities; 1 means the direction was found.

    Examples
    --------
    >>> import numpy as np
    >>> max_cosine(np.eye(2), np.array([[1.0, 0.0], [1.0, 1.0]])).round(3).tolist()
    [1.0, 0.707]
    """
    a = np.asarray(learned, dtype=float)
    b = np.asarray(true, dtype=float)
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    out: FloatArray = (b @ a.T).max(axis=1)
    return out


def _frozen_norm(x: nn.Tensor, norm: nn.LayerNorm | None, sigma: FloatArray) -> nn.Tensor:
    """A layer norm with its scale fixed from the real run, hence linear in ``x``."""
    if norm is None:
        return x
    centred = x - x.mean(axis=-1, keepdims=True)
    return centred * nn.Tensor(norm.gain.data / sigma) + nn.Tensor(norm.bias.data)


def _sigma(x: FloatArray, norm: nn.LayerNorm | None) -> FloatArray:
    eps = 0.0 if norm is None else norm.eps
    out: FloatArray = np.sqrt(x.var(axis=-1, keepdims=True) + eps)
    return out


def attribution_graph(
    model: HookedTransformer,
    transcoders: list[SparseDictionary],
    ids: IntArray,
    target: int,
    threshold: float = 0.0,
) -> AttributionGraph:
    """The attribution graph of the ``target`` logit at the last position of one prompt.

    Every MLP is replaced by its transcoder plus a constant error (the MLP output minus
    the transcoder's), attention patterns and norm scales are frozen at their values on
    ``ids``, and each active feature's activation becomes a leaf. The replacement then
    reproduces the model exactly, and every feature pre-activation and the logit are
    linear in the leaves (token embeddings, features, errors), so the edge weights
    ``grad * value`` add up to each node's value minus its all-leaves-zero baseline.

    Parameters
    ----------
    model : HookedTransformer
        A model with an MLP in every block.
    transcoders : list of SparseDictionary
        One per block, from ``hook_mlp_in`` to ``hook_mlp_out``.
    ids : numpy.ndarray of int
        ``(1, T)`` tokens of the prompt.
    target : int
        The output whose logit is explained.
    threshold : float, default 0.0
        Features with activations at or below it are dropped (their leaves stay zero, which is
        exact because their activation is zero when the threshold is 0).

    Returns
    -------
    AttributionGraph
        The nodes and the direct effects between them.

    Raises
    ------
    ValueError
        If ``ids`` holds several prompts, or there is not one transcoder and one MLP per block.
    """
    _validation.array(ids, "ids", ndim=2, kind="iu")
    if ids.shape[0] != 1:
        raise ValueError("an attribution graph is for one prompt")
    if len(transcoders) != model.n_layers or any(b.mlp is None for b in model.blocks):
        raise ValueError("need one transcoder per block and an MLP in every block")
    L, T = model.n_layers, ids.shape[1]
    names = ["hook_embed", "hook_pos"]
    for i in range(L):
        names += [
            f"blocks.{i}.hook_resid_pre",
            f"blocks.{i}.hook_resid_mid",
            f"blocks.{i}.hook_mlp_in",
            f"blocks.{i}.hook_mlp_out",
            f"blocks.{i}.attn.hook_pattern",
        ]
    names.append(f"blocks.{L - 1}.hook_resid_post")
    with nn.no_grad():
        _, cache = run_with_cache(model, ids, names=names)
        codes, errors = [], []
        for i, tc in enumerate(transcoders):
            c = tc.encode(nn.Tensor(cache[f"blocks.{i}.hook_mlp_in"]))
            codes.append(c.data[0])
            errors.append(cache[f"blocks.{i}.hook_mlp_out"][0] - tc.decode(c).data[0])
    active = [np.argwhere(c > threshold) for c in codes]  # (k, 2) rows of (t, j)
    labels: list[str] = [f"emb@{t}" for t in range(T)]
    kinds: list[str] = ["input"] * T
    acts: list[float] = [0.0] * T
    for i in range(L):
        for t, j in active[i].tolist():
            labels.append(f"L{i}F{j}@{t}")
            kinds.append("feature")
            acts.append(float(codes[i][t, j]))
        for t in range(T):
            labels.append(f"err L{i}@{t}")
            kinds.append("error")
            acts.append(0.0)
    labels.append("logit")
    kinds.append("output")
    N = len(labels)

    def run(
        scale: float,
    ) -> tuple[nn.Tensor, list[nn.Tensor], list[nn.Tensor], list[nn.Tensor], nn.Tensor]:
        """The replacement forward with every leaf multiplied by ``scale``: the leaves
        (embeddings, features, errors), the feature pre-activations and the logit."""
        emb = nn.Tensor(scale * cache["hook_embed"][0], requires_grad=True)
        x = emb + nn.Tensor(cache["hook_pos"].reshape(T, -1))
        feats, errs, pres = [], [], []
        for i, (block, tc) in enumerate(zip(model.blocks, transcoders, strict=True)):
            sigma = _sigma(cache[f"blocks.{i}.hook_resid_pre"][0], block.ln1)
            h = _frozen_norm(x, block.ln1, sigma)
            pattern = cache[f"blocks.{i}.attn.hook_pattern"][0]
            _, _, Wv, Wo = head_weights(block.attn)
            for head in range(model.n_heads):
                v = h @ nn.Tensor(Wv[head])
                x = x + nn.Tensor(pattern[head]) @ v @ nn.Tensor(Wo[head])
            sigma = _sigma(cache[f"blocks.{i}.hook_resid_mid"][0], block.ln2)
            m = _frozen_norm(x, block.ln2, sigma)
            pres.append(m @ nn.Tensor(tc.W_enc.data) + nn.Tensor(tc.b_enc.data))
            leaf = np.zeros_like(codes[i])
            t_idx, j_idx = active[i][:, 0], active[i][:, 1]
            leaf[t_idx, j_idx] = scale * codes[i][t_idx, j_idx]
            f = nn.Tensor(leaf, requires_grad=True)
            e = nn.Tensor(scale * errors[i], requires_grad=True)
            feats.append(f)
            errs.append(e)
            x = x + f @ nn.Tensor(tc.decoder()) + nn.Tensor(tc.b_dec.data) + e
        final = cache[f"blocks.{L - 1}.hook_resid_post"][0]
        h = _frozen_norm(x, model.ln_f, _sigma(final, model.ln_f))
        logit = (h @ nn.Tensor(model.unembed.weight.data[:, [target]]))[T - 1, 0]
        return emb, feats, errs, pres, logit

    def edges(emb: nn.Tensor, feats: list[nn.Tensor], errs: list[nn.Tensor]) -> FloatArray:
        """Edge weights ``grad * value`` from every node, in label order."""
        g = _grad(emb)
        row = [float((g[t] * emb.data[t]).sum()) for t in range(T)]
        for i in range(L):
            g = _grad(feats[i])
            row += [float(g[t, j] * feats[i].data[t, j]) for t, j in active[i]]
            g = _grad(errs[i])
            row += [float((g[t] * errs[i].data[t]).sum()) for t in range(T)]
        return np.array(row + [0.0])

    # (row in the graph, layer or None for the logit, position, latent)
    nodes: list[tuple[int, int | None, int, int]] = []
    k = T
    for i in range(L):
        for t, j in active[i].tolist():
            nodes.append((k, i, t, j))
            k += 1
        k += T
    nodes.append((N - 1, None, T - 1, target))

    def pick(
        pres: list[nn.Tensor], logit: nn.Tensor, layer: int | None, t: int, j: int
    ) -> nn.Tensor:
        return logit if layer is None else pres[layer][t, j]

    adjacency = np.zeros((N, N))
    values, baseline = np.zeros(N), np.zeros(N)
    with nn.no_grad():
        _, _, _, pres0, logit0 = run(0.0)
    for row, layer, t, j in nodes:
        emb, feats, errs, pres, logit = run(1.0)
        node = pick(pres, logit, layer, t, j)
        node.backward()
        adjacency[row] = edges(emb, feats, errs)
        values[row] = float(node.data)
        baseline[row] = float(pick(pres0, logit0, layer, t, j).data)
    return AttributionGraph(
        labels=tuple(labels),
        kinds=tuple(kinds),
        activations=np.array(acts),
        adjacency=adjacency,
        values=values,
        baseline=baseline,
    )


def _grad(t: nn.Tensor) -> FloatArray:
    return np.zeros_like(t.data) if t.grad is None else t.grad


def graph_influence(graph: AttributionGraph) -> FloatArray:
    """Each node's total (direct and indirect) influence on the logit.

    The absolute adjacency is normalized so each row sums to 1, and the influence is the
    logit row of ``(I - A)^{-1} - I``, the sum over all paths of the products of edge
    weights (Ameisen et al. 2025).

    Parameters
    ----------
    graph : AttributionGraph
        A graph from :func:`attribution_graph`.

    Returns
    -------
    numpy.ndarray
        ``(N,)`` non-negative influences, one per node.

    Examples
    --------
    >>> import numpy as np
    >>> A = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 3.0, 0.0]])
    >>> g = AttributionGraph(("a", "b", "logit"), ("input", "feature", "output"),
    ...                      np.zeros(3), A, np.zeros(3), np.zeros(3))
    >>> graph_influence(g).tolist()
    [1.0, 0.75, 0.0]
    """
    A = np.abs(graph.adjacency)
    total = A.sum(axis=1, keepdims=True)
    A = A / np.where(total > 0, total, 1.0)
    out: FloatArray = (np.linalg.inv(np.eye(len(A)) - A) - np.eye(len(A)))[-1]
    return out
