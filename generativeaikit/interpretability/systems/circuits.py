"""Reading circuits off the weights of an attention-only transformer (Elhage et al. 2021).

Without MLPs and norms, a head reads the residual stream through two low-rank matrices:
``W_QK = W_Q W_K^T`` decides where it attends and ``W_OV = W_V W_O`` what it moves. The
logits are then an exact sum over *paths* (the direct path, each head, and each chain of
heads across layers) once the attention patterns are fixed. Induction heads (Olsson et al.
2022) are the two-layer circuit that copies the token after an earlier copy of the current
one; they are found by their attention on repeated sequences and by K-composition with a
previous-token head below.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import neural as nn
from generativeaikit.interpretability.core.base import FloatArray, IntArray
from generativeaikit.interpretability.systems.hooks import run_with_cache
from generativeaikit.interpretability.systems.transformer import HookedTransformer, head_weights

__all__ = [
    "composition_score",
    "composition_scores",
    "copying_score",
    "induction_scores",
    "ov_circuit",
    "path_logits",
    "previous_token_scores",
    "qk_circuit",
]


def _attention_only(model: HookedTransformer) -> None:
    if model.ln_f is not None or any(b.mlp is not None for b in model.blocks):
        raise ValueError("circuit analysis needs an attention-only model without norms")


def qk_circuit(model: HookedTransformer, layer: int, head: int) -> FloatArray:
    """Token-to-token attention scores ``W_E W_Q W_K^T W_E^T`` of one head.

    Positional embeddings and the ``1 / sqrt(d_head)`` factor are left out.

    Parameters
    ----------
    model : HookedTransformer
        The model. Its MLPs and norms are ignored, so the result is exact only without them.
    layer : int
        The head's block.
    head : int
        The head within the block.

    Returns
    -------
    numpy.ndarray
        ``(vocab, vocab)`` scores: the query token by row, the key token by column.
    """
    Wq, Wk, _, _ = head_weights(model.blocks[layer].attn)
    E = model.tok.weight.data
    out: FloatArray = E @ Wq[head] @ Wk[head].T @ E.T
    return out


def ov_circuit(model: HookedTransformer, layer: int, head: int) -> FloatArray:
    """What attending to a token does to the logits: ``W_E W_V W_O W_U`` of one head.

    Parameters
    ----------
    model : HookedTransformer
        The model. Its MLPs and norms are ignored, so the result is exact only without them.
    layer : int
        The head's block.
    head : int
        The head within the block.

    Returns
    -------
    numpy.ndarray
        ``(vocab, n_out)`` logit changes: the attended token by row, the output by column.
    """
    _, _, Wv, Wo = head_weights(model.blocks[layer].attn)
    E = model.tok.weight.data
    out: FloatArray = E @ Wv[head] @ Wo[head] @ model.unembed.weight.data
    return out


def copying_score(matrix: FloatArray) -> float:
    """``sum(eigenvalues) / sum(|eigenvalues|)``: near 1 for a head that copies tokens.

    Parameters
    ----------
    matrix : numpy.ndarray
        ``(vocab, vocab)`` OV circuit.

    Returns
    -------
    float
        From -1 to 1; positive when attending to a token raises its own logit on the whole.

    Examples
    --------
    >>> import numpy as np
    >>> copying_score(np.eye(3)), copying_score(-np.eye(3))
    (1.0, -1.0)
    """
    lam = np.linalg.eigvals(np.asarray(matrix, dtype=float))
    return float(np.real(lam.sum()) / np.abs(lam).sum())


def composition_score(first: FloatArray, second: FloatArray) -> float:
    """``||A B||_F / (||A||_F ||B||_F)``: how much of ``B`` reads what ``A`` writes.

    Parameters
    ----------
    first : numpy.ndarray
        ``(d, d)`` matrix ``A`` of the earlier head, acting on row vectors.
    second : numpy.ndarray
        ``(d, d)`` matrix ``B`` of the later head.

    Returns
    -------
    float
        From 0 (``B`` ignores what ``A`` writes) to 1.

    Examples
    --------
    >>> import numpy as np
    >>> a = np.diag([1.0, 0.0])
    >>> composition_score(a, a), composition_score(a, np.diag([0.0, 1.0]))
    (1.0, 0.0)
    """
    a, b = np.asarray(first, float), np.asarray(second, float)
    return float(np.linalg.norm(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def composition_scores(model: HookedTransformer, kind: str, earlier: int = 0) -> FloatArray:
    """Q-, K- or V-composition of every head of layer ``earlier`` into the next layer.

    Parameters
    ----------
    model : HookedTransformer
        The model. Its MLPs and norms are ignored, so the result is exact only without them.
    kind : {"q", "k", "v"}
        Which input of the later heads to test.
    earlier : int, default 0
        The earlier layer; it is compared with layer ``earlier + 1``.

    Returns
    -------
    numpy.ndarray
        ``(H, H)`` scores, ``[h_earlier, h_later]``. With row vectors, K-composition is
        ``score(W_OV^1, (W_QK^2)^T)``, Q-composition ``score(W_OV^1, W_QK^2)`` and V-composition
        ``score(W_OV^1, W_OV^2)``.

    Raises
    ------
    ValueError
        If ``kind`` is unknown.
    """
    if kind not in ("q", "k", "v"):
        raise ValueError(f"kind must be 'q', 'k' or 'v', got {kind!r}")
    _, _, Wv1, Wo1 = head_weights(model.blocks[earlier].attn)
    Wq2, Wk2, Wv2, Wo2 = head_weights(model.blocks[earlier + 1].attn)
    H = len(Wv1)
    out = np.empty((H, len(Wq2)))
    for i in range(H):
        ov1 = Wv1[i] @ Wo1[i]
        for j in range(len(Wq2)):
            qk2 = Wq2[j] @ Wk2[j].T
            second = {"q": qk2, "k": qk2.T, "v": Wv2[j] @ Wo2[j]}[kind]
            out[i, j] = composition_score(ov1, second)
    return out


def path_logits(model: HookedTransformer, ids: IntArray) -> dict[str, FloatArray]:
    """The logits of an attention-only model split exactly into paths.

    The attention patterns are taken from the actual run and held fixed, so each path is
    linear: ``"direct"`` is the embedding read by the unembedding, ``"L0H1"`` one head,
    ``"L0H1>L1H0"`` a virtual head through two layers. The values sum to the logits.

    Parameters
    ----------
    model : HookedTransformer
        An attention-only model without norms.
    ids : numpy.ndarray of int
        ``(B, T)`` tokens.

    Returns
    -------
    dict
        ``{path: logits}``, each array ``(B, T, n_out)``.

    Raises
    ------
    ValueError
        If the model has MLPs or norms.

    Examples
    --------
    >>> import numpy as np
    >>> m = HookedTransformer(5, 8, 2, 2, 4, seed=0, mlp=False, norm=False)
    >>> ids = np.array([[1, 2, 3]])
    >>> paths = path_logits(m, ids)
    >>> len(paths), bool(np.allclose(sum(paths.values()), m(ids).data))
    (9, True)
    """
    _attention_only(model)
    names = [f"blocks.{i}.attn.hook_pattern" for i in range(model.n_layers)]
    with nn.no_grad():
        _, cache = run_with_cache(model, ids, names=names)
    x0 = model.tok.weight.data[ids] + model.pos.weight.data[: ids.shape[1]]
    terms: dict[str, FloatArray] = {"direct": x0}
    for layer, block in enumerate(model.blocks):
        pattern = cache[names[layer]]
        _, _, Wv, Wo = head_weights(block.attn)
        new: dict[str, FloatArray] = {}
        for head in range(model.n_heads):
            ov = Wv[head] @ Wo[head]
            for path, x in terms.items():
                label = f"L{layer}H{head}" if path == "direct" else f"{path}>L{layer}H{head}"
                new[label] = pattern[:, head] @ x @ ov
        terms.update(new)
    W_U = model.unembed.weight.data
    return {path: x @ W_U for path, x in terms.items()}


def previous_token_scores(pattern: FloatArray) -> FloatArray:
    """Mean attention of each head from a position to the one before it.

    Parameters
    ----------
    pattern : numpy.ndarray
        ``(B, H, T, T)`` attention, a cached ``hook_pattern``.

    Returns
    -------
    numpy.ndarray
        ``(H,)`` scores in ``[0, 1]``.
    """
    p = np.asarray(pattern)
    T = p.shape[-1]
    out: FloatArray = p[:, :, np.arange(1, T), np.arange(T - 1)].mean(axis=(0, 2))
    return out


def induction_scores(pattern: FloatArray, half: int) -> FloatArray:
    """Mean attention of each head to the token that followed the earlier copy.

    Measured on sequences repeated after ``half`` tokens, such as those of
    :func:`~generativeaikit.interpretability.repeated_tokens`.

    Parameters
    ----------
    pattern : numpy.ndarray
        ``(B, H, T, T)`` attention, a cached ``hook_pattern``.
    half : int
        Length of the repeated block.

    Returns
    -------
    numpy.ndarray
        ``(H,)`` scores in ``[0, 1]``; an induction head is near 1.

    Examples
    --------
    >>> import numpy as np
    >>> p = np.zeros((1, 1, 4, 4))
    >>> p[0, 0, [2, 3], [1, 2]] = 1.0
    >>> induction_scores(p, 2).tolist()
    [1.0]
    """
    p = np.asarray(pattern)
    q = np.arange(half, p.shape[-1])
    out: FloatArray = p[:, :, q, q - half + 1].mean(axis=(0, 2))
    return out
