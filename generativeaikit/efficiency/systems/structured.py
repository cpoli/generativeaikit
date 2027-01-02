"""Structured pruning: removing whole heads, neurons and layers, so the model really shrinks."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.efficiency.utils.lm import copy_model

__all__ = ["PrunedAttention", "head_importance", "keep_layers", "prune_heads", "prune_neurons"]

Array = npt.NDArray[Any]


class PrunedAttention(nn.CausalSelfAttention):
    """Self-attention that keeps only some heads of another attention layer.

    The kept heads' columns of the query-key-value projection and rows of the output
    projection are copied into smaller matrices, so the layer has fewer parameters and does
    less work. Its output equals that of the full layer with the other heads' outputs set to
    zero.

    Parameters
    ----------
    attention : ~generativeaikit.neural.CausalSelfAttention
        The layer to take the heads from; it is not modified.
    heads : sequence of int
        Distinct indices of the heads to keep, at least one.

    References
    ----------
    Michel, Levy and Neubig, *Are Sixteen Heads Really Better than One?*, NeurIPS 2019.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> full = nn.CausalSelfAttention(8, 4, rng=0)
    >>> small = ef.PrunedAttention(full, [0, 2])
    >>> small(nn.Tensor(np.zeros((1, 5, 8)))).shape
    (1, 5, 8)
    >>> full.num_parameters(), small.num_parameters()
    (288, 148)
    """

    def __init__(self, attention: nn.CausalSelfAttention, heads: Sequence[int]) -> None:
        H, D = attention.n_heads, attention.d_model
        keep = np.unique(np.asarray(heads, dtype=np.int64))
        if keep.size == 0 or keep.size != len(heads) or keep[0] < 0 or keep[-1] >= H:
            raise ValueError(f"heads must be distinct indices in [0, {H}), at least one")
        bias = attention.qkv.bias is not None
        super().__init__(D, H, bias=bias, causal=attention.causal)
        self.head_dim = D // H
        self.n_heads = keep.size
        width = keep.size * self.head_dim
        # Column c of head h is h * head_dim + c, in each of the three blocks q, k and v.
        rows = (keep[:, None] * self.head_dim + np.arange(self.head_dim)).ravel()
        cols = (np.arange(3)[:, None] * D + rows).ravel()
        self.qkv = nn.Linear(D, 3 * width, bias=bias)
        self.proj = nn.Linear(width, D, bias=bias)
        self.qkv.weight.data[...] = attention.qkv.weight.data[:, cols]
        self.proj.weight.data[...] = attention.proj.weight.data[rows]
        if attention.qkv.bias is not None and self.qkv.bias is not None:
            self.qkv.bias.data[...] = attention.qkv.bias.data[cols]
        if attention.proj.bias is not None and self.proj.bias is not None:
            self.proj.bias.data[...] = attention.proj.bias.data

    def forward(
        self,
        x: nn.Tensor,
        mask: npt.ArrayLike | None = None,
        kv_cache: nn.KVCache | None = None,
    ) -> nn.Tensor:
        """Attend over ``x`` with the kept heads.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            Input, of shape ``(batch, time, d_model)``.
        mask : array_like of bool, optional
            True where attention is blocked, broadcasting to ``(batch, heads, time, source)``.
        kv_cache : ~generativeaikit.neural.KVCache, optional
            Keys and values of the earlier tokens, extended in place.

        Returns
        -------
        generativeaikit.neural.Tensor
            Same shape as `x`.
        """
        B, T, _ = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = (qkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3))
        offset = 0
        if kv_cache is not None:
            offset = kv_cache.length
            k, v = kv_cache.update(k, v)
        full: Array | None = None
        if self.causal:
            full = np.arange(offset + T)[None, :] > (offset + np.arange(T))[:, None]
        if mask is not None:
            m = np.asarray(mask, dtype=bool)
            full = m if full is None else full | m
        y = nn.scaled_dot_product_attention(q, k, v, full).transpose(0, 2, 1, 3)
        out: nn.Tensor = self.proj(y.reshape(B, T, self.n_heads * self.head_dim))
        return out


def head_importance(
    model: nn.TinyGPT, ids: npt.ArrayLike, batches: int = 8, batch: int = 32, seed: int = 0
) -> Array:
    r"""How much the loss reacts to switching each attention head off, to first order.

    Put a gate :math:`\xi_h = 1` on the output of every head. The importance is
    :math:`I_h = \mathbb E\,|\partial\mathcal L/\partial\xi_h|`, averaged over random batches;
    one backward pass gives it for all heads at once.

    Parameters
    ----------
    model : ~generativeaikit.neural.TinyGPT
        The model; its weights are not changed.
    ids : array_like of int
        1-D token ids to draw the batches from.
    batches : int
        Number of batches averaged.
    batch : int
        Windows of ``context`` tokens per batch.
    seed : int
        Seed of the windows.

    Returns
    -------
    numpy.ndarray
        Importances, of shape ``(layers, heads)``.

    References
    ----------
    Michel, Levy and Neubig, *Are Sixteen Heads Really Better than One?*, NeurIPS 2019.

    Examples
    --------
    >>> from generativeaikit import efficiency as ef
    >>> ef.head_importance(ef.load_gpt(), ef.corpus("val"), batches=1).shape
    (2, 4)
    """
    _validation.integer(batches, "batches", minimum=1)
    _validation.integer(batch, "batch", minimum=1)
    _validation.seed(seed)
    text = np.asarray(ids)
    probe = copy_model(model)
    T, H = probe.config.context, probe.config.n_heads
    rng = np.random.default_rng(seed)
    total = np.zeros((len(probe.blocks), H))
    for _ in range(batches):
        start = rng.integers(0, text.size - T, size=batch)[:, None] + np.arange(T)
        probe.zero_grad()
        probe.loss(text[start], text[start + 1]).backward()
        for layer, block in enumerate(probe.blocks):
            W = block.attn.proj.weight
            # Gate h scales the rows of W that read head h, so dL/dxi_h = sum(W * dL/dW) there.
            total[layer] += np.abs((W.data * W.grad).reshape(H, -1).sum(axis=1))
    return total / batches


def prune_heads(model: nn.TinyGPT, heads: Sequence[Sequence[int]]) -> nn.TinyGPT:
    """A copy of ``model`` that keeps only the given attention heads.

    Parameters
    ----------
    model : ~generativeaikit.neural.TinyGPT
        The model; it is not modified.
    heads : sequence of sequence of int
        For each layer, the heads to keep, at least one.

    Returns
    -------
    ~generativeaikit.neural.TinyGPT
        The smaller model, with a :class:`PrunedAttention` in every block.

    Examples
    --------
    >>> from generativeaikit import efficiency as ef
    >>> model = ef.load_gpt()
    >>> small = ef.prune_heads(model, [[0, 1], [2]])
    >>> [block.attn.n_heads for block in small.blocks]
    [2, 1]
    """
    if len(heads) != len(model.blocks):
        raise ValueError(f"heads needs {len(model.blocks)} layers, not {len(heads)}")
    small = copy_model(model)
    for block, keep in zip(small.blocks, heads, strict=True):
        block.attn = PrunedAttention(block.attn, keep)
    return small


def prune_neurons(model: nn.TinyGPT, fraction: float) -> nn.TinyGPT:
    """A copy of ``model`` without the hidden MLP neurons whose input weights are smallest.

    Li et al. rank the filters of a convolution by the sum of their absolute weights and
    delete the smallest, with the inputs of the next layer that read them. A hidden neuron is
    the same object in an MLP: a column of the first matrix and a row of the second.

    Parameters
    ----------
    model : ~generativeaikit.neural.TinyGPT
        The model; it is not modified.
    fraction : float
        Share of each layer's hidden neurons to delete, in ``[0, 1)``.

    Returns
    -------
    ~generativeaikit.neural.TinyGPT
        The smaller model.

    References
    ----------
    Li, Kadav, Durdanovic, Samet and Graf, *Pruning Filters for Efficient ConvNets*, ICLR 2017.

    Examples
    --------
    >>> from generativeaikit import efficiency as ef
    >>> small = ef.prune_neurons(ef.load_gpt(), 0.25)
    >>> small.blocks[0].mlp.layers[0].weight.shape
    (32, 96)
    """
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"fraction must be in [0, 1), not {fraction}")
    small = copy_model(model)
    for block in small.blocks:
        up, down = block.mlp.layers
        assert up.bias is not None and down.bias is not None
        norm = np.abs(up.weight.data).sum(axis=0)
        keep = np.sort(np.argsort(-norm, kind="stable")[: norm.size - int(fraction * norm.size)])
        mlp = nn.MLP([up.weight.shape[0], keep.size, down.weight.shape[1]], block.mlp.activation)
        mlp.layers[0].weight.data[...] = up.weight.data[:, keep]
        new_up, new_down = mlp.layers[0].bias, mlp.layers[1].bias
        assert new_up is not None and new_down is not None
        new_up.data[...] = up.bias.data[keep]
        mlp.layers[1].weight.data[...] = down.weight.data[keep]
        new_down.data[...] = down.bias.data
        block.mlp = mlp
    return small


def keep_layers(model: nn.TinyGPT, layers: Sequence[int]) -> nn.TinyGPT:
    """A shallower copy of ``model``, made of the given blocks.

    DistilBERT starts its student this way: every second layer of the teacher, with the
    teacher's embeddings and output layer.

    Parameters
    ----------
    model : ~generativeaikit.neural.TinyGPT
        The model; it is not modified.
    layers : sequence of int
        Indices of the blocks to keep, in order, at least one.

    Returns
    -------
    ~generativeaikit.neural.TinyGPT
        The shallower model.

    References
    ----------
    Sanh, Debut, Chaumond and Wolf, *DistilBERT, a distilled version of BERT: smaller, faster,
    cheaper and lighter*, 2019.

    Examples
    --------
    >>> from generativeaikit import efficiency as ef
    >>> student = ef.keep_layers(ef.load_gpt(), [0])
    >>> student.config.n_layers
    1
    """
    if len(layers) == 0 or not all(0 <= i < len(model.blocks) for i in layers):
        raise ValueError(f"layers must be indices in [0, {len(model.blocks)}), at least one")
    small = copy_model(model)
    small.blocks = [copy_model(model.blocks[i]) for i in layers]
    small.config = dataclasses.replace(model.config, n_layers=len(layers))
    return small
