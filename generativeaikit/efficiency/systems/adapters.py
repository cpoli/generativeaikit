"""Adapters and prefix tuning: a frozen model steered by a few new parameters."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.efficiency.utils.lm import copy_model
from generativeaikit.efficiency.utils.modules import _walk, get_submodule, set_submodule

__all__ = ["AdapterLinear", "PrefixAttention", "apply_adapters", "apply_prefix"]

Array = npt.NDArray[Any]


def _generator(rng: Any) -> np.random.Generator:
    return rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)


class AdapterLinear(nn.Module):
    """A frozen linear layer followed by a trainable bottleneck with a skip connection.

    With ``h = x W + b`` from the frozen layer, the output is ``h + gelu(h D + c) U + e``.
    ``D`` (``out x m``) is Gaussian and ``U`` (``m x out``) starts at zero, so the adapted
    layer starts equal to the base layer. The ``2 m out + m + out`` adapter parameters are
    the only trainable ones.

    Parameters
    ----------
    base : generativeaikit.neural.Linear
        The pretrained layer; its parameters are frozen (``requires_grad = False``).
    bottleneck : int
        Width ``m`` of the adapter.
    rng : int or numpy.random.Generator
        Seed for ``D``.

    References
    ----------
    Houlsby et al., *Parameter-Efficient Transfer Learning for NLP*, ICML 2019.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> base = nn.Linear(6, 4, rng=0)
    >>> layer = ef.AdapterLinear(base, bottleneck=2, rng=1)
    >>> x = nn.Tensor(np.ones((3, 6)))
    >>> bool(np.allclose(layer(x).data, base(x).data)), sum(
    ...     p.size for p in ef.trainable_parameters(layer)
    ... )
    (True, 22)
    """

    def __init__(self, base: nn.Linear, bottleneck: int, rng: Any = 0) -> None:
        super().__init__()
        _validation.integer(bottleneck, "bottleneck", minimum=1)
        n_out = base.weight.shape[1]
        self.base = base
        for p in base.parameters():
            p.requires_grad = False
        g = _generator(rng)
        self.down = nn.Linear(n_out, bottleneck, rng=g)
        self.up = nn.Linear(bottleneck, n_out, rng=g)
        self.down.weight.data = g.normal(0.0, 1.0 / math.sqrt(n_out), (n_out, bottleneck))
        self.up.weight.data = np.zeros((bottleneck, n_out))

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """The base layer's output plus the adapter's correction.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(..., in)`` inputs.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(..., out)`` outputs.
        """
        h: nn.Tensor = self.base(x)
        out: nn.Tensor = h + self.up(nn.gelu(self.down(h)))
        return out


def apply_adapters(
    model: nn.Module, bottleneck: int, targets: Sequence[str] | None = None, seed: int = 0
) -> nn.Module:
    """A frozen copy of ``model`` with an adapter after each of the ``targets`` layers.

    Parameters
    ----------
    model : generativeaikit.neural.Module
        Pretrained model; it is not modified.
    bottleneck : int
        Width ``m`` of every adapter.
    targets : sequence of str, optional
        Dotted names of the linear layers that get an adapter. By default the last layer of
        every attention and MLP sublayer of a :class:`~generativeaikit.neural.TinyGPT`, which
        puts the adapters where Houlsby et al. did: on the sublayer's output, before it
        joins the residual stream.
    seed : int
        Seed for the adapters.

    Returns
    -------
    generativeaikit.neural.Module
        The adapted copy; train it on
        :func:`~generativeaikit.efficiency.systems.lora.trainable_parameters`.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> gpt = nn.TinyGPT(vocab=5, d_model=8, n_layers=1, n_heads=2, context=4, seed=0)
    >>> m = ef.apply_adapters(gpt, bottleneck=2)
    >>> sum(p.size for p in ef.trainable_parameters(m))  # 2 (2 * 2 * 8 + 2 + 8)
    84
    """
    work = copy_model(model)
    for p in work.parameters():
        p.requires_grad = False
    if targets is None:
        names = []
        for name, module in _walk(work, ""):
            if isinstance(module, nn.TransformerBlock):
                last = len(module.mlp.layers) - 1
                names += [f"{name}.attn.proj", f"{name}.mlp.layers.{last}"]
        if not names:
            raise ValueError("the model has no TransformerBlock; name the targets")
    else:
        names = list(targets)
    rng = np.random.default_rng(seed)
    for name in names:
        layer = get_submodule(work, name)
        if not isinstance(layer, nn.Linear):
            raise TypeError(f"{name!r} is a {type(layer).__name__}, not a Linear")
        set_submodule(work, name, AdapterLinear(layer, bottleneck, rng))
    return work


class PrefixAttention(nn.Module):
    """Frozen causal attention that also attends to ``length`` trained keys and values.

    The prefix sits before the first token in every sequence and is never masked. It takes
    no position of the context and has no token of its own: only keys and values exist.

    Parameters
    ----------
    base : generativeaikit.neural.CausalSelfAttention
        The pretrained layer; its parameters are frozen (``requires_grad = False``).
    length : int
        Number ``L`` of prefix positions, for ``2 L d_model`` trainable parameters.
    rng : int or numpy.random.Generator
        Seed of the initial prefix.
    std : float
        Standard deviation of the initial keys and values.

    References
    ----------
    Li and Liang, *Prefix-Tuning: Optimizing Continuous Prompts for Generation*, ACL 2021.
    The paper trains the prefix through an MLP that is dropped afterwards; here
    the keys and values are trained directly.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> layer = ef.PrefixAttention(nn.CausalSelfAttention(8, 2, rng=0), length=3)
    >>> layer(nn.Tensor(np.zeros((2, 5, 8)))).shape, layer.keys.shape
    ((2, 5, 8), (1, 2, 3, 4))
    """

    def __init__(
        self, base: nn.CausalSelfAttention, length: int, rng: Any = 0, std: float = 0.5
    ) -> None:
        super().__init__()
        _validation.integer(length, "length", minimum=1)
        _validation.positive(std, "std")
        self.base = base
        for p in base.parameters():
            p.requires_grad = False
        shape = (1, base.n_heads, length, base.d_model // base.n_heads)
        g = _generator(rng)
        self.keys = nn.Tensor(g.normal(0.0, std, shape), requires_grad=True)
        self.values = nn.Tensor(g.normal(0.0, std, shape), requires_grad=True)

    def forward(
        self,
        x: nn.Tensor,
        mask: npt.ArrayLike | None = None,
        kv_cache: nn.KVCache | None = None,
    ) -> nn.Tensor:
        """Attend over the prefix and the earlier tokens.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(batch, time, d_model)`` inputs.
        mask : array_like of bool, optional
            True where attention is blocked, broadcasting to
            ``(batch, heads, time, length + time)``.
        kv_cache : generativeaikit.neural.KVCache, optional
            Not supported; leave it out.

        Returns
        -------
        generativeaikit.neural.Tensor
            Same shape as ``x``.

        Raises
        ------
        ValueError
            A ``kv_cache`` was given.
        """
        if kv_cache is not None:
            raise ValueError("PrefixAttention does not support a kv_cache")
        rows = nn.Tensor(np.zeros((x.shape[0], 1, 1, 1)))
        cache = nn.KVCache()
        cache.update(self.keys + rows, self.values + rows)
        out: nn.Tensor = self.base(x, mask, cache)
        return out


def apply_prefix(model: nn.Module, length: int, seed: int = 0, std: float = 0.5) -> nn.Module:
    """A frozen copy of ``model`` whose attention layers each get a trainable prefix.

    Parameters
    ----------
    model : generativeaikit.neural.Module
        Pretrained model with :class:`~generativeaikit.neural.CausalSelfAttention` layers; it
        is not modified.
    length : int
        Prefix positions ``L`` in every layer.
    seed : int
        Seed of the initial prefixes.
    std : float
        Standard deviation of the initial keys and values.

    Returns
    -------
    generativeaikit.neural.Module
        The copy, with ``2 L d_model`` trainable parameters per attention layer; train it on
        :func:`~generativeaikit.efficiency.systems.lora.trainable_parameters`.

    Raises
    ------
    ValueError
        The model has no attention layer.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> gpt = nn.TinyGPT(vocab=5, d_model=8, n_layers=1, n_heads=2, context=4, seed=0)
    >>> sum(p.size for p in ef.trainable_parameters(ef.apply_prefix(gpt, length=3)))
    48
    """
    work = copy_model(model)
    for p in work.parameters():
        p.requires_grad = False
    found = [(n, m) for n, m in _walk(work, "") if isinstance(m, nn.CausalSelfAttention)]
    if not found:
        raise ValueError("the model has no CausalSelfAttention layer")
    rng = np.random.default_rng(seed)
    for name, layer in found:
        set_submodule(work, name, PrefixAttention(layer, length, rng, std))
    return work
