"""LoRA and QLoRA: frozen (optionally NF4) weights plus a trainable low-rank update."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.efficiency.systems.quantization import nf4_quantize
from generativeaikit.efficiency.utils.lm import copy_model
from generativeaikit.efficiency.utils.modules import (
    _walk,
    get_submodule,
    linear_layers,
    set_submodule,
)

__all__ = ["LoRALinear", "apply_lora", "merge_lora", "trainable_parameters"]

Array = npt.NDArray[Any]


class LoRALinear(nn.Module):
    """``y = x W + b + (alpha / r) x A B`` with ``W, b`` frozen and ``A, B`` trained.

    ``A`` (``in x r``) is Gaussian with variance ``1 / in`` and ``B`` (``r x out``) starts
    at zero, so the adapted layer starts equal to the base layer and the update
    ``Delta W = (alpha / r) A B`` has rank at most ``r``.

    Parameters
    ----------
    base : generativeaikit.neural.Linear
        The pretrained layer; its parameters are frozen (``requires_grad = False``).
    rank : int
        Rank ``r`` of the update.
    alpha : float, optional
        Scale numerator; by default ``alpha = r``, so the scale is 1.
    rng : int or numpy.random.Generator
        Seed for ``A``.

    References
    ----------
    Hu, Shen, Wallis, Allen-Zhu, Li, Wang, Wang and Chen, *LoRA: Low-Rank Adaptation of
    Large Language Models*, ICLR 2022, Section 4.1.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> base = nn.Linear(6, 4, rng=0)
    >>> lora = ef.LoRALinear(base, rank=2, rng=1)
    >>> x = nn.Tensor(np.ones((3, 6)))
    >>> bool(np.allclose(lora(x).data, base(x).data)), lora.num_parameters() - base.num_parameters()
    (True, 20)
    """

    def __init__(
        self, base: nn.Linear, rank: int, alpha: float | None = None, rng: Any = 0
    ) -> None:
        super().__init__()
        _validation.integer(rank, "rank", minimum=1)
        n_in, n_out = base.weight.shape
        if rank > min(n_in, n_out):
            raise ValueError(f"rank {rank} exceeds min(in, out) = {min(n_in, n_out)}")
        self.base = base
        for p in base.parameters():
            p.requires_grad = False
        g = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        self.A = nn.Tensor(g.normal(0.0, 1.0 / math.sqrt(n_in), (n_in, rank)), requires_grad=True)
        self.B = nn.Tensor(np.zeros((rank, n_out)), requires_grad=True)
        self.rank = rank
        if alpha is not None:
            _validation.positive(alpha, "alpha")
        self.scale = (rank if alpha is None else float(alpha)) / rank

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        """The base layer's output plus the scaled low-rank update.

        Parameters
        ----------
        x : generativeaikit.neural.Tensor
            ``(..., in)`` inputs.

        Returns
        -------
        generativeaikit.neural.Tensor
            ``(..., out)`` outputs ``x W + b + (alpha / r) x A B``.
        """
        out: nn.Tensor = self.base(x) + (x @ self.A) @ self.B * self.scale
        return out

    def delta(self) -> Array:
        """The weight update ``Delta W = (alpha / r) A B``.

        Returns
        -------
        numpy.ndarray
            ``(in, out)`` matrix of rank at most ``r``, zero before training.
        """
        return np.asarray(self.scale * self.A.data @ self.B.data)


def apply_lora(
    model: nn.Module,
    rank: int,
    alpha: float | None = None,
    targets: Sequence[str] | None = None,
    quantize: str | None = None,
    seed: int = 0,
) -> nn.Module:
    """A frozen copy of ``model`` whose ``targets`` layers carry LoRA adapters.

    With ``quantize="nf4"`` (QLoRA) every frozen linear weight of the copy is first
    replaced by its blockwise NF4 reconstruction, so only the 4-bit codes, the block
    scales and the adapters would need storing.

    Parameters
    ----------
    model : generativeaikit.neural.Module
        Pretrained model; it is not modified.
    rank : int
        Adapter rank ``r``.
    alpha : float, optional
        Scale numerator (see :class:`LoRALinear`).
    targets : sequence of str, optional
        Dotted names of the adapted layers; by default every
        :class:`~generativeaikit.neural.Linear`.
    quantize : {None, "nf4"}
        Quantize the frozen base weights.
    seed : int
        Seed for the adapters' ``A`` matrices.

    Returns
    -------
    generativeaikit.neural.Module
        The adapted copy; train it on :func:`trainable_parameters`.

    References
    ----------
    Dettmers, Pagnoni, Holtzman and Zettlemoyer, *QLoRA: Efficient Finetuning of
    Quantized LLMs*, NeurIPS 2023, Section 3.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> m = ef.apply_lora(nn.MLP([8, 16, 4], rng=0), rank=2)
    >>> sum(p.size for p in ef.trainable_parameters(m))  # 2(8 + 16) + 2(16 + 4)
    88
    """
    if quantize not in (None, "nf4"):
        raise ValueError(f'quantize must be None or "nf4", not {quantize!r}')
    work = copy_model(model)
    for p in work.parameters():
        p.requires_grad = False
    if quantize == "nf4":
        for _, layer in linear_layers(work):
            layer.weight.data = nf4_quantize(layer.weight.data).dequantize()
    names = [n for n, _ in linear_layers(work)] if targets is None else list(targets)
    rng = np.random.default_rng(seed)
    for name in names:
        target = get_submodule(work, name)
        if not isinstance(target, nn.Linear):
            raise TypeError(f"{name!r} is a {type(target).__name__}, not a Linear")
        set_submodule(work, name, LoRALinear(target, rank, alpha, rng))
    return work


def merge_lora(model: nn.Module) -> nn.Module:
    """A copy with every :class:`LoRALinear` folded into a plain Linear ``W + Delta W``.

    The merged model computes the same function with no extra inference cost.

    Parameters
    ----------
    model : generativeaikit.neural.Module
        A model returned by :func:`apply_lora`; it is not modified.

    Returns
    -------
    generativeaikit.neural.Module
        The merged copy. The parameters of the merged layers are trainable again.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> m = ef.apply_lora(nn.MLP([3, 2], rng=0), rank=1)
    >>> m.layers[0].B.data[:] = 1.0
    >>> x = nn.Tensor(np.ones((2, 3)))
    >>> bool(np.allclose(ef.merge_lora(m)(x).data, m(x).data))
    True
    """
    work = copy_model(model)
    for name, _ in _walk_lora(work):
        lora = get_submodule(work, name)
        assert isinstance(lora, LoRALinear)
        base = lora.base
        base.weight.data = base.weight.data + lora.delta()
        for p in base.parameters():
            p.requires_grad = True
        set_submodule(work, name, base)
    return work


def _walk_lora(model: nn.Module) -> list[tuple[str, LoRALinear]]:
    return [(n, m) for n, m in _walk(model, "") if isinstance(m, LoRALinear)]


def trainable_parameters(model: nn.Module) -> list[nn.Tensor]:
    """The parameters with ``requires_grad`` set: the adapters of a LoRA model.

    Parameters
    ----------
    model : generativeaikit.neural.Module
        Any model; for one from :func:`apply_lora` these are the ``A`` and ``B`` matrices.

    Returns
    -------
    list of generativeaikit.neural.Tensor
        The parameters themselves, not copies, ready to pass to an optimizer.

    Examples
    --------
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> len(ef.trainable_parameters(nn.Linear(2, 2, rng=0)))
    2
    """
    return [p for p in model.parameters() if p.requires_grad]
