"""Whole-model compression: one layer-wise compressor applied layer after layer."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.efficiency.core.base import CompressedLayer, CompressedModel
from generativeaikit.efficiency.utils.lm import copy_model
from generativeaikit.efficiency.utils.modules import get_submodule, linear_layers, record_inputs

__all__ = ["compress_model"]

Array = npt.NDArray[Any]
Compressor = Callable[[Array, Array], CompressedLayer]


def compress_model(
    model: nn.Module,
    compress: Compressor,
    inputs: Any,
    layers: Sequence[str] | None = None,
    sequential: bool = True,
) -> CompressedModel:
    """Compress every linear layer of a copy of ``model`` with ``compress(W, X)``.

    The calibration inputs ``X`` of a layer are recorded while ``model(inputs)`` runs.
    With ``sequential=True`` (GPTQ, SparseGPT) they are recorded on the partly compressed
    copy, so each layer also corrects the errors of the layers before it; otherwise every
    layer sees the original model's activations.

    Parameters
    ----------
    model : generativeaikit.neural.Module
        The model; it is not modified.
    compress : callable
        ``compress(W, X) -> CompressedLayer``, e.g.
        ``lambda W, X: gptq_quantize(W, X, bits=3)``.
    inputs : object
        What ``model`` is called on: token ids for a :class:`~generativeaikit.neural.TinyGPT`.
    layers : sequence of str, optional
        Dotted names of the layers to compress; by default every
        :class:`~generativeaikit.neural.Linear` (see
        :func:`~generativeaikit.efficiency.linear_layers`).
    sequential : bool
        Recalibrate on the compressed prefix.

    Returns
    -------
    CompressedModel

    References
    ----------
    Frantar, Ashkboos, Hoefler and Alistarh, *GPTQ: Accurate Post-Training Quantization
    for Generative Pre-trained Transformers*, ICLR 2023, Section 3 (layer-wise setting).

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import neural as nn
    >>> from generativeaikit import efficiency as ef
    >>> mlp = nn.MLP([4, 8, 2], rng=0)
    >>> x = nn.Tensor(np.random.default_rng(0).normal(size=(64, 4)))
    >>> res = ef.compress_model(mlp, lambda W, X: ef.magnitude_prune(W, X, 0.5), x)
    >>> res.density, sorted(res.errors)
    (0.5, ['layers.0', 'layers.1'])
    """
    work = copy_model(model)
    names = [n for n, _ in linear_layers(work)] if layers is None else list(layers)
    original = record_inputs(work, names, lambda: work(inputs)) if not sequential else {}
    errors: dict[str, float] = {}
    kept = total = 0
    for name in names:
        layer = get_submodule(work, name)
        if not isinstance(layer, nn.Linear):
            raise TypeError(f"{name!r} is a {type(layer).__name__}, not a Linear")
        X = (
            original[name]
            if not sequential
            else record_inputs(work, [name], lambda: work(inputs))[name]
        )
        res = compress(layer.weight.data, X)
        layer.weight.data = np.asarray(res.weight, dtype=np.float64).copy()
        errors[name] = res.error
        kept += int(np.count_nonzero(res.weight))
        total += res.weight.size
    return CompressedModel(model=work, errors=errors, density=kept / max(total, 1))
