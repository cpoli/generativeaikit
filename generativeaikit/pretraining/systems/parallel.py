"""Data, tensor, pipeline and ZeRO parallelism, simulated in one process.

Nothing here runs faster: the functions split the work as a cluster would, so that the
results can be checked against one device and the memory and communication counted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.pretraining.core.base import FloatArray, IntArray, ObjectiveBatch
from generativeaikit.pretraining.systems.objectives import objective_loss

__all__ = [
    "TensorParallelResult",
    "data_parallel_gradients",
    "pipeline_schedule",
    "pipeline_utilization",
    "tensor_parallel_mlp",
    "zero_memory",
]


@dataclass(frozen=True)
class TensorParallelResult:
    """Output and cost of a two-layer MLP split over devices.

    Attributes
    ----------
    output : numpy.ndarray
        ``(n, d_out)`` result after the all-reduce.
    partial : numpy.ndarray
        ``(devices, n, d_out)`` contribution of each device; they sum to ``output``.
    weights_per_device : int
        Largest number of weights that one device stores.
    reduced_values : int
        Numbers that each device contributes to the all-reduce.
    """

    output: FloatArray
    partial: FloatArray
    weights_per_device: int
    reduced_values: int


def data_parallel_gradients(
    model: nn.Module, batch: ObjectiveBatch, workers: int
) -> dict[str, FloatArray]:
    """Gradients averaged over ``workers`` equal shards of a batch.

    Each worker computes :math:`g_k` on its own rows and the all-reduce returns
    :math:`\\frac1K \\sum_k g_k`, which equals the gradient of the whole batch when every
    shard has the same number of targets.

    Parameters
    ----------
    model
        The replicated model. Its own gradients are cleared.
    batch
        Inputs and targets ``(B, T)``, with every target counted in the loss.
    workers
        Number of shards, a divisor of ``B``.

    Returns
    -------
    dict of str to numpy.ndarray
        The averaged gradient of each named parameter.

    Raises
    ------
    ValueError
        ``workers`` does not divide the batch, or some targets are ignored.

    Examples
    --------
    >>> from generativeaikit.pretraining.systems.parallel import data_parallel_gradients
    >>> pt = generativeaikit.pretraining
    >>> m = pt.TinyTransformer(5, 8, 1, 2, 4, seed=0)
    >>> batch = pt.causal_lm(np.arange(20).reshape(4, 5) % 5)
    >>> one, two = (data_parallel_gradients(m, batch, k)["tok.weight"] for k in (1, 2))
    >>> bool(np.allclose(one, two))
    True
    """
    _validation.integer(workers, "workers", minimum=1)
    if len(batch.inputs) % workers:
        raise ValueError(f"{workers} workers do not divide a batch of {len(batch.inputs)}")
    if np.any(batch.targets < 0):
        raise ValueError("shards with ignored targets would need a weighted average")
    total = {name: np.zeros(p.shape) for name, p in model.named_parameters()}
    for x, y in zip(np.split(batch.inputs, workers), np.split(batch.targets, workers), strict=True):
        model.zero_grad()
        objective_loss(model, ObjectiveBatch(x, y)).backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                total[name] += p.grad / workers
    model.zero_grad()
    return total


def tensor_parallel_mlp(
    x: FloatArray, W1: FloatArray, W2: FloatArray, devices: int
) -> TensorParallelResult:
    """Megatron's split of ``relu(x W1) W2``: columns of ``W1``, rows of ``W2``.

    Device :math:`k` holds the block :math:`W_1^{(k)}` of columns and the matching rows
    :math:`W_2^{(k)}`. The nonlinearity acts on each hidden unit alone, so no device needs
    another's activations until the final sum:

    .. math::

       \\phi(x W_1) W_2 = \\sum_k \\phi(x W_1^{(k)}) W_2^{(k)}.

    Parameters
    ----------
    x
        ``(n, d_in)`` inputs, present on every device.
    W1
        ``(d_in, hidden)`` weights.
    W2
        ``(hidden, d_out)`` weights.
    devices
        Number of devices, at most ``hidden``.

    Returns
    -------
    TensorParallelResult
        The output, each device's part, and the memory and communication per device.

    References
    ----------
    M. Shoeybi et al., "Megatron-LM: training multi-billion parameter language models using
    model parallelism", arXiv:1909.08053, 2019, sec. 3.

    Examples
    --------
    >>> from generativeaikit.pretraining.systems.parallel import tensor_parallel_mlp
    >>> r = tensor_parallel_mlp(np.ones((1, 2)), np.ones((2, 4)), np.ones((4, 3)), 2)
    >>> r.output.tolist(), r.weights_per_device, r.reduced_values
    ([[8.0, 8.0, 8.0]], 10, 3)
    """
    _validation.array(x, "x", ndim=2, kind="f")
    _validation.array(W1, "W1", shape=(x.shape[1], None), kind="f")
    _validation.array(W2, "W2", shape=(W1.shape[1], None), kind="f")
    _validation.integer(devices, "devices", minimum=1)
    if devices > W1.shape[1]:
        raise ValueError(f"{devices} devices exceed the {W1.shape[1]} hidden units")
    blocks = np.array_split(np.arange(W1.shape[1]), devices)
    partial = np.stack([np.maximum(x @ W1[:, b], 0.0) @ W2[b] for b in blocks])
    most = max(len(b) for b in blocks) * (W1.shape[0] + W2.shape[1])
    return TensorParallelResult(partial.sum(axis=0), partial, most, partial[0].size)


def pipeline_schedule(stages: int, micro_batches: int) -> IntArray:
    """Which micro-batch each stage processes at each clock tick of a forward pass.

    Parameters
    ----------
    stages
        Number of devices, each holding consecutive layers.
    micro_batches
        Number of pieces that the batch is cut into.

    Returns
    -------
    numpy.ndarray
        ``(stages + micro_batches - 1, stages)`` micro-batch indices, -1 where a stage
        is idle. The backward pass is the same table run in reverse.

    References
    ----------
    Y. Huang et al., "GPipe: efficient training of giant neural networks using pipeline
    parallelism", *NeurIPS*, 2019, fig. 2.

    Examples
    --------
    >>> from generativeaikit.pretraining.systems.parallel import pipeline_schedule
    >>> pipeline_schedule(2, 3).tolist()
    [[0, -1], [1, 0], [2, 1], [-1, 2]]
    """
    _validation.integer(stages, "stages", minimum=1)
    _validation.integer(micro_batches, "micro_batches", minimum=1)
    table = np.arange(stages + micro_batches - 1)[:, None] - np.arange(stages)
    return np.where((table >= 0) & (table < micro_batches), table, -1)


def pipeline_utilization(stages: int, micro_batches: int) -> float:
    """Fraction of stage-ticks spent working, :math:`M / (M + S - 1)`.

    Parameters
    ----------
    stages
        Number of pipeline stages :math:`S`, taken to be equally slow.
    micro_batches
        Number of micro-batches :math:`M`.

    Returns
    -------
    float
        Utilization in ``(0, 1]``, ignoring communication.

    Examples
    --------
    >>> from generativeaikit.pretraining.systems.parallel import pipeline_utilization
    >>> pipeline_utilization(4, 1), pipeline_utilization(4, 9)
    (0.25, 0.75)
    """
    return float(np.mean(pipeline_schedule(stages, micro_batches) >= 0))


def zero_memory(parameters: float, devices: int, stage: int = 0) -> float:
    """Bytes per device for the training state of mixed-precision Adam under ZeRO.

    Each parameter needs 2 bytes of fp16 weight, 2 of fp16 gradient, and 12 of optimizer
    state (an fp32 master copy and two fp32 moments). Plain data parallelism (stage 0)
    repeats all 16 on every device. Stage 1 shards the optimizer state, stage 2 also the
    gradients, and stage 3 also the weights:

    .. math::

       &16P, \\quad \\Bigl(4 + \\tfrac{12}{N}\\Bigr)P, \\\\
       &\\Bigl(2 + \\tfrac{14}{N}\\Bigr)P, \\quad \\tfrac{16}{N} P.

    Parameters
    ----------
    parameters
        Number of parameters :math:`P`.
    devices
        Number of data-parallel devices :math:`N`.
    stage
        ZeRO stage, 0 to 3.

    Returns
    -------
    float
        Bytes per device, without activations or buffers.

    References
    ----------
    S. Rajbhandari, J. Rasley, O. Ruwase and Y. He, "ZeRO: memory optimizations toward
    training trillion parameter models", *SC20*, 2020, fig. 1.

    Examples
    --------
    >>> from generativeaikit.pretraining.systems.parallel import zero_memory
    >>> [round(zero_memory(7.5e9, 64, s) / 1e9, 1) for s in range(4)]
    [120.0, 31.4, 16.6, 1.9]
    """
    _validation.positive(parameters, "parameters")
    _validation.integer(devices, "devices", minimum=1)
    _validation.integer(stage, "stage")
    if stage > 3:
        raise ValueError("stage must be 0, 1, 2 or 3")
    sharded = (0, 12, 14, 16)[stage]
    return parameters * (16 - sharded + sharded / devices)
