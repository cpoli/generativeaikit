"""Frozen result dataclasses shared by :mod:`generativeaikit.efficiency`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn

__all__ = [
    "AWQResult",
    "AttentionResult",
    "CompressedLayer",
    "CompressedModel",
    "EvictionResult",
    "Int8Matmul",
    "IntegerMatmul",
    "LotteryTicket",
    "OnlineSoftmax",
    "PhaseResult",
    "Quantized",
    "Requests",
    "RoutingStats",
    "ServingResult",
    "SharedWeights",
]

Array = npt.NDArray[Any]


@dataclass(frozen=True)
class Quantized:
    """Integer codes and the grid that maps them back to reals.

    Attributes
    ----------
    q : numpy.ndarray
        Integer codes, the shape of the input.
    scale : numpy.ndarray
        Step size, broadcastable to ``q``.
    zero : numpy.ndarray
        Zero point (the code of the real value 0), broadcastable to ``q``.
    bits : int
        Bits per code.
    levels : numpy.ndarray or None
        A codebook in ``[-1, 1]`` for non-uniform grids (NF4); then the value of a code is
        ``levels[q] * scale`` and ``zero`` is unused.
    """

    q: Array
    scale: Array
    zero: Array
    bits: int
    levels: Array | None = None

    def dequantize(self) -> Array:
        """The real values the codes stand for.

        Returns
        -------
        numpy.ndarray
            ``(q - zero) * scale``, or ``levels[q] * scale`` with a codebook; float64, the
            shape of ``q``.
        """
        if self.levels is not None:
            return np.asarray(self.levels[self.q] * self.scale, dtype=np.float64)
        return np.asarray((self.q - self.zero) * self.scale, dtype=np.float64)


@dataclass(frozen=True)
class IntegerMatmul:
    """An integer-only matrix product ``r3 = S3 (q3 - Z3)`` (Jacob et al. 2018).

    Attributes
    ----------
    q : numpy.ndarray
        Output codes, ``uint8``-valued.
    scale : float
        Output scale ``S3``.
    zero : int
        Output zero point ``Z3``.
    accumulator : numpy.ndarray
        The ``int32`` sums of ``(q1 - Z1)(q2 - Z2)`` before requantization.
    multiplier : int
        The fixed-point mantissa ``M0`` of ``M = S1 S2 / S3 = M0 2^-shift``.
    shift : int
        The right shift of the fixed-point multiplier.
    """

    q: Array
    scale: float
    zero: int
    accumulator: Array
    multiplier: int
    shift: int

    def dequantize(self) -> Array:
        """The real output ``S3 (q3 - Z3)``.

        Returns
        -------
        numpy.ndarray
            ``(N, out)`` float64 approximation of ``x @ W``.
        """
        return self.scale * (self.q.astype(np.float64) - self.zero)


@dataclass(frozen=True)
class Int8Matmul:
    """An LLM.int8() product: int8 for most features, float for the outliers.

    Attributes
    ----------
    out : numpy.ndarray
        The product ``X W``.
    outliers : numpy.ndarray
        Indices of the input features kept in floating point.
    """

    out: Array
    outliers: Array


@dataclass(frozen=True)
class CompressedLayer:
    """A quantized or pruned weight matrix and its layer-wise reconstruction error.

    Attributes
    ----------
    weight : numpy.ndarray
        The new weight ``(in, out)``, already dequantized.
    error : float
        ``||X W - X W_hat||_F^2`` on the calibration inputs.
    """

    weight: Array
    error: float


@dataclass(frozen=True)
class CompressedModel:
    """A model whose linear layers were compressed one after another.

    Attributes
    ----------
    model : generativeaikit.neural.Module
        The compressed copy; the original is left untouched.
    errors : dict
        Layer name to its layer-wise error ``||X W - X W_hat||_F^2``.
    density : float
        Fraction of nonzero weights over the compressed layers.
    """

    model: nn.Module
    errors: dict[str, float]
    density: float


@dataclass(frozen=True)
class AWQResult:
    """Activation-aware weight quantization with its grid search.

    Attributes
    ----------
    weight : numpy.ndarray
        The effective weight ``diag(s)^-1 Q(diag(s) W)``.
    alpha : float
        The chosen exponent of ``s = mean|x|^alpha``.
    scales : numpy.ndarray
        The per-input-channel scales ``s``.
    alphas : numpy.ndarray
        Every exponent tried.
    errors : numpy.ndarray
        The reconstruction error at each exponent.
    """

    weight: Array
    alpha: float
    scales: Array
    alphas: Array
    errors: Array

    @property
    def error(self) -> float:
        """The error ``||X W - X W_hat||_F^2`` at :attr:`alpha`, the smallest of :attr:`errors`."""
        return float(np.min(self.errors))


@dataclass(frozen=True)
class SharedWeights:
    """Weights shared through a k-means codebook (Han et al. 2016).

    Attributes
    ----------
    codebook : numpy.ndarray
        The cluster centroids.
    codes : numpy.ndarray
        The centroid index of every weight; ``-1`` marks a pruned weight.
    """

    codebook: Array
    codes: Array

    def weight(self) -> Array:
        """Look every code up in the codebook.

        Returns
        -------
        numpy.ndarray
            The shared weights, the shape of ``codes``, zero where pruned.
        """
        out: Array = np.where(self.codes < 0, 0.0, self.codebook[np.maximum(self.codes, 0)])
        return out


@dataclass(frozen=True)
class OnlineSoftmax:
    """A softmax computed in one pass, with its running statistics.

    Attributes
    ----------
    probs : numpy.ndarray
        The softmax along the last axis.
    max : numpy.ndarray
        The running maximum ``m`` at the end of the pass.
    normalizer : numpy.ndarray
        The running sum ``d = sum exp(x - m)``.
    accesses : int
        Memory accesses per element: 3 (one fused read, one read, one write), against 4
        for the safe three-pass softmax.
    """

    probs: Array
    max: Array
    normalizer: Array
    accesses: int


@dataclass(frozen=True)
class AttentionResult:
    """Attention output with the slow-memory traffic it took, counted in elements.

    Attributes
    ----------
    out : numpy.ndarray
        ``softmax(Q K^T / sqrt(d)) V``.
    lse : numpy.ndarray
        Log-sum-exp of every row of scores, the only statistic kept for the backward pass.
    reads : int
        Elements read from slow memory (HBM).
    writes : int
        Elements written to slow memory.
    """

    out: Array
    lse: Array
    reads: int
    writes: int

    @property
    def traffic(self) -> int:
        """Elements moved to or from slow memory, :attr:`reads` plus :attr:`writes`."""
        return self.reads + self.writes


@dataclass(frozen=True)
class Requests:
    """A simulated serving trace.

    Attributes
    ----------
    arrival : numpy.ndarray
        Arrival step of each request, nondecreasing.
    prompt : numpy.ndarray
        Prompt length in tokens.
    output : numpy.ndarray
        Number of tokens the request will generate.
    """

    arrival: Array
    prompt: Array
    output: Array

    @property
    def n(self) -> int:
        """The number of requests in the trace."""
        return int(self.arrival.size)


@dataclass(frozen=True)
class ServingResult:
    """What a serving simulation did, step by step.

    Attributes
    ----------
    running : numpy.ndarray
        Requests in the batch at each step.
    used : numpy.ndarray
        KV slots holding a token at each step.
    reserved : numpy.ndarray
        KV slots allocated at each step.
    finished : numpy.ndarray
        Step at which each request finished.
    preemptions : int
        Requests evicted to make room and recomputed later.
    capacity : int
        KV slots in the pool.
    """

    running: Array
    used: Array
    reserved: Array
    finished: Array
    preemptions: int
    capacity: int

    @property
    def waste(self) -> float:
        """Fraction of allocated slots that hold no token, in ``[0, 1]``.

        Averaged over the steps with at least one slot allocated; 0 if there are none.
        """
        busy = self.reserved > 0
        if not busy.any():
            return 0.0
        return float(np.mean(1.0 - self.used[busy] / self.reserved[busy]))

    @property
    def throughput(self) -> float:
        """Tokens decoded per step, the mean of :attr:`running` over all steps.

        Tokens that a preemption later discards are counted too.
        """
        return float(np.mean(self.running))


@dataclass(frozen=True)
class EvictionResult:
    """Decoding with a bounded KV cache.

    Attributes
    ----------
    out : numpy.ndarray
        Attention output ``(T, d)`` with the bounded cache.
    full : numpy.ndarray
        Attention output with the full cache.
    kept : numpy.ndarray
        ``kept[t, j]`` is True when key ``j`` was in the cache at step ``t``.
    """

    out: Array
    full: Array
    kept: Array

    @property
    def error(self) -> float:
        """Relative Frobenius error ``||out - full|| / ||full||`` of the bounded cache."""
        return float(np.linalg.norm(self.out - self.full) / np.linalg.norm(self.full))


@dataclass(frozen=True)
class RoutingStats:
    """How a mixture-of-experts layer routed one batch.

    Attributes
    ----------
    expert : numpy.ndarray
        ``(N, k)`` experts chosen per token, best first.
    load : numpy.ndarray
        Tokens processed by each expert after capacity dropping.
    importance : numpy.ndarray
        Sum of gate values per expert.
    dropped : int
        Token-expert assignments dropped for lack of capacity.
    """

    expert: Array
    load: Array
    importance: Array
    dropped: int

    @property
    def utilization(self) -> Array:
        """``(E,)`` share of the processed assignments that went to each expert.

        The shares sum to 1, and a balanced layer has ``1 / E`` everywhere. Dropped
        assignments are not counted.
        """
        total = max(int(self.load.sum()), 1)
        return np.asarray(self.load / total, dtype=np.float64)


@dataclass(frozen=True)
class LotteryTicket:
    """The rounds of iterative magnitude pruning with rewinding.

    Attributes
    ----------
    masks : dict of str to numpy.ndarray
        Final boolean keep-mask of each pruned layer's weight, keyed by layer name.
    density : numpy.ndarray
        Fraction of the pruned weights kept, per round (round 0 is dense).
    scores : numpy.ndarray
        What the training callback returned, per round.
    init : dict of str to numpy.ndarray
        The state the surviving weights are rewound to before every round.
    """

    masks: dict[str, Array]
    density: Array
    scores: Array
    init: dict[str, Array]


@dataclass(frozen=True)
class PhaseResult:
    """Latency of each request in :func:`~generativeaikit.efficiency.simulate_phases`.

    Attributes
    ----------
    ttft : numpy.ndarray
        Time to first token: from arrival to the end of prefill, in milliseconds.
    tpot : numpy.ndarray
        Mean time per output token after the first, in milliseconds.
    """

    ttft: Array
    tpot: Array

    def attainment(self, ttft: float, tpot: float) -> float:
        """Share of the requests that meet both latency limits.

        Parameters
        ----------
        ttft, tpot : float
            Longest acceptable time to first token and time per output token, in milliseconds.

        Returns
        -------
        float
            In ``[0, 1]``.
        """
        return float(np.mean((self.ttft <= ttft) & (self.tpot <= tpot)))
