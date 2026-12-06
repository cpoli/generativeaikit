"""Result types for :mod:`llmkit.efficiency`."""

from llmkit.efficiency.core.base import (
    AttentionResult,
    AWQResult,
    CompressedLayer,
    CompressedModel,
    EvictionResult,
    Int8Matmul,
    IntegerMatmul,
    LotteryTicket,
    OnlineSoftmax,
    Quantized,
    Requests,
    RoutingStats,
    ServingResult,
    SharedWeights,
)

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
    "Quantized",
    "Requests",
    "RoutingStats",
    "ServingResult",
    "SharedWeights",
]
