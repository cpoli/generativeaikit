"""Models and algorithms for :mod:`llmkit.neural`."""

from llmkit.neural.systems.attention import (
    CausalSelfAttention,
    KVCache,
    TransformerBlock,
    sinusoidal_positions,
)
from llmkit.neural.systems.functional import (
    layer_norm,
    linear,
    rms_norm,
    scaled_dot_product_attention,
    upsample,
)
from llmkit.neural.systems.gpt import SMALL_100K, TINY_25K, TinyGPT, sample_logits
from llmkit.neural.systems.gradcheck import gradcheck
from llmkit.neural.systems.init import (
    fans,
    he_normal,
    he_uniform,
    init_normal,
    xavier_normal,
    xavier_uniform,
)
from llmkit.neural.systems.layers import (
    MLP,
    Conv1d,
    Conv2d,
    Dropout,
    Embedding,
    GRUCell,
    LayerNorm,
    Linear,
    LSTMCell,
    RMSNorm,
    Upsample,
)
from llmkit.neural.systems.module import Module
from llmkit.neural.systems.optim import SGD, Adam, AdamW, Optimizer, clip_grad_norm
from llmkit.neural.systems.schedules import constant, cosine, linear_warmup
from llmkit.neural.systems.train import train

__all__ = [
    "Adam",
    "AdamW",
    "CausalSelfAttention",
    "clip_grad_norm",
    "constant",
    "Conv1d",
    "Conv2d",
    "cosine",
    "Dropout",
    "Embedding",
    "fans",
    "gradcheck",
    "GRUCell",
    "he_normal",
    "he_uniform",
    "init_normal",
    "KVCache",
    "layer_norm",
    "LayerNorm",
    "linear",
    "Linear",
    "linear_warmup",
    "LSTMCell",
    "MLP",
    "Module",
    "Optimizer",
    "rms_norm",
    "RMSNorm",
    "sample_logits",
    "scaled_dot_product_attention",
    "SGD",
    "sinusoidal_positions",
    "SMALL_100K",
    "TINY_25K",
    "TinyGPT",
    "train",
    "TransformerBlock",
    "Upsample",
    "upsample",
    "xavier_normal",
    "xavier_uniform",
]
