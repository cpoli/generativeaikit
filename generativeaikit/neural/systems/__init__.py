"""Models and algorithms for :mod:`generativeaikit.neural`."""

from generativeaikit.neural.systems.attention import (
    CausalSelfAttention,
    KVCache,
    TransformerBlock,
    sinusoidal_positions,
)
from generativeaikit.neural.systems.functional import (
    avg_pool,
    layer_norm,
    linear,
    rms_norm,
    scaled_dot_product_attention,
    upsample,
)
from generativeaikit.neural.systems.gpt import SMALL_100K, TINY_25K, TinyGPT, sample_logits
from generativeaikit.neural.systems.gradcheck import gradcheck
from generativeaikit.neural.systems.init import (
    fans,
    he_normal,
    he_uniform,
    init_normal,
    xavier_normal,
    xavier_uniform,
)
from generativeaikit.neural.systems.layers import (
    MLP,
    BatchNorm,
    Conv1d,
    Conv2d,
    ConvTranspose2d,
    Dropout,
    Embedding,
    GRUCell,
    LayerNorm,
    Linear,
    LSTMCell,
    RMSNorm,
    Upsample,
)
from generativeaikit.neural.systems.module import Module
from generativeaikit.neural.systems.optim import SGD, Adam, AdamW, Optimizer, clip_grad_norm
from generativeaikit.neural.systems.schedules import constant, cosine, linear_warmup
from generativeaikit.neural.systems.train import train

__all__ = [
    "Adam",
    "AdamW",
    "avg_pool",
    "BatchNorm",
    "CausalSelfAttention",
    "clip_grad_norm",
    "constant",
    "Conv1d",
    "Conv2d",
    "ConvTranspose2d",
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
