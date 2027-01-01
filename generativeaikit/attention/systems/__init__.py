"""Models and algorithms for :mod:`generativeaikit.attention`."""

from generativeaikit.attention.systems.classic import (
    AdditiveAttention,
    MultiplicativeAttention,
    Seq2SeqAttention,
)
from generativeaikit.attention.systems.collapse import (
    rank_collapse,
    rank_one_distance,
)
from generativeaikit.attention.systems.efficient import (
    linformer_attention,
    lsh_buckets,
    lsh_mask,
    orthogonal_gaussians,
    performer_attention,
    positive_features,
)
from generativeaikit.attention.systems.encoder_decoder import (
    CrossAttention,
    EncoderDecoder,
)
from generativeaikit.attention.systems.extrapolation import (
    POSITION_SCHEMES,
    TASK_VOCAB,
    fit_task,
    position_model,
    task_batch,
)
from generativeaikit.attention.systems.intra import (
    DecomposableAttention,
    StructuredSelfAttention,
    redundancy_penalty,
)
from generativeaikit.attention.systems.kv import (
    GroupedQueryAttention,
    LatentCache,
    MultiHeadLatentAttention,
    MultiQueryAttention,
    cache_bytes,
    mha_to_gqa,
)
from generativeaikit.attention.systems.pointer import (
    PointerNetwork,
)
from generativeaikit.attention.systems.positions import (
    ALiBiAttention,
    RelativeAttention,
    RotaryAttention,
    alibi_slopes,
    apply_rotary,
    relative_buckets,
    rotary_angles,
)
from generativeaikit.attention.systems.self_attention import SelfAttention, attention_probs
from generativeaikit.attention.systems.sinks import (
    SINK_MODEL,
    SINK_STEPS,
    sink_mass,
    sink_model,
    streaming_mask,
    with_start,
)
from generativeaikit.attention.systems.sparse import (
    MaskedAttention,
    density,
    fixed_mask,
    reachable,
    sliding_window_mask,
    strided_mask,
)
from generativeaikit.attention.systems.stabilized import (
    DifferentialAttention,
    QKNormAttention,
)
from generativeaikit.attention.systems.transformer import (
    Block,
    GatedMLP,
    TransformerLM,
    layer_grad_norms,
    loss_by_position,
    softmax_saturation,
    task_accuracy,
    task_loss,
    task_targets,
)
from generativeaikit.attention.systems.transformer_xl import (
    TransformerXL,
    XLAttention,
)
from generativeaikit.attention.systems.yarn import (
    YaRNAttention,
    yarn_frequencies,
    yarn_temperature,
)

__all__ = [
    "PointerNetwork",
    "DecomposableAttention",
    "StructuredSelfAttention",
    "redundancy_penalty",
    "CrossAttention",
    "EncoderDecoder",
    "TransformerXL",
    "XLAttention",
    "linformer_attention",
    "lsh_buckets",
    "lsh_mask",
    "orthogonal_gaussians",
    "performer_attention",
    "positive_features",
    "rank_collapse",
    "rank_one_distance",
    "YaRNAttention",
    "yarn_frequencies",
    "yarn_temperature",
    "DifferentialAttention",
    "QKNormAttention",
    "ALiBiAttention",
    "AdditiveAttention",
    "Block",
    "GatedMLP",
    "GroupedQueryAttention",
    "LatentCache",
    "MaskedAttention",
    "MultiHeadLatentAttention",
    "MultiQueryAttention",
    "MultiplicativeAttention",
    "POSITION_SCHEMES",
    "RelativeAttention",
    "SINK_MODEL",
    "SINK_STEPS",
    "RotaryAttention",
    "SelfAttention",
    "Seq2SeqAttention",
    "TASK_VOCAB",
    "TransformerLM",
    "alibi_slopes",
    "apply_rotary",
    "attention_probs",
    "cache_bytes",
    "density",
    "fit_task",
    "fixed_mask",
    "layer_grad_norms",
    "loss_by_position",
    "mha_to_gqa",
    "position_model",
    "reachable",
    "relative_buckets",
    "rotary_angles",
    "sink_mass",
    "sink_model",
    "sliding_window_mask",
    "softmax_saturation",
    "streaming_mask",
    "strided_mask",
    "task_accuracy",
    "task_batch",
    "task_loss",
    "task_targets",
    "with_start",
]
