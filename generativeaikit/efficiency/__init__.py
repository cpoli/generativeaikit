"""Efficiency: making trained language models cheaper to store, run and adapt.

From Optimal Brain Damage (1989) and the first mixtures of experts (1991) to model
compression, knowledge distillation, magnitude pruning, the lottery ticket, integer-only
inference, binarized networks, online softmax, adapters, prefix tuning, Switch routing,
LoRA, LLM.int8(), GPTQ, SmoothQuant, FlashAttention, Orca's continuous batching, SparseGPT,
heavy-hitter KV eviction, AWQ, QuIP's rotations, QLoRA's NF4, PagedAttention, ternary
BitNet b1.58, head and layer pruning, prefix caching, the separation of prefill from decode
and KIVI's 2-bit cache. The compression methods are applied to one trained TinyGPT checkpoint and
judged by perplexity; the systems methods count memory traffic and KV slots on
simulated traces. Everything trains on :mod:`generativeaikit.neural`.

>>> from generativeaikit import efficiency as ef
>>> ef.absmax_quantize(__import__("numpy").array([-1.0, 1.0]), bits=8).q.tolist()
[-127, 127]
"""

from generativeaikit.efficiency.core import *  # noqa: F403
from generativeaikit.efficiency.core import __all__ as _core
from generativeaikit.efficiency.systems import *  # noqa: F403
from generativeaikit.efficiency.systems import __all__ as _systems
from generativeaikit.efficiency.utils import *  # noqa: F403
from generativeaikit.efficiency.utils import __all__ as _utils

__all__ = [*_core, *_systems, *_utils]
