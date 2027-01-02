generativeaikit.efficiency
==========================

.. include:: /_generated/nav/efficiency.rst

.. automodule:: generativeaikit.efficiency
   :no-members:

Every public name in ``core.base``, ``systems`` and ``utils`` is re-exported as
``generativeaikit.efficiency.<name>``; for example ``generativeaikit.efficiency.gptq_quantize`` is
:func:`generativeaikit.efficiency.systems.gptq.gptq_quantize`. Most layer compressors share one signature,
``(W, X, ...) -> CompressedLayer``, taking a weight of shape ``(in, out)`` and its calibration
inputs ``X``; :func:`~generativeaikit.efficiency.systems.model.compress_model` applies one to every
linear layer of a model and records the inputs it needs. The language-model experiments use
a bundled character-level :class:`~generativeaikit.neural.TinyGPT` checkpoint loaded by
:func:`~generativeaikit.efficiency.utils.lm.load_gpt`. Attention and serving functions count simulated
memory traffic instead of timing hardware. Plots live in
:mod:`generativeaikit.efficiency.visualizers.plots`, which ``import generativeaikit`` does not load. The history
behind each module is in :doc:`/history/efficiency_breakthroughs`.

Core types
----------

.. automodule:: generativeaikit.efficiency.core.base
   :members:

Pruning and weight sharing
--------------------------

.. automodule:: generativeaikit.efficiency.systems.pruning
   :members:

Pruning heads, neurons and layers
---------------------------------

.. automodule:: generativeaikit.efficiency.systems.structured
   :members:

Whole-model compression
-----------------------

.. automodule:: generativeaikit.efficiency.systems.model
   :members:

Lottery tickets
---------------

.. automodule:: generativeaikit.efficiency.systems.lottery
   :members:

Quantization
------------

.. automodule:: generativeaikit.efficiency.systems.quantization
   :members:

GPTQ and AWQ
------------

.. automodule:: generativeaikit.efficiency.systems.gptq
   :members:

SmoothQuant and rotations
-------------------------

.. automodule:: generativeaikit.efficiency.systems.rotation
   :members:

Binarized networks
------------------

.. automodule:: generativeaikit.efficiency.systems.binary
   :members:

BitNet
------

.. automodule:: generativeaikit.efficiency.systems.bitnet
   :members:

Adapters and prefix tuning
--------------------------

.. automodule:: generativeaikit.efficiency.systems.adapters
   :members:

LoRA and QLoRA
--------------

.. automodule:: generativeaikit.efficiency.systems.lora
   :members:

Distillation
------------

.. automodule:: generativeaikit.efficiency.systems.distillation
   :members:

Mixtures of experts
-------------------

.. automodule:: generativeaikit.efficiency.systems.moe
   :members:

Online softmax and FlashAttention
---------------------------------

.. automodule:: generativeaikit.efficiency.systems.flash
   :members:

Batching, paged serving and KV-cache eviction
---------------------------------------------

.. automodule:: generativeaikit.efficiency.systems.serving
   :members:

Prefix caching
--------------

.. automodule:: generativeaikit.efficiency.systems.prefix
   :members:

Separating prefill from decode
------------------------------

.. automodule:: generativeaikit.efficiency.systems.phases
   :members:

KV-cache quantization
---------------------

.. automodule:: generativeaikit.efficiency.systems.kivi
   :members:

Language-model helpers
----------------------

.. automodule:: generativeaikit.efficiency.utils.lm
   :members:

Module traversal
----------------

.. automodule:: generativeaikit.efficiency.utils.modules
   :members:

Plots
-----

.. automodule:: generativeaikit.efficiency.visualizers.plots
   :members:
