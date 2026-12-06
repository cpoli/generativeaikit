llmkit.efficiency
=================

.. include:: /_generated/nav/efficiency.rst

.. automodule:: llmkit.efficiency
   :no-members:

Every public name in ``core.base``, ``systems`` and ``utils`` is re-exported as
``llmkit.efficiency.<name>``; for example ``llmkit.efficiency.gptq_quantize`` is
:func:`llmkit.efficiency.systems.gptq.gptq_quantize`. Most layer compressors share one signature,
``(W, X, ...) -> CompressedLayer``, taking a weight of shape ``(in, out)`` and its calibration
inputs ``X``; :func:`~llmkit.efficiency.systems.model.compress_model` applies one to every
linear layer of a model and records the inputs it needs. The language-model experiments use
a bundled character-level :class:`~llmkit.neural.TinyGPT` checkpoint loaded by
:func:`~llmkit.efficiency.utils.lm.load_gpt`. Attention and serving functions count simulated
memory traffic instead of timing hardware. Plots live in
:mod:`llmkit.efficiency.visualizers.plots`, which ``import llmkit`` does not load. The history
behind each module is in :doc:`/history/efficiency_breakthroughs`.

Core types
----------

.. automodule:: llmkit.efficiency.core.base
   :members:

Pruning and weight sharing
--------------------------

.. automodule:: llmkit.efficiency.systems.pruning
   :members:

Whole-model compression
-----------------------

.. automodule:: llmkit.efficiency.systems.model
   :members:

Lottery tickets
---------------

.. automodule:: llmkit.efficiency.systems.lottery
   :members:

Quantization
------------

.. automodule:: llmkit.efficiency.systems.quantization
   :members:

GPTQ and AWQ
------------

.. automodule:: llmkit.efficiency.systems.gptq
   :members:

BitNet
------

.. automodule:: llmkit.efficiency.systems.bitnet
   :members:

LoRA and QLoRA
--------------

.. automodule:: llmkit.efficiency.systems.lora
   :members:

Distillation
------------

.. automodule:: llmkit.efficiency.systems.distillation
   :members:

Mixtures of experts
-------------------

.. automodule:: llmkit.efficiency.systems.moe
   :members:

Online softmax and FlashAttention
---------------------------------

.. automodule:: llmkit.efficiency.systems.flash
   :members:

KV-cache eviction and paged serving
-----------------------------------

.. automodule:: llmkit.efficiency.systems.serving
   :members:

Language-model helpers
----------------------

.. automodule:: llmkit.efficiency.utils.lm
   :members:

Module traversal
----------------

.. automodule:: llmkit.efficiency.utils.modules
   :members:

Plots
-----

.. automodule:: llmkit.efficiency.visualizers.plots
   :members:
