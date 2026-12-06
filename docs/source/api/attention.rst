llmkit.attention
================

.. include:: /_generated/nav/attention.rst

.. automodule:: llmkit.attention
   :no-members:

Attention from the RNN translators of 2014 to the decoders of today: additive and
multiplicative attention in a GRU encoder-decoder, scaled dot-product and multi-head
self-attention, a configurable decoder-only transformer (norm placement, gated MLPs),
position schemes (learned, sinusoidal, relative, rotary, ALiBi, interpolation) compared
by training short and testing long, sparse and windowed patterns, multi-query,
grouped-query and multi-head latent attention with their cache sizes, and attention
sinks for streaming. Every attention layer is a drop-in replacement for
:class:`llmkit.neural.CausalSelfAttention`. Every name below except the head helpers
and plots is also available directly from ``llmkit.attention``. Plotting helpers live
in :mod:`llmkit.attention.visualizers`, which ``import llmkit`` does not load.

Results
-------

.. automodule:: llmkit.attention.core.base
   :members:

Attention before transformers
-----------------------------

.. automodule:: llmkit.attention.systems.classic
   :members:

Self-attention
--------------

.. automodule:: llmkit.attention.systems.self_attention
   :members:

The transformer
---------------

.. automodule:: llmkit.attention.systems.transformer
   :members:

Position schemes
----------------

.. automodule:: llmkit.attention.systems.positions
   :members:

Train short, test long
----------------------

.. automodule:: llmkit.attention.systems.extrapolation
   :members:

Sparse and windowed attention
-----------------------------

.. automodule:: llmkit.attention.systems.sparse
   :members:

Smaller key-value caches
------------------------

.. automodule:: llmkit.attention.systems.kv
   :members:

Attention sinks and streaming
-----------------------------

.. automodule:: llmkit.attention.systems.sinks
   :members:

Heads, masks and the softmax core
---------------------------------

.. automodule:: llmkit.attention.utils.heads
   :members:

Plots
-----

.. automodule:: llmkit.attention.visualizers
   :no-members:

.. automodule:: llmkit.attention.visualizers.plots
   :members:
