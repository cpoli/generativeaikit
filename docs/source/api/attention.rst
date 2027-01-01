generativeaikit.attention
=========================

.. include:: /_generated/nav/attention.rst

.. automodule:: generativeaikit.attention
   :no-members:

Attention from the RNN translators of 2014 to the decoders of today: additive and
multiplicative attention in a GRU encoder-decoder, scaled dot-product and multi-head
self-attention, a configurable decoder-only transformer (norm placement, gated MLPs),
position schemes (learned, sinusoidal, relative, rotary, ALiBi, interpolation) compared
by training short and testing long, sparse and windowed patterns, multi-query,
grouped-query and multi-head latent attention with their cache sizes, and attention
sinks for streaming. Pointer networks, the encoder-decoder transformer, Transformer-XL and
the sub-quadratic methods have their own sections. Every subclass of
:class:`~generativeaikit.attention.SelfAttention` is a drop-in replacement for
:class:`generativeaikit.neural.CausalSelfAttention`. Every name below except the head helpers
and plots is also available directly from ``generativeaikit.attention``. Plotting helpers live
in :mod:`generativeaikit.attention.visualizers`, which ``import generativeaikit`` does not load.

Results
-------

.. automodule:: generativeaikit.attention.core.base
   :members:

Attention before transformers
-----------------------------

.. automodule:: generativeaikit.attention.systems.classic
   :members:

Pointer networks
----------------

.. automodule:: generativeaikit.attention.systems.pointer
   :members:

Self-attention before the transformer
-------------------------------------

.. automodule:: generativeaikit.attention.systems.intra
   :members:

Self-attention
--------------

.. automodule:: generativeaikit.attention.systems.self_attention
   :members:

The transformer
---------------

.. automodule:: generativeaikit.attention.systems.transformer
   :members:

Encoder-decoder transformer
---------------------------

.. automodule:: generativeaikit.attention.systems.encoder_decoder
   :members:

Normalized and differential attention
-------------------------------------

.. automodule:: generativeaikit.attention.systems.stabilized
   :members:

Rank collapse
-------------

.. automodule:: generativeaikit.attention.systems.collapse
   :members:

Position schemes
----------------

.. automodule:: generativeaikit.attention.systems.positions
   :members:

YaRN
----

.. automodule:: generativeaikit.attention.systems.yarn
   :members:

Transformer-XL
--------------

.. automodule:: generativeaikit.attention.systems.transformer_xl
   :members:

Train short, test long
----------------------

.. automodule:: generativeaikit.attention.systems.extrapolation
   :members:

Sparse and windowed attention
-----------------------------

.. automodule:: generativeaikit.attention.systems.sparse
   :members:

Reformer, Linformer and Performer
---------------------------------

.. automodule:: generativeaikit.attention.systems.efficient
   :members:

Smaller key-value caches
------------------------

.. automodule:: generativeaikit.attention.systems.kv
   :members:

Attention sinks and streaming
-----------------------------

.. automodule:: generativeaikit.attention.systems.sinks
   :members:

Heads, masks and the softmax core
---------------------------------

.. automodule:: generativeaikit.attention.utils.heads
   :members:

Plots
-----

.. automodule:: generativeaikit.attention.visualizers
   :no-members:

.. automodule:: generativeaikit.attention.visualizers.plots
   :members:
