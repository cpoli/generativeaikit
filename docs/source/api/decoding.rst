generativeaikit.decoding
========================

.. include:: /_generated/nav/decoding.rst

.. automodule:: generativeaikit.decoding
   :no-members:

Every public name in ``core.base`` and ``systems`` is re-exported as
``generativeaikit.decoding.<name>``; for example ``generativeaikit.decoding.beam_search`` is
:func:`generativeaikit.decoding.systems.search.beam_search`. Models implement the
:class:`~generativeaikit.decoding.systems.models.LanguageModel` protocol (next-token
logits for a prefix), samplers are pure functions of logits and a seeded
generator, and logit processors plug into
:func:`~generativeaikit.decoding.systems.generation.generate`. Results are frozen
dataclasses in :mod:`generativeaikit.decoding.core.base`. Plots live in
:mod:`generativeaikit.decoding.visualizers.plots`, which ``import generativeaikit`` does not load.
The history behind each module is in :doc:`/history/decoding_breakthroughs`.

Core types
----------

.. automodule:: generativeaikit.decoding.core.base
   :members:

Generation, repetition penalty and text statistics
--------------------------------------------------

.. automodule:: generativeaikit.decoding.systems.generation
   :members:

Sampling: Gumbel-max, temperature, top-k, nucleus, typical and min-p
--------------------------------------------------------------------

.. automodule:: generativeaikit.decoding.systems.sampling
   :members:

Search: Viterbi, forward-backward, beam search, GNMT penalties and diverse beams
--------------------------------------------------------------------------------

.. automodule:: generativeaikit.decoding.systems.search
   :members:

Minimum Bayes risk decoding
---------------------------

.. automodule:: generativeaikit.decoding.systems.risk
   :members:

Language models to decode
-------------------------

.. automodule:: generativeaikit.decoding.systems.models
   :members:

Speculative sampling
--------------------

.. automodule:: generativeaikit.decoding.systems.speculative
   :members:

Blockwise parallel decoding and Medusa
--------------------------------------

.. automodule:: generativeaikit.decoding.systems.parallel
   :members:

Lookahead decoding and EAGLE
----------------------------

.. automodule:: generativeaikit.decoding.systems.lookahead
   :members:

Contrastive decoding and classifier-free guidance
-------------------------------------------------

.. automodule:: generativeaikit.decoding.systems.guidance
   :members:

Controlled decoding with a classifier
-------------------------------------

.. automodule:: generativeaikit.decoding.systems.control
   :members:

Green-list watermark
--------------------

.. automodule:: generativeaikit.decoding.systems.watermark
   :members:

Distortion-free watermarks
--------------------------

.. automodule:: generativeaikit.decoding.systems.distortion_free
   :members:

Grammar-constrained generation
------------------------------

.. automodule:: generativeaikit.decoding.systems.grammar
   :members:

Utilities
---------

.. automodule:: generativeaikit.decoding.utils
   :members:

Visualizers
-----------

.. automodule:: generativeaikit.decoding.visualizers.plots
   :members:
