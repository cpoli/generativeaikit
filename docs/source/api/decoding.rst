llmkit.decoding
===============

.. include:: /_generated/nav/decoding.rst

.. automodule:: llmkit.decoding
   :no-members:

Every public name in ``core.base`` and ``systems`` is re-exported as
``llmkit.decoding.<name>``; for example ``llmkit.decoding.beam_search`` is
:func:`llmkit.decoding.systems.search.beam_search`. Models implement the
:class:`~llmkit.decoding.systems.models.LanguageModel` protocol (next-token
logits for a prefix), samplers are pure functions of logits and a seeded
generator, and logit processors plug into
:func:`~llmkit.decoding.systems.generation.generate`. Results are frozen
dataclasses in :mod:`llmkit.decoding.core.base`. Plots live in
:mod:`llmkit.decoding.visualizers.plots`, which ``import llmkit`` does not load.
The history behind each module is in :doc:`/history/decoding_breakthroughs`.

Core types
----------

.. automodule:: llmkit.decoding.core.base
   :members:

Generation and text statistics
------------------------------

.. automodule:: llmkit.decoding.systems.generation
   :members:

Sampling: Gumbel-max, top-k, nucleus, typical and min-p
-------------------------------------------------------

.. automodule:: llmkit.decoding.systems.sampling
   :members:

Search: Viterbi, beam search, GNMT penalties and diverse beams
--------------------------------------------------------------

.. automodule:: llmkit.decoding.systems.search
   :members:

Language models to decode
-------------------------

.. automodule:: llmkit.decoding.systems.models
   :members:

Speculative sampling
--------------------

.. automodule:: llmkit.decoding.systems.speculative
   :members:

Blockwise parallel decoding and Medusa
--------------------------------------

.. automodule:: llmkit.decoding.systems.parallel
   :members:

Contrastive decoding and classifier-free guidance
-------------------------------------------------

.. automodule:: llmkit.decoding.systems.guidance
   :members:

Green-list watermark
--------------------

.. automodule:: llmkit.decoding.systems.watermark
   :members:

Grammar-constrained generation
------------------------------

.. automodule:: llmkit.decoding.systems.grammar
   :members:

Utilities
---------

.. automodule:: llmkit.decoding.utils
   :members:

Visualizers
-----------

.. automodule:: llmkit.decoding.visualizers.plots
   :members:
