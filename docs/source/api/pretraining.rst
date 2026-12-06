llmkit.pretraining
==================

.. include:: /_generated/nav/pretraining.rst

.. automodule:: llmkit.pretraining
   :no-members:

Pretraining objectives, optimization and data for tiny language models. Every
objective is a collator, a function from a batch of token windows to an
:class:`~llmkit.pretraining.core.base.ObjectiveBatch` of inputs and targets, applied to
one shared :class:`~llmkit.pretraining.systems.model.TinyTransformer`. The objectives
are causal LM, masked LM, span corruption, fill-in-the-middle, multi-token prediction
and replaced-token detection. Around them sit learning-rate schedules (SGDR, warmup,
slanted triangular, warmup-stable-decay), float16 numerics with loss scaling, μP and
the Muon optimizer, fine-tuning and probing helpers, memorization and deduplication,
and DoReMi domain weights. Every name in the sections below except ``utils`` and the
plots is also available directly from ``llmkit.pretraining``.

The package builds on :mod:`llmkit.neural` and the corpora of :mod:`llmkit.datasets`.
See :doc:`/history/pretraining_breakthroughs` for the history and
:doc:`/exercises/pretraining` for exercises. Plotting helpers live in
:mod:`llmkit.pretraining.visualizers.plots`, which ``import llmkit`` does not load.

Results
-------

.. automodule:: llmkit.pretraining.core.base
   :members:

Model and special tokens
------------------------

.. automodule:: llmkit.pretraining.systems.model
   :members:

Objectives
----------

.. automodule:: llmkit.pretraining.systems.objectives
   :members:

Schedules
---------

.. automodule:: llmkit.pretraining.systems.schedules
   :members:

Mixed precision
---------------

.. automodule:: llmkit.pretraining.systems.precision
   :members:

Optimizers: Muon and scaled Adam
--------------------------------

.. automodule:: llmkit.pretraining.systems.optim
   :members:

μP
--

.. automodule:: llmkit.pretraining.systems.mup
   :members:

Fine-tuning and probes
----------------------

.. automodule:: llmkit.pretraining.systems.finetune
   :members:

Memorization and deduplication
------------------------------

.. automodule:: llmkit.pretraining.systems.memorization
   :members:

DoReMi
------

.. automodule:: llmkit.pretraining.systems.doremi
   :members:

Utilities
---------

.. automodule:: llmkit.pretraining.utils.data
   :members:

Plots
-----

.. automodule:: llmkit.pretraining.visualizers.plots
   :members:
