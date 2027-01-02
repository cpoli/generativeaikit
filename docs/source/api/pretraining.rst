generativeaikit.pretraining
===========================

.. include:: /_generated/nav/pretraining.rst

.. automodule:: generativeaikit.pretraining
   :no-members:

Pretraining objectives, optimization and data for tiny language models. Every
objective is a collator, a function from a batch of token windows to an
:class:`~generativeaikit.pretraining.core.base.ObjectiveBatch` of inputs and targets, applied to
one shared :class:`~generativeaikit.pretraining.systems.model.TinyTransformer`. The objectives
are causal LM, masked LM, span corruption, prefix LM, text infilling, the UL2 mixture of
denoisers, fill-in-the-middle, multi-token prediction and replaced-token detection;
permutation language modelling (XLNet) has its own model. Around them sit learning-rate
schedules (SGDR, warmup, slanted triangular, warmup-stable-decay), float16 numerics with
loss scaling, μP and the Muon, LARS and LAMB optimizers, greedy layer-wise pretraining, fine-tuning and probing
helpers, few-shot tasks, memorization and deduplication, quality filters for web text,
synthetic stories, DoReMi domain weights, weight averaging, elastic weight consolidation,
simulated data, tensor and pipeline parallelism, and model collapse. Every name in the
sections below except ``utils`` and the plots is also available directly from
``generativeaikit.pretraining``.

The package builds on :mod:`generativeaikit.neural` and the corpora of :mod:`generativeaikit.datasets`.
See :doc:`/history/pretraining_breakthroughs` for the history and
:doc:`/exercises/pretraining` for exercises. Plotting helpers live in
:mod:`generativeaikit.pretraining.visualizers.plots`, which ``import generativeaikit`` does not load.

Results
-------

.. automodule:: generativeaikit.pretraining.core.base
   :members:

Model and special tokens
------------------------

.. automodule:: generativeaikit.pretraining.systems.model
   :members:

Objectives
----------

.. automodule:: generativeaikit.pretraining.systems.objectives
   :members:

Permutation language modelling
------------------------------

.. automodule:: generativeaikit.pretraining.systems.permutation
   :members:

Schedules
---------

.. automodule:: generativeaikit.pretraining.systems.schedules
   :members:

Mixed precision
---------------

.. automodule:: generativeaikit.pretraining.systems.precision
   :members:

Optimizers: Muon, LARS, LAMB and scaled Adam
--------------------------------------------

.. automodule:: generativeaikit.pretraining.systems.optim
   :members:

Weight averaging
----------------

.. automodule:: generativeaikit.pretraining.systems.averaging
   :members:

μP
--

.. automodule:: generativeaikit.pretraining.systems.mup
   :members:

Parallel training
-----------------

.. automodule:: generativeaikit.pretraining.systems.parallel
   :members:

Greedy layer-wise pretraining
-----------------------------

.. automodule:: generativeaikit.pretraining.systems.greedy
   :members:

Fine-tuning and probes
----------------------

.. automodule:: generativeaikit.pretraining.systems.finetune
   :members:

Elastic weight consolidation
----------------------------

.. automodule:: generativeaikit.pretraining.systems.forgetting
   :members:

Few-shot tasks
--------------

.. automodule:: generativeaikit.pretraining.systems.fewshot
   :members:

Memorization and deduplication
------------------------------

.. automodule:: generativeaikit.pretraining.systems.memorization
   :members:

Quality filters for web text
----------------------------

.. automodule:: generativeaikit.pretraining.systems.quality
   :members:

Synthetic stories
-----------------

.. automodule:: generativeaikit.pretraining.systems.synthetic
   :members:

DoReMi
------

.. automodule:: generativeaikit.pretraining.systems.doremi
   :members:

Model collapse
--------------

.. automodule:: generativeaikit.pretraining.systems.collapse
   :members:

Utilities
---------

.. automodule:: generativeaikit.pretraining.utils.data
   :members:

Plots
-----

.. automodule:: generativeaikit.pretraining.visualizers.plots
   :members:
