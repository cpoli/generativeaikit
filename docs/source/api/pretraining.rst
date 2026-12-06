generativeaikit.pretraining
===========================

.. include:: /_generated/nav/pretraining.rst

.. automodule:: generativeaikit.pretraining
   :no-members:

Pretraining objectives, optimization and data for tiny language models. Every
objective is a collator, a function from a batch of token windows to an
:class:`~generativeaikit.pretraining.core.base.ObjectiveBatch` of inputs and targets, applied to
one shared :class:`~generativeaikit.pretraining.systems.model.TinyTransformer`. The objectives
are causal LM, masked LM, span corruption, fill-in-the-middle, multi-token prediction
and replaced-token detection. Around them sit learning-rate schedules (SGDR, warmup,
slanted triangular, warmup-stable-decay), float16 numerics with loss scaling, μP and
the Muon optimizer, fine-tuning and probing helpers, memorization and deduplication,
and DoReMi domain weights. Every name in the sections below except ``utils`` and the
plots is also available directly from ``generativeaikit.pretraining``.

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

Schedules
---------

.. automodule:: generativeaikit.pretraining.systems.schedules
   :members:

Mixed precision
---------------

.. automodule:: generativeaikit.pretraining.systems.precision
   :members:

Optimizers: Muon and scaled Adam
--------------------------------

.. automodule:: generativeaikit.pretraining.systems.optim
   :members:

μP
--

.. automodule:: generativeaikit.pretraining.systems.mup
   :members:

Fine-tuning and probes
----------------------

.. automodule:: generativeaikit.pretraining.systems.finetune
   :members:

Memorization and deduplication
------------------------------

.. automodule:: generativeaikit.pretraining.systems.memorization
   :members:

DoReMi
------

.. automodule:: generativeaikit.pretraining.systems.doremi
   :members:

Utilities
---------

.. automodule:: generativeaikit.pretraining.utils.data
   :members:

Plots
-----

.. automodule:: generativeaikit.pretraining.visualizers.plots
   :members:
