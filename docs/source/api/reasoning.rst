generativeaikit.reasoning
=========================

.. include:: /_generated/nav/reasoning.rst

.. automodule:: generativeaikit.reasoning
   :no-members:

Reasoning at inference time, on problems whose every step can be checked: multi-digit
addition written with or without a scratchpad, multiplication, bit-string parity, table
lookups, invented facts, a subtraction game and the game of 24. Every public name in ``core.base`` and ``systems`` is re-exported as
``generativeaikit.reasoning.<name>``; for example ``generativeaikit.reasoning.self_consistency`` is
:func:`generativeaikit.reasoning.systems.verifiers.self_consistency`. Text models are
:class:`~generativeaikit.neural.TinyGPT` instances over
``VOCAB``, trained by
:func:`~generativeaikit.reasoning.systems.lm.fit` and decoded by
:func:`~generativeaikit.reasoning.systems.lm.complete`; final answers are checked with
``generativeaikit.datasets.verify``. Bundled models load with
:func:`~generativeaikit.reasoning.utils.checkpoints.load_model`. Plots live in
:mod:`generativeaikit.reasoning.visualizers.plots`, which ``import generativeaikit`` does not load. The
history behind each module is in :doc:`/history/reasoning_breakthroughs`.

Core types
----------

.. automodule:: generativeaikit.reasoning.core.base
   :members:

Text formats
------------

.. automodule:: generativeaikit.reasoning.systems.formats
   :members:

Language models
---------------

.. automodule:: generativeaikit.reasoning.systems.backbone
   :members:

.. automodule:: generativeaikit.reasoning.systems.lm
   :members:

Prompting and budget forcing
----------------------------

.. automodule:: generativeaikit.reasoning.systems.prompting
   :members:

Sampling, voting and verifiers
------------------------------

.. automodule:: generativeaikit.reasoning.systems.verifiers
   :members:

Self-correction
---------------

.. automodule:: generativeaikit.reasoning.systems.self_correction
   :members:

Self-taught reasoning
---------------------

.. automodule:: generativeaikit.reasoning.systems.star
   :members:

Search
------

.. automodule:: generativeaikit.reasoning.systems.search
   :members:

Learning to search by self-play
-------------------------------

.. automodule:: generativeaikit.reasoning.systems.self_play
   :members:

In-context learning as Bayesian inference
-----------------------------------------

.. automodule:: generativeaikit.reasoning.systems.concepts
   :members:

In-context regression
---------------------

.. automodule:: generativeaikit.reasoning.systems.icl
   :members:

Expressivity
------------

.. automodule:: generativeaikit.reasoning.systems.expressivity
   :members:

Limits of composing steps
-------------------------

.. automodule:: generativeaikit.reasoning.systems.compositionality
   :members:

Faithfulness
------------

.. automodule:: generativeaikit.reasoning.systems.faithfulness
   :members:

Continuous thought
------------------

.. automodule:: generativeaikit.reasoning.systems.coconut
   :members:

What demonstrations teach
-------------------------

.. automodule:: generativeaikit.reasoning.systems.demonstrations
   :members:

Irrelevant context
------------------

.. automodule:: generativeaikit.reasoning.systems.distractors
   :members:

The reversal curse
------------------

.. automodule:: generativeaikit.reasoning.systems.reversal
   :members:

Filler tokens
-------------

.. automodule:: generativeaikit.reasoning.systems.fillers
   :members:

Monitoring the chain of thought
-------------------------------

.. automodule:: generativeaikit.reasoning.systems.monitoring
   :members:

Checkpoints
-----------

.. automodule:: generativeaikit.reasoning.utils.checkpoints
   :members:

Plots
-----

.. automodule:: generativeaikit.reasoning.visualizers.plots
   :members:
