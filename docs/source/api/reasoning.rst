llmkit.reasoning
================

.. include:: /_generated/nav/reasoning.rst

.. automodule:: llmkit.reasoning
   :no-members:

Reasoning at inference time, on problems whose every step can be checked: multi-digit
addition written with or without a scratchpad, bit-string parity, a subtraction game and
the game of 24. Every public name in ``core.base`` and ``systems`` is re-exported as
``llmkit.reasoning.<name>``; for example ``llmkit.reasoning.self_consistency`` is
:func:`llmkit.reasoning.systems.verifiers.self_consistency`. Text models are
:class:`~llmkit.neural.TinyGPT` instances over
``VOCAB``, trained by
:func:`~llmkit.reasoning.systems.lm.fit` and decoded by
:func:`~llmkit.reasoning.systems.lm.complete`; final answers are checked with
``llmkit.datasets.verify``. Bundled models load with
:func:`~llmkit.reasoning.utils.checkpoints.load_model`. Plots live in
:mod:`llmkit.reasoning.visualizers.plots`, which ``import llmkit`` does not load. The
history behind each module is in :doc:`/history/reasoning_breakthroughs`.

Core types
----------

.. automodule:: llmkit.reasoning.core.base
   :members:

Text formats
------------

.. automodule:: llmkit.reasoning.systems.formats
   :members:

Language models
---------------

.. automodule:: llmkit.reasoning.systems.backbone
   :members:

.. automodule:: llmkit.reasoning.systems.lm
   :members:

Prompting and budget forcing
----------------------------

.. automodule:: llmkit.reasoning.systems.prompting
   :members:

Sampling, voting and verifiers
------------------------------

.. automodule:: llmkit.reasoning.systems.verifiers
   :members:

Self-taught reasoning
---------------------

.. automodule:: llmkit.reasoning.systems.star
   :members:

Search
------

.. automodule:: llmkit.reasoning.systems.search
   :members:

In-context regression
---------------------

.. automodule:: llmkit.reasoning.systems.icl
   :members:

Expressivity
------------

.. automodule:: llmkit.reasoning.systems.expressivity
   :members:

Faithfulness
------------

.. automodule:: llmkit.reasoning.systems.faithfulness
   :members:

Continuous thought
------------------

.. automodule:: llmkit.reasoning.systems.coconut
   :members:

Checkpoints
-----------

.. automodule:: llmkit.reasoning.utils.checkpoints
   :members:

Plots
-----

.. automodule:: llmkit.reasoning.visualizers.plots
   :members:
