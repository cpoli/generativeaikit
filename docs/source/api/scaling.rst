llmkit.scaling
==============

.. include:: /_generated/nav/scaling.rst

.. automodule:: llmkit.scaling
   :no-members:

Every public name in ``core.base``, ``systems`` and ``utils`` is re-exported as
``llmkit.scaling.<name>``; for example ``llmkit.scaling.fit_chinchilla`` is
:func:`llmkit.scaling.systems.fitting.fit_chinchilla`. The learning-curve theory runs in
closed form or in milliseconds: teacher-student perceptrons, least squares, random
features and piecewise-linear regression on a manifold. Scaling laws are fitted to loss
tables of tiny :class:`~llmkit.neural.TinyGPT` sweeps that run once in
``scripts/checkpoints/scaling.py``; :func:`~llmkit.scaling.utils.checkpoints.checkpoint_table`
loads them (they hold losses, never weights). Plots live in
:mod:`llmkit.scaling.visualizers.plots`, which ``import llmkit`` does not load. The history
behind each module is in :doc:`/history/scaling_breakthroughs`.

Core types
----------

.. automodule:: llmkit.scaling.core.base
   :members:

Learning curves in theory
-------------------------

.. automodule:: llmkit.scaling.systems.learning_curves
   :members:

.. automodule:: llmkit.scaling.systems.double_descent
   :members:

.. automodule:: llmkit.scaling.systems.manifold
   :members:

Fitting scaling laws
--------------------

.. automodule:: llmkit.scaling.systems.fitting
   :members:

Compute allocation
------------------

.. automodule:: llmkit.scaling.systems.allocation
   :members:

Training sweeps
---------------

.. automodule:: llmkit.scaling.systems.training
   :members:

Emergence and test-time compute
-------------------------------

.. automodule:: llmkit.scaling.systems.emergence
   :members:

.. automodule:: llmkit.scaling.systems.test_time
   :members:

Grokking
--------

.. automodule:: llmkit.scaling.systems.grokking
   :members:

Optimizers and checkpoints
--------------------------

.. automodule:: llmkit.scaling.utils.optimize
   :members:

.. automodule:: llmkit.scaling.utils.checkpoints
   :members:

Plots
-----

.. automodule:: llmkit.scaling.visualizers.plots
   :members:
