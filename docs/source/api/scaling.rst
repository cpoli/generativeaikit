generativeaikit.scaling
=======================

.. include:: /_generated/nav/scaling.rst

.. automodule:: generativeaikit.scaling
   :no-members:

Every public name in ``core.base``, ``systems`` and ``utils`` is re-exported as
``generativeaikit.scaling.<name>``; for example ``generativeaikit.scaling.fit_chinchilla`` is
:func:`generativeaikit.scaling.systems.fitting.fit_chinchilla`. The learning-curve theory runs in
closed form or in seconds: teacher-student perceptrons, least squares, random features,
piecewise-linear regression on a manifold, power-law spectra and discrete quanta. Scaling laws are fitted to loss
tables of tiny :class:`~generativeaikit.neural.TinyGPT` sweeps that run once in
``scripts/checkpoints/scaling.py``; :func:`~generativeaikit.scaling.utils.checkpoints.checkpoint_table`
loads them (they hold losses, never weights). Plots live in
:mod:`generativeaikit.scaling.visualizers.plots`, which ``import generativeaikit`` does not load. The history
behind each module is in :doc:`/history/scaling_breakthroughs`.

Core types
----------

.. automodule:: generativeaikit.scaling.core.base
   :members:

Learning curves in theory
-------------------------

.. automodule:: generativeaikit.scaling.systems.learning_curves
   :members:

.. automodule:: generativeaikit.scaling.systems.double_descent
   :members:

.. automodule:: generativeaikit.scaling.systems.manifold
   :members:

.. automodule:: generativeaikit.scaling.systems.explained
   :members:

.. automodule:: generativeaikit.scaling.systems.pruning
   :members:

.. automodule:: generativeaikit.scaling.systems.quanta
   :members:

Fitting scaling laws
--------------------

.. automodule:: generativeaikit.scaling.systems.fitting
   :members:

.. automodule:: generativeaikit.scaling.systems.extrapolation
   :members:

.. automodule:: generativeaikit.scaling.systems.routing
   :members:

.. automodule:: generativeaikit.scaling.systems.precision
   :members:

.. automodule:: generativeaikit.scaling.systems.broken
   :members:

Compute allocation
------------------

.. automodule:: generativeaikit.scaling.systems.allocation
   :members:

.. automodule:: generativeaikit.scaling.systems.batch_size
   :members:

Training sweeps
---------------

.. automodule:: generativeaikit.scaling.systems.training
   :members:

Emergence and test-time compute
-------------------------------

.. automodule:: generativeaikit.scaling.systems.emergence
   :members:

.. automodule:: generativeaikit.scaling.systems.test_time
   :members:

Grokking
--------

.. automodule:: generativeaikit.scaling.systems.grokking
   :members:

Optimizers and checkpoints
--------------------------

.. automodule:: generativeaikit.scaling.utils.optimize
   :members:

.. automodule:: generativeaikit.scaling.utils.checkpoints
   :members:

Plots
-----

.. automodule:: generativeaikit.scaling.visualizers.plots
   :members:
