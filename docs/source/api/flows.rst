llmkit.flows
============

.. include:: /_generated/nav/flows.rst

.. automodule:: llmkit.flows
   :no-members:

Every public name in ``core.base``, ``systems`` and ``utils`` is re-exported as
``llmkit.flows.<name>``; for example ``llmkit.flows.CNF`` is
:class:`llmkit.flows.systems.continuous.CNF`. Every flow is a
:class:`~llmkit.flows.core.base.Flow` with ``forward`` (data to base), ``inverse`` and
``log_det``, and the tests compare each log-determinant with
:func:`~llmkit.flows.utils.brute_force_log_det`. Continuous flows integrate with
fixed-step RK4 and backpropagate directly through the solver; matching methods train a
velocity field (usually a :class:`~llmkit.flows.systems.networks.TanhMLP`) by regression
and sample it with :func:`~llmkit.flows.systems.matching.integrate`. Plots live in
:mod:`llmkit.flows.visualizers.plots`, which ``import llmkit`` does not load. The history
behind each module is in :doc:`/history/flows_breakthroughs`.

Core types
----------

.. automodule:: llmkit.flows.core.base
   :members:

Gaussianization
---------------

.. automodule:: llmkit.flows.systems.gaussianization
   :members:

Coupling layers
---------------

.. automodule:: llmkit.flows.systems.coupling
   :members:

Glow layers
-----------

.. automodule:: llmkit.flows.systems.glow
   :members:

Autoregressive flows
--------------------

.. automodule:: llmkit.flows.systems.autoregressive
   :members:

Spline flows
------------

.. automodule:: llmkit.flows.systems.splines
   :members:

Planar flows
------------

.. automodule:: llmkit.flows.systems.planar
   :members:

Continuous normalizing flows
----------------------------

.. automodule:: llmkit.flows.systems.continuous
   :members:

Invertible residual networks
----------------------------

.. automodule:: llmkit.flows.systems.iresnet
   :members:

Flow matching
-------------

.. automodule:: llmkit.flows.systems.matching
   :members:

Networks
--------

.. automodule:: llmkit.flows.systems.networks
   :members:

Training
--------

.. automodule:: llmkit.flows.systems.training
   :members:

Energies and Boltzmann generators
---------------------------------

.. automodule:: llmkit.flows.systems.energies
   :members:

.. automodule:: llmkit.flows.systems.boltzmann
   :members:

Utilities
---------

.. automodule:: llmkit.flows.utils
   :members:

Plots
-----

.. automodule:: llmkit.flows.visualizers.plots
   :members:
