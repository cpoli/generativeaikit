generativeaikit.flows
=====================

.. include:: /_generated/nav/flows.rst

.. automodule:: generativeaikit.flows
   :no-members:

Every public name in ``core.base``, ``systems`` and ``utils`` is re-exported as
``generativeaikit.flows.<name>``; for example ``generativeaikit.flows.CNF`` is
:class:`generativeaikit.flows.systems.continuous.CNF`. Every flow is a
:class:`~generativeaikit.flows.core.base.Flow` with ``forward`` (data to base), ``inverse`` and
``log_det``, and the tests compare each log-determinant with
:func:`~generativeaikit.flows.utils.brute_force_log_det`. Continuous flows integrate with
fixed-step RK4 and backpropagate directly through the solver; matching methods train a
velocity field (usually a :class:`~generativeaikit.flows.systems.networks.TanhMLP`) by regression
and sample it with :func:`~generativeaikit.flows.systems.matching.integrate`. Plots live in
:mod:`generativeaikit.flows.visualizers.plots`, which ``import generativeaikit`` does not load. The history
behind each module is in :doc:`/history/flows_breakthroughs`.

Core types
----------

.. automodule:: generativeaikit.flows.core.base
   :members:

Gaussianization
---------------

.. automodule:: generativeaikit.flows.systems.gaussianization
   :members:

Coupling layers
---------------

.. automodule:: generativeaikit.flows.systems.coupling
   :members:

Glow layers
-----------

.. automodule:: generativeaikit.flows.systems.glow
   :members:

Autoregressive flows
--------------------

.. automodule:: generativeaikit.flows.systems.autoregressive
   :members:

Neural autoregressive flows
---------------------------

.. automodule:: generativeaikit.flows.systems.naf
   :members:

Spline flows
------------

.. automodule:: generativeaikit.flows.systems.splines
   :members:

Planar flows
------------

.. automodule:: generativeaikit.flows.systems.planar
   :members:

Continuous normalizing flows
----------------------------

.. automodule:: generativeaikit.flows.systems.continuous
   :members:

Augmented neural ODEs
---------------------

.. automodule:: generativeaikit.flows.systems.augmented
   :members:

Invertible residual networks
----------------------------

.. automodule:: generativeaikit.flows.systems.iresnet
   :members:

Equivariant flows
-----------------

.. automodule:: generativeaikit.flows.systems.equivariant
   :members:

Flow matching
-------------

.. automodule:: generativeaikit.flows.systems.matching
   :members:

Flows on tori and spheres
-------------------------

.. automodule:: generativeaikit.flows.systems.manifolds
   :members:

Networks
--------

.. automodule:: generativeaikit.flows.systems.networks
   :members:

Training
--------

.. automodule:: generativeaikit.flows.systems.training
   :members:

Dequantization
--------------

.. automodule:: generativeaikit.flows.systems.dequantization
   :members:

Likelihood and typicality
-------------------------

.. automodule:: generativeaikit.flows.systems.typicality
   :members:

Energies and Boltzmann generators
---------------------------------

.. automodule:: generativeaikit.flows.systems.energies
   :members:

.. automodule:: generativeaikit.flows.systems.boltzmann
   :members:

Utilities
---------

.. automodule:: generativeaikit.flows.utils
   :members:

Plots
-----

.. automodule:: generativeaikit.flows.visualizers.plots
   :members:
