llmkit.neural
=============

.. include:: /_generated/nav/neural.rst

.. automodule:: llmkit.neural
   :no-members:

The autodiff engine that every other subpackage trains on: a tape-based reverse-mode
:class:`~llmkit.neural.Tensor`, differentiable operations with hand-written
vector-Jacobian products, fused layer primitives, modules and layers up to the pre-LN
Transformer block, initializers, optimizers, learning-rate schedules, a shared training
loop, a finite-difference gradient check and the reference ``TinyGPT``. Every name in
the engine sections below is also available directly from ``llmkit.neural``. The engine
is frozen (PLAN.md D4): its names and behaviour do not change between domain sessions.

:mod:`llmkit.neural.systems.history` is separate. It holds small standalone versions of
the historical mechanisms that the engine does not ship, used by the
:doc:`/history/neural_breakthroughs` and their gallery examples: threshold logic, the
perceptron and LMS rules, forward-mode dual numbers, a constructive universal
approximator, depth and initialization probes, batch normalization and gradient
checkpointing. Plotting helpers live in :mod:`llmkit.neural.visualizers.plots`, which
``import llmkit`` does not load.

Results
-------

.. automodule:: llmkit.neural.core.base
   :members:

Tensors and the tape
--------------------

.. automodule:: llmkit.neural.core.tensor
   :members:

Differentiable operations
-------------------------

.. automodule:: llmkit.neural.core.ops
   :members:

Fused primitives
----------------

.. automodule:: llmkit.neural.systems.functional
   :members:

Modules
-------

.. automodule:: llmkit.neural.systems.module
   :members:

Layers
------

.. automodule:: llmkit.neural.systems.layers
   :members:

Attention and the Transformer block
-----------------------------------

.. automodule:: llmkit.neural.systems.attention
   :members:

Initialization
--------------

.. automodule:: llmkit.neural.systems.init
   :members:

Optimizers
----------

.. automodule:: llmkit.neural.systems.optim
   :members:

Learning-rate schedules
-----------------------

.. automodule:: llmkit.neural.systems.schedules
   :members:

Training loop
-------------

.. automodule:: llmkit.neural.systems.train
   :members:

Gradient check
--------------

.. automodule:: llmkit.neural.systems.gradcheck
   :members:

TinyGPT
-------

.. automodule:: llmkit.neural.systems.gpt
   :members:

History: mechanisms for the gallery
-----------------------------------

.. automodule:: llmkit.neural.systems.history
   :no-members:

Results
~~~~~~~

.. automodule:: llmkit.neural.systems.history.base
   :members:

Threshold logic
~~~~~~~~~~~~~~~

.. automodule:: llmkit.neural.systems.history.threshold
   :members:

Perceptron and LMS
~~~~~~~~~~~~~~~~~~

.. automodule:: llmkit.neural.systems.history.perceptron
   :members:

Forward-mode differentiation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: llmkit.neural.systems.history.forward_mode
   :members:

Universal approximation
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: llmkit.neural.systems.history.universal
   :members:

Initialization and signal propagation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: llmkit.neural.systems.history.initialization
   :members:

Per-layer gradients
~~~~~~~~~~~~~~~~~~~

.. automodule:: llmkit.neural.systems.history.depth
   :members:

Batch normalization
~~~~~~~~~~~~~~~~~~~

.. automodule:: llmkit.neural.systems.history.batchnorm
   :members:

Gradient checkpointing
~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: llmkit.neural.systems.history.checkpoint
   :members:

Plots
-----

.. automodule:: llmkit.neural.visualizers.plots
   :members:
