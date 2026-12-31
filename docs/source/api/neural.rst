generativeaikit.neural
======================

.. include:: /_generated/nav/neural.rst

.. automodule:: generativeaikit.neural
   :no-members:

The autodiff engine that every other subpackage trains on: a tape-based reverse-mode
:class:`~generativeaikit.neural.Tensor`, differentiable operations with hand-written
vector-Jacobian products, fused layer primitives, modules and layers up to the pre-LN
Transformer block, initializers, optimizers, learning-rate schedules, a shared training
loop, a finite-difference gradient check and the reference ``TinyGPT``. Every name in
the engine sections below is also available directly from ``generativeaikit.neural``. The engine
is stable (PLAN.md D4): changes to it are additions that keep existing calls working.

:mod:`generativeaikit.neural.systems.history` is separate. It holds small standalone versions of
the historical mechanisms, written to show the idea rather than to train with, used by the
:doc:`/history/neural_breakthroughs` and their gallery examples: threshold logic, the
perceptron and LMS rules, forward-mode dual numbers, a constructive universal
approximator, depth and initialization probes, Nesterov's momentum, AdaGrad and RMSProp,
batch normalization, gradient checkpointing and the neural tangent kernel. Plotting helpers live in :mod:`generativeaikit.neural.visualizers.plots`, which
``import generativeaikit`` does not load.

Results
-------

.. automodule:: generativeaikit.neural.core.base
   :members:

Tensors and the tape
--------------------

.. automodule:: generativeaikit.neural.core.tensor
   :members:

Differentiable operations
-------------------------

.. automodule:: generativeaikit.neural.core.ops
   :members:

Fused primitives
----------------

.. automodule:: generativeaikit.neural.systems.functional
   :members:

Modules
-------

.. automodule:: generativeaikit.neural.systems.module
   :members:

Layers
------

.. automodule:: generativeaikit.neural.systems.layers
   :members:

Attention and the Transformer block
-----------------------------------

.. automodule:: generativeaikit.neural.systems.attention
   :members:

Initialization
--------------

.. automodule:: generativeaikit.neural.systems.init
   :members:

Optimizers
----------

.. automodule:: generativeaikit.neural.systems.optim
   :members:

Learning-rate schedules
-----------------------

.. automodule:: generativeaikit.neural.systems.schedules
   :members:

Training loop
-------------

.. automodule:: generativeaikit.neural.systems.train
   :members:

Gradient check
--------------

.. automodule:: generativeaikit.neural.systems.gradcheck
   :members:

TinyGPT
-------

.. automodule:: generativeaikit.neural.systems.gpt
   :members:

History: mechanisms for the gallery
-----------------------------------

.. automodule:: generativeaikit.neural.systems.history
   :no-members:

Results
~~~~~~~

.. automodule:: generativeaikit.neural.systems.history.base
   :members:

Threshold logic
~~~~~~~~~~~~~~~

.. automodule:: generativeaikit.neural.systems.history.threshold
   :members:

Perceptron and LMS
~~~~~~~~~~~~~~~~~~

.. automodule:: generativeaikit.neural.systems.history.perceptron
   :members:

Forward-mode differentiation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: generativeaikit.neural.systems.history.forward_mode
   :members:

Universal approximation
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: generativeaikit.neural.systems.history.universal
   :members:

Initialization and signal propagation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: generativeaikit.neural.systems.history.initialization
   :members:

Per-layer gradients
~~~~~~~~~~~~~~~~~~~

.. automodule:: generativeaikit.neural.systems.history.depth
   :members:

Momentum and adaptive learning rates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: generativeaikit.neural.systems.history.optimizers
   :members:

Batch normalization
~~~~~~~~~~~~~~~~~~~

.. automodule:: generativeaikit.neural.systems.history.batchnorm
   :members:

Gradient checkpointing
~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: generativeaikit.neural.systems.history.checkpoint
   :members:

Neural tangent kernel
~~~~~~~~~~~~~~~~~~~~~

.. automodule:: generativeaikit.neural.systems.history.tangent_kernel
   :members:

Plots
-----

.. automodule:: generativeaikit.neural.visualizers.plots
   :members:
