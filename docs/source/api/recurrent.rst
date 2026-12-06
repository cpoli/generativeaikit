llmkit.recurrent
================

.. include:: /_generated/nav/recurrent.rst

.. automodule:: llmkit.recurrent
   :no-members:

Recurrent networks and the linear-time sequence models that followed them: Hopfield
memories classical and modern, Elman networks with hand-written backpropagation
through time, gradient-flow diagnostics, LSTM, GRU and encoder-decoder models built on
:mod:`llmkit.neural`, and NumPy linear memories (linear attention, the delta rule and
DeltaNet, RWKV, retention, S4, Mamba, Mamba-2, Titans and exact flow linear
attention), each with a recurrent form and a parallel or chunked form that give the
same numbers. Every name below except the tasks and plots is also available directly
from ``llmkit.recurrent``. Plotting helpers live in
:mod:`llmkit.recurrent.visualizers`, which ``import llmkit`` does not load.

Results
-------

.. automodule:: llmkit.recurrent.core.base
   :members:

Hopfield memories
-----------------

.. automodule:: llmkit.recurrent.systems.hopfield
   :members:

Recurrent networks
------------------

.. automodule:: llmkit.recurrent.systems.rnn
   :members:

Backpropagation through time
----------------------------

.. automodule:: llmkit.recurrent.systems.through_time
   :members:

Gradient flow
-------------

.. automodule:: llmkit.recurrent.systems.gradient_flow
   :members:

Linear attention and fast weights
---------------------------------

.. automodule:: llmkit.recurrent.systems.linear_attention
   :members:

Delta rule, DeltaNet and EFLA
-----------------------------

.. automodule:: llmkit.recurrent.systems.delta
   :members:

RWKV
----

.. automodule:: llmkit.recurrent.systems.rwkv
   :members:

Retention
---------

.. automodule:: llmkit.recurrent.systems.retention
   :members:

Structured state spaces
-----------------------

.. automodule:: llmkit.recurrent.systems.ssm
   :members:

Selective scan
--------------

.. automodule:: llmkit.recurrent.systems.mamba
   :members:

State space duality
-------------------

.. automodule:: llmkit.recurrent.systems.ssd
   :members:

Titans
------

.. automodule:: llmkit.recurrent.systems.titans
   :members:

Associative recall and induction
--------------------------------

.. automodule:: llmkit.recurrent.systems.recall
   :members:

Tasks
-----

.. automodule:: llmkit.recurrent.utils.tasks
   :members:

Plots
-----

.. automodule:: llmkit.recurrent.visualizers
   :no-members:

.. automodule:: llmkit.recurrent.visualizers.plots
   :members:
