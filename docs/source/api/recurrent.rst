generativeaikit.recurrent
=========================

.. include:: /_generated/nav/recurrent.rst

.. automodule:: generativeaikit.recurrent
   :no-members:

Recurrent networks and the linear-time sequence models that followed them: Hopfield
memories classical, dense and modern, Elman networks with hand-written backpropagation
through time and real-time recurrent learning, gradient-flow diagnostics, echo state
networks, LSTM, GRU, bidirectional and encoder-decoder models built on
:mod:`generativeaikit.neural`, and NumPy linear memories (linear attention, the delta rule and
DeltaNet, RWKV, retention, S4, Mamba, Mamba-2, Titans and exact flow linear
attention), each with a recurrent form and a parallel or chunked form that give the
same numbers. Every name below except the tasks and plots is also available directly
from ``generativeaikit.recurrent``. Plotting helpers live in
:mod:`generativeaikit.recurrent.visualizers`, which ``import generativeaikit`` does not load.

Results
-------

.. automodule:: generativeaikit.recurrent.core.base
   :members:

Hopfield memories
-----------------

.. automodule:: generativeaikit.recurrent.systems.hopfield
   :members:

Recurrent networks
------------------

.. automodule:: generativeaikit.recurrent.systems.rnn
   :members:

Backpropagation through time and real-time recurrent learning
-------------------------------------------------------------

.. automodule:: generativeaikit.recurrent.systems.through_time
   :members:

Gradient flow
-------------

.. automodule:: generativeaikit.recurrent.systems.gradient_flow
   :members:

Echo state networks
-------------------

.. automodule:: generativeaikit.recurrent.systems.reservoir
   :members:

Linear attention and fast weights
---------------------------------

.. automodule:: generativeaikit.recurrent.systems.linear_attention
   :members:

Delta rule, DeltaNet and EFLA
-----------------------------

.. automodule:: generativeaikit.recurrent.systems.delta
   :members:

RWKV
----

.. automodule:: generativeaikit.recurrent.systems.rwkv
   :members:

Retention
---------

.. automodule:: generativeaikit.recurrent.systems.retention
   :members:

Structured state spaces
-----------------------

.. automodule:: generativeaikit.recurrent.systems.ssm
   :members:

Selective scan
--------------

.. automodule:: generativeaikit.recurrent.systems.mamba
   :members:

State space duality
-------------------

.. automodule:: generativeaikit.recurrent.systems.ssd
   :members:

Titans
------

.. automodule:: generativeaikit.recurrent.systems.titans
   :members:

Associative recall and induction
--------------------------------

.. automodule:: generativeaikit.recurrent.systems.recall
   :members:

Tasks
-----

.. automodule:: generativeaikit.recurrent.utils.tasks
   :members:

Plots
-----

.. automodule:: generativeaikit.recurrent.visualizers
   :no-members:

.. automodule:: generativeaikit.recurrent.visualizers.plots
   :members:
