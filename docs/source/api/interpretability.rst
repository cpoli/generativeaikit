llmkit.interpretability
=======================

.. include:: /_generated/nav/interpretability.rst

.. automodule:: llmkit.interpretability
   :no-members:

Tools for opening up the models of the other domains, at a size where every claim can be
checked against the truth. Hooks expose any activation of a model for caching or
replacement. The attribution methods (saliency, occlusion, the deconvnet, LIME, SHAP,
integrated gradients and TCAV) explain a small convolutional classifier of shape images,
and Kernel SHAP is checked against exact Shapley values on four features. The
representation tools are linear probes, the logit and tuned lenses, and steering and
reading vectors. The circuit tools cover the QK and OV circuits, composition scores,
induction heads, activation patching, causal tracing and ROME. The feature tools are toy
models of superposition, sparse autoencoders and transcoders, and attribution graphs
built from transcoders. Grokking comes with its Fourier progress measures.

Every name below is also available directly from ``llmkit.interpretability``. The
bundled models load with :func:`llmkit.interpretability.utils.checkpoints.checkpoint`.
Plotting helpers live in :mod:`llmkit.interpretability.visualizers.plots`, which
``import llmkit`` does not load.

Results
-------

.. automodule:: llmkit.interpretability.core.base
   :members:

Hooks
-----

.. automodule:: llmkit.interpretability.systems.hooks
   :members:

A hooked transformer
--------------------

.. automodule:: llmkit.interpretability.systems.transformer
   :members:

Tasks
-----

.. automodule:: llmkit.interpretability.systems.tasks
   :members:

Gradient and perturbation attribution
-------------------------------------

.. automodule:: llmkit.interpretability.systems.attribution
   :members:

Surrogates and Shapley values
-----------------------------

.. automodule:: llmkit.interpretability.systems.surrogates
   :members:

Concept activation vectors
--------------------------

.. automodule:: llmkit.interpretability.systems.concepts
   :members:

Attention as explanation
------------------------

.. automodule:: llmkit.interpretability.systems.attention
   :members:

Probes and lenses
-----------------

.. automodule:: llmkit.interpretability.systems.probes
   :members:

Circuits
--------

.. automodule:: llmkit.interpretability.systems.circuits
   :members:

Activation patching and causal tracing
--------------------------------------

.. automodule:: llmkit.interpretability.systems.patching
   :members:

Model editing and steering
--------------------------

.. automodule:: llmkit.interpretability.systems.editing
   :members:

Superposition
-------------

.. automodule:: llmkit.interpretability.systems.superposition
   :members:

Sparse dictionaries and attribution graphs
------------------------------------------

.. automodule:: llmkit.interpretability.systems.dictionaries
   :members:

Grokking
--------

.. automodule:: llmkit.interpretability.systems.grokking
   :members:

Checkpoints and models
----------------------

.. automodule:: llmkit.interpretability.utils.checkpoints
   :members:

.. automodule:: llmkit.interpretability.utils.models
   :members:

Visualizers
-----------

.. automodule:: llmkit.interpretability.visualizers.plots
   :members:
