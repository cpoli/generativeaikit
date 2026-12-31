generativeaikit.interpretability
================================

.. include:: /_generated/nav/interpretability.rst

.. automodule:: generativeaikit.interpretability
   :no-members:

Tools for opening up the models of the other domains, at a size where every claim can be
checked against the truth. Hooks expose any activation of a model for caching or
replacement. The attribution methods (saliency, occlusion, the deconvnet, LIME, SHAP,
integrated gradients and TCAV) explain a small convolutional classifier of shape images,
and Kernel SHAP is checked against exact Shapley values on four features. Relevance
propagation and DeepLIFT split a score exactly, Grad-CAM locates it in a convolutional
network, influence functions trace it to training examples, and randomizing the weights
tests whether a map depends on the model at all. The
representation tools are linear probes, the logit and tuned lenses, and steering and
reading vectors, with control tasks to tell what a probe memorized. The circuit tools cover the QK and OV circuits, composition scores,
induction heads, activation patching, causal tracing, ROME and interchange interventions, which test a
whole algorithm. The feature tools are activation maximization, toy
models of superposition, sparse autoencoders and transcoders, and attribution graphs
built from transcoders. Grokking comes with its Fourier progress measures.

Every name below is also available directly from ``generativeaikit.interpretability``. The
bundled models load with :func:`generativeaikit.interpretability.utils.checkpoints.checkpoint`.
Plotting helpers live in :mod:`generativeaikit.interpretability.visualizers.plots`, which
``import generativeaikit`` does not load.

Results
-------

.. automodule:: generativeaikit.interpretability.core.base
   :members:

Hooks
-----

.. automodule:: generativeaikit.interpretability.systems.hooks
   :members:

A hooked transformer
--------------------

.. automodule:: generativeaikit.interpretability.systems.transformer
   :members:

Tasks
-----

.. automodule:: generativeaikit.interpretability.systems.tasks
   :members:

Gradient and perturbation attribution
-------------------------------------

.. automodule:: generativeaikit.interpretability.systems.attribution
   :members:

Relevance propagation and DeepLIFT
----------------------------------

.. automodule:: generativeaikit.interpretability.systems.relevance
   :members:

Grad-CAM
--------

.. automodule:: generativeaikit.interpretability.systems.gradcam
   :members:

Sanity checks for saliency maps
-------------------------------

.. automodule:: generativeaikit.interpretability.systems.sanity
   :members:

Influence functions
-------------------

.. automodule:: generativeaikit.interpretability.systems.influence
   :members:

Surrogates and Shapley values
-----------------------------

.. automodule:: generativeaikit.interpretability.systems.surrogates
   :members:

Concept activation vectors
--------------------------

.. automodule:: generativeaikit.interpretability.systems.concepts
   :members:

Attention as explanation
------------------------

.. automodule:: generativeaikit.interpretability.systems.attention
   :members:

Probes and lenses
-----------------

.. automodule:: generativeaikit.interpretability.systems.probes
   :members:

Control tasks for probes
------------------------

.. automodule:: generativeaikit.interpretability.systems.control
   :members:

Circuits
--------

.. automodule:: generativeaikit.interpretability.systems.circuits
   :members:

Activation patching and causal tracing
--------------------------------------

.. automodule:: generativeaikit.interpretability.systems.patching
   :members:

Causal abstraction
------------------

.. automodule:: generativeaikit.interpretability.systems.abstraction
   :members:

Model editing and steering
--------------------------

.. automodule:: generativeaikit.interpretability.systems.editing
   :members:

Activation maximization
-----------------------

.. automodule:: generativeaikit.interpretability.systems.visualization
   :members:

Superposition
-------------

.. automodule:: generativeaikit.interpretability.systems.superposition
   :members:

Sparse dictionaries and attribution graphs
------------------------------------------

.. automodule:: generativeaikit.interpretability.systems.dictionaries
   :members:

Grokking
--------

.. automodule:: generativeaikit.interpretability.systems.grokking
   :members:

Checkpoints and models
----------------------

.. automodule:: generativeaikit.interpretability.utils.checkpoints
   :members:

.. automodule:: generativeaikit.interpretability.utils.models
   :members:

Visualizers
-----------

.. automodule:: generativeaikit.interpretability.visualizers.plots
   :members:
