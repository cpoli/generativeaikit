llmkit.diffusion
================

.. include:: /_generated/nav/diffusion.rst

.. automodule:: llmkit.diffusion
   :no-members:

Every public name in ``core.base``, ``systems`` and ``utils`` is re-exported as
``llmkit.diffusion.<name>``; for example ``llmkit.diffusion.ddim_sample`` is
:func:`llmkit.diffusion.systems.ddim.ddim_sample`. Theory runs on a
:class:`~llmkit.diffusion.core.base.GaussianMixture`, whose noised score and denoiser are
exact at every noise level, so a learned network can be checked against the truth. Samplers
take a plain function (an ``eps``, score, denoiser or ``x0`` predictor) and return
:class:`~llmkit.diffusion.core.base.Samples`; the ``model_*`` helpers wrap a trained network
as such a function. The image and text models load bundled checkpoints with
:func:`~llmkit.diffusion.utils.checkpoint_state`. Plots live in
:mod:`llmkit.diffusion.visualizers.plots`, which ``import llmkit`` does not load. The history
behind each module is in :doc:`/history/diffusion_breakthroughs`.

Core types
----------

.. automodule:: llmkit.diffusion.core.base
   :members:

Noise schedules and exact noise
-------------------------------

.. automodule:: llmkit.diffusion.systems.schedules
   :members:

Score matching
--------------

.. automodule:: llmkit.diffusion.systems.score_matching
   :members:

Langevin samplers
-----------------

.. automodule:: llmkit.diffusion.systems.langevin
   :members:

The variational bound
---------------------

.. automodule:: llmkit.diffusion.systems.bound
   :members:

DDPM
----

.. automodule:: llmkit.diffusion.systems.ddpm
   :members:

DDIM
----

.. automodule:: llmkit.diffusion.systems.ddim
   :members:

Score SDEs and likelihoods
--------------------------

.. automodule:: llmkit.diffusion.systems.sde
   :members:

Improved DDPM variances
-----------------------

.. automodule:: llmkit.diffusion.systems.improved
   :members:

Guidance
--------

.. automodule:: llmkit.diffusion.systems.guidance
   :members:

EDM
---

.. automodule:: llmkit.diffusion.systems.edm
   :members:

Progressive distillation
------------------------

.. automodule:: llmkit.diffusion.systems.distill
   :members:

Consistency models
------------------

.. automodule:: llmkit.diffusion.systems.consistency
   :members:

Discrete diffusion (D3PM)
-------------------------

.. automodule:: llmkit.diffusion.systems.d3pm
   :members:

Masked diffusion language models
--------------------------------

.. automodule:: llmkit.diffusion.systems.masked
   :members:

Continuous latent diffusion language models
-------------------------------------------

.. automodule:: llmkit.diffusion.systems.cola
   :members:

Networks
--------

.. automodule:: llmkit.diffusion.systems.networks
   :members:

Metrics and checkpoints
-----------------------

.. automodule:: llmkit.diffusion.utils.metrics
   :members:

.. automodule:: llmkit.diffusion.utils.checkpoints
   :members:

Plots
-----

.. automodule:: llmkit.diffusion.visualizers.plots
   :members:
