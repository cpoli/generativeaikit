generativeaikit.diffusion
=========================

.. include:: /_generated/nav/diffusion.rst

.. automodule:: generativeaikit.diffusion
   :no-members:

Every public name in ``core.base``, ``systems`` and ``utils`` is re-exported as
``generativeaikit.diffusion.<name>``; for example ``generativeaikit.diffusion.ddim_sample`` is
:func:`generativeaikit.diffusion.systems.ddim.ddim_sample`. Theory runs on a
:class:`~generativeaikit.diffusion.core.base.GaussianMixture`, whose noised score and denoiser are
exact at every noise level, so a learned network can be checked against the truth. Samplers
take a plain function (an ``eps``, score, denoiser or ``x0`` predictor) and return
:class:`~generativeaikit.diffusion.core.base.Samples`; the ``model_*`` helpers wrap a trained network
as such a function. The image and text models load bundled checkpoints with
:func:`~generativeaikit.diffusion.utils.checkpoint_state`. Plots live in
:mod:`generativeaikit.diffusion.visualizers.plots`, which ``import generativeaikit`` does not load. The history
behind each module is in :doc:`/history/diffusion_breakthroughs`.

Core types
----------

.. automodule:: generativeaikit.diffusion.core.base
   :members:

Noise schedules and exact noise
-------------------------------

.. automodule:: generativeaikit.diffusion.systems.schedules
   :members:

Score matching
--------------

.. automodule:: generativeaikit.diffusion.systems.score_matching
   :members:

Langevin samplers
-----------------

.. automodule:: generativeaikit.diffusion.systems.langevin
   :members:

The variational bound
---------------------

.. automodule:: generativeaikit.diffusion.systems.bound
   :members:

DDPM
----

.. automodule:: generativeaikit.diffusion.systems.ddpm
   :members:

DDIM
----

.. automodule:: generativeaikit.diffusion.systems.ddim
   :members:

Score SDEs and likelihoods
--------------------------

.. automodule:: generativeaikit.diffusion.systems.sde
   :members:

Improved DDPM variances
-----------------------

.. automodule:: generativeaikit.diffusion.systems.improved
   :members:

Guidance
--------

.. automodule:: generativeaikit.diffusion.systems.guidance
   :members:

EDM
---

.. automodule:: generativeaikit.diffusion.systems.edm
   :members:

Progressive distillation
------------------------

.. automodule:: generativeaikit.diffusion.systems.distill
   :members:

Consistency models
------------------

.. automodule:: generativeaikit.diffusion.systems.consistency
   :members:

Discrete diffusion (D3PM)
-------------------------

.. automodule:: generativeaikit.diffusion.systems.d3pm
   :members:

Masked diffusion language models
--------------------------------

.. automodule:: generativeaikit.diffusion.systems.masked
   :members:

Continuous latent diffusion language models
-------------------------------------------

.. automodule:: generativeaikit.diffusion.systems.cola
   :members:

Denoising from the score
------------------------

.. automodule:: generativeaikit.diffusion.systems.denoising
   :members:

Fast ODE solvers
----------------

.. automodule:: generativeaikit.diffusion.systems.solvers
   :members:

Editing and inverse problems
----------------------------

.. automodule:: generativeaikit.diffusion.systems.inverse
   :members:

Variational diffusion models
----------------------------

.. automodule:: generativeaikit.diffusion.systems.vdm
   :members:

Masked and score-entropy text diffusion
---------------------------------------

.. automodule:: generativeaikit.diffusion.systems.sedd
   :members:

ControlNet
----------

.. automodule:: generativeaikit.diffusion.systems.controlnet
   :members:

Distribution matching distillation
----------------------------------

.. automodule:: generativeaikit.diffusion.systems.dmd
   :members:

Networks
--------

.. automodule:: generativeaikit.diffusion.systems.networks
   :members:

Metrics and checkpoints
-----------------------

.. automodule:: generativeaikit.diffusion.utils.metrics
   :members:

.. automodule:: generativeaikit.diffusion.utils.checkpoints
   :members:

Plots
-----

.. automodule:: generativeaikit.diffusion.visualizers.plots
   :members:
