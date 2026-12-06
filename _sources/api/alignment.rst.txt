generativeaikit.alignment
=========================

.. include:: /_generated/nav/alignment.rst

.. automodule:: generativeaikit.alignment
   :no-members:

Every public name in ``core.base``, ``systems`` and ``utils`` is re-exported as
``generativeaikit.alignment.<name>``; for example ``generativeaikit.alignment.dpo_loss`` is
:func:`generativeaikit.alignment.systems.direct.dpo_loss`. Everything works on three-digit addition
through one fixed pipeline: :func:`~generativeaikit.alignment.systems.pipeline.load_policy` gives the
bundled base and SFT models, :func:`~generativeaikit.alignment.systems.reward_model.load_reward_model`
the reward model, and the simulated human prefers by Bradley-Terry on the hidden
:func:`~generativeaikit.alignment.systems.rewards.gold_reward`, so overoptimization is measured
exactly. Every policy update samples with :func:`~generativeaikit.alignment.systems.rollout.sample`
and differentiates through :func:`~generativeaikit.alignment.systems.rollout.token_logprobs`: online
methods run in :func:`~generativeaikit.alignment.systems.rl.optimize_policy`, offline ones in
:func:`~generativeaikit.alignment.systems.offline.optimize_preferences`. Plots live in
:mod:`generativeaikit.alignment.visualizers.plots`, which ``import generativeaikit`` does not load. The
history behind each module is in :doc:`/history/alignment_breakthroughs`.

Core types
----------

.. automodule:: generativeaikit.alignment.core.base
   :members:

The addition pipeline
---------------------

.. automodule:: generativeaikit.alignment.systems.pipeline
   :members:

Rollouts and log-probabilities
------------------------------

.. automodule:: generativeaikit.alignment.systems.rollout
   :members:

Rewards
-------

.. automodule:: generativeaikit.alignment.systems.rewards
   :members:

Preferences and Bradley-Terry
-----------------------------

.. automodule:: generativeaikit.alignment.systems.preferences
   :members:

Reward models
-------------

.. automodule:: generativeaikit.alignment.systems.reward_model
   :members:

Policy-gradient losses
----------------------

.. automodule:: generativeaikit.alignment.systems.policy_gradient
   :members:

The policy-optimization loop
----------------------------

.. automodule:: generativeaikit.alignment.systems.rl
   :members:

Direct preference losses
------------------------

.. automodule:: generativeaikit.alignment.systems.direct
   :members:

Offline preference optimization
-------------------------------

.. automodule:: generativeaikit.alignment.systems.offline
   :members:

Overoptimization
----------------

.. automodule:: generativeaikit.alignment.systems.overoptimization
   :members:

Instruction tuning
------------------

.. automodule:: generativeaikit.alignment.systems.instruction
   :members:

Constitutional AI
-----------------

.. automodule:: generativeaikit.alignment.systems.constitutional
   :members:

Sycophancy
----------

.. automodule:: generativeaikit.alignment.systems.sycophancy
   :members:

Text and checkpoints
--------------------

.. automodule:: generativeaikit.alignment.utils.text
   :members:

.. automodule:: generativeaikit.alignment.utils.checkpoints
   :members:

Plots
-----

.. automodule:: generativeaikit.alignment.visualizers.plots
   :members:
