llmkit.alignment
================

.. include:: /_generated/nav/alignment.rst

.. automodule:: llmkit.alignment
   :no-members:

Every public name in ``core.base``, ``systems`` and ``utils`` is re-exported as
``llmkit.alignment.<name>``; for example ``llmkit.alignment.dpo_loss`` is
:func:`llmkit.alignment.systems.direct.dpo_loss`. Everything works on three-digit addition
through one fixed pipeline: :func:`~llmkit.alignment.systems.pipeline.load_policy` gives the
bundled base and SFT models, :func:`~llmkit.alignment.systems.reward_model.load_reward_model`
the reward model, and the simulated human prefers by Bradley-Terry on the hidden
:func:`~llmkit.alignment.systems.rewards.gold_reward`, so overoptimization is measured
exactly. Every policy update samples with :func:`~llmkit.alignment.systems.rollout.sample`
and differentiates through :func:`~llmkit.alignment.systems.rollout.token_logprobs`: online
methods run in :func:`~llmkit.alignment.systems.rl.optimize_policy`, offline ones in
:func:`~llmkit.alignment.systems.offline.optimize_preferences`. Plots live in
:mod:`llmkit.alignment.visualizers.plots`, which ``import llmkit`` does not load. The
history behind each module is in :doc:`/history/alignment_breakthroughs`.

Core types
----------

.. automodule:: llmkit.alignment.core.base
   :members:

The addition pipeline
---------------------

.. automodule:: llmkit.alignment.systems.pipeline
   :members:

Rollouts and log-probabilities
------------------------------

.. automodule:: llmkit.alignment.systems.rollout
   :members:

Rewards
-------

.. automodule:: llmkit.alignment.systems.rewards
   :members:

Preferences and Bradley-Terry
-----------------------------

.. automodule:: llmkit.alignment.systems.preferences
   :members:

Reward models
-------------

.. automodule:: llmkit.alignment.systems.reward_model
   :members:

Policy-gradient losses
----------------------

.. automodule:: llmkit.alignment.systems.policy_gradient
   :members:

The policy-optimization loop
----------------------------

.. automodule:: llmkit.alignment.systems.rl
   :members:

Direct preference losses
------------------------

.. automodule:: llmkit.alignment.systems.direct
   :members:

Offline preference optimization
-------------------------------

.. automodule:: llmkit.alignment.systems.offline
   :members:

Overoptimization
----------------

.. automodule:: llmkit.alignment.systems.overoptimization
   :members:

Instruction tuning
------------------

.. automodule:: llmkit.alignment.systems.instruction
   :members:

Constitutional AI
-----------------

.. automodule:: llmkit.alignment.systems.constitutional
   :members:

Sycophancy
----------

.. automodule:: llmkit.alignment.systems.sycophancy
   :members:

Text and checkpoints
--------------------

.. automodule:: llmkit.alignment.utils.text
   :members:

.. automodule:: llmkit.alignment.utils.checkpoints
   :members:

Plots
-----

.. automodule:: llmkit.alignment.visualizers.plots
   :members:
