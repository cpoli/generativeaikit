r"""
Reward-ranked fine-tuning (2023)
================================

Dong et al. replaced reinforcement learning by repeated selection. RAFT samples several
responses to each prompt, keeps the one the reward ranks highest, and fine-tunes on those
with ordinary cross-entropy:

.. math::

   \mathcal{D}_k = \Big\{\big(x, \operatorname*{arg\,max}_{y_1, \dots, y_G \sim
   \pi_{k}(\cdot | x)} r(x, y_i)\big)\Big\}, \qquad
   \pi_{k+1} = \operatorname*{arg\,max}_\pi \sum_{(x, y) \in \mathcal{D}_k} \log \pi(y | x) .

There is no value network, no importance ratio and no clipping, only the order of the
rewards within a group.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.alignment.visualizers import plots

al = generativeaikit.alignment

# %%
# Selection
# ---------

r = np.array([0.1, 0.9, 0.3, 0.2, 5.0, 1.0, 7.0, 6.0])
print("kept:", al.select_best(r, group=4))
assert np.array_equal(al.select_best(r, 4), al.select_best(r**3, 4))

# %%
# RAFT from the supervised model
# ------------------------------
# Each round draws 8 answers to 64 problems and ranks them with the verifier. Best of 1
# trains on its own samples without selection.

prompts = al.addition_prompts(1024, seed=7)
runs = {}
for group in (8, 1):
    policy = al.load_policy("sft")
    runs[group] = al.optimize_ranked(
        policy, prompts, al.verifiable_reward, rounds=12, batch=64, group=group, seed=0
    )
    h = runs[group]
    print(f"best of {group}: accuracy {h.accuracy[0]:.2f} -> {h.accuracy[-3:].mean():.2f}, "
          f"length {h.length[0]:.0f} -> {h.length[-1]:.0f}")  # fmt: skip
assert runs[8].accuracy[-3:].mean() > runs[8].accuracy[0] + 0.25
assert runs[8].accuracy[-3:].mean() > runs[1].accuracy[-3:].mean() + 0.2

fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
for ax, field, title in zip(
    axes,
    ("accuracy", "length", "kl"),
    ("verified accuracy", "response length (tokens)", "KL from the start (nats)"),
    strict=True,
):
    plots.plot_rl_history(runs[8], (field,), ax, smooth=1, label="best of 8")
    plots.plot_rl_history(runs[1], (field,), ax, smooth=1, label="no selection")
    ax.set_xlabel("round")
    ax.set_title(title)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# A policy answers correctly with probability :math:`p`. With a perfect verifier, what is the
# chance that the best of :math:`G` samples is correct? Evaluate it for :math:`p = 0.46` and
# :math:`G = 8`.
#
# A worked solution is in :doc:`/exercises/alignment`.
