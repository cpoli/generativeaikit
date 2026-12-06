r"""
Direct preference optimization (2023)
=====================================

Rafailov et al. noticed that the KL-regularized RLHF objective has a closed-form
optimum, :math:`\pi^*(y \mid x) \propto \pi_{\text{ref}}(y \mid x)\, e^{r(x, y)/\beta}`.
Solving it for :math:`r` and putting it into the Bradley-Terry likelihood removes both
the reward model and the RL loop:

.. math::

   \mathcal{L}_{\text{DPO}} = -\log \sigma\!\Big(
   \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)}
   - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \Big).
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.alignment.visualizers import plots

al = generativeaikit.alignment

sft = al.load_policy("sft")
test = al.addition_prompts(256, seed=50)


def gold(policy):
    roll = al.sample(policy, test.tokens, 32, np.random.default_rng(1))
    return al.gold_reward(roll.responses, test.problems).mean()


# %%
# The closed-form optimum
# -----------------------
# On three responses with rewards 0, 1 and 2, the optimum tilts the reference toward
# the best one as :math:`\beta` falls.

ref = np.array([[0.5, 0.3, 0.2]])
for beta in (10.0, 1.0, 0.1):
    print(f"beta {beta:>4}: pi* = {al.kl_optimal_policy(ref, [[0.0, 1.0, 2.0]], beta).round(3)}")

# %%
# DPO on the simulated human's comparisons
# ----------------------------------------
# The same 1024 pairs that trained the reward model's ablation, no sampling during
# training.

pairs = al.collect_preferences(sft, al.addition_prompts(1024, seed=7), seed=1)
policy = al.load_policy("sft")
hist = al.optimize_preferences(policy, pairs, method="dpo", beta=0.5, steps=60, lr=1e-4)
before, after = gold(sft), gold(policy)
print(f"hidden reward {before:.3f} -> {after:.3f}; margin {hist.margins[0]:.2f} -> "
      f"{hist.margins[-1]:.2f}")  # fmt: skip
assert after > before + 0.05 and hist.losses[-10:].mean() < hist.losses[:10].mean()

fig, ax = plt.subplots(figsize=(6, 3.8))
plots.plot_preference_history(hist, ax, label="DPO")
ax.set_title("DPO loss and implicit-reward margin")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# DPO's implicit reward is :math:`\beta \log \pi_\theta / \pi_{\text{ref}}`. Use
# ``al.implicit_reward`` on the held-out pairs ``collect_preferences(sft,
# addition_prompts(512, seed=99), seed=3)``: how often does it rank the chosen response
# first?
#
# A worked solution is in :doc:`/exercises/alignment`.
