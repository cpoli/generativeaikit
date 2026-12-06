r"""
A general theoretical paradigm for learning from preferences: IPO (2023)
========================================================================

Azar et al. showed that DPO can overfit: when a preference is (nearly) deterministic,
the Bradley-Terry likelihood is maximized only as the log-ratio margin :math:`h` goes to
infinity, whatever :math:`\beta`. Their identity preference optimization (IPO) regresses
the margin onto a finite target instead:

.. math::

   \mathcal{L}_{\text{IPO}} = \Big(h - \frac{1}{2\tau}\Big)^2, \qquad
   h = \log \frac{\pi_\theta(y_w)\, \pi_{\text{ref}}(y_l)}{\pi_\theta(y_l)\,
   \pi_{\text{ref}}(y_w)}.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.alignment.visualizers import plots

al = generativeaikit.alignment

sft = al.load_policy("sft")
test = al.addition_prompts(256, seed=50)
pairs = al.collect_preferences(sft, al.addition_prompts(1024, seed=7), seed=1)


def gold(policy):
    roll = al.sample(policy, test.tokens, 32, np.random.default_rng(1))
    return al.gold_reward(roll.responses, test.problems).mean()


# %%
# Long training at a small coefficient
# ------------------------------------
# DPO's margin keeps growing; IPO's stops near :math:`1/(2\tau) = 5`.

runs, golds = {}, {}
for method in ("dpo", "ipo"):
    policy = al.load_policy("sft")
    runs[method] = al.optimize_preferences(policy, pairs, method=method, beta=0.1, steps=150,
                                           lr=3e-4)  # fmt: skip
    golds[method] = gold(policy)
    print(f"{method}: final margin {runs[method].margins[-1]:6.2f}, hidden reward "
          f"{golds[method]:.3f}")  # fmt: skip
print(f"SFT hidden reward {gold(sft):.3f}")
assert runs["dpo"].margins[-1] > runs["ipo"].margins[-1]
assert golds["ipo"] > golds["dpo"]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, (method, h) in zip(axes, runs.items(), strict=True):
    plots.plot_preference_history(h, ax, label=method.upper())
    ax.set_title(f"{method.upper()}, beta = 0.1")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show from the loss that the IPO optimum for a single pair sits at
# :math:`h = 1/(2\tau)`, and check ``al.ipo_loss`` against :math:`(h - 1/(2\tau))^2` on a
# hand-built margin.
#
# A worked solution is in :doc:`/exercises/alignment`.
