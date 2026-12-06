r"""
Proximal policy optimization (2017)
===================================

Schulman, Wolski, Dhariwal, Radford and Klimov made it safe to take several gradient
steps on one batch of samples. With the probability ratio
:math:`\rho_t = \pi_\theta(y_t \mid \cdot) / \pi_{\text{old}}(y_t \mid \cdot)` and
advantage :math:`A_t`, PPO maximizes the clipped surrogate

.. math::

   L^{\text{clip}}(\theta) = \mathbb{E}_t\big[\min\big(\rho_t A_t,\;
   \operatorname{clip}(\rho_t, 1 - \epsilon, 1 + \epsilon) A_t\big)\big],

which stops rewarding a token once its probability has moved by more than
:math:`\epsilon`. Reusing the samples makes each update stronger.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.alignment.visualizers import plots

al = generativeaikit.alignment

prompts = al.addition_prompts(512, seed=11)

# %%
# Epochs per batch
# ----------------
# Forty batches of 16 samples at one learning rate, with one or four PPO epochs on
# each. Four epochs learn more from the same number of rollouts. The clip fraction,
# measured after the update, counts the tokens whose ratio left
# :math:`[1 - \epsilon, 1 + \epsilon]`: more epochs push more of them to the edge.

runs = {}
for epochs in (1, 4):
    runs[epochs] = al.optimize_policy(
        al.load_policy("sft"), prompts, al.verifiable_reward, method="ppo", steps=40,
        batch=16, group=1, max_new=32, lr=1e-4, epochs=epochs, seed=0,
    )  # fmt: skip
    h = runs[epochs]
    print(
        f"{epochs} epoch(s): reward {h.reward[:8].mean():.2f} -> {h.reward[-8:].mean():.2f}, "
        f"clip fraction {h.clip_fraction.mean():.3f}"
    )
assert runs[4].clip_fraction.mean() > runs[1].clip_fraction.mean()
assert runs[4].reward[-10:].mean() > runs[1].reward[-10:].mean()

# %%
# The clipped objective
# ---------------------
# For one token the objective is flat once the ratio passes :math:`1 + \epsilon` with a
# positive advantage (or :math:`1 - \epsilon` with a negative one), so its gradient
# vanishes there.

ratio = np.linspace(0.5, 1.5, 201)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
for A, color in ((1.0, "#2563eb"), (-1.0, "#dc2626")):
    axes[0].plot(ratio, np.minimum(ratio * A, np.clip(ratio, 0.8, 1.2) * A), color=color,
                 label=f"A = {A:+.0f}")  # fmt: skip
axes[0].set_xlabel("probability ratio")
axes[0].set_ylabel("clipped surrogate")
axes[0].legend()
for epochs, h in runs.items():
    plots.plot_rl_history(h, ("reward",), axes[1], smooth=5, label=f"{epochs} epoch(s)")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# With four epochs, set ``clip=10.0`` so the clip never binds. What happens to the
# reward curve and to the KL from the SFT model?
#
# A worked solution is in :doc:`/exercises/alignment`.
