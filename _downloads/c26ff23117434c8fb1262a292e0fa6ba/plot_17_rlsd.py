r"""
Self-distilled RLVR (2026)
==========================

Yang et al. combined RLVR with on-policy self-distillation (RLSD). The verifier sets
the sign of each response's update, as in GRPO, while the model itself, shown the
reference answer as privileged information, acts as a teacher whose log-ratio to the
student redistributes the credit across tokens:

.. math::

   \Delta_t = \log \pi_\theta(y_t \mid h, x, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t}),
   \qquad
   \hat A_t = \hat A \Big((1 - \lambda) + \lambda\, \mathrm{clip}\big(e^{\operatorname{sign}
   (\hat A)\, \Delta_t}, 1 - \epsilon, 1 + \epsilon\big)\Big),

with :math:`h` the hint and :math:`\lambda` decayed to zero. Tokens the informed teacher
agrees with get more credit, so the policy moves less where it need not.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.alignment.visualizers import plots

al = generativeaikit.alignment

prompts = al.addition_prompts(512, seed=11)

# %%
# GRPO against RLSD from the base model
# -------------------------------------

runs = {}
for method in ("grpo", "rlsd"):
    runs[method] = al.optimize_policy(
        al.load_policy("base"), prompts, al.verifiable_reward, method=method, steps=80,
        batch=8, group=8, max_new=32, lr=3e-4, seed=0,
    )  # fmt: skip
    h = runs[method]
    print(f"{method}: accuracy {h.accuracy[-10:].mean():.2f}, KL {h.kl[-10:].mean():5.2f} nats")
assert runs["rlsd"].kl[-10:].mean() < runs["grpo"].kl[-10:].mean()
assert abs(runs["rlsd"].accuracy[-10:].mean() - runs["grpo"].accuracy[-10:].mean()) < 0.1

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for method, h in runs.items():
    plots.plot_rl_history(h, ("accuracy",), axes[0], smooth=5, label=method.upper())
    axes[1].plot(np.convolve(h.kl, np.ones(5) / 5, "valid"), label=method.upper())
axes[0].set_title("verified accuracy")
axes[1].set_title("KL from the base model")
axes[1].set_xlabel("step")
axes[1].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Set ``lam=0.0``: RLSD should then match GRPO exactly. Check that both runs give the
# same reward curve for the same seed.
#
# A worked solution is in :doc:`/exercises/alignment`.
