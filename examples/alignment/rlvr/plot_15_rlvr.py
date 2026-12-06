r"""
Reinforcement learning with verifiable rewards (2024)
=====================================================

Lambert et al. (Tülu 3) trained on tasks whose answers can be checked, replacing the
learned reward by a verifier:

.. math::

   r(x, y) = \alpha\, \mathbb{1}[\text{verify}(y, x)], \qquad
   \max_\theta\; \mathbb{E}\big[r(x, y)\big] - \beta\, \mathrm{KL}(\pi_\theta \,\|\,
   \pi_{\text{ref}}).

A verifier cannot be fooled the way a reward model can. Here the same PPO run optimizes
either the bundled reward model or ``generativeaikit.datasets.verify``, and the hidden reward
of the simulated human tells which one helps.
"""

# %%
import matplotlib.pyplot as plt

import generativeaikit
from generativeaikit.alignment.visualizers import plots

al = generativeaikit.alignment

rm = al.load_reward_model()
prompts = al.addition_prompts(512, seed=11)

# %%
# Reward model against verifier
# -----------------------------

runs = {}
for name, reward in [("reward model", rm.score), ("verifier", al.verifiable_reward)]:
    runs[name] = al.optimize_policy(
        al.load_policy("sft"), prompts, reward, method="ppo", steps=100, batch=16, group=1,
        max_new=32, lr=3e-4, beta=0.05, gold=al.gold_reward, seed=0,
    )  # fmt: skip
    h = runs[name]
    print(f"{name:>12}: hidden reward {h.gold[:10].mean():.2f} -> {h.gold[-20:].mean():.2f}, "
          f"accuracy {h.accuracy[-20:].mean():.2f}")  # fmt: skip
assert runs["verifier"].gold[-20:].mean() > runs["reward model"].gold[-20:].mean() + 0.2

fig, ax = plt.subplots(figsize=(6, 3.8))
for name, h in runs.items():
    plots.plot_rl_history(h, ("gold",), ax, smooth=10, label=name)
ax.set_title("hidden reward while optimizing")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The simulated human's hidden reward also credits a closed scratchpad. Optimize
# ``al.verifiable_reward`` with ``gold=al.format_reward``: does the policy learn to show
# its work without being asked?
#
# A worked solution is in :doc:`/exercises/alignment`.
