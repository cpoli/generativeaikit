r"""
KTO: model alignment as prospect-theoretic optimization (2024)
==============================================================

Ethayarajh et al. dropped the pairs. Kahneman-Tversky optimization (KTO) needs only a
label per response, desirable or not, and values it against a reference point
:math:`z_0` like a gain or a loss in prospect theory:

.. math::

   \mathcal{L}_{\text{KTO}} = \mathbb{E}\big[\lambda_y - v(x, y)\big], \quad
   v = \begin{cases} \lambda_D\, \sigma\big(\beta (r_\theta - z_0)\big) & \text{desirable} \\
   \lambda_U\, \sigma\big(\beta (z_0 - r_\theta)\big) & \text{undesirable,} \end{cases}

with :math:`r_\theta = \log \pi_\theta(y \mid x) / \pi_{\text{ref}}(y \mid x)` and
:math:`z_0` an estimate of the KL to the reference.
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
# Unpaired labels against paired ones
# -----------------------------------
# KTO reads every chosen response as desirable and every rejected one as undesirable,
# the pairing thrown away.

runs, golds = {}, {"SFT": gold(sft)}
for method, beta, steps, lr in [("dpo", 0.5, 60, 1e-4), ("kto", 0.1, 150, 3e-4)]:
    policy = al.load_policy("sft")
    runs[method] = al.optimize_preferences(policy, pairs, method=method, beta=beta,
                                           steps=steps, lr=lr)  # fmt: skip
    golds[method.upper()] = gold(policy)
print({k: round(float(v), 3) for k, v in golds.items()})
assert golds["KTO"] > golds["SFT"] + 0.1

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
plots.plot_preference_history(runs["kto"], axes[0], label="KTO")
axes[0].set_title("KTO loss and margin")
axes[1].bar(list(golds), list(golds.values()), color="#2563eb")
axes[1].set_ylim(0, 1)
axes[1].set_title("hidden reward after training")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# KTO's reference point is the batch mean of :math:`r_\theta`, clipped at zero. Compute
# ``al.kto_reference_point`` by hand for policy log-probabilities ``[-1, -2]`` and
# reference ``[-1.5, -1.5]``.
#
# A worked solution is in :doc:`/exercises/alignment`.
