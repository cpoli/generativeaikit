r"""
The quantization model of scaling (2023)
========================================

Losses fall smoothly with scale, yet single abilities seem to appear at once. Michaud et al.
reconciled the two. Suppose skills come in discrete *quanta*, and the :math:`k`-th is needed
with probability proportional to :math:`k^{-1-\alpha}`. A model that has learned the
:math:`n` most frequent quanta fails on the rest, so

.. math:: L(n) = \sum_{k > n} p_k \propto n^{-\alpha}.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

sc = generativeaikit.scaling

# %%
# A power law in capacity
# -----------------------
# If each quantum takes one unit of capacity, the exponent in parameters is :math:`\alpha`.
n = np.array([10, 30, 100, 300])
loss = sc.quanta_loss(n, alpha=1.0, n_quanta=1_000_000)
in_capacity = np.polyfit(np.log(n), np.log(loss), 1)[0]
print(f"exponent in capacity {in_capacity:.3f}")
assert np.isclose(in_capacity, -1, atol=0.03)

# %%
# A slower power law in data
# --------------------------
# Now let a quantum be learned once five training examples have needed it. Rare quanta take
# long to be seen five times, and the exponent drops to :math:`\alpha / (1 + \alpha) = 1/2`.
samples = np.geomspace(1e2, 1e6, 60)
run = sc.learn_quanta(samples, alpha=1.0, n_quanta=100_000, trials=1)
middle = (samples > 1e3) & (samples < 3e5)
in_data = np.polyfit(np.log(samples[middle]), np.log(run.loss[middle]), 1)[0]
print(f"exponent in data {in_data:.3f}")
assert np.isclose(in_data, -0.5, atol=0.03)

# %%
# Every step is sudden
# --------------------
# In one training run a quantum is either learned or not. The smooth curve is a sum of steps.
assert set(np.unique(run.learned)) == {0.0, 1.0}

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
for k in (10, 30, 100, 300):
    axes[0].semilogx(samples, 1 - run.learned[:, k - 1], drawstyle="steps-post")
    learned_at = samples[np.argmax(run.learned[:, k - 1] > 0)]
    axes[0].text(learned_at, 0.5, f"k = {k} ", rotation=90, ha="right", va="center")
axes[0].set(xlabel="training examples", ylabel="loss on one quantum", title="Each skill: a step")
axes[1].loglog(samples, run.loss, label="mean loss")
guide = run.loss[30] * (samples / samples[30]) ** -0.5
axes[1].loglog(samples, guide, "k--", lw=1, label="slope $-1/2$")
axes[1].set(xlabel="training examples", ylabel="loss", title="Their sum: a power law")
axes[1].legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Kaplan et al. measured an exponent near 0.08 in parameters for language models. Which
# exponent in data does the quantization model give for :math:`\alpha = 0.5`, and for 0.08?
#
# A worked solution is in :doc:`/exercises/scaling`.
