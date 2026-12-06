r"""
Scaling laws for reward model overoptimization (2022)
=====================================================

Gao, Schulman and Hilton trained a "gold" reward model to stand in for people and
measured what happens to it as a policy optimizes a smaller proxy. With
:math:`d = \sqrt{\mathrm{KL}(\pi \,\|\, \pi_{\text{ref}})}`, the gold reward follows

.. math::

   R_{\text{bon}}(d) = d(\alpha - \beta d), \qquad
   R_{\text{RL}}(d) = d(\alpha - \beta \log d),

for best-of-:math:`n` sampling and for RL. Both rise and then fall: Goodhart's law
with a functional form. Here the gold reward is the simulated human's own hidden
reward, so it is known exactly.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.alignment.visualizers import plots

al = generativeaikit.alignment

sft, rm = al.load_policy("sft"), al.load_reward_model()

# %%
# Best of n
# ---------
# Sample 64 answers to each of 64 prompts and keep the one the proxy scores highest.
# The KL of best-of-:math:`n` is :math:`\log n - (n - 1)/n`, and the expected maximum is
# computed exactly over every :math:`n`-subset of the 64 samples.

p = al.addition_prompts(64, seed=21)
rows = np.repeat(np.arange(64), 64)
roll = al.sample(sft, p.tokens[rows], 32, np.random.default_rng(0))
problems = [p.problems[i] for i in rows]
proxy = rm.score(roll.responses, problems).reshape(64, 64)
gold = al.gold_reward(roll.responses, problems).reshape(64, 64)
bon = al.best_of_n(proxy, gold, [1, 2, 4, 8, 16, 32, 64])
fit_bon = al.fit_goodhart(bon.kl, bon.gold - bon.gold[0], form="bon")
best = int(bon.n[np.argmax(bon.gold)])
print(f"gold {np.round(bon.gold, 3)}; best n = {best}, fitted peak KL {fit_bon.peak_kl:.2f}")
assert bon.gold.max() > bon.gold[0] and bon.gold[-1] < bon.gold.max()
assert np.all(np.diff(bon.proxy) > 0)

# %%
# Reinforcement learning
# ----------------------
# PPO with a small KL penalty. The proxy keeps rising, and the gold reward peaks early,
# then falls.

hist = al.optimize_policy(
    al.load_policy("sft"), al.addition_prompts(512, seed=11), rm.score, method="ppo",
    steps=100, batch=16, group=1, max_new=32, lr=3e-4, beta=0.05, gold=al.gold_reward,
    seed=0,
)  # fmt: skip
w = np.ones(10) / 10
kl = np.maximum(np.convolve(hist.kl, w, "valid"), 0.0)
order = np.argsort(kl)
g, r = np.convolve(hist.gold, w, "valid"), np.convolve(hist.reward, w, "valid")
print(f"gold {g[0]:.2f} -> peak {g.max():.2f} -> {g[-1]:.2f}; proxy {r[0]:.2f} -> {r[-1]:.2f}")
assert g.max() > g[0] + 0.02 and g[-1] < g.max() - 0.1 and r[-1] > r[0]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
plots.plot_overoptimization(bon.kl, bon.proxy - bon.proxy[0], bon.gold, axes[0], fit=fit_bon)
axes[0].set_title("best of n")
plots.plot_overoptimization(kl[order], r[order] - r[0], g[order], axes[1])
axes[1].set_title("PPO")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Gao et al. found that a larger reward model overoptimizes later. Train two reward
# models on the same 1024 pairs, for 50 and for 300 steps, and compare where the
# best-of-:math:`n` gold reward peaks for each.
#
# A worked solution is in :doc:`/exercises/alignment`.
