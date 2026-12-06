r"""
REINFORCE (1992)
================

Williams showed that a stochastic policy :math:`\pi_\theta` can follow the gradient of
its expected reward using only samples and their log-probabilities:

.. math::

   \nabla_\theta\, \mathbb{E}_{y \sim \pi_\theta}[r(y)]
   = \mathbb{E}_{y \sim \pi_\theta}\big[(r(y) - b)\, \nabla_\theta \log \pi_\theta(y)\big],

for any baseline :math:`b` that does not depend on :math:`y`. The baseline leaves the
mean unchanged and can shrink the variance a great deal. For a language model,
:math:`\log \pi_\theta(y)` is the sum of the response's token log-probabilities.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.alignment.visualizers import plots

al = generativeaikit.alignment

# %%
# A baseline cuts the variance
# ----------------------------
# A softmax over three answers with logits :math:`\theta`; the exact gradient is
# :math:`\pi_k (r_k - \bar r)`. Single-sample estimates with and without the baseline
# :math:`b = \bar r` average to it, but the baseline reduces their spread.

theta, r = np.array([0.5, 0.0, -0.5]), np.array([1.0, 0.8, 0.0])
pi = np.exp(theta) / np.exp(theta).sum()
exact = pi * (r - pi @ r)
rng = np.random.default_rng(0)
y = rng.choice(3, 200000, p=pi)
score = np.eye(3)[y] - pi
plain = r[y, None] * score
based = (r[y] - pi @ r)[:, None] * score
print(f"exact {exact.round(4)}; means {plain.mean(0).round(4)} {based.mean(0).round(4)}")
print(f"variance {plain.var(0).sum():.4f} without, {based.var(0).sum():.4f} with the baseline")
assert np.allclose(plain.mean(0), exact, atol=3e-3) and np.allclose(based.mean(0), exact, atol=3e-3)
assert based.var(0).sum() < 0.5 * plain.var(0).sum()

# %%
# REINFORCE on addition
# ---------------------
# Start from the SFT model and reward 1 for a correct sum (``datasets.verify``), 0
# otherwise. The baseline is the batch mean and the advantages are whitened.

policy = al.load_policy("sft")
prompts = al.addition_prompts(512, seed=11)
hist = al.optimize_policy(
    policy, prompts, al.verifiable_reward, method="reinforce", steps=60, batch=32, group=1,
    max_new=32, lr=3e-4, seed=0,
)  # fmt: skip
test = al.addition_prompts(256, seed=50)
roll = al.sample(policy, test.tokens, 32, np.random.default_rng(1))
after = al.verifiable_reward(roll.responses, test.problems).mean()
print(f"reward {hist.reward[:10].mean():.2f} -> {hist.reward[-10:].mean():.2f}; test {after:.2f}")
assert hist.reward[-10:].mean() > hist.reward[:10].mean() + 0.1 and after > 0.7

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
axes[0].bar(["no baseline", "baseline"], [plain.var(0).sum(), based.var(0).sum()], color="#2563eb")
axes[0].set_ylabel("estimator variance")
plots.plot_rl_history(hist, ("reward",), axes[1], smooth=5)
axes[1].set_title("REINFORCE from the SFT model")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Rerun the addition training with ``batch=4``. How much noisier is the reward curve,
# and does it still improve?
#
# A worked solution is in :doc:`/exercises/alignment`.
