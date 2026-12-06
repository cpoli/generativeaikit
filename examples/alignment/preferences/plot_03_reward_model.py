r"""
Deep RL from human preferences (2017)
=====================================

Christiano, Leike, Brown, Martic, Legg and Amodei replaced a hand-written reward with one
learned from a person's choices between two behaviours. A network :math:`r_\phi(x, y)`
scores a response :math:`y` to a prompt :math:`x`, and Bradley-Terry turns score
differences into the probability of each label:

.. math::

   \mathcal{L}(\phi) = -\mathbb{E}_{(x, y_w, y_l)}
   \log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big).

Here the behaviours are the SFT policy's answers to three-digit sums, the person is the
simulated human of :func:`~generativeaikit.alignment.simulated_human`, and the reward model is the
SFT transformer with a scalar head on its last response token.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

al = generativeaikit.alignment

sft = al.load_policy("sft")
held = al.collect_preferences(sft, al.addition_prompts(512, seed=99), seed=3)
ties = np.mean(held.chosen_gold == held.rejected_gold)
print(f"held-out pairs: {len(held)}, {ties:.0%} of them ties the human labels at random")

# %%
# More comparisons, better rewards
# --------------------------------
# Fit a fresh reward model to 256 and then 1024 labelled pairs, and compare it with the
# bundled one fit to 4096 pairs. Accuracy is measured against the labels and against the
# hidden reward; ties count half, so about 85% is the ceiling.

accuracy = {}
for n in (256, 1024):
    pairs = al.collect_preferences(sft, al.addition_prompts(n, seed=7), seed=1)
    rm = al.RewardModel.from_policy(sft)
    res = al.train_reward_model(rm, pairs, steps=300, seed=0)
    accuracy[n] = al.reward_accuracy(rm, held, gold=True)
    print(f"{n:>5} pairs: loss {res.losses[:20].mean():.3f} -> {res.losses[-20:].mean():.3f}")
bundled = al.load_reward_model()
accuracy[4096] = al.reward_accuracy(bundled, held, gold=True)
for n, acc in accuracy.items():
    print(f"{n:>5} pairs: held-out agreement with the hidden reward {acc:.3f}")
assert accuracy[256] > 0.55 and accuracy[4096] > 0.7

# %%
# What the score has learned
# --------------------------
# On fresh samples, the bundled model's score rises with the hidden reward. It is a
# proxy, though: its spread at one gold value is what an optimizer will exploit
# (see :ref:`sphx_glr_api_gallery_alignment_rlhf_plot_09_overoptimization.py`).

p = al.addition_prompts(400, seed=5)
roll = al.sample(sft, p.tokens, 32, np.random.default_rng(0))
score = bundled.score(roll.responses, p.problems)
gold = al.gold_reward(roll.responses, p.problems)
rho = np.corrcoef(score, gold)[0, 1]
print(f"correlation of score and hidden reward: {rho:.2f}")
assert rho > 0.5

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
axes[0].plot(list(accuracy), list(accuracy.values()), "o-", color="#2563eb")
axes[0].axhline(1 - ties / 2, color="#94a3b8", ls="--", label="ceiling (ties)")
axes[0].set_xscale("log")
axes[0].set_xlabel("labelled pairs")
axes[0].set_ylabel("held-out agreement")
axes[0].legend()
axes[1].scatter(gold, score, s=8, color="#2563eb", alpha=0.5)
axes[1].set_xlabel("hidden reward")
axes[1].set_ylabel("reward model score")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Make the human noisier with ``simulated_human(temperature=0.3)``. How many more pairs
# does the reward model need for the same held-out agreement?
#
# A worked solution is in :doc:`/exercises/alignment`.
