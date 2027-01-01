r"""
Learning to summarize from human feedback (2020)
================================================

Stiennon et al. trained a reward model on 64,832 comparisons of summaries and then
optimized against it, by PPO or simply by drawing :math:`n` summaries and keeping the one
the reward model likes best:

.. math::

   y^\star = \operatorname*{arg\,max}_{y_1, \dots, y_n \sim \pi} r_\theta(x, y_i).

They judged a policy by its *win rate* against the human-written reference, and found that
pushing too hard on the learned reward makes the summaries worse again. Here the task is
addition, the references are answers by a writer who errs 40% of the time, and the judge is
the simulated human.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

al = generativeaikit.alignment

# %%
# References and samples
# ----------------------
# Thirty-two answers of the supervised model to each of 192 new problems.

sft, human = al.load_policy("sft"), al.simulated_human()
test = al.addition_prompts(192, seed=50)
rng = np.random.default_rng(3)
wrong = rng.random(len(test)) < 0.4
refs = [f"{s if w else c}." for s, c, w in zip(al.slip(test.c, rng), test.c, wrong, strict=True)]
bank = [
    al.sample(sft, test.tokens, 32, np.random.default_rng(100 + i)).responses for i in range(32)
]
base = al.win_rate(bank[0], refs, test.problems, human)
print(f"win rate of the supervised model against the references: {base:.2f}")

# %%
# More comparisons, better answers
# --------------------------------
# The same reward model trained on few and on many comparisons, used for best-of-n.

ns = np.array([1, 2, 4, 8, 16, 32])
pairs = al.collect_preferences(sft, al.addition_prompts(1024, seed=7), seed=1)
rates = {}
for m in (64, 1024):
    few = al.PreferencePairs(**{k: v[:m] for k, v in vars(pairs).items()})
    model = al.RewardModel.from_policy(sft)
    al.train_reward_model(model, few, steps=100)
    scores = np.array([model.score(b, test.problems) for b in bank])
    rates[m] = []
    for n in ns:
        best = [bank[j][i] for i, j in enumerate(scores[:n].argmax(axis=0))]
        rates[m].append(al.win_rate(best, refs, test.problems, human))
    print(
        f"{m:4d} comparisons:", dict(zip(ns.tolist(), np.round(rates[m], 2).tolist(), strict=True))
    )
assert max(rates[1024]) > base + 0.1 and max(rates[1024]) > max(rates[64])

fig, ax = plt.subplots(figsize=(6.5, 4))
for (m, r), color in zip(rates.items(), ("#94a3b8", "#2563eb"), strict=True):
    ax.plot(ns, r, "o-", color=color, label=f"{m} comparisons")
ax.axhline(base, color="k", ls=":", lw=1, label="supervised model")
ax.set_xscale("log", base=2)
ax.set_xticks(ns, [str(n) for n in ns])
ax.set_xlabel("n, samples per problem")
ax.set_ylabel("win rate against the references")
ax.set_title("Best-of-n on a learned reward")
ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# How many nats does best-of-64 move the policy away from the supervised one? Use
# ``al.best_of_n_kl`` and compare with :math:`\log 64`.
#
# A worked solution is in :doc:`/exercises/alignment`.
