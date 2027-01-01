r"""
Self-Refine and the limits of self-correction (2023)
====================================================

Self-Refine (Madaan et al.) lets one model draft an answer, criticise it and rewrite
it, round after round. Huang et al. then showed that the gain on reasoning problems
depends on who says when to stop: with the correct answers as a guide accuracy rose,
and with only the model's own judgement it fell.

If a round fixes a share :math:`f` of the wrong answers and breaks a share :math:`b`
of the right ones, accuracy :math:`a` becomes

.. math::

   a' = a + (1 - a) f - a b,

so a good model has little to gain and much to lose. Here a small transformer adds
two-digit numbers in a scratchpad. A critic marks the first step it doubts, and the
model rewrites the solution from there.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

R = generativeaikit.reasoning
model = R.load_model("scratch")
problems = R.addition(400, 2, "scratchpad", seed=40)[0]

# %%
# Two critics
# -----------
# ``checker_feedback`` compares each step with the arithmetic. ``self_feedback`` knows
# only the model's own probabilities, and doubts a step that it finds unlikely.
right, wrong = "[7+8+0=15,8+4+1=13]135.", "[7+8+0=15,8+4+1=14]145."
critics = {"external checker": R.checker_feedback, "the model itself": R.self_feedback(model, 0.9)}
for name, critic in critics.items():
    keep = critic(["87+48="] * 2, [right, wrong])
    kept = [s if k is None else s[:k] for s, k in zip((right, wrong), keep, strict=True)]
    print(f"{name}: keeps {kept[0]} and {kept[1]}")

# %%
# The checker stops at the step that is wrong. The model also doubts the same step when
# it is right.

# %%
# Good drafts and poor drafts
# ---------------------------
# Greedy drafts are the model's best effort. Drafts sampled at temperature 1.5 are
# much worse. Each is refined for four rounds.
drafts = {
    "best drafts": R.complete(model, problems, max_new=24),
    "poor drafts": R.complete(model, problems, max_new=24, temperature=1.5, seed=0),
}
runs = {
    (d, c): R.self_refine(model, problems, answers, critic, rounds=4, seed=0)
    for d, answers in drafts.items()
    for c, critic in critics.items()
}
for (d, c), run in runs.items():
    print(f"{d}, {c}: {run.accuracy.round(3).tolist()}")

# %%
# A checker never breaks a right answer, so accuracy can only rise. Left to itself, the
# model breaks more of its best drafts than it fixes. On poor drafts self-correction
# does help, because almost any rewrite beats a bad first attempt, but it ends below
# the accuracy of simply answering well once.
checked, alone = (runs["best drafts", c] for c in critics)
assert checked.broken.sum() == 0 and checked.accuracy[-1] > checked.accuracy[0]
assert alone.broken[0] > alone.fixed[0]
assert alone.accuracy[1:].max() < alone.accuracy[0]
poor = runs["poor drafts", "the model itself"]
assert poor.accuracy[0] + 0.2 < poor.accuracy[-1] < alone.accuracy[0]

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, d in zip(axes[:2], drafts, strict=True):
    for c, style in zip(critics, ("o-", "s-"), strict=True):
        ax.plot(runs[d, c].accuracy, style, label=f"feedback: {c}")
    ax.axhline(alone.accuracy[0], color="0.5", ls=":", label="greedy answer")
    ax.set(xlabel="round", ylabel="accuracy", ylim=(0.5, 1.0), xticks=range(5), title=d)
axes[0].legend(fontsize=8, loc="lower right")
x = np.arange(1, 5)
axes[2].bar(x - 0.2, alone.fixed, 0.4, color="C0", label="wrong, then right")
axes[2].bar(x + 0.2, alone.broken, 0.4, color="C3", label="right, then wrong")
axes[2].set(xlabel="round", ylabel="answers out of 400", xticks=x, ylim=(0, 31))
axes[2].set_title("best drafts, the model alone")
axes[2].legend(fontsize=8, loc="upper left")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# ``self_feedback`` rewrites any step less likely than its threshold. Refine the greedy
# drafts for three rounds at thresholds 0.5, 0.9 and 0.99. Does any of them help?
#
# A worked solution is in :doc:`/exercises/reasoning`.
