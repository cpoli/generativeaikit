r"""
Faith and Fate: the limits of composing steps (2023)
====================================================

Dziri et al. asked whether transformers compose steps or match patterns. Multiplying
two numbers needs many small steps whose results feed one another. Without written
steps, models did well on small problems, collapsed as the numbers grew, and still got
some digits of a wrong answer right.

Relative information gain predicts which digits those are. For a part :math:`X` of the
input and a digit :math:`Y` of the answer,

.. math::

   \mathrm{RIG}(Y \mid X) = \frac{H(Y) - H(Y \mid X)}{H(Y)}

is 1 when :math:`X` alone settles the digit. Such digits can be learned as a shortcut,
with no multiplication behind them.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

R = generativeaikit.reasoning

# %%
# Which digits have a shortcut?
# -----------------------------
# Over all products of two-digit numbers, the last digit of the answer follows from the
# two last digits, and the two leading digits say a good deal about the first. The tens
# digit depends on everything.
problems = R.multiplications(2, 2)
pairs = np.array([[int(p[:2]), int(p[3:5])] for p in problems])
answers = [str(a * b) for a, b in pairs]
leading, last = [[tuple(v) for v in part] for part in (pairs // 10, pairs % 10)]
digits = {
    "first digit": [a[0] for a in answers],
    "tens digit": [a[-2] for a in answers],
    "last digit": [a[-1] for a in answers],
}
gain = {
    name: (R.relative_information_gain(leading, y), R.relative_information_gain(last, y))
    for name, y in digits.items()
}
for name, (g1, g2) in gain.items():
    print(f"{name}: {abs(g1):.2f} from the leading digits, {abs(g2):.2f} from the last digits")
assert np.isclose(gain["last digit"][1], 1.0, rtol=1e-6)
assert gain["first digit"][0] > 0.6 and max(gain["tens digit"]) < 0.2

# %%
# A transformer that answers at once
# ----------------------------------
# One small model learns products of three sizes, with a fifth of the problems held out.
sizes = [(1, 1), (2, 1), (2, 2)]
train, test = R.multiplication_split(sizes, held_out=0.2, seed=0)
model = R.train_multiplication(train, steps=2000, seed=0)
scores = {size: R.digit_accuracy(model, test[size][:600]) for size in sizes}
for (n, m), score in scores.items():
    print(f"{n} by {m}:", {k: round(v, 2) for k, v in score.items()})

# %%
# Whole answers collapse from one digit to two. In the two-by-two products the model is
# nearly always right about the first and last digits, those with a shortcut, and close
# to guessing on the tens digit.
whole = [scores[size]["whole answer"] for size in sizes]
assert whole[0] > whole[1] > whole[2] and whole[2] < 0.2
large = scores[2, 2]
assert min(large["first digit"], large["last digit"]) > 0.75
assert large["tens digit"] < 0.35

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
axes[0].bar([f"{n} by {m}" for n, m in sizes], whole)
axes[0].set(xlabel="digits in the two numbers", ylabel="accuracy", ylim=(0, 1))
axes[0].set_title("whole answers, held-out problems")
x = np.arange(len(digits))
axes[1].bar(x - 0.2, [g[0] for g in gain.values()], 0.4, label="from the leading digits")
axes[1].bar(x + 0.2, [g[1] for g in gain.values()], 0.4, label="from the last digits")
axes[1].set(ylabel="relative information gain", ylim=(0, 1.25), title="what a shortcut can know")
axes[1].legend(fontsize=8, loc="upper left")
axes[2].bar(x, [large[name] for name in digits], color="C2")
axes[2].axhline(0.1, color="0.5", ls=":", label="guessing one of ten")
axes[2].set(ylabel="accuracy", ylim=(0, 1.25), title="what the model gets right, 2 by 2")
axes[2].legend(fontsize=8, loc="upper left")
for ax in axes[1:]:
    ax.set_xticks(x, [name.split()[0] for name in digits])
    ax.set_xlabel("digit of the answer")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Compute the relative information gain of the tens digit for sums and for products of
# numbers below 100. Which operation has the shortcut?
#
# A worked solution is in :doc:`/exercises/reasoning`.
