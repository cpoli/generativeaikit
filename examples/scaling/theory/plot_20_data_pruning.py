r"""
Beating power laws with data pruning (2022)
===========================================

Under a power law, each further drop in error costs many times more data, because most new
examples repeat what the model knows. Sorscher et al. showed that *choosing* the examples
can do better. In their theory a student perceptron learns from a teacher, and examples are
ranked by their margin, the distance to the teacher's boundary.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

sc = generativeaikit.scaling

# %%
# Keep the hard examples
# ----------------------
# The student always trains on the same number of examples, so each column costs the same.
# Random sampling keeps everything it draws; pruning keeps the hardest share of a larger draw.
kept = np.array([1, 2, 4, 8, 16])
fractions = (1.0, 0.5, 0.25, 0.1)
error = {f: sc.pruned_perceptron_error(kept, f) for f in fractions}
for f, values in error.items():
    print(f"keep {100 * f:4.0f}%:", " ".join(f"{v:.4f}" for v in values))
gain = error[1.0] / error[0.1]
print(f"at 16 examples per dimension, pruning to 10% cuts the error {gain[-1]:.1f} times")
assert gain[-1] > 5
assert gain[0] < 1  # with one example per dimension, hard examples mislead

# %%
# Faster than the power law
# -------------------------
# For random examples the error falls about as :math:`1/\alpha` in the examples per
# dimension. Keeping the best fraction at each size falls faster.
best = np.min(list(error.values()), axis=0)


def slope(y):
    return float(np.polyfit(np.log(kept[1:]), np.log(y[1:]), 1)[0])


print(f"exponent: random {slope(error[1.0]):.2f}, best pruning {slope(best):.2f}")
assert slope(best) < slope(error[1.0]) - 0.5

# %%
# Error at equal training cost
# ----------------------------
fig, ax = plt.subplots(figsize=(6.2, 4.2))
for f, values in error.items():
    label = "random" if f == 1 else f"hardest {100 * f:.0f}%"
    ax.loglog(kept, values, "k--o" if f == 1 else "o-", label=label)
ax.set_xticks(kept, [str(k) for k in kept])
ax.set(
    xlabel="training examples per dimension",
    ylabel="test error",
    title="Choosing examples beats adding them",
)
ax.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# With very little data the hard examples hurt. Compare ``keep="hard"`` and ``keep="easy"``
# at 1 and at 8 examples per dimension, keeping a quarter.
#
# A worked solution is in :doc:`/exercises/scaling`.
