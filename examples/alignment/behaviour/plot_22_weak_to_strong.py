r"""
Weak-to-strong generalization (2023)
====================================

How can people supervise a model that is better than they are? Burns et al. studied the
question with a small model as the supervisor of a large one. The student, trained only on
the supervisor's faulty labels, ends up better than the supervisor. They measure it by the
*performance gap recovered*,

.. math::

   \mathrm{PGR} = \frac{\text{student} - \text{weak}}{\text{ceiling} - \text{weak}},

where the ceiling is the same student trained on the truth. A student that keeps training
learns the supervisor's errors too; a loss that lets it trust its own confident predictions
delays that.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit import neural as nn

al = generativeaikit.alignment

# %%
# A weak supervisor and a strong student
# --------------------------------------
# The supervisor sees a noisy cue. The student sees the concept almost clearly and also, as
# one faint feature among many, the cue that the supervisor's errors come from.


def problems(n, rng):
    """Student features, the supervisor's labels and the truth."""
    truth = rng.integers(0, 2, n)
    sign = 2 * truth - 1
    concept = sign + 0.5 * rng.normal(size=n)
    cue = 0.8 * sign + rng.normal(size=n)
    noise = 0.25 * rng.normal(size=(n, 20))
    return np.c_[concept, 0.25 * cue, noise], (cue > 0).astype(float), truth


rng = np.random.default_rng(0)
x, weak, truth = problems(1000, rng)
x_test, weak_test, truth_test = problems(4000, rng)
supervisor = np.mean(weak_test == truth_test)
print(f"supervisor: {supervisor:.3f}")

# %%
# Three students
# --------------

checks = np.unique(np.geomspace(1, 3000, 25).astype(int))


def student(labels, alpha):
    """Test accuracy of a logistic regression at each of the checked steps."""
    w, curve = nn.Tensor(np.zeros((x.shape[1], 1)), requires_grad=True), []
    for step in range(1, checks[-1] + 1):
        w.grad = None
        logits = (nn.Tensor(x) @ w).reshape(-1)
        al.confidence_loss(logits, labels, alpha if step > 20 else 0.0).backward()
        w.data = w.data - 0.5 * w.grad
        if step in checks:
            curve.append(np.mean((x_test @ w.data[:, 0] > 0) == truth_test))
    return np.array(curve)


runs = {
    "truth (ceiling)": student(truth.astype(float), 0.0),
    "weak labels": student(weak, 0.0),
    "weak labels, confidence loss": student(weak, 0.75),
}
ceiling = runs["truth (ceiling)"][-1]
pgr = {}
for name, curve in list(runs.items())[1:]:
    at = np.searchsorted(checks, 300)
    pgr[name] = [
        al.performance_gap_recovered(supervisor, c, ceiling) for c in (curve[at], curve[-1])
    ]
    print(f"{name}: PGR {pgr[name][0]:.2f} at step {checks[at]}, {pgr[name][1]:.2f} at the end")
assert min(c.max() for c in runs.values()) > supervisor + 0.15
assert pgr["weak labels, confidence loss"][1] > pgr["weak labels"][1] + 0.2

fig, ax = plt.subplots(figsize=(7, 4))
for (name, curve), color in zip(runs.items(), ("#94a3b8", "#f59e0b", "#2563eb"), strict=True):
    ax.semilogx(checks, curve, "o-", ms=3, color=color, label=name)
ax.axhline(supervisor, color="k", ls=":", lw=1, label="the supervisor itself")
ax.set_xlabel("training step")
ax.set_ylabel("test accuracy")
ax.set_title("A student can beat its supervisor, until it learns the errors")
ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# A supervisor scores 0.60, a student it trained 0.75 and the ceiling is 0.90. What share of
# the gap was recovered, and what does a negative value mean?
#
# A worked solution is in :doc:`/exercises/alignment`.
