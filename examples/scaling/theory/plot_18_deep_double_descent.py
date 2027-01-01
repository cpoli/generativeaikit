r"""
Deep double descent (2019)
==========================

Nakkiran et al. found the double descent of classical models in deep networks, and found it
along two more axes. Training *longer* can make the test error fall, rise and fall again,
and training on *more data* can make a model worse. They tie all three together: the error
peaks where the training procedure can only just fit its training set.

Two small models show the new axes, each solved exactly.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

sc = generativeaikit.scaling

# %%
# Epoch-wise: a second descent in training time
# ---------------------------------------------
# Gradient flow on two groups of features, one with 100 times the variance of the other. The
# fast group is learned and then fits noise before the slow group has begun.
times = np.geomspace(0.1, 1e5, 49)
curve = sc.epoch_wise_curve(times)
test = curve.test_error
first = int(np.argmin(np.where(times < 4, test, np.inf)))
peak = first + int(np.argmax(test[first : first + 12]))
second = int(np.argmin(test))
print(f"first minimum  {test[first]:.2f} at time {times[first]:.1f}")
print(f"peak           {test[peak]:.2f} at time {times[peak]:.1f}")
print(f"second minimum {test[second]:.2f} at time {times[second]:.0f}")
assert first < peak < second
assert test[peak] > 1.05 * test[first]
assert test[second] < 0.65 * test[first]

# %%
# Sample-wise: more data hurt
# ---------------------------
# A model with 60 random features, trained on more and more noisy points. Going from 20 to 50
# points brings the training set up to what the model can just fit, and the error rises.
points = [10, 20, 30, 40, 50, 70, 80, 120, 240, 500]
by_points = np.array(
    [sc.random_features_curve([60], n_train=n, trials=60).test_error[0] for n in points]
)
for n, error in zip(points, by_points, strict=True):
    print(f"{n:4d} points: test error {error:.3f}")
assert by_points[points.index(50)] > 2 * by_points[points.index(20)]
assert by_points[-1] < 0.1 * by_points[0]

# %%
# Both axes
# ---------
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
axes[0].semilogx(times, test, label="test")
axes[0].semilogx(times, curve.train_error, "--", label="train")
for i, name in ((first, "first\nminimum"), (peak, "peak"), (second, "second\nminimum")):
    axes[0].plot(times[i], test[i], "ko", ms=4)
    below = name != "peak"
    axes[0].annotate(
        name,
        (times[i], test[i]),
        xytext=(0, -24 if below else 8),
        textcoords="offset points",
        ha="center",
        va="top" if below else "bottom",
    )
axes[0].set(xlabel="training time", ylabel="squared error", title="Training longer", ylim=(0, 2.7))
axes[0].legend()
axes[1].loglog(points, by_points, "o-")
axes[1].axvline(60, color="k", ls=":", lw=1)
axes[1].text(64, by_points.min(), "points = features")
axes[1].set(xlabel="training points", ylabel="test error", title="More data, 60 features")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Remove the label noise with ``noise=0.0`` in :func:`~generativeaikit.scaling.epoch_wise_curve`.
# Does training longer still hurt at any point?
#
# A worked solution is in :doc:`/exercises/scaling`.
