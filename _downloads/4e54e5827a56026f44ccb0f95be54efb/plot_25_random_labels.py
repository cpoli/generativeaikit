r"""
Networks that memorize random labels (Zhang et al. 2017)
========================================================

Classical bounds explain generalization by the limited capacity of the model. Zhang et
al. replace the training labels by random ones: the same network, with the same
optimizer, still reaches zero training error. Its capacity is enough to memorize the
training set, so capacity alone cannot explain why it generalizes on the true labels.
"""

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn

# %%
# More parameters than samples
# ----------------------------
# 300 training digits, each with its own pixel noise so that no two images are equal, and
# a network with 64 parameters per sample.

digits = datasets.digits(2300, seed=0)
rng = np.random.default_rng(0)
images = digits.images.reshape(2300, -1) + rng.normal(scale=0.1, size=(2300, 64))
images = (images - images.mean()) / images.std()
x, y, x_test, y_test = images[:300], digits.labels[:300], images[300:], digits.labels[300:]


def train(labels, steps=300):
    """Training accuracy at each step, and the test accuracy at the end."""
    model = nn.MLP([64, 256, 10], activation="relu", rng=0)
    optimizer, accuracy = nn.Adam(model.parameters(), lr=3e-3), []
    for _ in range(steps):
        optimizer.zero_grad()
        logits = model(nn.Tensor(x))
        accuracy.append(np.mean(logits.data.argmax(axis=1) == labels))
        nn.cross_entropy(logits, labels).backward()
        optimizer.step()
    test = np.mean(model(nn.Tensor(x_test)).data.argmax(axis=1) == y_test)
    return np.array(accuracy), test, sum(p.size for p in model.parameters())


# %%
# From true labels to random ones
# -------------------------------

fractions = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0])
order, random_labels = rng.permutation(300), rng.integers(0, 10, 300)
curves, tests = [], []
for fraction in fractions:
    labels = y.copy()
    replaced = order[: int(round(fraction * 300))]
    labels[replaced] = random_labels[replaced]
    curve, test, parameters = train(labels)
    curves.append(curve)
    tests.append(test)
    print(f"{fraction:4.0%} random labels: training {curve[-1]:.0%}, test {test:.0%}")

print(f"{parameters} parameters for 300 samples")
assert all(np.isclose(curve[-1], 1, rtol=1e-6) for curve in curves)
assert tests[0] > 0.9
assert np.isclose(tests[-1], 0.1, rtol=1e-6, atol=0.05)

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4))
ax0.plot(curves[0], label="true labels")
ax0.plot(curves[-1], label="random labels")
ax0.set(xlabel="step", ylabel="training accuracy", title="Both are fitted exactly", xlim=(0, 100))
ax0.legend()
ax1.plot(fractions, [curve[-1] for curve in curves], "o-", label="training")
ax1.plot(fractions, tests, "s-", label="test (true labels)")
ax1.axhline(0.1, color="0.6", ls="--", lw=1, label="chance")
ax1.set(
    xlabel="fraction of random labels", ylabel="accuracy", title="After training", ylim=(0, 1.05)
)
ax1.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# How many labellings must a network that memorizes be able to produce?
# See :doc:`/exercises/neural`.
