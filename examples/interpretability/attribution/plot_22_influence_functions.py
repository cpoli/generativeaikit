r"""
Influence functions (Koh and Liang, 2017)
=========================================

Other attribution methods blame the input. Koh and Liang blamed the *training data*: how
would the loss on a test example change if training example :math:`i` had been left out?
Hampel's influence curve from robust statistics (1974) answers without retraining. To first
order,

.. math::

   \ell_{\mathrm{test}}(\theta_{-i}) - \ell_{\mathrm{test}}(\theta) \approx
   \frac{1}{n}\, \nabla \ell_{\mathrm{test}}^\top H^{-1} \nabla \ell_i ,

with :math:`H` the Hessian of the training objective. The model here is softmax regression
on 20 principal components of the shape images, so the Hessian is exact and retraining is
cheap enough to check every prediction.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit.interpretability import (
    fit_softmax,
    influence_on_loss,
    leave_one_out,
    self_influence,
    shape_images,
)

x, y, _ = shape_images(160, seed=0)
x_test, y_test, _ = shape_images(200, seed=1)
mean = x.mean(axis=0)
components = np.linalg.svd(x - mean, full_matrices=False)[2][:20]


def features(images: np.ndarray) -> np.ndarray:
    return np.column_stack([(images - mean) @ components.T, np.ones(len(images))])


weight = fit_softmax(features(x), y, 4)
accuracy = ((features(x_test) @ weight).argmax(axis=1) == y_test).mean()
print(f"test accuracy {accuracy:.2f}")

# %%
# Prediction against retraining
# -----------------------------
# For 20 test images and all 160 training images, the predicted change matches the true one
# almost perfectly in order. It is too small by about a quarter, since removing one of
# only 160 examples is not an infinitesimal change.

test = features(x_test[:20]), y_test[:20]
predicted = influence_on_loss(weight, features(x), y, *test)
actual = leave_one_out(weight, features(x), y, *test)
correlation = np.corrcoef(predicted.ravel(), actual.ravel())[0, 1]
slope = (predicted * actual).sum() / (actual**2).sum()
print(f"correlation {correlation:.3f}, slope {slope:.2f}")
assert correlation > 0.95 and 0.6 < slope < 0.9

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
axes[0].plot(actual.ravel(), predicted.ravel(), ".", ms=4, alpha=0.5)
axes[0].axline((0, 0), slope=1, color="grey", ls="--")
axes[0].set(xlabel="change of loss after retraining", ylabel="predicted change")

# %%
# Finding wrong labels
# --------------------
# *Self-influence* is the effect of an example on its own loss. Mislabelled examples have a
# large one, because only their own presence makes the model accept the label. With 40 of 400
# labels flipped, checking the top 80 finds most of them.

x, y, _ = shape_images(400, seed=2)
mean = x.mean(axis=0)
components = np.linalg.svd(x - mean, full_matrices=False)[2][:20]
rng = np.random.default_rng(0)
flipped = rng.choice(400, 40, replace=False)
noisy = y.copy()
noisy[flipped] = (noisy[flipped] + rng.integers(1, 4, 40)) % 4
weight = fit_softmax(features(x), noisy, 4)
order = np.argsort(-self_influence(weight, features(x), noisy))
found = np.isin(order, flipped).cumsum()
print(f"wrong labels among the top 40: {found[39]}, among the top 80: {found[79]}")
assert found[79] > 22

axes[1].plot(np.arange(1, 401), found, label="by self-influence")
axes[1].plot([0, 400], [0, 40], color="grey", ls="--", label="in random order")
axes[1].set(xlabel="training examples checked", ylabel="wrong labels found")
axes[1].legend()
fig.tight_layout()

# %%
# The most helpful and harmful examples
# -------------------------------------
# For one test image, removing the training image on the left raises the loss most, and
# removing the one on the right lowers it most.

x, y, _ = shape_images(160, seed=0)
fig, axes = plt.subplots(1, 3, figsize=(7, 2.6))
panels = [
    ("most helpful", x[predicted[0].argmax()], y[predicted[0].argmax()]),
    ("test image", x_test[0], y_test[0]),
    ("most harmful", x[predicted[0].argmin()], y[predicted[0].argmin()]),
]
for ax, (title, image, label) in zip(axes, panels, strict=True):
    ax.imshow(image.reshape(8, 8, 3))
    ax.set(title=f"{title}: {datasets.SHAPES[label]}", xticks=[], yticks=[])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Rank the 400 training examples by their loss instead. Does self-influence find the wrong
# labels any better than this simpler score?
#
# A worked solution is in :doc:`/exercises/interpretability`.
