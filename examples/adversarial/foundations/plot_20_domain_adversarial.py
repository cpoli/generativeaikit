r"""
Domain-adversarial training (2015)
==================================

Yaroslav Ganin and Victor Lempitsky used an adversary for something other than
generation: to carry a classifier from a labelled *source* domain to an
unlabelled *target* domain. A domain classifier tries to tell the features of
the two domains apart, and the features are trained to prevent it:

.. math::

   \min_{\theta_f, \theta_y} \max_{\theta_d} \;
   L_y(\theta_f, \theta_y) - \lambda L_d(\theta_f, \theta_d).

A *gradient reversal layer*, the identity going forward and
:math:`-\lambda` times the gradient going backward, turns this into one
ordinary backward pass.

Check the layer, then adapt a classifier from two moons to two rotated moons.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit import datasets
from generativeaikit import neural as nn

# %%
# The gradient reversal layer
# ---------------------------

h = nn.Tensor([1.0, 2.0], requires_grad=True)
out = adv.grad_reverse(h, strength=0.5)
(out * nn.Tensor([1.0, 3.0])).sum().backward()
print("forward", out.data, "backward", h.grad)
assert np.allclose(out.data, h.data) and np.allclose(h.grad, [-0.5, -1.5])

# %%
# Two rotated moons
# -----------------
# The target is a second sample of the moons, turned by 30 degrees. Its labels
# are used only to measure the accuracy. With :math:`\lambda = 0` the features
# ignore the domain classifier: this is training on the source alone.


def rotate(points, degrees):
    t, centre = np.deg2rad(degrees), points.mean(axis=0)
    turn = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    return (points - centre) @ turn + centre


fits, accuracy = {}, {0.0: [], 1.0: []}
for seed in range(3):
    source = datasets.moons(600, seed=10 + seed)
    target = datasets.moons(600, seed=50 + seed)
    target_x = rotate(target.x, 30)
    for strength in accuracy:
        fit = adv.train_domain_adversarial(
            source.x, source.labels, target_x, strength=strength, steps=1500, seed=seed
        )
        accuracy[strength].append(np.mean(fit.predict(target_x) == target.labels))
        fits[strength] = fit
for strength, values in accuracy.items():
    print(f"lambda {strength:.0f}: target accuracy {np.round(values, 2)}")
assert np.mean(accuracy[1.0]) > np.mean(accuracy[0.0]) + 0.05
assert min(accuracy[1.0]) > 0.85

# %%
# The domain classifier is confused
# ---------------------------------
# A classifier that cannot tell two equally frequent domains apart has the loss
# :math:`\log 2`. The adapted features come close to it.

late = {strength: fit.domain_losses[-200:].mean() for strength, fit in fits.items()}
print({k: round(v, 3) for k, v in late.items()}, "log 2 =", round(np.log(2), 3))
assert late[1.0] > late[0.0] + 0.1

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
gx, gy = np.meshgrid(np.linspace(-2, 3, 120), np.linspace(-2, 2.5, 120))
for ax, strength in zip(axes, fits, strict=False):
    regions = fits[strength].predict(np.column_stack([gx.ravel(), gy.ravel()]))
    ax.contourf(gx, gy, regions.reshape(gx.shape), levels=[-0.5, 0.5, 1.5], alpha=0.25)
    ax.scatter(*source.x.T, s=5, color="0.6", label="source")
    ax.scatter(*target_x.T, s=8, c=target.labels, cmap="coolwarm", label="target")
    ax.set(title=rf"$\lambda = {strength:.0f}$: {accuracy[strength][-1]:.0%} on the target")
axes[0].legend(loc="upper left", fontsize=8)
for strength, fit in fits.items():
    smooth = np.convolve(fit.domain_losses, np.ones(50) / 50, mode="valid")
    axes[2].plot(smooth, label=rf"$\lambda = {strength:.0f}$")
axes[2].axhline(np.log(2), color="0.6", ls="--", label=r"$\log 2$")
axes[2].set(xlabel="step", ylabel="domain loss", title="Domain classifier")
axes[2].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Aligning the two feature distributions assumes that the classes are equally
# frequent in both domains. Keep the target unrotated, but remove 90% of one
# of its classes. Does adaptation still help?
#
# A worked solution is in :doc:`/exercises/adversarial`.
