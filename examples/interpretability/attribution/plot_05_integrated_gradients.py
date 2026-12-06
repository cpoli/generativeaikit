r"""
Integrated gradients (Sundararajan, Taly and Yan, 2017)
=======================================================

Sundararajan, Taly and Yan asked which axioms an attribution method should
satisfy. Gradients fail *sensitivity*: a ReLU network can be flat at the
input even where a feature changes the output. Their fix integrates the
gradient along the straight path from a baseline :math:`x'` to the input,

.. math::

   \mathrm{IG}_i(x) = (x_i - x'_i) \int_0^1
   \frac{\partial F\bigl(x' + \alpha (x - x')\bigr)}{\partial x_i}\, d\alpha,

which satisfies *completeness*: :math:`\sum_i \mathrm{IG}_i(x) = F(x) -
F(x')`, by the fundamental theorem of calculus for path integrals. The
integral is a midpoint rule of ``steps`` points.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit.interpretability import input_gradient, integrated_gradients, shape_images
from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
from generativeaikit.interpretability.visualizers import plot_curves, plot_image_attribution

model = unpack(checkpoint("image"), "model")
x, shape, _ = shape_images(64, seed=7)
rows = np.arange(len(x))
with nn.no_grad():
    gap = (model(nn.Tensor(x)).data - model(nn.Tensor(np.zeros_like(x))).data)[rows, shape]

# %%
# Completeness, step by step
# --------------------------
# The black image is the baseline. The worst-case completeness error over 64
# images falls steadily once the rule has 8 or more points; with fewer it can
# miss the ReLU kinks along the path. Gradient times input, a one-point rule at the
# end of the path, misses by a large margin.

steps = np.array([2, 4, 8, 16, 32, 64, 128])
error = np.array(
    [np.abs(integrated_gradients(model, x, shape, steps=int(s)).sum(1) - gap).max() for s in steps]
)
naive = np.abs((input_gradient(model, x, shape) * x).sum(1) - gap).max()
print(dict(zip(steps.tolist(), np.round(error, 4).tolist(), strict=True)))
print(f"gradient x input error {naive:.3f}; smallest gap {np.abs(gap).min():.3f}")
assert np.all(np.diff(error[2:]) < 0)
assert error[-1] < 0.05 * np.abs(gap).min() < naive

ax = plot_curves(
    steps,
    {"integrated gradients": error},
    xlabel="steps",
    ylabel="max completeness error",
    logy=True,
)
ax.axhline(naive, color="grey", ls="--", label="gradient x input")
ax.set_xscale("log")
ax.legend()

# %%
# Attributions
# ------------
# Integrated gradients are signed. Summed over channels, the inked pixels
# carry the evidence for the class.

ig = integrated_gradients(model, x, shape, steps=64)
fig, axes = plt.subplots(1, 4, figsize=(9, 2.6))
for k, ax in enumerate(axes):
    i = int(np.flatnonzero(shape == k)[0])
    attribution = ig[i].reshape(8, 8, 3).sum(axis=2)
    plot_image_attribution(x[i].reshape(8, 8, 3), attribution, ax, datasets.SHAPES[k])
fig.tight_layout()

# %%
# Black pixels get nothing
# ------------------------
# The factor :math:`x_i - x'_i` is zero wherever the image equals the
# baseline, so a black-baseline explanation can never point at the
# background, unlike the saliency map.

assert np.all(ig[x == 0] == 0)

plt.show()

# %%
# Exercise
# --------
# Use the mean training image as the baseline instead of black. Check
# completeness again, and see whether background pixels now get attribution.
#
# A worked solution is in :doc:`/exercises/interpretability`.
