r"""
Classifier guidance (2021)
==========================

Dhariwal and Nichol steered an unconditional diffusion model towards a class by adding
the gradient of a classifier trained on noisy images. By Bayes' rule the conditional
score is the unconditional score plus the classifier's gradient; scaling that gradient
by :math:`s` samples from a sharpened distribution :math:`p(x)\,p(y \mid x)^s`:

.. math::

   \tilde\varepsilon(x_t, t) = \varepsilon_\theta(x_t, t)
   - s\,\sqrt{1 - \bar\alpha_t}\;\nabla_{x_t} \log p_\phi(y \mid x_t).

On the ring every mode is a class, so both the noise predictor and the noisy classifier
are exact. The guidance scale trades diversity for fidelity.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df = generativeaikit.diffusion
a = 2 * np.pi * np.arange(8) / 8
ring = df.GaussianMixture(2 * np.stack([np.cos(a), np.sin(a)], 1), np.ones(8) / 8, 0.2)
s = df.linear_schedule(200, 1e-3, 0.05)
sub = df.respace(s, 50)
eps = df.mixture_eps(ring, s)

# %%
# Sweeping the scale
# ------------------
# With :math:`s = 0` the samples cover all eight modes. As :math:`s` grows, almost every
# sample lands in the target mode (here mode 0), and for :math:`s > 1` the mode itself
# narrows towards the side facing away from the others, where the classifier is most
# confident.

y = 0
grad = df.exact_classifier_grad(ring, s, y)
scales = [0.0, 0.5, 1.0, 2.0, 5.0]
hit, width, samples = [], [], {}
for scale in scales:
    guided = df.classifier_guided_eps(eps, grad, scale, s)
    z = np.random.default_rng(0).standard_normal((2000, 2))
    x = df.ddpm_sample(guided, (2000, 2), sub, np.random.default_rng(1), x_T=z).x
    near = np.linalg.norm(x - ring.means[y], axis=1) < 3 * ring.std
    hit.append(near.mean())
    width.append(x[near].std(0).mean())
    samples[scale] = x
print("fraction in the target mode:", np.round(hit, 3))
print("spread within the mode:     ", np.round(width, 3))
assert abs(hit[0] - 1 / 8) < 0.03 and min(hit[2:]) > 0.95
assert width[-1] < width[2]

fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
for ax, scale in zip(axes, (0.0, 1.0, 5.0), strict=False):
    plots.plot_points(samples[scale], ax, reference=ring.means, title=f"scale {scale}")
plots.plot_curve(np.array(hit), axes[3], x=np.array(scales), label="in target mode")
plots.plot_curve(np.array(width) / width[0], axes[3], x=np.array(scales), label="spread (relative)")
axes[3].set_xlabel("guidance scale")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Guidance can also aim between classes. Replace the gradient with the average of the
# gradients for modes 0 and 1. Where do the samples go for large scales?
#
# A worked solution is in :doc:`/exercises/diffusion`.
