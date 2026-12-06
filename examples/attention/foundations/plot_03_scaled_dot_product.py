r"""
Scaled dot-product attention (Vaswani et al., 2017)
===================================================

The transformer scores every query against every key by a dot product and divides by
:math:`\sqrt{d_k}`:

.. math::

   \mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V .

Why the scale? If the entries of :math:`q` and :math:`k` are independent with mean 0
and variance 1, then :math:`q \cdot k = \sum_{i=1}^{d_k} q_i k_i` has variance
:math:`d_k`. Unscaled, wide heads give large logits, the softmax collapses onto one key
and its Jacobian :math:`\mathrm{diag}(p) - pp^\top`, the only path for gradients, goes
to zero. Dividing by :math:`\sqrt{d_k}` keeps the logits at unit scale at every width.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.attention import softmax_saturation
from generativeaikit.attention.visualizers import plot_saturation

dims = [1, 4, 16, 64, 256, 1024]
raw = softmax_saturation(dims, n_keys=64, scaled=False, seed=0)
scaled = softmax_saturation(dims, n_keys=64, scaled=True, seed=0)

# %%
# The logit scale grows as the square root of the width
# -----------------------------------------------------
# The closed form is :math:`\mathrm{std}(q \cdot k) = \sqrt{d_k}`.
print("unscaled std / sqrt(d):", (raw.logit_std / np.sqrt(dims)).round(2).tolist())
print("scaled std:            ", scaled.logit_std.round(2).tolist())
assert np.allclose(raw.logit_std / np.sqrt(dims), 1.0, atol=0.1)
assert np.allclose(scaled.logit_std, 1.0, atol=0.1)

# %%
# Saturation
# ----------
# Uniform attention over 64 keys has entropy :math:`\log 64 \approx 4.16` nats; a
# softmax of unit-variance logits stays near 3.7 at every width. Unscaled, the
# entropy falls toward 0 and, past a peak, the Jacobian norm with it.
print("entropy  unscaled", raw.entropy.round(2).tolist())
print("entropy  scaled  ", scaled.entropy.round(2).tolist())
print("Jacobian unscaled", raw.jacobian_norm.round(3).tolist())
assert raw.entropy[-1] < 1.0 < scaled.entropy.min()
assert raw.jacobian_norm[-1] < 0.5 * scaled.jacobian_norm[-1]
assert np.ptp(scaled.entropy) < 0.1

fig, ax = plt.subplots(figsize=(6, 4))
plot_saturation([raw, scaled], ax)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Derive the variance of :math:`q \cdot k` and check it numerically. See
# :doc:`/exercises/attention`.
