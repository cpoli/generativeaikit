r"""
The harmonium: a restricted Boltzmann machine (1986)
====================================================

Smolensky's harmonium removes the links inside each layer, leaving a bipartite graph
of visible units :math:`v` and hidden units :math:`h`:

.. math::

    E(v, h) = -v^\top W h - b^\top v - c^\top h, \qquad
    F(v) = -b^\top v - \sum_j \log\bigl(1 + e^{c_j + v^\top W_{:j}}\bigr), \qquad
    p(v) = \frac{e^{-F(v)}}{Z}.

Given one layer the other is factorial, and the hidden units sum out in closed form
into the free energy :math:`F`. With 16 visible and 8 hidden units the partition
function :math:`Z` is an exact sum over :math:`2^8` hidden states, so the true
log-likelihood can be tracked during training.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit.autoencoders.utils.data import all_binary_states
from generativeaikit.autoencoders.visualizers import plot_curves, plot_image_grid

# %%
# Bars and stripes
# ----------------
# The 30 distinct 4x4 images that fill a subset of columns or of rows. A perfect model
# puts probability 1/30 on each.

data = ae.bars_and_stripes(4)
assert data.shape == (30, 16)
r = ae.train_rbm(ae.init_rbm(16, 8, seed=0), data, steps=1500, lr=0.2, method="exact",
                 log_every=50)  # fmt: skip
optimum = float(np.log(1 / 30))
print(f"exact log-likelihood {r.log_likelihood[0]:.2f} -> {r.log_likelihood[-1]:.2f}"
      f" (optimum {optimum:.2f})")  # fmt: skip
assert r.log_likelihood[0] < -11.0 and r.log_likelihood[-1] > -5.0

# %%
# The partition function is exact
# -------------------------------
# Summing :math:`p(v)` over all :math:`2^{16}` images must give one, and the mass the
# model puts on the 30 training images is the quality of the fit.

every = all_binary_states(16)
p = np.exp(ae.rbm_log_likelihood(r.rbm, every))
assert abs(p.sum() - 1.0) < 1e-10
on_data = float(np.exp(ae.rbm_log_likelihood(r.rbm, data)).sum())
print(f"probability on the 30 training images: {on_data:.2f}")
assert on_data > 0.5

samples = ae.rbm_gibbs(r.rbm, np.zeros((16, 16)), k=200, seed=1)

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8))
plot_curves({"exact gradient": (r.steps, r.log_likelihood)}, reference=optimum,
            reference_label="log 1/30", ylabel="mean log-likelihood (nats)", ax=left)  # fmt: skip
plot_image_grid(samples.reshape(16, 4, 4), ncols=4, title="Gibbs samples", ax=right)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Repeat with 2 and with 16 hidden units. How does the final log-likelihood change,
# and why can no RBM with 2 hidden units reach the optimum?
#
# A worked solution is in :doc:`/exercises/autoencoders`.
