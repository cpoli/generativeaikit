r"""
Deep belief nets and greedy layer-wise training (2006)
======================================================

Hinton, Osindero and Teh stacked RBMs. Train one RBM on the data, then a second on the
hidden activities of the first. The new layer replaces the first RBM's prior over
:math:`h`, and the variational bound on the log-likelihood,

.. math::

    \log p(v) \ge \sum_h q(h \mid v) \bigl[\log p(h) + \log p(v \mid h)\bigr]
    + \mathcal H\bigl(q(h \mid v)\bigr),

can only rise if the second RBM is started from the transposed weights of the first
(where the bound is tight) and trained to model :math:`q(h \mid v)` better. With nine
units per layer the bound and the true log-likelihood are exact sums.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit.autoencoders.visualizers import plot_curves, plot_image_grid

# %%
# A tied start makes the bound tight
# ----------------------------------
# Stacking an RBM on its own transpose leaves the distribution over :math:`v` unchanged.

data = np.repeat(ae.bars_and_stripes(3), 20, axis=0)
first = ae.init_rbm(9, 9, scale=1.0, seed=0)
tied = ae.DBN((first, ae.transpose_rbm(first)))
before = ae.rbm_log_likelihood(first, data).mean()
assert abs(ae.dbn_log_likelihood(tied, data).mean() - before) < 1e-10
assert abs(ae.dbn_variational_bound(tied, data).mean() - before) < 1e-10

# %%
# Greedy training of the second layer
# -----------------------------------
# The first RBM is frozen; the second learns the aggregated posterior.

r = ae.greedy_pretrain(data, (9, 9), steps=200, lr=0.05, tied_init=True, first=first,
                       log_every=20, seed=0)  # fmt: skip
bound = ae.dbn_variational_bound(r.dbn, data).mean()
exact = ae.dbn_log_likelihood(r.dbn, data).mean()
print(f"one RBM {before:.3f}, DBN bound {bound:.3f}, DBN log-likelihood {exact:.3f} nats")
assert bound > before + 1.0 and exact >= bound

samples = ae.dbn_sample(r.dbn, 16, gibbs_steps=200, seed=1)

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
top = r.layer_curves[0]
plot_curves({"second RBM on q(h | v)": (top.steps, top.log_likelihood)},
            ylabel="mean log-likelihood of h (nats)", ax=left)  # fmt: skip
left.set_title(f"bound {before:.2f} -> {bound:.2f} nats on v")
plot_image_grid(samples.reshape(16, 3, 3), ncols=4, title="DBN samples p(v | h)", ax=right)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Train the first RBM on the data properly before stacking (say 2000 exact steps). Does
# the second layer still raise the bound by a full nat? Explain using the gap between
# :math:`q(h \mid v)` aggregated over the data and the first RBM's own prior.
#
# A worked solution is in :doc:`/exercises/autoencoders`.
