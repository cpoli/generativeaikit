r"""
Maximal-update parametrization (μP, Yang et al., 2022)
======================================================

Tuning the learning rate of a big model is expensive, and in the standard
parametrization (SP) the best rate moves as the model widens, so a rate tuned
on a small model does not transfer. Yang et al. rescaled the initialisation
and the per-layer Adam learning rates with the width :math:`n` so that every
layer's update stays the same size as :math:`n` grows. For Adam, relative to a
base width :math:`n_0`:

.. math::

   \eta_\text{hidden} = \eta\,\frac{n_0}{n}, \qquad
   \text{logits} = \frac{n_0}{n}\, W_\text{out} h, \qquad
   W_\text{out} \leftarrow 0 \text{ at initialisation}.

Then the best learning rate found at a small width is the best at every width
(*μTransfer*). Sweep the learning rate for character MLPs of width 32 to 256
on Shakespeare, under SP and under μP.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import shakespeare_ids
from generativeaikit.pretraining.visualizers import plot_mup_sweep

WIDTHS = [32, 64, 128, 256]
LRS = np.logspace(-3.5, -0.5, 7)

tok, ids = shakespeare_ids("train")
ids = ids[:200_000]

# %%
# The sweep
# ---------

sweeps = {
    p: pt.mup_sweep(ids, tok.vocab_size, WIDTHS, LRS, p, steps=300, batch=32, seed=0)
    for p in ("sp", "mup")
}
for p, sweep in sweeps.items():
    print(f"{p:4s} best learning rate at widths {WIDTHS}:", np.round(sweep.best_lrs, 4))
sp, mup = sweeps.values()
# Under SP the optimum drifts towards smaller rates as the model widens...
assert sp.best_lrs[-1] < sp.best_lrs[0]
# ...under μP it stays put.
assert np.all(mup.best_lrs == mup.best_lrs[0])
# And wider is better at the transferred rate.
best = np.argmin(mup.losses[0])
assert np.all(np.diff(mup.losses[:, best]) < 0)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
plot_mup_sweep(sp, ax=axes[0])
axes[0].set_title("standard parametrization")
plot_mup_sweep(mup, ax=axes[1])
axes[1].set_title("μP")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Take the learning rate that is best for SP at width 32 and train SP at width
# 256 with it. How much worse is it than SP's own optimum at 256, and than μP
# at 256 with its width-32 optimum?
#
# A worked solution is in :doc:`/exercises/pretraining`.
