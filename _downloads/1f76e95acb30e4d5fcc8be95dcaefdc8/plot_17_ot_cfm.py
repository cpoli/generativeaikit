r"""
Minibatch optimal-transport flow matching (2023)
================================================

Alexander Tong and colleagues kept the straight-line path but changed *which*
noise sample is paired with which data point. Within each minibatch they solve
the assignment problem

.. math::

   \pi^\star = \arg\min_{\pi \in S_n} \sum_i \|x_0^{(i)} - x_1^{(\pi(i))}\|^2 ,

and regress on :math:`x_1^{(\pi(i))} - x_0^{(i)}`. As the batch grows the
coupling approaches the optimal-transport plan, whose straight lines do not
cross, so the learned field is nearly straight from the first round, with no
reflow. :func:`~generativeaikit.flows.ot_pairing` uses the Hungarian method.
"""

# %%
import itertools

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets, flows
from generativeaikit.flows.visualizers import plots

# %%
# An independent check
# --------------------
# On six points the assignment can be checked against all 720 permutations.

gen = np.random.default_rng(0)
a, b = gen.normal(size=(6, 2)), gen.normal(size=(6, 2))
paired = flows.ot_pairing(a, b)
best = min(((a - b[list(p)]) ** 2).sum() for p in itertools.permutations(range(6)))
assert abs(((a - paired) ** 2).sum() - best) < 1e-10

# %%
# Independent against OT pairs
# ----------------------------

x = datasets.moons(2000, seed=0).x
x = (x - x.mean(0)) / x.std(0)
z = np.random.default_rng(2).normal(size=(1000, 2))
reports, fields = {}, {}
for name, method in (("independent", "rectified"), ("minibatch OT", "otcfm")):
    v = flows.TanhMLP([2, 64, 64, 2], time=True, rng=0)
    fit = flows.fit_matching(v, x, method, steps=1000, batch=128, lr=5e-3, seed=0)
    fields[name], reports[name] = v, flows.steps_report(v, seed=1)
    r = reports[name]
    print(
        f"{name:12s} {fit.seconds:4.1f} s  straightness {r.straightness:.4f}  "
        f"errors {np.round(r.error, 3)}"
    )
ind, ot = reports["independent"], reports["minibatch OT"]
assert ot.straightness < 0.1 * ind.straightness
assert ot.error[0] < 0.25 * ind.error[0]
w = flows.sliced_wasserstein(flows.integrate(fields["minibatch OT"], z, 2), x[:1000])
print(f"OT-CFM with 2 Euler steps: sliced W2 to data {w:.3f}")
assert w < 0.3

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, (name, v) in zip(axes[:2], fields.items(), strict=True):
    plots.plot_samples_2d(flows.integrate(v, z, 2), real=x[:1000], ax=ax)
    ax.set_title(f"{name}, 2 Euler steps")
plots.plot_steps(reports, ax=axes[2])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Retrain OT-CFM with minibatches of 16, 32 and 64. How does the straightness
# depend on the batch size, and why does a batch of one recover independent
# flow matching?
#
# A worked solution is in :doc:`/exercises/flows`.
