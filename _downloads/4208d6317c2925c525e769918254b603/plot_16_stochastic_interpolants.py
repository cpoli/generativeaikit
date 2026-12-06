r"""
Stochastic interpolants (2022)
==============================

Michael Albergo and Eric Vanden-Eijnden framed flow matching as a choice of
*interpolant* between two densities, any path with the right endpoints, plus an
optional latent noise that vanishes at both ends:

.. math::

   x_t = \alpha(t)\, x_0 + \beta(t)\, x_1 + \gamma(t)\, z, \qquad
   \alpha = \cos\tfrac{\pi t}{2},\; \beta = \sin\tfrac{\pi t}{2},\;
   \gamma = \sigma\, t (1 - t).

The velocity target is :math:`\dot x_t`, and the regression is the same as in
flow matching. Different interpolants give different marginal fields between
the same endpoints, so they need different numbers of steps.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets, flows
from generativeaikit.flows.visualizers import plots

x = datasets.moons(2000, seed=0).x
x = (x - x.mean(0)) / x.std(0)
z = np.random.default_rng(2).normal(size=(1000, 2))
fields, reports, quality = {}, {}, {}
for name, method in (("linear", "rectified"), ("trigonometric", "trig")):
    v = flows.TanhMLP([2, 64, 64, 2], time=True, rng=0)
    flows.fit_matching(v, x, method, steps=1500, batch=256, lr=5e-3, seed=0)
    fields[name], reports[name] = v, flows.steps_report(v, seed=1)
    quality[name] = flows.sliced_wasserstein(flows.integrate(v, z, 32, "rk4"), x[:1000])
    print(
        f"{name:13s} straightness {reports[name].straightness:.3f}  "
        f"errors {np.round(reports[name].error, 3)}  W2 {quality[name]:.3f}"
    )

# %%
# An independent check
# --------------------
# The target is the exact time derivative of the interpolant: compare it with a
# central difference in :math:`t` at fixed endpoints and latent.

gen = np.random.default_rng(4)
a, b, n = gen.normal(size=(8, 2)), x[:8], gen.normal(size=(8, 2))
t, h = gen.uniform(0.1, 0.9, size=8), 1e-6
_, u = flows.matching_targets(a, b, t, "trig", 0.5, n)
plus, _ = flows.matching_targets(a, b, t + h, "trig", 0.5, n)
minus, _ = flows.matching_targets(a, b, t - h, "trig", 0.5, n)
assert np.allclose(u, (plus - minus) / (2 * h), atol=1e-6)

# Both reach the data with a fine solver; the trigonometric path has the
# straighter learned field here and needs fewer Euler steps.
assert max(quality.values()) < 0.25
assert reports["trigonometric"].straightness < reports["linear"].straightness
assert reports["trigonometric"].error[2] < reports["linear"].error[2]

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, (name, v) in zip(axes[:2], fields.items(), strict=True):
    plots.plot_samples_2d(flows.integrate(v, z, 4), real=x[:1000], ax=ax)
    ax.set_title(f"{name}, 4 Euler steps")
plots.plot_steps(reports, ax=axes[2])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Train the trigonometric interpolant with ``sigma=0`` and ``sigma=1``. How does
# the latent noise change the straightness and the number of Euler steps?
#
# A worked solution is in :doc:`/exercises/flows`.
