r"""
Flow matching (2022)
====================

Training a continuous flow by maximum likelihood means solving the ODE at every
step. Yaron Lipman, Ricky Chen, Heli Ben-Hamu, Maximilian Nickel and Matt Le
regressed the field directly on the velocity of a conditional path instead,
with no solver in the loop:

.. math::

   x_t = \big(1 - (1 - \sigma_{\min}) t\big)\, x_0 + t\, x_1, \qquad
   \mathcal L(\theta) = \mathbb E_{t, x_0, x_1}
   \big\| v_\theta(x_t, t) - \big(x_1 - (1 - \sigma_{\min}) x_0\big) \big\|^2 .

The minimizer is the *marginal* velocity, whose flow carries
:math:`\mathcal N(0, I)` to the data. Each training step costs one forward pass,
so the same budget buys far more steps than the neural ODE example.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets, flows
from generativeaikit import neural as nn
from generativeaikit.flows.visualizers import plots

x = datasets.moons(2000, seed=0).x
x = (x - x.mean(0)) / x.std(0)
v = flows.TanhMLP([2, 64, 64, 2], time=True, rng=0)
fit = flows.fit_matching(v, x, "fm", steps=1500, batch=256, lr=5e-3, seed=0)
print(f"{v.num_parameters()} parameters, {fit.seconds:.1f} s for {len(fit.losses)} steps")

# %%
# Steps needed at sampling time
# -----------------------------
# The learned field is not straight, so a few Euler steps land far from the
# fine-solver endpoint. :func:`~generativeaikit.flows.steps_report` measures the gap and the
# straightness :math:`S = \int_0^1 \mathbb E \|(x_1 - x_0) - v(x_t, t)\|^2 dt`
# (zero for a field whose paths are straight lines).

report = flows.steps_report(v, n=512, seed=1)
z = np.random.default_rng(2).normal(size=(1000, 2))
quality = {k: flows.sliced_wasserstein(flows.integrate(v, z, k), x[:1000]) for k in report.steps}
for k, e in zip(report.steps, report.error, strict=True):
    print(f"{k:2d} Euler steps: endpoint error {e:.3f}, sliced W2 to data {quality[k]:.3f}")
print(f"straightness {report.straightness:.3f}")
assert report.straightness > 0.1
assert np.all(np.diff(report.error) < 0)
assert quality[16] < 0.25 and quality[16] < quality[1]

# %%
# An independent check
# --------------------
# Wrapped in :class:`~generativeaikit.flows.CNF`, the same field is an exact-likelihood
# flow: its density must integrate to one over a grid.

cnf = flows.CNF(2, steps=16, field=v, rng=0)
log_z = flows.grid_log_partition(lambda a: -flows.log_prob(cnf, a).data, lim=4.0, n=60)
print(f"log integral of the density: {log_z:.4f}")
assert abs(log_z) < 0.05

paths = [z[:300]]
with nn.no_grad():
    for k in range(16):
        paths.append(paths[-1] + v(nn.Tensor(paths[-1]), k / 16).data / 16)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
plots.plot_vector_field(lambda a: v(nn.Tensor(a), 0.5).data, lim=3, ax=axes[0])
axes[0].set_title("Field at t = 0.5")
plots.plot_trajectories(np.stack(paths), ax=axes[1])
axes[1].set_title("16 Euler steps")
plots.plot_steps({"flow matching": report}, ax=axes[2])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that the conditional velocity :math:`x_1 - (1 - \sigma_{\min}) x_0` is
# the time derivative of :math:`x_t` above, and that :math:`x_t` at :math:`t = 1`
# is :math:`\mathcal N(x_1, \sigma_{\min}^2 I)` when :math:`x_0 \sim \mathcal N(0, I)`.
#
# A worked solution is in :doc:`/exercises/flows`.
