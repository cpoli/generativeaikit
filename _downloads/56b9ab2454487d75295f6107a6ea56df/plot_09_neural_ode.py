r"""
Neural ordinary differential equations (2018)
=============================================

Ricky Chen, Yulia Rubanova, Jesse Bettencourt and David Duvenaud let a network
define a velocity instead of a map. A sample moves along
:math:`\dot x = f_\theta(x, t)`, and its log-density moves along the
*instantaneous change of variables*:

.. math::

   \frac{d \log p(x(t))}{dt} = -\operatorname{tr} \frac{\partial f_\theta}
   {\partial x}, \qquad
   \log p_1(x(1)) = \log p_0(x(0)) - \int_0^1 \operatorname{tr}
   \frac{\partial f_\theta}{\partial x}\, dt .

Any field gives an invertible flow (run the ODE backwards), so the network needs
no coupling or masking. :class:`~generativeaikit.flows.CNF` integrates both equations with
fixed-step RK4 and trains by **direct backpropagation through the solver**, not
the adjoint method: eight steps on 2D data keep the tape small, and the
gradients are exact for the discretized flow. The trace here is exact, one
Jacobian column per dimension.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets, flows
from generativeaikit import neural as nn
from generativeaikit.flows.visualizers import plots

x = datasets.moons(1000, seed=0).x
x = (x - x.mean(0)) / x.std(0)
cnf = flows.CNF(2, hidden=[32, 32], steps=8, trace="exact", rng=0)
print(f"parameters: {cnf.num_parameters()}")
fit = flows.fit_flow(cnf, x, steps=800, batch=128, lr=1e-2, seed=0)
nll = float(-flows.log_prob(cnf, x).data.mean())
print(f"NLL {fit.losses[0]:.3f} -> {nll:.3f} in {fit.seconds:.1f} s")
assert nll < fit.losses[0] - 0.5

# %%
# An independent check
# --------------------
# The ODE's log-determinant is a by-product of the solve: RK4 integrates the
# trace alongside the state, so it matches central differences of the RK4 map
# only up to the solver's error, which falls about :math:`2^4` times per halving
# of the step. Running RK4 backwards inverts the map up to the same kind of error.
# Last, integrate the density over a grid.

errors, trips = [], []
for steps in (8, 16, 32):
    fine = flows.CNF(2, steps=steps, field=cnf.field, rng=0)
    ld = fine.log_det(x[:50]).data
    brute = flows.brute_force_log_det(lambda a, f=fine: f.forward(a).data, x[:50])
    errors.append(float(np.max(np.abs(ld - brute))))
    trips.append(float(np.max(np.abs(fine.inverse(fine.forward(x[:50])).data - x[:50]))))
    print(f"{steps:2d} RK4 steps: log-det error {errors[-1]:.1e}, round trip {trips[-1]:.1e}")
assert errors[0] < 5e-3 and errors[2] < errors[0] / 20
assert trips[2] < 1e-4 and trips[2] < trips[0] / 20
log_z = flows.grid_log_partition(lambda a: -flows.log_prob(cnf, a).data, lim=4.0, n=80)
print(f"log integral of the density: {log_z:.4f}")
assert abs(log_z) < 0.05

# Paths from noise (t = 0) to data (t = 1), one RK4 step at a time.
paths = [np.random.default_rng(1).normal(size=(300, 2))]
with nn.no_grad():
    for k in range(8):
        (y,) = flows.rk4(
            lambda s, t: (cnf.field(s[0], t),), (nn.Tensor(paths[-1]),), k / 8, (k + 1) / 8, 1
        )
        paths.append(y.data)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
plots.plot_density(lambda a: flows.log_prob(cnf, a).data, lim=3, n=60, ax=axes[0])
axes[0].set_title("Neural ODE density")
plots.plot_trajectories(np.stack(paths), ax=axes[1])
axes[1].set_title("Paths from noise to data")
plots.plot_curves({"exact trace": fit.losses}, ax=axes[2])
axes[2].set_title("Training NLL")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Train with ``steps=2`` and ``steps=16`` RK4 steps. How do the training time,
# the final NLL and the log-determinant error against central differences change?
#
# A worked solution is in :doc:`/exercises/flows`.
