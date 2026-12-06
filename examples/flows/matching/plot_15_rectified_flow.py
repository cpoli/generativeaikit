r"""
Rectified flow (2022)
=====================

Xingchao Liu, Chengyue Gong and Qiang Liu trained on straight lines,
:math:`x_t = (1 - t) x_0 + t x_1` with target :math:`x_1 - x_0`, and then
*reflowed*: draw noise, push it through the learned ODE, and train a new field
on those deterministic pairs.

.. math::

   (x_0, x_1) \;\to\; \big(x_0,\; \mathrm{ODE}_{v_1}(x_0)\big), \qquad
   \mathbb E\, c(x_1' - x_0) \le \mathbb E\, c(x_1 - x_0) \text{ for convex } c.

Independent pairs cross, so the marginal field averages over crossing
directions and bends. The reflowed pairs no longer cross, and each round makes
the flow straighter (their theorem 3.6), until one Euler step suffices.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets, flows
from generativeaikit import neural as nn
from generativeaikit.flows.visualizers import plots

x = datasets.moons(2000, seed=0).x
x = (x - x.mean(0)) / x.std(0)
v1 = flows.TanhMLP([2, 64, 64, 2], time=True, rng=0)
flows.fit_matching(v1, x, "rectified", steps=1500, batch=256, lr=5e-3, seed=0)

# %%
# One round of reflow
# -------------------
# The second field trains on 2000 pairs from 32 RK4 steps of the first.

x0, x1 = flows.reflow_pairs(v1, 2000, steps=32, seed=3)
v2 = flows.TanhMLP([2, 64, 64, 2], time=True, rng=0)
flows.fit_matching(v2, x, "rectified", steps=1500, batch=256, lr=5e-3, pairs=(x0, x1), seed=0)
reports = {
    "1-rectified": flows.steps_report(v1, seed=1),
    "2-rectified": flows.steps_report(v2, seed=1),
}
for name, r in reports.items():
    print(f"{name}: straightness {r.straightness:.4f}, error at 1 step {r.error[0]:.3f}")
assert reports["2-rectified"].straightness < 0.05 * reports["1-rectified"].straightness
assert reports["2-rectified"].error[0] < 0.2 * reports["1-rectified"].error[0]

# %%
# Steps needed for a given quality
# --------------------------------
# The fewest Euler steps whose endpoint is within 0.1 of the fine solve.


def needed(r: flows.StepsReport, tol: float = 0.1) -> int:
    ok = r.steps[r.error < tol]
    return int(ok[0]) if len(ok) else 10**9


for name, r in reports.items():
    print(f"{name}: {needed(r)} steps")
assert needed(reports["2-rectified"]) == 1 and needed(reports["1-rectified"]) >= 8

z = np.random.default_rng(2).normal(size=(1000, 2))
one_step = flows.integrate(v2, z, 1)
w = flows.sliced_wasserstein(one_step, x[:1000])
print(f"one-step sample, sliced W2 to data {w:.3f}")
assert w < 0.25

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, (name, field) in zip(axes[:2], (("1-rectified", v1), ("2-rectified", v2)), strict=True):
    paths = [z[:300]]
    with nn.no_grad():
        for k in range(16):
            paths.append(paths[-1] + field(nn.Tensor(paths[-1]), k / 16).data / 16)
    plots.plot_trajectories(np.stack(paths), ax=ax)
    ax.set_title(f"{name} paths")
plots.plot_steps(reports, ax=axes[2])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Run a third round of reflow. Does the straightness keep falling, and does the
# one-step sample quality improve or does the error of fitting the pairs start
# to dominate?
#
# A worked solution is in :doc:`/exercises/flows`.
