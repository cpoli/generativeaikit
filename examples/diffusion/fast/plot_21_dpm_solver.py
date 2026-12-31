r"""
DPM-Solver (2022)
=================

Sampling from a diffusion model means solving the probability flow ODE. Written in the
half log-SNR :math:`\lambda = \log(\alpha/\sigma)`, its linear part can be solved exactly:

.. math:: x_t = \frac{\alpha_t}{\alpha_s} x_s
    - \alpha_t \int_{\lambda_s}^{\lambda_t} e^{-\lambda}\,
    \hat\varepsilon(x_\lambda, \lambda)\, d\lambda

Only the network's output is left to approximate. Holding it constant over a step gives
DDIM; expanding it to first or second order gives DPM-Solver-2 and 3, whose error falls as
the square or the cube of the step. DPM-Solver++(2M) gets second order from one evaluation
per step by reusing the previous one, and became a default sampler of Stable Diffusion.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df = generativeaikit.diffusion
a = 2 * np.pi * np.arange(8) / 8
ring = df.GaussianMixture(2 * np.stack([np.cos(a), np.sin(a)], 1), np.ones(8) / 8, 0.2)
sde = df.VPSDE()
score = df.mixture_score(ring, sde)
start = np.random.default_rng(0).standard_normal((500, 2))
reference = df.dpm_solver_sample(score, sde, start, 400, order=3).x

# %%
# The order of accuracy
# ---------------------
# The score of the ring is exact, so the only error is the solver's: the distance to a
# very fine solution from the same starting points.


def error(x):
    return np.sqrt(np.mean(np.sum((x - reference) ** 2, axis=1)))


budgets = np.array([12, 24, 48, 96, 192])
names = {1: "DDIM (order 1)", 2: "DPM-Solver-2", 3: "DPM-Solver-3"}
errors = {
    name: [error(df.dpm_solver_sample(score, sde, start, n // o, order=o).x) for n in budgets]
    for o, name in names.items()
}
errors["DPM-Solver++(2M)"] = [
    error(df.dpm_solver_pp_sample(score, sde, start, n).x) for n in budgets
]
slopes = {}
for name, e in errors.items():
    slopes[name] = -np.polyfit(np.log(budgets[-3:]), np.log(e[-3:]), 1)[0]
    print(f"{name:17s} order {slopes[name]:.2f}  errors", np.round(e, 4))
assert np.isclose(slopes["DDIM (order 1)"], 1, rtol=1e-6, atol=0.1)
assert np.isclose(slopes["DPM-Solver-2"], 2, rtol=1e-6, atol=0.2)
assert np.isclose(slopes["DPM-Solver-3"], 3, rtol=1e-6, atol=0.4)

# %%
# Few evaluations
# ---------------
# With 12 evaluations the high orders have too few steps to pay off, and DPM-Solver-3 is
# worse than DDIM. The multistep solver takes 12 steps and is the most accurate.

assert errors["DPM-Solver++(2M)"][0] < errors["DDIM (order 1)"][0] < errors["DPM-Solver-3"][0]

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for name, e in errors.items():
    axes[0].loglog(budgets, e, "o-", label=name)
axes[0].set(xlabel="score evaluations", ylabel="distance to the exact solution", title="Error")
axes[0].set_xticks(budgets, budgets)
axes[0].set_xticks([], minor=True)
axes[0].legend(fontsize=8)
for ax, x, title in (
    (axes[1], df.dpm_solver_sample(score, sde, start, 12, order=1).x, "DDIM, 12 evaluations"),
    (axes[2], df.dpm_solver_pp_sample(score, sde, start, 12).x, "DPM-Solver++, 12 evaluations"),
):
    ax.plot(*np.stack([reference, x]).transpose(2, 0, 1), color="0.8", lw=0.6, zorder=0)
    plots.plot_points(x, ax, reference=ring.means, title=title)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# How many DDIM steps does it take to match the error of DPM-Solver++(2M) with 24
# evaluations?
#
# A worked solution is in :doc:`/exercises/diffusion`.
