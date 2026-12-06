r"""
Improved denoising diffusion probabilistic models (2021)
========================================================

Nichol and Dhariwal made two changes to DDPM that improve its log-likelihood and let it
sample in fewer steps. First, a cosine schedule,
:math:`\bar\alpha_t = f(t)/f(0)` with :math:`f(t) = \cos^2\!\big(\tfrac{\pi}{2}
\tfrac{t/T + s}{1 + s}\big)`, which destroys information gradually where the linear
schedule wastes its last steps on pure noise. Second, a learned reverse variance that
interpolates between the two fixed DDPM choices in log space,

.. math::

   \Sigma_\theta(x_t, t) = \exp\big(v \log\beta_t + (1 - v)\log\tilde\beta_t\big).

Here the data is Gaussian, so the optimal :math:`v` per step is known in closed form and
stands in for the learned one.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df = generativeaikit.diffusion
rng = np.random.default_rng(0)

# %%
# The cosine schedule
# -------------------
# The linear schedule's signal-to-noise ratio collapses early: by the middle of the
# chain, the data is already almost gone. The cosine schedule keeps a log-linear SNR
# decay through most of the chain.

T = 1000
lin, cos = df.linear_schedule(T), df.cosine_schedule(T)
gone = {k: float((df.snr(s) < 1e-3).mean()) for k, s in {"linear": lin, "cosine": cos}.items()}
print("fraction of steps with SNR < 1e-3:", {k: round(v, 3) for k, v in gone.items()})
assert gone["linear"] > 2 * gone["cosine"]

# %%
# A variance between the two
# --------------------------
# For data :math:`N(0, 0.25 I)` the true reverse variance lies between
# :math:`\tilde\beta_t` and :math:`\beta_t`. ``df.optimal_interpolation`` recovers the
# :math:`v` that matches it. For this data :math:`\beta_t` is the better fixed choice and
# :math:`\tilde\beta_t` is far too small, and the interpolated variance beats both at
# every step count, most clearly with few respaced steps.

g = df.GaussianMixture(np.zeros((1, 2)), np.ones(1), 0.5)
x = g.sample(2000, 0)[0]
bounds = {"posterior": [], "beta": [], "interpolated": []}
steps = [10, 25, 50, 100, 250]
for S in steps:
    sub = df.respace(cos, S)
    eps = df.mixture_eps(g, cos)
    v = df.optimal_interpolation(sub, df.gaussian_reverse_variance(sub, 0.25))
    for name, var in (
        ("posterior", "posterior"),
        ("beta", "beta"),
        ("interpolated", df.interpolated_variance(v, sub)),
    ):
        r = np.random.default_rng(1)
        bounds[name].append(df.variational_bound(eps, x, sub, r, var).total)
for k, b in bounds.items():
    print(f"{k:>12}: bound by steps {np.round(b, 3)}")
assert all(
    bounds["interpolated"][i] < min(bounds["posterior"][i], bounds["beta"][i])
    for i in range(len(steps))
)

sub = df.respace(cos, 50)
v = df.optimal_interpolation(sub, df.gaussian_reverse_variance(sub, 0.25))
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
plots.plot_schedule({"linear": lin, "cosine": cos}, axes[0])
plots.plot_curve(v, axes[1])
axes[1].set_xlabel("step (50 respaced)")
axes[1].set_title("optimal interpolation v")
for k, b in bounds.items():
    plots.plot_curve(np.array(b), axes[2], x=np.array(steps), label=k)
axes[2].set_xscale("log")
axes[2].set_xlabel("steps")
axes[2].set_title("bound (nats)")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Repeat the variance comparison for data :math:`N(0, I)` and for data :math:`N(0, 0.01
# I)`. Which fixed choice is optimal in each case, and what does the optimal :math:`v`
# become?
#
# A worked solution is in :doc:`/exercises/diffusion`.
