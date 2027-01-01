r"""
The gradient noise scale (2018)
===============================

How large a batch is worth computing? McCandlish et al. predict it from one statistic, the
*gradient noise scale*

.. math:: B = \frac{\operatorname{tr} \Sigma}{|G|^2},

for the mean gradient :math:`G` and the covariance :math:`\Sigma` of single-example gradients.
Training to a fixed loss takes about :math:`S = S_{\min} (1 + B_\mathrm{crit} / B)` steps:
small batches trade steps for batch size evenly, large ones gain nothing.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

sc = generativeaikit.scaling

# %%
# Measure the noise scale
# -----------------------
# For linear regression in 50 dimensions with unit noise, the noise scale is
# :math:`51 + 50 / r` at squared distance :math:`r` from the solution: it grows as training
# proceeds and the gradient shrinks.
rng = np.random.default_rng(0)
measured = {}
for r in (4.0, 1.0):
    w = np.full(50, np.sqrt(r / 50))
    X = rng.normal(size=(20_000, 50))
    per_example = X * (X @ w + rng.normal(size=20_000))[:, None]
    measured[r] = sc.gradient_noise_scale(per_example)
    print(f"r = {r:.0f}: measured {measured[r]:.1f}, exact {51 + 50 / r:.1f}")
    assert np.isclose(measured[r], 51 + 50 / r, rtol=0.05)

# %%
# Count the steps
# ---------------
# Train from :math:`r = 4` to :math:`r = 1` at each batch size and fit the law. The critical
# batch size falls between the noise scales at the two ends.
batch = 2 ** np.arange(1, 13)
steps = sc.sgd_steps_to_target(batch)
fit = sc.fit_critical_batch(batch, steps)
print(f"minimum steps {fit.min_steps:.1f}, critical batch {fit.critical_batch:.0f}")
assert measured[4.0] < fit.critical_batch < measured[1.0]
assert fit.rmse < 0.03

# %%
# The cost of time and the cost of compute
# ----------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
grid = np.geomspace(2, 4096, 100)
axes[0].loglog(batch, steps, "o", label="measured")
axes[0].loglog(grid, fit.steps(grid), "k-", lw=1, label="fit")
axes[0].set(xlabel="batch size", ylabel="steps to target", title="Time")
axes[1].loglog(batch, batch * steps, "o", label="measured")
axes[1].loglog(grid, fit.examples(grid), "k-", lw=1, label="fit")
axes[1].set(xlabel="batch size", ylabel="examples to target", title="Compute")
for ax in axes:
    ax.axvspan(measured[4.0], measured[1.0], color="C1", alpha=0.3, label="noise scale")
    ax.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Without label noise the noise scale is 51 throughout. Check that the critical batch size
# follows, and find what training at the critical batch costs in steps and in examples.
#
# A worked solution is in :doc:`/exercises/scaling`.
