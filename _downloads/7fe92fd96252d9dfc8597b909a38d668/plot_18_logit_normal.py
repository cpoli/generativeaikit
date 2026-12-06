r"""
Logit-normal timestep sampling (2024)
=====================================

Patrick Esser and colleagues trained rectified flows for text-to-image models
and compared ways of choosing the training time. Uniform :math:`t` spends as
much effort near the endpoints, where the target velocity is easy to predict
(near :math:`t = 0` it is almost the data mean minus the noise), as in the
middle. Their best sampler was logit-normal:

.. math::

   t = \sigma(m + s\, \varepsilon), \quad \varepsilon \sim \mathcal N(0, 1),
   \qquad \pi(t) = \frac{1}{s \sqrt{2 \pi}}\, \frac{1}{t (1 - t)}
   \exp\!\Big(-\frac{(\operatorname{logit} t - m)^2}{2 s^2}\Big).

Here the same rectified flow is trained with each sampler on a short budget, and
the few-step samples are compared. On a 2D toy with 600 steps the paper's gain
does not appear: uniform times give the better samples here, and the example
reports that rather than claiming the result for images.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets, flows
from generativeaikit.flows.visualizers import plots

# %%
# An independent check
# --------------------
# The histogram of :func:`~generativeaikit.flows.sample_times` against the density above.

t = flows.sample_times(200_000, "logit_normal", seed=0)
hist, edges = np.histogram(t, bins=20, range=(0.0, 1.0), density=True)
mid = (edges[:-1] + edges[1:]) / 2
pdf = np.exp(-(np.log(mid / (1 - mid)) ** 2) / 2) / (np.sqrt(2 * np.pi) * mid * (1 - mid))
print(f"largest histogram error {np.max(np.abs(hist - pdf)):.3f}")
assert np.max(np.abs(hist - pdf)) < 0.05

# %%
# Uniform against logit-normal times
# ----------------------------------

x = datasets.moons(2000, seed=0).x
x = (x - x.mean(0)) / x.std(0)
z = np.random.default_rng(2).normal(size=(1000, 2))
reports, quality = {}, {}
for name in ("uniform", "logit_normal"):
    v = flows.TanhMLP([2, 64, 64, 2], time=True, rng=0)
    flows.fit_matching(v, x, "rectified", steps=600, batch=256, lr=5e-3, times=name, seed=0)
    reports[name] = flows.steps_report(v, seed=1)
    quality[name] = [
        flows.sliced_wasserstein(flows.integrate(v, z, k), x[:1000]) for k in (4, 8, 16)
    ]
    print(f"{name:12s} sliced W2 at 4, 8, 16 steps {np.round(quality[name], 3)}")
for q in quality.values():
    assert q[-1] < 0.3
assert abs(reports["uniform"].straightness - reports["logit_normal"].straightness) < 0.3

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
axes[0].bar(mid, hist, width=0.045, label="samples")
axes[0].plot(mid, pdf, "k-", label="density")
axes[0].set(title="Logit-normal training times", xlabel="t")
axes[0].legend()
plots.plot_steps(reports, ax=axes[1])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Shift the sampler with ``loc=-1`` and ``loc=1``. Which half of the path does
# each one emphasize, and which few-step sample quality suffers more?
#
# A worked solution is in :doc:`/exercises/flows`.
