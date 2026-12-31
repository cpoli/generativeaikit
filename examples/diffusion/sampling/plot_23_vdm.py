r"""
Variational diffusion models (2021)
===================================

Kingma and co-authors rewrote the diffusion bound in terms of the signal-to-noise ratio
:math:`\mathrm{SNR}(t) = e^{-\gamma(t)}`. With infinitely many steps it is one integral,

.. math:: \mathcal L_\infty(x_0) = \tfrac12\, E_{\varepsilon,\, t}\!\left[\gamma'(t)\,
    \lVert \varepsilon - \hat\varepsilon(z_t; \gamma(t)) \rVert^2\right]
    = -\tfrac12 \int \mathrm{SNR}'(t)\, E\lVert x_0 - \hat x_0 \rVert^2\, dt

and changing variables from :math:`t` to the SNR removes the schedule altogether: only its
endpoints matter. The shape of the schedule changes only the variance of the estimate, so
it can be learned to reduce it. Trained this way, diffusion models beat the autoregressive
models that had led likelihood benchmarks for years.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

df = generativeaikit.diffusion
a = 2 * np.pi * np.arange(8) / 8
ring = df.GaussianMixture(2 * np.stack([np.cos(a), np.sin(a)], 1), np.ones(8) / 8, 0.2)
x0, _ = ring.sample(100000, 0)
nll = -float(ring.log_prob(x0).mean())
rng = np.random.default_rng(1)

# %%
# The bound tightens with the number of steps
# -------------------------------------------
# With the exact denoiser, the bound reaches the true negative log-likelihood in the
# continuous limit: nothing is lost by the variational argument.

steps = [30, 100, 300, 1000]
linear = df.linear_gamma()
bounds = [df.vdm_bound(ring.denoise, x0, linear, rng, T=T) for T in steps]
schedules = {
    "linear": linear,
    "cubic": lambda t: -10 + 20 * np.asarray(t) ** 3,
    "low variance": df.low_variance_gamma(ring.denoise, x0[:4000], rng),
}
limit = df.vdm_bound(ring.denoise, x0, schedules["low variance"], rng)
print(f"exact NLL {nll:.3f}; continuous bound {limit:.3f}")
print("bound by steps:", {T: round(b, 3) for T, b in zip(steps, bounds, strict=True)})
assert bounds[0] > bounds[1] > bounds[2] > nll
assert np.isclose(limit, nll, rtol=1e-6, atol=0.15)  # the Monte Carlo error is 0.035

# %%
# The schedule does not matter, its variance does
# -----------------------------------------------
# Three schedules with the same endpoints give the same loss. The one fitted to have low
# variance needs about half as many samples for the same precision.

loss = {name: df.vdm_loss(ring.denoise, x0, g, rng) for name, g in schedules.items()}
for name, v in loss.items():
    print(f"{name:12s} loss {v.mean():.2f} +- {v.std() / np.sqrt(len(v)):.2f}, std {v.std():.1f}")
average = [v.mean() for v in loss.values()]
assert np.allclose(average, average[0], rtol=1e-6, atol=0.3)
assert loss["low variance"].var() < 0.65 * loss["linear"].var()

fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
axes[0].semilogx(steps, bounds, "o-", color="C0", label="discrete bound")
axes[0].axhline(nll, color="C3", ls="--", label="exact NLL")
axes[0].set(xlabel="steps $T$", ylabel="nats", title="Bound on the NLL")
axes[0].legend()
t = np.linspace(0, 1, 200)
for name, g in schedules.items():
    axes[1].plot(t, g(t), label=name)
axes[1].set(xlabel="$t$", ylabel=r"$\gamma(t)$", title="Schedules")
axes[1].legend()
axes[2].bar(list(loss), [v.std() for v in loss.values()], color=["C0", "C1", "C2"])
axes[2].set(ylabel="standard deviation", title="Same loss, different noise")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The continuous loss depends on the endpoints. Lower ``gamma_max`` from 10 to 0 in
# :func:`~generativeaikit.diffusion.linear_gamma`: which of the three terms of the bound
# now grows?
#
# A worked solution is in :doc:`/exercises/diffusion`.
