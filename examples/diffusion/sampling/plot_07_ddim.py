r"""
Denoising diffusion implicit models (2020)
==========================================

Song, Meng and Ermon noticed that DDPM's training loss only depends on the marginals
:math:`q(x_t\mid x_0)`, so any process with those marginals can reuse the same network.
They built a family of non-Markovian processes indexed by :math:`\eta`:

.. math::

   x_{t-1} = \sqrt{\bar\alpha_{t-1}}\,\hat x_0
   + \sqrt{1 - \bar\alpha_{t-1} - \sigma_t^2}\;\varepsilon_\theta(x_t, t) + \sigma_t z,
   \qquad \sigma_t = \eta\,\sqrt{\tilde\beta_t}.

:math:`\eta = 1` is DDPM. At :math:`\eta = 0` the sampler is deterministic, a
discretization of an ODE, so it tolerates large steps. It can also be run backwards to
*invert* a data point into the noise that generates it.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df = generativeaikit.diffusion
rng = np.random.default_rng(0)
a = 2 * np.pi * np.arange(8) / 8
ring = df.GaussianMixture(2 * np.stack([np.cos(a), np.sin(a)], 1), np.ones(8) / 8, 0.2)
data = ring.sample(2000, 0)[0]
base = df.linear_schedule(1000)
eps = df.mixture_eps(ring, base)

# %%
# Fewer steps
# -----------
# Respace the 1000-step schedule to :math:`S` steps. With the exact predictor both
# samplers reach the data with about 10 steps: the network trained for 1000 steps is
# reused unchanged. (With a learned predictor, DDIM's deterministic path is usually the
# more robust of the two at few steps.) What DDIM adds is a deterministic map.

steps = [5, 10, 20, 50, 100]
mmd = {"DDIM": [], "DDPM": []}
for S in steps:
    sub = df.respace(base, S)
    z = rng.standard_normal((2000, 2))
    mmd["DDIM"].append(df.mmd(df.ddim_sample(eps, z, sub).x, data))
    mmd["DDPM"].append(df.mmd(df.ddpm_sample(eps, (2000, 2), sub, rng, x_T=z).x, data))
for k, v in mmd.items():
    print(f"{k} MMD by steps {np.round(v, 4)}")
assert max(mmd["DDIM"][1], mmd["DDPM"][1]) < 0.01 < mmd["DDIM"][0]

# %%
# Inversion round-trips
# ---------------------
# Running the deterministic update forwards maps data to latents that look standard
# normal; sampling from those latents gives the data back. The round-trip error is first
# order in the step size, so it halves when the steps double.

errors = []
for S in (25, 50, 100, 200):
    sub = df.respace(base, S)
    inv = df.ddim_invert(eps, data[:500], sub)
    back = df.ddim_sample(eps, inv.x, sub)
    errors.append(np.abs(back.x - data[:500]).mean())
print("round-trip error by steps", np.round(errors, 4))
print(f"latent mean {inv.x.mean():.3f}, std {inv.x.std():.3f}")
assert np.all(np.diff(errors) < 0) and errors[-1] < 0.5 * errors[-2] + 1e-3
assert abs(inv.x.std() - 1) < 0.1

# %%
# Interpolating to DDPM
# ---------------------
# :math:`\eta` between 0 and 1 trades determinism for noise. From one latent, the
# :math:`\eta = 0` sample is a single point, and :math:`\eta = 1` spreads out like DDPM.

sub = df.respace(base, 50)
z = np.tile(inv.x[:1], (300, 1))
spread = {}
for eta in (0.0, 0.5, 1.0):
    out = df.ddim_sample(eps, z, sub, eta=eta, rng=np.random.default_rng(1))
    spread[eta] = out.x.std(0).mean()
print("spread from one latent by eta:", {k: round(v, 3) for k, v in spread.items()})
assert spread[0.0] < 1e-12 < spread[0.5] < spread[1.0]

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for k, v in mmd.items():
    plots.plot_curve(np.array(v), axes[0], x=np.array(steps), label=k, logy=True)
axes[0].set_xscale("log")
axes[0].set_xlabel("sampling steps")
axes[0].set_title("MMD to the data")
plots.plot_trajectories(inv.path, axes[1], max_paths=40)
axes[1].set_title("DDIM inversion: data to noise")
plots.plot_curve(np.array(errors), axes[2], x=np.array([25, 50, 100, 200]), logy=True)
axes[2].set_xscale("log")
axes[2].set_xlabel("steps")
axes[2].set_title("round-trip error")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# DDIM inversion lets you interpolate between data points through their latents. Invert
# two points from different modes, and sample from spherical interpolations of the two
# latents. Do the intermediate samples land on the ring?
#
# A worked solution is in :doc:`/exercises/diffusion`.
