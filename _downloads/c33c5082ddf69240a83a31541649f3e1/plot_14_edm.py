r"""
Elucidating the design space of diffusion models (2022)
=======================================================

Karras, Aittala, Aila and Laine separated the choices that earlier papers had tangled
together. With :math:`x = y + \sigma n` and a denoiser :math:`D(x, \sigma)` the
probability flow ODE becomes

.. math::

   \frac{dx}{d\sigma} = \frac{x - D(x, \sigma)}{\sigma},

and the design reduces to the noise levels (spaced as :math:`\sigma_i^{1/\rho}` with
:math:`\rho = 7`), the ODE solver (Heun's second-order method), the training noise
distribution (log-normal) and a preconditioning that keeps the network's inputs and
targets at unit variance,
:math:`D = c_{\text{skip}}(\sigma)\,x + c_{\text{out}}(\sigma)\,F_\theta(c_{\text{in}} x,
c_{\text{noise}})`.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df, nn = generativeaikit.diffusion, generativeaikit.neural
a = 2 * np.pi * np.arange(8) / 8
ring = df.GaussianMixture(2 * np.stack([np.cos(a), np.sin(a)], 1), np.ones(8) / 8, 0.2)
data = generativeaikit.datasets.gaussian_mixture(20000, k=8, radius=2.0, scale=0.2, seed=0).x


def exact(x, sigma):
    return ring.denoise(x, 1.0, sigma)


# %%
# Solver and spacing
# ------------------
# With the exact denoiser, the only error is the ODE solver's. Compare each sampler with
# a 500-step reference from the same starting noise. Heun costs two evaluations per step
# but its error falls with the square of the step: at a handful of steps it overshoots
# and loses to Euler, but from about 30 evaluations it wins at equal cost, and the gap
# grows. Karras spacing, dense near :math:`\sigma = 0`, beats uniform spacing.

z = 20.0 * np.random.default_rng(0).standard_normal((1000, 2))
ref = df.edm_sample(exact, z, df.karras_sigmas(500, 0.002, 20.0)).x
uniform = lambda n: np.append(np.linspace(20.0, 0.002, n), 0.0)  # noqa: E731
curves = {"Euler, Karras": [], "Heun, Karras": [], "Heun, uniform": []}
nfes = {k: [] for k in curves}
for n in (4, 8, 16, 32):
    for name, sig, solver in (
        ("Euler, Karras", df.karras_sigmas(2 * n, 0.002, 20.0), "euler"),
        ("Heun, Karras", df.karras_sigmas(n, 0.002, 20.0), "heun"),
        ("Heun, uniform", uniform(n), "heun"),
    ):
        out = df.edm_sample(exact, z, sig, solver=solver)
        curves[name].append(np.abs(out.x - ref).mean())
        nfes[name].append(out.nfe)
for k in curves:
    print(f"{k:>14}: NFE {nfes[k]}, error {np.round(curves[k], 4)}")
assert np.all(np.array(curves["Heun, Karras"][2:]) < np.array(curves["Euler, Karras"][2:]))
assert np.all(np.array(curves["Heun, Karras"]) < np.array(curves["Heun, uniform"]))

# %%
# A preconditioned network
# ------------------------
# Train :math:`F_\theta` with the EDM loss: log-normal :math:`\sigma`, the weighted
# denoising target and the preconditioning above. 18 Heun steps (35 evaluations)
# reproduce the ring.

net = df.ScoreMLP(2, 128, depth=3, rng=0)
noise = np.random.default_rng(1)
res = nn.train(
    net,
    lambda r: data[r.integers(0, len(data), 256)],
    lambda model, batch: df.edm_loss(model, batch, noise),
    nn.Adam(net.parameters(), lr=5e-3),
    2000,
    seed=0,
    log_every=100,
    schedule=lambda k: nn.cosine(k, 5e-3, 2000),
)
learned = df.edm_sample(df.edm_denoiser(net), z, df.karras_sigmas(18, 0.002, 20.0))
print(
    f"loss {res.log_losses[0]:.3f} -> {res.log_losses[-1]:.3f}; {learned.nfe} NFE, "
    f"MMD {df.mmd(learned.x, data[:2000]):.4f}"
)
assert learned.nfe == 35 and df.mmd(learned.x, data[:2000]) < 0.01

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for k in curves:
    plots.plot_curve(np.array(curves[k]), axes[0], x=np.array(nfes[k]), label=k, logy=True)
axes[0].set_xscale("log")
axes[0].set_xlabel("network evaluations")
axes[0].set_title("error vs 500-step reference")
axes[1].semilogy(df.karras_sigmas(18, 0.002, 20.0)[:-1], "o-", label="Karras")
axes[1].semilogy(uniform(18)[:-1], "s-", label="uniform")
axes[1].set_title("noise levels")
axes[1].legend()
plots.plot_points(learned.x, axes[2], reference=ring.means, title="learned, 35 NFE")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The paper's :math:`\rho = 7` was chosen by search. With the exact denoiser and 8 Heun
# steps, sweep :math:`\rho` from 1 to 15. Where is the error lowest?
#
# A worked solution is in :doc:`/exercises/diffusion`.
