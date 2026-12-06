r"""
Denoising diffusion probabilistic models (2020)
===============================================

Ho, Jain and Abbeel made Sohl-Dickstein's model work by changing the parameterization.
The forward process has the closed-form marginal
:math:`x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon`. Instead of
the reverse mean, a network predicts the noise :math:`\varepsilon`, and the weighted
bound reduces to plain regression:

.. math::

   L_\text{simple} = \mathbb E_{t, x_0, \varepsilon}
   \big\|\varepsilon - \varepsilon_\theta(\sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}
   \varepsilon,\ t)\big\|^2 .

The optimum is :math:`\varepsilon^* = -\sqrt{1-\bar\alpha_t}\,\nabla\log p_t`, a scaled
score, which ties DDPM to denoising score matching. Sampling is the ancestral chain
:math:`x_{t-1} = \mu_\theta(x_t, t) + \sigma_t z`.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df, nn = generativeaikit.diffusion, generativeaikit.neural
rng = np.random.default_rng(0)
a = 2 * np.pi * np.arange(8) / 8
ring = df.GaussianMixture(2 * np.stack([np.cos(a), np.sin(a)], 1), np.ones(8) / 8, 0.2)
data = generativeaikit.datasets.gaussian_mixture(20000, k=8, radius=2.0, scale=0.2, seed=0).x

# %%
# Training the noise predictor
# ----------------------------
# A 69k-parameter ``ScoreMLP`` takes :math:`(x_t, t/T)`. It trains for 2000 Adam steps on
# :math:`L_\text{simple}` with a 200-step linear schedule.

s = df.linear_schedule(200, 1e-3, 0.05)
net = df.ScoreMLP(2, 128, depth=3, rng=0)
noise = np.random.default_rng(1)
res = nn.train(
    net,
    lambda r: data[r.integers(0, len(data), 256)],
    lambda model, batch: df.ddpm_loss(model, batch, s, noise),
    nn.Adam(net.parameters(), lr=5e-3),
    2000,
    seed=0,
    log_every=100,
    schedule=lambda k: nn.cosine(k, 5e-3, 2000),
)
print(
    f"{net.num_parameters()} parameters, loss {res.log_losses[0]:.3f} -> {res.log_losses[-1]:.3f}"
)

# %%
# Against the exact predictor
# ---------------------------
# The ring's :math:`\varepsilon^*` is known, so the learned predictor can be compared
# with it at every step. The error is largest at small :math:`t`, where the noised density
# is sharpest.

eps_net, eps_star = df.model_eps(net, s.T), df.mixture_eps(ring, s)
ts = np.arange(1, s.T + 1, 10)
errs = []
for t in ts:
    x0 = ring.sample(1000, int(t))[0]
    xt = np.sqrt(s.alpha_bars[t]) * x0 + np.sqrt(1 - s.alpha_bars[t]) * rng.standard_normal(
        x0.shape
    )
    errs.append(np.mean((eps_net(xt, int(t)) - eps_star(xt, int(t))) ** 2))
print(f"mean squared error against eps*: t=1 {errs[0]:.3f}, t=T {errs[-1]:.4f}")
assert errs[0] > errs[-1]

# %%
# Sampling
# --------
# Run the 200-step ancestral sampler with the learned and the exact predictors from the
# same noise.

learned = df.ddpm_sample(eps_net, (2000, 2), s, np.random.default_rng(2), save_every=20)
exact = df.ddpm_sample(eps_star, (2000, 2), s, np.random.default_rng(2))
cover = df.mode_coverage(learned.x, ring)
print(f"learned: mode weights {cover.round(3)}, MMD {df.mmd(learned.x, data[:2000]):.4f}")
print(f"exact:   MMD {df.mmd(exact.x, data[:2000]):.4f}")
assert np.all(np.abs(cover - 1 / 8) < 0.04) and df.mmd(learned.x, data[:2000]) < 0.01

fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
plots.plot_schedule({"linear": s, "cosine": df.cosine_schedule(200)}, axes[0])
plots.plot_curve(np.array(errs), axes[1], x=ts, logy=True)
axes[1].set_xlabel("t")
axes[1].set_title(r"$\|\varepsilon_\theta - \varepsilon^*\|^2$")
plots.plot_trajectories(learned.path, axes[2], max_paths=40)
axes[2].set_title("ancestral paths")
plots.plot_points(learned.x, axes[3], reference=data[:2000], title="DDPM samples")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# DDPM clips the predicted :math:`x_0` to the data range during sampling. Sample with
# ``clip=1.0`` instead of no clipping. What happens to the ring of radius 2, and why?
#
# A worked solution is in :doc:`/exercises/diffusion`.
