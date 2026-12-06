r"""
Progressive distillation (2022)
===============================

Salimans and Ho halved the number of sampling steps again and again. A student,
initialized from its teacher, learns to cover two of the teacher's deterministic DDIM
steps with one of its own. From :math:`(z_t, t)` the teacher takes two steps of size
:math:`1/2N` and lands on :math:`z_{t''}`; the student's target is the clean-data
prediction :math:`\tilde x` for which a single DDIM step lands on the same point,

.. math::

   \tilde x = \frac{z_{t''} - (\sigma_{t''}/\sigma_t)\, z_t}
   {\alpha_{t''} - (\sigma_{t''}/\sigma_t)\, \alpha_t}.

The student then becomes the teacher. Each round halves the steps, down to one.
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


def exact(z, t):
    return ring.denoise(z, *map(float, df.cosine_alpha_sigma(t)))


# %%
# The original teacher
# --------------------
# The first teacher is the exact denoiser of the ring on the cosine schedule
# :math:`\alpha_t = \cos(\pi t/2)`, :math:`\sigma_t = \sin(\pi t/2)`. Deterministic DDIM
# with it is good with 32 steps but collapses towards the ring's centre with one or two.

z = np.random.default_rng(0).standard_normal((2000, 2))
teacher_mmd = {n: df.mmd(df.denoiser_sample(exact, z, n).x, data[:2000]) for n in (1, 2, 4, 32)}
print("exact DDIM MMD by steps:", {k: round(v, 4) for k, v in teacher_mmd.items()})

# %%
# Halving the steps
# -----------------
# Five rounds take a student from 16 steps to 1: 800 training steps for the first, which
# starts from scratch, then 300 for each later one, which starts from its teacher.

student = df.ScoreMLP(2, 128, depth=3, rng=0)
noise = np.random.default_rng(1)
teacher, results = exact, {}
for steps in (16, 8, 4, 2, 1):
    budget, lr = (800, 5e-3) if steps == 16 else (300, 2e-3)
    nn.train(
        student,
        lambda r: data[r.integers(0, len(data), 256)],
        lambda model, batch, tf=teacher, n=steps: df.distillation_loss(model, tf, batch, n, noise),
        nn.Adam(student.parameters(), lr=lr),
        budget,
        seed=steps,
        log_every=100,
        schedule=lambda k, lr=lr, budget=budget: nn.cosine(k, lr, budget),
    )
    results[steps] = df.denoiser_sample(df.model_x(student), z, steps).x
    frozen = df.ScoreMLP(2, 128, depth=3, rng=0)
    frozen.load_state_dict(student.state_dict())
    teacher = df.model_x(frozen)
student_mmd = {n: df.mmd(x, data[:2000]) for n, x in results.items()}
print("distilled MMD by steps: ", {k: round(v, 4) for k, v in student_mmd.items()})
assert student_mmd[1] < teacher_mmd[1] and student_mmd[2] < teacher_mmd[2]
assert student_mmd[1] < 1.5 * student_mmd[16]  # halving keeps the quality

fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
plots.plot_points(
    df.denoiser_sample(exact, z, 1).x, axes[0], reference=ring.means, title="exact DDIM, 1 step"
)
for ax, n in zip(axes[1:], (4, 2, 1), strict=False):
    plots.plot_points(results[n], ax, reference=ring.means, title=f"distilled, {n} step(s)")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Skip the progression: train a one-step student directly against the exact 32-step
# teacher for the same 2000 steps. Is it better or worse than the progressive student?
#
# A worked solution is in :doc:`/exercises/diffusion`.
