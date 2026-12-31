r"""
Distribution matching distillation (2023)
=========================================

Earlier distillation made a student follow its teacher's trajectories. DMD asks only that
the *distribution* of its one-step samples be right. The gradient of the KL divergence
between generated and real points, both noised, is a difference of two scores,

.. math:: \nabla_\theta\, \mathrm{KL}(p_\text{fake} \Vert p_\text{real}) = E\!\left[
    w_t\, \alpha_t \left( s_\text{fake}(x_t) - s_\text{real}(x_t) \right)
    \frac{\partial G_\theta(z)}{\partial \theta} \right]

The real score is the teacher. The fake one is a second diffusion model, trained along the
way on whatever the generator currently produces. A regression loss on noise and image
pairs of the teacher is added to keep the generator from dropping modes. It brought
one-step generation close to the quality of the full Stable Diffusion sampler.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df, nn = generativeaikit.diffusion, generativeaikit.neural
a = 2 * np.pi * np.arange(8) / 8
ring = df.GaussianMixture(2 * np.stack([np.cos(a), np.sin(a)], 1), np.ones(8) / 8, 0.2)
data, _ = ring.sample(2000, 0)


def exact(z, t):
    return ring.denoise(z, *map(float, df.cosine_alpha_sigma(t)))


# %%
# Two networks trained in turn
# ----------------------------
# The teacher is the exact denoiser of the ring, and only 16 of its noise and sample pairs
# are kept. The generator first learns to reproduce them. Then each round updates it once,
# with the distribution matching gradient and the regression loss, and the fake model twice.

pair_z = np.random.default_rng(9).standard_normal((16, 2))
pair_x = df.denoiser_sample(exact, pair_z, 32).x
n, once = 256, np.ones(256)


def distill(matching, warmup=800, rounds=800):
    rng = np.random.default_rng(1)
    generator, fake = df.ScoreMLP(2, 128, rng=0), df.ScoreMLP(2, 128, rng=1)
    fake_opt = nn.Adam(fake.parameters(), lr=2e-3)

    def draw():
        return generator(nn.Tensor(rng.standard_normal((n, 2))), once)

    def train_fake(steps):
        for _ in range(steps):
            fake.zero_grad()
            df.x_loss(fake, draw().data, rng).backward()
            fake_opt.step()

    for steps, lr, match in ((warmup, 3e-3, False), (rounds, 1e-3, matching)):
        opt = nn.Adam(generator.parameters(), lr=lr)
        if match:
            train_fake(500)
        for k in range(steps):
            i = rng.integers(0, len(pair_z), n)
            loss = ((generator(nn.Tensor(pair_z[i]), once) - pair_x[i]) ** 2).sum(axis=1).mean()
            if match:
                train_fake(2)
                x = draw()
                gradient = df.dmd_gradient(x.data, exact, df.model_x(fake), rng)
                loss = 0.25 * loss + df.dmd_loss(x, gradient)
            generator.zero_grad()
            loss.backward()
            opt.lr = nn.cosine(k, lr, steps)
            opt.step()
    return generator


# %%
# One step
# --------
# One DDIM step of the teacher lands in the middle of the ring. The two generators also use
# one evaluation, on noise they have not seen. Regression alone, trained for as many steps,
# only knows its 16 pairs and guesses the rest. Distribution matching sees fresh noise all the
# time, which more than halves the distance to the data. It finds the ring and all eight
# modes, but this small generator still leaves points between them, unlike 32 steps of the
# teacher.

z = np.random.default_rng(0).standard_normal((2000, 2))
samples = {"teacher, 1 step": df.denoiser_sample(exact, z, 1).x}
for name, matching in (("16 pairs only", False), ("DMD", True)):
    student = distill(matching)
    with nn.no_grad():
        samples[name] = student(nn.Tensor(z), np.ones(len(z))).data
samples["teacher, 32 steps"] = df.denoiser_sample(exact, z, 32).x
distance = {name: df.mmd(x, data) for name, x in samples.items()}
for name, x in samples.items():
    cover = df.mode_coverage(x, ring)
    print(
        f"{name:17s} MMD {distance[name]:.4f}, on a mode {cover.sum():.0%}, "
        f"rarest mode {cover.min():.1%}"
    )
assert distance["DMD"] < 0.6 * distance["16 pairs only"]
assert distance["16 pairs only"] < 0.05 * distance["teacher, 1 step"]
assert df.mode_coverage(samples["DMD"], ring).min() > 0.04

fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
for ax, (name, x) in zip(axes, samples.items(), strict=True):
    plots.plot_points(x, ax, reference=ring.means, title=name)
    ax.set(xlim=(-3, 3), ylim=(-3, 3))
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The gradient compares two denoisers. What is it, on average, when the fake model equals
# the real one? Check it with :func:`~generativeaikit.diffusion.dmd_gradient`.
#
# A worked solution is in :doc:`/exercises/diffusion`.
