r"""
Progressive growing of GANs (2017)
==================================

Tero Karras, Timo Aila, Samuli Laine and Jaakko Lehtinen trained GANs from
4x4 upwards, adding a block to both networks whenever the current resolution
was learned. A new block is *faded in*: during the transition the output
mixes the upsampled old image with the new block's image,

.. math::

   x_{\text{out}} = (1 - \alpha) \, \mathrm{up}\big(\mathrm{toRGB}_{\text{old}}(h)\big)
   + \alpha \, \mathrm{toRGB}_{\text{new}}\big(\mathrm{block}(\mathrm{up}(h))\big),
   \qquad \alpha: 0 \to 1,

so the networks never face an untrained layer at full weight. The coarse
layout is settled at low resolution, where the game is easy, and later
blocks only add detail. The paper also adds a *minibatch standard deviation*
channel to the discriminator so that it can see a lack of variety.

Check the fade-in and the schedule, then grow a generator of digits from 4x4
to 8x8.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit.adversarial.visualizers import plots

# %%
# Fade-in and minibatch standard deviation
# ----------------------------------------
# Independent checks in NumPy: :math:`\alpha = 0` is nearest-neighbour
# upsampling of the old image, and the extra channel is the mean over
# positions and channels of the per-pixel standard deviation over the batch.

rng = np.random.default_rng(0)
low, high = rng.random((2, 1, 4, 4)), rng.random((2, 1, 8, 8))
up = low.repeat(2, axis=2).repeat(2, axis=3)
for alpha in (0.0, 0.25, 1.0):
    mixed = adv.fade_in(nn.Tensor(low), nn.Tensor(high), alpha).data
    assert np.allclose(mixed, (1 - alpha) * up + alpha * high)
h = rng.normal(size=(6, 2, 4, 4))
assert np.allclose(adv.minibatch_stddev(nn.Tensor(h)).data[:, 2], h.std(axis=0).mean(), atol=1e-6)

# %%
# Growing 4x4 to 8x8
# ------------------
# Three phases of 250 steps: stable at 4x4 (on downsampled digits), fade in
# the 8x8 block, then stable at 8x8.

data = datasets.digits(1024, 8, seed=0)
X = data.images[:, None]
run = adv.train_progressive(X, 8, levels=2, steps_per_phase=250, batch=32, width=16, seed=0)
assert run.resolution.tolist() == [4] * 250 + [8] * 500
assert np.allclose(run.alpha[250:500], np.arange(1, 251) / 250)
assert np.all(run.alpha[:250] == 1) and np.all(run.alpha[500:] == 1)


def nearest(samples: np.ndarray, real: np.ndarray) -> float:
    a, b = samples.reshape(len(samples), -1), real.reshape(len(real), -1)
    return float(np.linalg.norm(a[:, None] - b[None], axis=-1).min(axis=1).mean())


X4 = X.reshape(-1, 1, 4, 2, 4, 2).mean(axis=(3, 5))
for side, samples, real in ((4, run.samples[0], X4), (8, run.samples[1], X)):
    noise = np.random.default_rng(1).random(samples.shape)
    ours, ref = nearest(samples, real), nearest(noise, real)
    print(f"{side}x{side}: nearest real at {ours:.2f} (uniform noise {ref:.2f})")
    assert ours < 0.6 * ref

# %%
# At this budget the 8x8 samples are further from real digits than the
# DCGAN ones trained for 1000 steps at 8x8; growing pays off at high
# resolution, where training from scratch is slow and unstable.
#
# The 8x8 samples keep the layout of the 4x4 ones drawn from the same latents:
# the new block refines what the old one had settled.

coarse = run.samples[0].repeat(2, axis=2).repeat(2, axis=3)
pooled = run.samples[1].reshape(-1, 1, 4, 2, 4, 2).mean(axis=(3, 5))
corr = np.corrcoef(pooled.ravel(), run.samples[0].ravel())[0, 1]
print(f"correlation of pooled 8x8 samples with the 4x4 samples: {corr:.2f}")

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
plots.plot_image_grid(coarse, columns=4, ax=axes[0])
axes[0].set_title("4x4 phase (upsampled)")
plots.plot_image_grid(run.samples[1], columns=4, ax=axes[1])
axes[1].set_title("8x8 phase, same latents")
axes[2].plot(run.alpha, label=r"fade-in $\alpha$")
axes[2].plot(run.resolution / 8, label="resolution / 8")
axes[2].set(xlabel="step", ylim=(0, 1.1))
axes[2].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Train for the same 750 steps directly at 8x8 (``levels=2`` with the 4x4
# and fade-in phases shortened to 1 step each is close to that). Compare the
# nearest-real distance with the progressive run.
#
# A worked solution is in :doc:`/exercises/adversarial`.
