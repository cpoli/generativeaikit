r"""
Augmentation for small datasets: DiffAugment and ADA (2020)
===========================================================

With few images the discriminator memorizes them. In 2020 two groups found the
same remedy: augment *everything* the discriminator sees, real and generated,
in both players' steps, and let the generator's gradient pass through the
augmentation :math:`T`,

.. math::

   L_D = \mathbb{E}_{p_d}[f_D(-D(T(x)))] + \mathbb{E}_z[f_D(D(T(G(z))))], \qquad
   L_G = \mathbb{E}_z[f_G(-D(T(G(z))))].

Shengyu Zhao and co-authors (DiffAugment) fix the augmentation; Tero Karras and
co-authors (ADA) adapt its probability :math:`p` to the overfitting.

Measure the memorization with 24 images, see when an augmentation can leak into
the samples, and watch ADA set its probability.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit.adversarial.visualizers import plots

# %%
# A discriminator with 24 images
# ------------------------------
# Train the discriminator alone against fixed fakes: digits with 8% of their
# pixels flipped. Then ask it about 500 real digits it has not seen. Without
# augmentation it recognizes its 24 images but rejects many new ones; shifts
# by one pixel are enough to fix this.

policies = {"none": (), "translation": ("translation",), "+ cutout": ("translation", "cutout")}
unseen_accuracy = {name: [] for name in policies}
for seed in range(3):
    digits = datasets.digits(1200, size=8, seed=seed).images[:, None] * 2.0 - 1.0
    rng = np.random.default_rng(seed)
    flawed = np.where(rng.random(digits[600:].shape) < 0.08, -digits[600:], digits[600:])
    train, unseen, fakes = digits[:24], digits[100:600], flawed[:300]
    for name, policy in policies.items():
        D, rng = adv.ConvDiscriminator(size=8, rng=seed), np.random.default_rng(seed)
        opt = nn.Adam(D.parameters(), lr=2e-3)
        for _ in range(600):
            real = nn.Tensor(train[rng.integers(24, size=24)])
            fake = nn.Tensor(fakes[rng.integers(300, size=24)])
            loss = adv.discriminator_loss(
                D(adv.diff_augment(real, rng, policy)), D(adv.diff_augment(fake, rng, policy))
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        with nn.no_grad():
            unseen_accuracy[name].append(np.mean(D(nn.Tensor(unseen)).data > 0))
            assert np.mean(D(nn.Tensor(train)).data > 0) > 0.9
for name, values in unseen_accuracy.items():
    print(f"{name:>11}: unseen real digits called real {np.round(values, 2)}")
assert max(unseen_accuracy["none"]) < 0.8
assert min(unseen_accuracy["translation"]) > 0.85

# %%
# When does an augmentation leak?
# -------------------------------
# Turn each image by a random multiple of 90 degrees with probability
# :math:`p`. The distribution of orientations is multiplied by a matrix with
# eigenvalues 1 and :math:`1 - p`. It can be inverted for every
# :math:`p < 1`, so matching the augmented distributions still matches the
# originals. At :math:`p = 1` the orientation is lost.

strengths = np.linspace(0, 1, 11)
smallest = [np.linalg.eigvalsh(adv.rotation_mixing(p)).min() for p in strengths]
assert np.allclose(smallest, 1 - strengths, rtol=1e-6, atol=1e-12)
print("smallest eigenvalue at p = 0.8:", round(smallest[8], 3))

# %%
# ADA in a GAN
# ------------
# ADA measures overfitting by :math:`r_t = \mathbb{E}[\mathrm{sign} D]` on the real
# images and raises :math:`p` while :math:`r_t` is above 0.6. Here it controls a
# short GAN run on the same number of images. At this size and length the
# samples are not visibly better for it; the point is the controller.

train = datasets.digits(24, size=8, seed=0).images[:, None].astype(float)
G, D = adv.ConvGenerator(8, size=8, rng=0), adv.ConvDiscriminator(size=8, rng=1)
ada = adv.AdaptiveAugment(("translation", "cutout"), rate=0.01)
run = adv.train_gan(
    G,
    D,
    lambda rng, n: train[rng.integers(24, size=n)],
    8,
    steps=400,
    batch=32,
    augment=ada,
    seed=0,
)
p, r = np.array(ada.p_history), np.array(ada.r_history)
print(f"p rose to {p.max():.2f}; r ended at {r[-1]:.2f}")
moves = np.diff(p)
inside = (p[1:] > 0) & (p[1:] < 0.85)
assert np.allclose(moves[inside], 0.01 * np.sign(r[1:] - 0.6)[inside], atol=1e-9)
assert p.max() > 0.05

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for i, values in enumerate(unseen_accuracy.values()):
    axes[0].bar(i, np.mean(values), color=f"C{i}", alpha=0.7)
    axes[0].plot([i] * len(values), values, "k.")
axes[0].set_xticks(range(3), policies)
axes[0].set(ylim=(0, 1.05), ylabel="unseen digits called real", title="24 training images")
example = nn.Tensor(np.repeat(train[:4], 4, axis=0))
shown = adv.diff_augment(example, np.random.default_rng(0), ("translation", "cutout"))
plots.plot_image_grid(shown.data, columns=4, ax=axes[1])
axes[1].set_title("Translation and cutout, 4 digits")
axes[2].plot(p, label="p")
axes[2].plot(r, label=r"$r_t$", alpha=0.7)
axes[2].axhline(0.6, color="0.5", ls="--", label="target")
axes[2].set(xlabel="step", title="ADA's controller")
axes[2].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Images are upright 70% of the time and upside down 30%. Turn them at random
# with :math:`p = 0.5` and recover the original frequencies from 20000 augmented
# images. How much does the inversion amplify the sampling noise, and what
# happens as :math:`p \to 1`?
#
# A worked solution is in :doc:`/exercises/adversarial`.
