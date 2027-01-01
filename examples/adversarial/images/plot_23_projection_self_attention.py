r"""
Hinge loss, projection discriminator and self-attention GAN (2018)
==================================================================

Three parts of the large conditional GANs that followed. Lim and Ye's
*Geometric GAN* trains with the hinge loss of support vector machines,

.. math::

   L_D = \mathbb{E}_{p_d}[\max(0, 1 - D(x))] + \mathbb{E}_{p_g}[\max(0, 1 + D(x))],
   \qquad L_G = -\mathbb{E}_{p_g}[D(x)].

Miyato and Koyama's *projection discriminator* lets the label in through an
inner product, :math:`f(x, y) = v_y^\top \phi(x) + \psi(\phi(x))`. And the
*self-attention GAN* of Zhang, Goodfellow, Metaxas and Odena lets every
position of an image look at every other one,

.. math::

   o_i = \sum_j \mathrm{softmax}_j(q_i^\top k_j) \, v_j, \qquad y_i = \gamma o_i + x_i,

where :math:`\gamma` starts at 0.

Derive the projection form for Gaussian classes, then build a task that a
convolution with a small window cannot solve and attention can.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit import neural as nn

# %%
# Why an inner product with the label
# -----------------------------------
# Let the real classes be unit Gaussians with means :math:`\mu_y` and the
# generated ones with means :math:`\nu_y`. The optimal logit is
# :math:`\log p(x | y) - \log q(x | y)`, which is linear in :math:`x`:
# :math:`(\mu_y - \nu_y)^\top x - (|\mu_y|^2 - |\nu_y|^2)/2`. So
# :math:`\phi(x) = (x, 1)` with one vector per class is already optimal.

rng = np.random.default_rng(0)
mu, nu = rng.normal(size=(3, 2)), rng.normal(size=(3, 2))
points, labels = rng.normal(size=(500, 2)), rng.integers(3, size=500)
log_ratio = 0.5 * np.sum((points - nu[labels]) ** 2 - (points - mu[labels]) ** 2, axis=1)
phi = np.column_stack([points, np.ones(500)])
v = np.column_stack([mu - nu, (np.sum(nu**2, axis=1) - np.sum(mu**2, axis=1)) / 2])
projection = np.sum(v[labels] * phi, axis=1)
print("largest difference", np.abs(projection - log_ratio).max())
assert np.allclose(projection, log_ratio, rtol=1e-6, atol=1e-12)

# %%
# A long-range task
# -----------------
# Each 8x8 image has a patch in two opposite corners. In "real" images the two
# have the same sign, in "fake" ones opposite signs. Every small window looks
# alike in both, so the discriminator must compare the corners.


def images(rng, n, same):
    first = rng.choice([-1.0, 1.0], n)
    second = first if same else -first
    x = 0.1 * rng.normal(size=(n, 1, 8, 8))
    x[:, 0, :2, :2] += first[:, None, None]
    x[:, 0, 6:, 6:] += second[:, None, None]
    return x


class Discriminator(nn.Module):
    """A 3x3 convolution, optional attention, and an average over positions."""

    def __init__(self, attend, rng):
        super().__init__()
        gen = np.random.default_rng(rng)
        self.first = nn.Conv2d(1, 8, 3, padding=1, rng=gen)
        self.attend = adv.SelfAttention2d(8, 4, rng=gen) if attend else None
        self.mix = nn.Conv2d(8, 8, 1, rng=gen)
        self.out = nn.Linear(8, 1, rng=gen)

    def hidden(self, x):
        return adv.leaky_relu(self.first(x))

    def forward(self, x):
        h = self.hidden(x)
        if self.attend is not None:
            h = self.attend(h)
        return self.out(adv.leaky_relu(self.mix(h)).mean(axis=(2, 3))).reshape(-1)


# %%
# Train both with the hinge loss. The average over positions hides where
# anything was, so without attention the discriminator does no better than chance.

accuracy = {}
for attend in (False, True):
    D, rng = Discriminator(attend, 0), np.random.default_rng(0)
    opt = nn.Adam(D.parameters(), lr=1e-2)
    for _ in range(600):
        real, fake = images(rng, 32, same=True), images(rng, 32, same=False)
        loss = adv.discriminator_loss(D(nn.Tensor(real)), D(nn.Tensor(fake)), "hinge")
        opt.zero_grad()
        loss.backward()
        opt.step()
    with nn.no_grad():
        hits = np.mean(D(nn.Tensor(images(rng, 1000, True))).data > 0)
        rejections = np.mean(D(nn.Tensor(images(rng, 1000, False))).data < 0)
    accuracy[attend] = (hits + rejections) / 2
    print(f"attention {attend}: accuracy {accuracy[attend]:.3f}")
assert accuracy[False] < 0.6 and accuracy[True] > 0.95
print(f"gamma grew from 0 to {D.attend.gamma.data[0]:.2f}")

# %%
# What a corner looks at
# ----------------------
# Average the attention of the top-left pixel over images where its patch is
# negative. The two maps differ in how much weight lands on the opposite corner,
# and that difference is what the rest of the network reads. Which sign does
# the looking is an accident of the training run.


def corner_map(same):
    x = images(np.random.default_rng(3), 200, same)
    x = x[x[:, 0, :2, :2].mean(axis=(1, 2)) < 0]
    with nn.no_grad():
        weights = D.attend.attention(D.hidden(nn.Tensor(x))).data
    assert np.allclose(weights.sum(axis=-1), 1)
    return weights[:, 0].mean(axis=0).reshape(8, 8)


maps = {"real: same sign": corner_map(True), "fake: opposite sign": corner_map(False)}
for name, view in maps.items():
    print(f"{name:>19}: weight on the opposite corner {view[6:, 6:].sum():.2f}")

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
shown = images(np.random.default_rng(2), 1, same=False)
axes[0].imshow(shown[0, 0], cmap="RdBu", vmin=-1.2, vmax=1.2)
axes[0].set(title="A fake image")
for ax, (name, view) in zip(axes[1:3], maps.items(), strict=True):
    ax.imshow(view, cmap="magma", vmin=0)
    ax.plot(0, 0, "c+", ms=14, mew=2)
    ax.set(title=f"Attention of +, {name}")
axes[3].bar(["convolution", "with attention"], [accuracy[False], accuracy[True]])
axes[3].axhline(0.5, color="0.4", ls="--")
axes[3].set(ylim=(0, 1.05), ylabel="accuracy", title="Comparing distant corners")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The hinge loss can be minimized separately at each :math:`x`. Show that the best
# :math:`D` is the sign of :math:`p_d - p_g` and that its loss is
# :math:`2 (1 - \mathrm{TV}(p_d, p_g))`, with TV the total variation distance.
# Check both on two Gaussians.
#
# A worked solution is in :doc:`/exercises/adversarial`.
