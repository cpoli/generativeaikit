r"""
StyleGAN2 (2019)
================

Images from StyleGAN carried blob-shaped artefacts. Tero Karras and co-authors
traced them to instance normalization inside AdaIN: it divides each feature map
by its actual standard deviation, and the generator learned to hide signal
strength from it by painting one strong spike. StyleGAN2 scales the convolution
weights instead, and normalizes by the *expected* standard deviation:

.. math::

   w'_{ijk} = s_i w_{ijk}, \qquad
   w''_{ijk} = \frac{w'_{ijk}}{\sqrt{\sum_{i,k} w'^2_{ijk} + \epsilon}}.

It also regularizes the *path length*, so that equal steps in the latent
:math:`w` change the image equally:

.. math::

   \mathbb{E}_{w, y} \left( \| J_w^\top y \| - a \right)^2, \qquad
   J_w = \frac{\partial g}{\partial w}, \quad y \sim N(0, I).

Show the spike trick, check the demodulation, and minimize the path-length
penalty.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit import neural as nn
from generativeaikit.adversarial.visualizers import plots

# %%
# The spike trick
# ---------------
# Put one value of 300 in a map of unit noise. AdaIN's statistics are dominated
# by it, so everything else shrinks: the generator has found a way to switch a
# map down that the normalization was meant to prevent. Demodulation never
# looks at the activations, so away from the spike nothing changes.

rng = np.random.default_rng(0)
plain = rng.normal(size=(1, 8, 32, 32))
spiked = plain.copy()
spiked[0, 0, 16, 16] = 300.0
weight, style = nn.Tensor(rng.normal(size=(8, 8, 3, 3))), nn.Tensor(np.exp(rng.normal(size=(1, 8))))
far = np.ones((32, 32), dtype=bool)
far[14:19, 14:19] = False


def instance_norm(x):
    return (x - x.mean(axis=(2, 3), keepdims=True)) / x.std(axis=(2, 3), keepdims=True)


spread = {}
for name, x in (("plain", plain), ("spiked", spiked)):
    spread["instance norm", name] = instance_norm(x)[0, 0][far].std()
    demodulated = adv.modulated_conv2d(nn.Tensor(x), weight, style).data
    spread["demodulation", name] = demodulated[0][:, far].std()
for key, value in spread.items():
    print(f"{key[0]:>13}, {key[1]:>6}: standard deviation away from the spike {value:.3f}")
assert spread["instance norm", "spiked"] < 0.2 * spread["instance norm", "plain"]
assert np.isclose(spread["demodulation", "spiked"], spread["demodulation", "plain"], rtol=1e-6)

# %%
# Demodulation keeps the variance at one
# --------------------------------------
# For independent inputs of unit variance, whatever the style.

noise = nn.Tensor(rng.normal(size=(64, 8, 16, 16)))
styles = nn.Tensor(np.exp(rng.normal(size=(64, 8))))
std = {
    on: adv.modulated_conv2d(noise, weight, styles, demodulate=on).data[:, :, 1:-1, 1:-1].std()
    for on in (True, False)
}
print(f"output standard deviation: {std[True]:.3f} with, {std[False]:.1f} without demodulation")
assert abs(std[True] - 1) < 0.05 and std[False] > 5

# %%
# Path-length regularization
# --------------------------
# Minimize the penalty alone on an untrained generator, towards a running mean
# of the lengths as in the paper. The spread of the lengths relative to their
# mean falls. (In the paper the penalty is a small addition to the GAN loss.)

G = adv.StyleGenerator2(4, w_dim=4, size=8, width=8, rng=0)
w = np.random.default_rng(1).normal(size=(256, 4))
start = adv.path_lengths(G.synthesize, w, rng=0)
opt, rng = nn.Adam(G.parameters(), lr=3e-3), np.random.default_rng(0)
mean, penalties = start.mean(), []
for _ in range(400):
    penalty, lengths = adv.path_length_penalty(
        G.synthesize, rng.normal(size=(32, 4)), mean, rng=rng
    )
    mean += 0.01 * (lengths.mean() - mean)
    opt.zero_grad()
    penalty.backward()
    opt.step()
    penalties.append(penalty.item())
end = adv.path_lengths(G.synthesize, w, rng=0)
relative = {"before": start.std() / start.mean(), "after": end.std() / end.mean()}
print({k: round(v, 3) for k, v in relative.items()}, f"mean {start.mean():.3f} -> {end.mean():.3f}")
assert relative["after"] < 0.93 * relative["before"]
assert np.mean(penalties[-50:]) < 0.5 * np.mean(penalties[:50])

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
bars = np.arange(2)
for offset, name in ((-0.2, "plain"), (0.2, "spiked")):
    heights = [spread[kind, name] for kind in ("instance norm", "demodulation")]
    axes[0].bar(bars + offset, heights, width=0.4, label=name)
axes[0].set_xticks(bars, ["instance norm\n(AdaIN)", "demodulation"])
axes[0].set(
    ylabel="standard deviation away from the spike", title="The spike trick", ylim=(0, 1.35)
)
axes[0].legend(loc="upper center", ncols=2)
bins = np.linspace(0, 3.5, 30)
axes[1].hist(start / start.mean(), bins=bins, alpha=0.6, label="before")
axes[1].hist(end / end.mean(), bins=bins, alpha=0.6, label="after")
axes[1].set(xlabel="path length / mean", ylabel="latents", title="Path lengths")
axes[1].legend()
with nn.no_grad():
    shown = G(nn.Tensor(np.random.default_rng(2).normal(size=(16, 4)))).data
plots.plot_image_grid(shown, columns=4, ax=axes[2])
axes[2].set_title("Output of this untrained generator")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# For a linear generator :math:`g(w) = A w` the Jacobian is :math:`A`. Show that the
# mean squared path length is :math:`\|A\|_F^2 / (HW)` (the images :math:`y` are divided
# by :math:`\sqrt{HW}`), and check it with
# :func:`~generativeaikit.adversarial.path_lengths`.
#
# A worked solution is in :doc:`/exercises/adversarial`.
