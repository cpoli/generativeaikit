r"""
ControlNet (2023)
=================

How can a large pretrained model follow a new kind of instruction, such as an edge map or a
pose, without forgetting what it knows? ControlNet freezes it, trains a copy of its layers
that also reads the condition :math:`c`, and joins the two with linear layers
:math:`Z` whose weights start at zero:

.. math:: h_{l} = F_l(h_{l-1}; \theta) + Z_l\!\left(\tilde F_l(\tilde h_{l-1}, c; \theta_c)\right),
    \qquad Z_l = 0 \text{ at the start.}

Training therefore begins at the pretrained model exactly, and no noise from untrained
layers ever reaches it. It made spatial control of Stable Diffusion a matter of adding a
file, and hundreds of controls followed.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

df, nn = generativeaikit.diffusion, generativeaikit.neural
a = 2 * np.pi * np.arange(8) / 8
ring = df.GaussianMixture(2 * np.stack([np.cos(a), np.sin(a)], 1), np.ones(8) / 8, 0.2)
s = df.linear_schedule(200, 1e-3, 0.05)
data, _ = ring.sample(20000, 0)
noise = np.random.default_rng(1)

# %%
# The pretrained model
# --------------------
# An unconditional model of the ring, which knows nothing about directions.


def fit(model, batch, loss, steps, lr):
    opt = nn.Adam(model.parameters(), lr=lr)
    nn.train(model, batch, loss, opt, steps, seed=0, schedule=lambda k: nn.cosine(k, lr, steps))


base = df.ScoreMLP(2, 128, depth=3, rng=0)
fit(
    base,
    lambda r: data[r.integers(0, len(data), 256)],
    lambda m, b: df.ddpm_loss(m, b, s, noise),
    2000,
    5e-3,
)
before = {name: value.copy() for name, value in base.state_dict().items()}

# %%
# Adding a control
# ----------------
# The condition is a direction in the plane. Before training, the controlled network gives
# the base's output to the last bit. It then learns from 256 labelled points.

net = df.ControlNet(base, cond_dim=2)
want = np.tile(np.arange(8), 125)
direction = ring.means / 2
z, level = nn.Tensor(noise.standard_normal((1000, 2))), np.full(1000, 0.5)
assert np.array_equal(net(z, level, cond=direction[want]).data, base(z, level).data)

points, labels = ring.sample(256, 5)


def pairs(r):
    i = r.integers(0, len(points), 256)
    return points[i], direction[labels[i]]


def control_loss(m, b):
    return df.ddpm_loss(lambda x, t, y=None: m(x, t, cond=b[1]), b[0], s, noise)


def generate(cond):
    def eps(x, t):
        with nn.no_grad():
            return net(nn.Tensor(x), np.full(len(x), t / s.T), cond=cond).data

    return df.ddpm_sample(eps, (len(want), 2), s, np.random.default_rng(3)).x


def on_target(x):
    d = np.linalg.norm(x - ring.means[want], axis=1)
    return float(np.mean(d < 3 * ring.std))


samples = {"no control": generate(None)}
fit(net, pairs, control_loss, 600, 2e-3)
samples["with control"] = generate(direction[want])
hits = {name: on_target(x) for name, x in samples.items()}
print("samples on the requested mode:", {name: f"{h:.0%}" for name, h in hits.items()})
assert hits["no control"] < 0.2 and hits["with control"] > 0.95

# %%
# The base is untouched, so removing the condition gives back the original model.

assert all(np.array_equal(before[name], value) for name, value in base.state_dict().items())
assert np.array_equal(generate(None), samples["no control"])

fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.2))
for ax, (name, x) in zip(axes, samples.items(), strict=True):
    ax.scatter(*x.T, s=6, c=want, cmap="hsv", vmin=0, vmax=8)
    ax.set(title=f"{name}: {hits[name]:.0%} on target", aspect="equal")
    ax.set(xlim=(-3, 3), ylim=(-3, 3))
fig.suptitle("Colour: requested direction")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# If every joining layer starts at zero, how does training ever start? Find which parameters
# of a new network have a nonzero gradient at the first step.
#
# A worked solution is in :doc:`/exercises/diffusion`.
