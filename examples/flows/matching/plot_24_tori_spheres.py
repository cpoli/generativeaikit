r"""
Flows on tori and spheres (2020)
================================

Angles and directions have no edge, but a flow on :math:`\mathbb{R}^d` gives them one. Rezende
and co-authors built flows from maps of the circle onto itself, such as the Möbius map

.. math:: h_w(z) = \frac{1 - |w|^2}{|z - w|^2}\,(z - w) - w, \qquad |z| = 1, \quad |w| < 1,

and coupled several circles into a torus, as in :class:`~generativeaikit.flows.TorusFlow`.
Mathieu and Nickel, in the same year, used ODEs on the manifold. Chen and Lipman (2023) then
trained such ODEs without solving them, by regressing on the velocities of geodesics:
:func:`~generativeaikit.flows.fit_sphere_matching` does it on the sphere.
"""

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import flows

# %%
# Two angles, with and without a seam
# -----------------------------------
# One of the two clusters lies across :math:`\pm\pi`. The same budget goes to a torus flow and
# to a RealNVP that treats the angles as real numbers. The torus flow's density has total mass
# one on the torus; the other one loses what it places beyond the seam.


def draw_angles(n, seed):
    gen = np.random.default_rng(seed)
    first = gen.integers(0, 2, size=n) == 0
    a = np.where(first, np.pi, 0.0) + 0.5 * gen.normal(size=n)
    b = a + np.where(first, np.pi, 1.5) + 0.3 * gen.normal(size=n)
    return (np.stack([a, b], axis=1) + np.pi) % (2 * np.pi) - np.pi


train, test = draw_angles(3000, 0), draw_angles(2000, 1)
torus = flows.TorusFlow(2, layers=6, rng=0)
flows.fit_torus(torus, train, steps=800)
flat = flows.FlowSequence(flows.coupling_stack(2, 6, hidden=[32, 32], seed=0))
flows.fit_flow(flat, train, steps=800, lr=5e-3)
log_prob = {
    "torus flow": lambda x: torus.log_prob(x).data,
    "flat flow": lambda x: flows.log_prob(flat, x).data,
}
n = 200
axis = (np.arange(n) + 0.5) * 2 * np.pi / n - np.pi
cells = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
mass, nll = {}, {}
for name, f in log_prob.items():
    mass[name] = np.exp(f(cells)).sum() * (2 * np.pi / n) ** 2
    nll[name] = -f(test).mean()
    print(f"{name}: mass on the torus {mass[name]:.3f}, held-out NLL {nll[name]:.2f}")
assert np.isclose(mass["torus flow"], 1, atol=0.005) and mass["flat flow"] < 0.97
assert nll["torus flow"] < nll["flat flow"] - 0.1

# %%
# Flow matching on the sphere
# ---------------------------
# Uniform points are carried to four clusters of directions. The density uses the exact
# divergence of the field on the sphere and again integrates to one.
centres = np.array([[1, 0, 0], [0, 1, 0], [0, 0, -1], [-1, -1, 1]], dtype=float)
centres /= np.linalg.norm(centres, axis=1, keepdims=True)


def draw_directions(n, seed):
    gen = np.random.default_rng(seed)
    x = gen.choice(centres, size=n) + 0.25 * gen.normal(size=(n, 3))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


field = flows.SphereField(rng=0)
flows.fit_sphere_matching(field, draw_directions(3000, 0), steps=1500)
height = (np.arange(120) + 0.5) / 60 - 1
longitude = (np.arange(60) + 0.5) * np.pi / 30 - np.pi
H, L = np.meshgrid(height, longitude)
ring = np.sqrt(1 - H**2)
sphere = np.stack([ring * np.cos(L), ring * np.sin(L), H], axis=-1)
density = np.exp(flows.sphere_log_prob(field, sphere.reshape(-1, 3), steps=10))
sphere_mass = 4 * np.pi * density.mean()
sphere_nll = -flows.sphere_log_prob(field, draw_directions(1000, 1), steps=10).mean()
print(f"sphere: mass {sphere_mass:.3f}, NLL {sphere_nll:.2f} (uniform {np.log(4 * np.pi):.2f})")
assert np.isclose(sphere_mass, 1, atol=0.01) and sphere_nll < np.log(4 * np.pi) - 0.7

# %%
# The pictures
# ------------
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, (name, f) in zip(axes, log_prob.items(), strict=False):
    ax.pcolormesh(axis, axis, np.exp(f(cells)).reshape(n, n), cmap="magma")
    ax.set(xlabel=r"$\theta_1$", ylabel=r"$\theta_2$", aspect="equal")
    ax.set_title(f"{name.capitalize()}: mass {mass[name]:.2f}")
axes[2].remove()
ax = fig.add_subplot(1, 3, 3, projection="3d", computed_zorder=False)
samples = flows.integrate_sphere(field, flows.uniform_sphere(1500, seed=2))
u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 40), np.linspace(0, np.pi, 20))
ax.plot_surface(
    0.97 * np.cos(u) * np.sin(v), 0.97 * np.sin(u) * np.sin(v), 0.97 * np.cos(v), color="0.9"
)
view = np.array([np.cos(0.3) * np.cos(0.8), np.cos(0.3) * np.sin(0.8), np.sin(0.3)])
front = samples[samples @ view > 0]
ax.scatter(*front.T, s=3, color="C1")
ax.view_init(elev=np.degrees(0.3), azim=np.degrees(0.8))
ax.set(title="Samples on the sphere", aspect="equal")
ax.set_axis_off()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The constant field :math:`(0, 0, 1)`, projected onto the sphere, flows from the south pole to
# the north pole. What is its divergence?
#
# A worked solution is in :doc:`/exercises/flows`.
