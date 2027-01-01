r"""
Identity and orthogonal recurrent weights (2015)
================================================

Gates are one cure for the vanishing gradient. Another is to choose the recurrent matrix
so that there is nothing to cure. An orthogonal or unitary :math:`W_h` keeps the length of
every vector, however often it is applied:

.. math::

   \lVert v\, W_h^{\,k} \rVert = \lVert v \rVert
   \quad\text{for all } k \qquad\text{if}\qquad W_h W_h^{*} = I .

Quoc Le, Navdeep Jaitly and Geoffrey Hinton started a ReLU network at the simplest such
matrix, the identity (the IRNN). Martin Arjovsky, Amar Shah and Yoshua Bengio kept the
matrix unitary during training (the uRNN), building it from rotations, reflections and
Fourier transforms with only :math:`7n` parameters.

Follow a gradient through 300 steps, then train on the adding problem.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit import neural as nn
from generativeaikit.neural.systems.history import orthogonal
from generativeaikit.recurrent.utils.tasks import adding_problem
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent
rng = np.random.default_rng(0)

# %%
# Products of the recurrent matrix
# --------------------------------
# A Gaussian matrix scaled to spectral radius 0.95 loses the gradient, and at 1.05 it
# explodes. The orthogonal one does neither.

n, STEPS = 64, 300
gaussian = rng.normal(size=(n, n))
gaussian /= np.max(np.abs(np.linalg.eigvals(gaussian)))
matrices = {
    "Gaussian, radius 0.95": 0.95 * gaussian,
    "Gaussian, radius 1.05": 1.05 * gaussian,
    "orthogonal": orthogonal((n, n), rng),
}
flows = {name: rc.jacobian_norms(W, np.zeros((STEPS, n))) for name, W in matrices.items()}
print("norm after 300 steps:", {name: f"{flow.norms[-1]:.1e}" for name, flow in flows.items()})
assert np.allclose(flows["orthogonal"].norms, flows["orthogonal"].norms[0], rtol=1e-6)
assert flows["Gaussian, radius 0.95"].norms[-1] < 1e-4
assert flows["Gaussian, radius 1.05"].norms[-1] > 1e4

# %%
# A unitary matrix from 7n numbers
# --------------------------------
# All its eigenvalues lie on the unit circle, so the state keeps its length.

U = rc.unitary_matrix(n, seed=0)
v = rng.normal(size=n) + 0j
assert np.allclose(U @ U.conj().T, np.eye(n), atol=1e-10)
assert np.isclose(
    np.linalg.norm(v @ np.linalg.matrix_power(U, STEPS)), np.linalg.norm(v), rtol=1e-6
)
print(f"{7 * n} parameters in place of {n * n}")

# %%
# The adding problem
# ------------------
# Add two marked numbers among 60. Always answering 1 has a mean squared error of 1/6.
# The identity network gets well below it, while a tanh network started at Gaussian
# weights stays there. The ReLU deserves part of the credit: at this length a ReLU
# network with Gaussian weights learns the task too.

LENGTH, HIDDEN = 60, 32


def train(cell, steps=900):
    model = rc.CellNet(cell, n_out=1, seed=0)
    opt = nn.Adam(model.parameters(), lr=0.001)
    losses = []
    for step in range(steps):
        x, y = adding_problem(32, LENGTH, seed=step)
        error = model(x)[:, -1, 0] - nn.Tensor(y)
        loss = (error * error).mean()
        opt.zero_grad()
        loss.backward()
        nn.clip_grad_norm(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    return np.array(losses)


runs = {
    "ReLU, identity": train(rc.IdentityCell(2, HIDDEN, rng=0)),
    "tanh, Gaussian": train(rc.ElmanCell(2, HIDDEN, rng=0)),
}
final = {name: float(losses[-100:].mean()) for name, losses in runs.items()}
print("mean squared error, last 100 steps:", {k: round(v, 3) for k, v in final.items()})
assert final["ReLU, identity"] < 0.5 / 6 and final["tanh, Gaussian"] > 0.8 / 6

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
plots.plot_gradient_flow(flows, ax=axes[0])
axes[0].set_title("Only the orthogonal matrix is neutral")
angle = np.linspace(0, 2 * np.pi, 200)
axes[1].plot(np.cos(angle), np.sin(angle), color="0.7", lw=1)
for name, values in (
    ("unitary", np.linalg.eigvals(U)),
    ("Gaussian, radius 0.95", np.linalg.eigvals(0.95 * gaussian)),
):
    axes[1].plot(values.real, values.imag, "o", ms=4, label=name)
axes[1].set(aspect="equal", xlabel="real part", ylabel="imaginary part", ylim=(-1.1, 1.6))
axes[1].set_title("Eigenvalues")
axes[1].legend(loc="upper center", fontsize=8)
smooth = {name: losses.reshape(-1, 20).mean(axis=1) for name, losses in runs.items()}
plots.plot_curves(
    smooth, x=20.0 * np.arange(45), ax=axes[2], xlabel="training step", ylabel="mean squared error"
)
axes[2].axhline(1 / 6, color="0.5", ls="--", label="always answer 1")
axes[2].set(ylim=(0, 0.4), title="Adding problem, 60 steps")
axes[2].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# With an orthogonal :math:`W_h` and a tanh, the Jacobian product can still vanish. Use
# ``jacobian_norms`` with every hidden unit at 0.3 to measure how fast.
#
# A worked solution is in :doc:`/exercises/recurrent`.
