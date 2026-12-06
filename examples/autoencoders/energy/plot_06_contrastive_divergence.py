r"""
Contrastive divergence (2002)
=============================

The model term of the RBM gradient needs samples from the equilibrium distribution,
which Gibbs sampling reaches only slowly. Hinton's contrastive divergence starts the
chain at the data and stops after :math:`k` steps:

.. math::

    \Delta W \propto \langle v h^\top \rangle_{\text{data}}
    - \langle v h^\top \rangle_{k}, \qquad
    \text{CD}_k = \mathrm{KL}(p_0 \,\|\, p_\infty) - \mathrm{KL}(p_k \,\|\, p_\infty).

The update is biased, but cheap. Persistent CD (Tieleman 2008) keeps the chains running
between updates instead. On 4x4 bars and stripes the exact gradient is available too,
so both the bias and its effect on training can be measured.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit.autoencoders.visualizers import plot_curves

# %%
# The bias of a short chain
# -------------------------
# A strongly coupled RBM mixes slowly. Compare the CD-k weight gradient with the exact
# one, computed by enumerating the hidden layer.

rng = np.random.default_rng(2)
strong = ae.RBM(rng.normal(0, 1.5, (4, 3)), rng.normal(0, 0.3, 4), rng.normal(0, 0.3, 3))
pairs = np.repeat(np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]]), 4000, axis=0)
exact = ae.rbm_exact_gradient(strong, pairs)
ks = [1, 2, 5, 10, 20, 50]
bias = [np.abs(ae.rbm_cd_gradient(strong, pairs, k=k, seed=0)[0].weights - exact.weights).max()
        for k in ks]  # fmt: skip
for k, b in zip(ks, bias, strict=True):
    print(f"CD-{k:<2d} max |error| {b:.3f}")
assert bias[0] > 0.06 and bias[-1] < 0.025

# %%
# Training curves
# ---------------
# The exact log-likelihood of each run, against the optimum :math:`\log(1/30)`.

data = ae.bars_and_stripes(4)
runs = {
    "exact": ae.train_rbm(
        ae.init_rbm(16, 8, seed=0), data, 800, lr=0.2, method="exact", log_every=40
    ),  # fmt: skip
    "CD-1": ae.train_rbm(
        ae.init_rbm(16, 8, seed=0), data, 800, lr=0.2, method="cd", k=1, log_every=40
    ),  # fmt: skip
    "CD-10": ae.train_rbm(
        ae.init_rbm(16, 8, seed=0), data, 800, lr=0.2, method="cd", k=10, log_every=40
    ),  # fmt: skip
    "PCD": ae.train_rbm(
        ae.init_rbm(16, 8, seed=0), data, 800, lr=0.2, method="pcd", log_every=40
    ),  # fmt: skip
}
for name, run in runs.items():
    print(f"{name:>6}: {run.log_likelihood[-1]:.2f} nats")
    assert run.log_likelihood[-1] > run.log_likelihood[0] + 3.0

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
left.plot(ks, bias, "o-")
left.set(xscale="log", xlabel="Gibbs steps k", ylabel="max |CD-k - exact|",
         title="gradient bias")  # fmt: skip
plot_curves({n: (r.steps, r.log_likelihood) for n, r in runs.items()},
            reference=float(np.log(1 / 30)), reference_label="log 1/30",
            ylabel="mean log-likelihood (nats)", ax=right)  # fmt: skip
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Repeat the bias measurement with weights drawn at scale 0.3 instead of 1.5. Why is
# CD-1 then nearly unbiased?
#
# A worked solution is in :doc:`/exercises/autoencoders`.
