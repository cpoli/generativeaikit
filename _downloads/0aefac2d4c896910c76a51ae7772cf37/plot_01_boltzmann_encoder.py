r"""
The Boltzmann machine learns the 4-2-4 encoder (1985)
=====================================================

Ackley, Hinton and Sejnowski gave a network of stochastic binary units an energy and
a Boltzmann distribution,

.. math::

    E(s) = -\tfrac12 s^\top W s - b^\top s, \qquad
    p(s) = \frac{e^{-E(s)}}{Z}, \qquad
    \frac{\partial \log p(v)}{\partial w_{ij}}
    = \langle s_i s_j \rangle_\text{clamped} - \langle s_i s_j \rangle_\text{free}.

The learning rule needs only two correlations. In the encoder problem two groups of
four visible units show the same one-hot code and may talk only through two hidden
units, so the machine must invent a 2-bit code. With ten units every expectation can
be summed exactly over the :math:`2^{10}` states.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit.autoencoders.utils.data import encoder_patterns
from generativeaikit.autoencoders.visualizers import plot_curves, plot_weights

# %%
# Training with the exact Boltzmann rule
# --------------------------------------
# The mask removes every visible-visible link across the two groups, so the hidden
# units are the only channel. The best possible log-likelihood is :math:`\log(1/4)`.

data = encoder_patterns(4)
machine = ae.boltzmann_machine(8, 2, mask=ae.encoder_mask(4, 2), scale=0.5, seed=1)
r = ae.train_boltzmann(machine, data, steps=300, lr=1.0, log_every=10)
print(f"log-likelihood {r.log_likelihood[0]:.3f} -> {r.log_likelihood[-1]:.3f}"
      f" (optimum {np.log(0.25):.3f})")  # fmt: skip
assert r.log_likelihood[-1] > np.log(0.25) - 0.3
assert r.log_likelihood[-1] <= np.log(0.25) + 1e-10  # no model beats the data entropy

# %%
# Pattern completion
# ------------------
# Clamp the first group and ask for the exact marginals of the second: the code has
# been passed through the two hidden units.

known = np.r_[np.ones(4, bool), np.zeros(4, bool)]
completed = ae.conditional_marginals(r.machine, data, known)[:, 4:]
print(np.round(completed, 2))
assert np.all(np.diag(completed) > 0.9)

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.5))
plot_curves({"exact rule": (r.steps, r.log_likelihood)}, reference=float(np.log(0.25)),
            reference_label="log 1/4", ylabel="mean log-likelihood (nats)", ax=left)  # fmt: skip
plot_weights(r.machine.weights[:8, 8:], title="visible-to-hidden weights", ax=right)
right.set(xlabel="hidden unit", ylabel="visible unit")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Train the same machine with ``method="gibbs"``. How many sweeps per phase does the
# sampled rule need before it reaches the same log-likelihood?
#
# A worked solution is in :doc:`/exercises/autoencoders`.
