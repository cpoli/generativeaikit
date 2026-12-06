r"""
Inverse autoregressive flow (2016)
==================================

Diederik Kingma, Tim Salimans and colleagues turned MADE around. An IAF step
maps noise to a sample with shift and scale computed from the *noise* that came
before:

.. math::

   x_d = z_d\, e^{\alpha_d(z_{<d})} + \mu_d(z_{<d}), \qquad
   \log q(x) = \log \mathcal N(z) - \sum_d \alpha_d(z_{<d}).

Every coordinate comes from one MADE pass, so sampling *and* the density of
one's own samples are parallel. That is what variational inference needs: the
reverse KL divergence to a target :math:`p = e^{-u} / Z`,

.. math::

   \mathrm{KL}(q \,\|\, p) = \mathbb E_{q}\big[\log q(x) + u(x)\big] + \log Z \ge 0,

asks only for samples of :math:`q` and their log-density. The price is that the
density of an arbitrary point needs :math:`D` sequential passes.

Fit an IAF to Rezende and Mohamed's ring energy without any data.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import flows
from generativeaikit import neural as nn
from generativeaikit.flows.visualizers import plots

flow = flows.FlowSequence(
    [
        flows.IAF(2, hidden=[32, 32], rng=0),
        flows.Permute([1, 0]),
        flows.IAF(2, hidden=[32, 32], rng=1),
        flows.Permute([1, 0]),
        flows.IAF(2, hidden=[32, 32], rng=2),
    ]
)
fit = flows.fit_reverse_kl(flow, flows.ring_energy, steps=3000, batch=128, lr=5e-3, seed=0)

# %%
# An independent check
# --------------------
# A grid gives :math:`\log Z` directly. The training loss estimates
# :math:`\mathrm{KL} - \log Z`, so it must stay above :math:`-\log Z`; and the
# importance-sampling estimate :math:`\log \frac1n \sum_i e^{-u(x_i)} / q(x_i)`
# from the flow's own samples must recover the grid's value. Where :math:`q`
# misses a little of the target's mass, that estimate falls slightly short.

log_z = flows.grid_log_partition(lambda a: flows.ring_energy(a).data, lim=4.0)
z = np.random.default_rng(1).normal(size=(20000, 2))
with nn.no_grad():
    xs, ld = flow.inverse_and_log_det(nn.Tensor(z))
    log_q = flows.standard_normal_log_prob(nn.Tensor(z)).data - ld.data
    log_w = -flows.ring_energy(xs).data - log_q
kl = float(-log_w.mean() + log_z)
m = float(np.max(log_w))
log_z_is = m + float(np.log(np.exp(log_w - m).mean()))
print(f"log Z grid {log_z:.4f}, importance sampling {log_z_is:.4f}, KL(q||p) {kl:.3f}")
assert kl > 0 and abs(log_z_is - log_z) < 0.1
assert np.allclose(flow.forward(xs.data[:20]).data, z[:20])

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
plots.plot_density(lambda a: -flows.ring_energy(a).data, lim=4, ax=axes[0])
axes[0].set_title("Target $e^{-u}$")
plots.plot_samples_2d(xs.data[:2000], ax=axes[1])
axes[1].set(xlim=(-4, 4), ylim=(-4, 4))
axes[1].set_title("IAF samples")
plots.plot_curves({"KL - log Z": fit.losses}, ax=axes[2])
axes[2].axhline(-log_z, color="grey", ls=":")
axes[2].set_title("Reverse KL")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Replace the IAF layers with :class:`~generativeaikit.flows.MAF` layers and train the
# same way. Both reach a similar KL; time 100 training steps of each and explain
# the difference.
#
# A worked solution is in :doc:`/exercises/flows`.
