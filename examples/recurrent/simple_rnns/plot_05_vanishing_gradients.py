r"""
Learning long-term dependencies is difficult (1994)
===================================================

Bengio, Simard and Frasconi proved a dilemma for any recurrent network. To store a
bit robustly against noise, the state must sit in an attractor where the Jacobian
:math:`\partial h_t / \partial h_{t-1} = \operatorname{diag}(1 - h_t^2)\, W_h^\top`
contracts; but then the gradient through :math:`\ell` steps,

.. math::

   \frac{\partial h_T}{\partial h_{T-\ell}} = \prod_{t=T-\ell+1}^{T}
   \operatorname{diag}(1 - h_t^2)\, W_h^\top ,

shrinks exponentially in :math:`\ell`. Either the network forgets, or it cannot learn
what to remember. Hochreiter (1991) had found the same vanishing gradient.

Train an Elman network on the latch task at growing lengths, and measure the
Jacobian products directly.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit import neural as nn
from generativeaikit.recurrent.utils.tasks import latch_task
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

# %%
# The latch task
# --------------
# Each sequence starts with a bit and continues with noise tokens; the network must
# output the bit at the end. Chance is 0.5.

x, y = latch_task(3, 6, seed=0)
print(x, y)


def latch_accuracy(length: int) -> float:
    model = rc.RecurrentNet(4, 8, kind="elman", n_out=2, seed=0)
    opt = nn.Adam(model.parameters(), lr=0.01)
    for step in range(200):
        xb, yb = latch_task(32, length, seed=step)
        opt.zero_grad()
        loss = nn.cross_entropy(model(xb)[:, -1, :], yb)
        loss.backward()
        opt.step()
    xt, yt = latch_task(256, length, seed=999)
    with nn.no_grad():
        return float(np.mean(model(xt).data[:, -1].argmax(1) == yt))


lengths = (5, 10, 20, 40, 60)
acc = np.array([latch_accuracy(n) for n in lengths])
print("Elman latch accuracy:", dict(zip(lengths, acc.tolist(), strict=True)))
assert acc[0] == 1.0 and acc[2] > 0.95 and acc[-1] < 0.6

# %%
# The Jacobian through time
# -------------------------
# The norm of the product of Jacobians along a trajectory, for recurrent weights
# drawn at four scales. Small weights contract at once; large weights saturate the
# tanh, which zeroes :math:`1 - h_t^2`, and contract too.

tokens = np.random.default_rng(0).integers(0, 4, size=40)
flows = {
    f"scale {s}": rc.rnn_jacobian_flow(rc.init_rnn(4, 8, seed=0, scale=s), tokens)
    for s in (0.5, 1.0, 2.0, 4.0)
}
for name, flow in flows.items():
    print(name, f"lag 1: {flow.norms[0]:.2f}  lag 39: {flow.norms[-1]:.1e}")
assert flows["scale 0.5"].norms[-1] < 1e-12 and flows["scale 4.0"].norms[-1] < 1e-12

# the same product by hand at lag 3
params = rc.init_rnn(4, 8, seed=0, scale=0.5)
hs, _ = rc.rnn_forward(params, tokens)
J = np.eye(8)
for t in range(39, 36, -1):
    J = J @ (np.diag(1 - hs[t] ** 2) @ params.W_h.T)
assert abs(np.linalg.norm(J, 2) - flows["scale 0.5"].norms[2]) < 1e-10

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_curves(
    {"Elman": acc},
    x=np.array(lengths),
    ax=axes[0],
    xlabel="sequence length",
    ylabel="latch accuracy",
)
axes[0].axhline(0.5, color="grey", ls=":")
plots.plot_gradient_flow(flows, ax=axes[1])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that for a linear RNN (no tanh) the Jacobian norm at lag :math:`\ell` is at
# most :math:`\lVert W_h \rVert_2^\ell`, and that it equals
# :math:`\rho(W_h)^\ell` asymptotically when :math:`W_h` is symmetric.
#
# A worked solution is in :doc:`/exercises/recurrent`.
