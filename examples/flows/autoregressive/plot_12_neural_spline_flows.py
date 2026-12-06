r"""
Neural spline flows (2019)
==========================

Conor Durkan, Artur Bekasov, Iain Murray and George Papamakarios replaced the
affine map inside a coupling with a monotone rational-quadratic spline. A
network outputs :math:`K` bin widths, :math:`K` heights and :math:`K - 1` knot
derivatives; inside bin :math:`k`, with :math:`\xi = (x - x^k) / w^k` and
:math:`s_k = h^k / w^k`,

.. math::

   y = y^k + \frac{h^k\big(s_k \xi^2 + \delta^k \xi (1 - \xi)\big)}
   {s_k + (\delta^{k+1} + \delta^k - 2 s_k)\, \xi (1 - \xi)}.

The derivative is closed form and the inverse is the root of a quadratic, so
the layer costs as much as an affine coupling but can bend each coordinate into
any monotone shape. Outside :math:`[-B, B]` it is the identity.

Fit spline and affine couplings to a checkerboard, whose sharp edges no smooth
affine flow can draw.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets, flows
from generativeaikit.flows.visualizers import plots

x = datasets.checkerboard(2000, cells=4, seed=0).x
models = {
    "spline": flows.FlowSequence(
        [
            flows.RQSplineCoupling(2, hidden=[32, 32], bins=8, bound=2.5, parity=i % 2, rng=i)
            for i in range(4)
        ]
    ),
    "affine": flows.FlowSequence(flows.coupling_stack(2, 4, "affine", hidden=[32, 32], seed=0)),
}
losses, nll = {}, {}
for name, flow in models.items():
    losses[name] = flows.fit_flow(flow, x, steps=3000, batch=256, lr=5e-3, seed=0).losses
    nll[name] = float(-flows.log_prob(flow, x).data.mean())
    params = sum(p.data.size for p in flow.parameters())
    print(f"{name:7s} NLL {nll[name]:.3f} nats with {params} parameters")
flow = models["spline"]

# %%
# An independent check
# --------------------
# The checkerboard is uniform on half of :math:`[-2, 2]^2`, so its entropy is
# exactly :math:`\log 8`, the best NLL any model can reach in expectation. The
# spline's log-determinant also matches central differences.

print(f"entropy log 8 = {np.log(8):.3f}")
assert np.log(8) - 0.05 < nll["spline"] < nll["affine"]
assert np.allclose(
    flow.log_det(x[:100]).data,
    flows.brute_force_log_det(lambda a: flow.forward(a).data, x[:100]),
    atol=1e-5,
)
assert np.allclose(flow.inverse(flow.forward(x)).data, x, atol=1e-8)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
plots.plot_density(lambda a: flows.log_prob(flow, a).data, lim=2.5, ax=axes[0])
axes[0].set_title("Spline flow density")
plots.plot_density(lambda a: flows.log_prob(models["affine"], a).data, lim=2.5, ax=axes[1])
axes[1].set_title("Affine coupling density")
plots.plot_curves(losses, ax=axes[2])
axes[2].axhline(np.log(8), color="grey", ls=":")
axes[2].set_title("Training NLL (dotted: log 8)")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Vary ``bins`` over 2, 4, 8 and 16 with the network fixed. How close to
# :math:`\log 8` does each get, and what does a single bin reduce to?
#
# A worked solution is in :doc:`/exercises/flows`.
