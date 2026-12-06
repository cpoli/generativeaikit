r"""
Mamba-2: state space duality (2024)
===================================

Dao and Gu restricted Mamba's state matrix to a scalar times the identity,
:math:`h_t = a_t h_{t-1} + B_t^\top x_t`, :math:`y_t = C_t h_t`. Unrolled, the whole
layer is one masked matrix product,

.. math::

   y = \big(L \odot C B^\top\big)\, x, \qquad
   L_{ts} = a_{s+1} a_{s+2}\cdots a_t \;\; (t \ge s),

a 1-semiseparable mask times an attention-like score matrix. The recurrence costs
:math:`O(T)`, the quadratic form uses matrix units, and the chunked algorithm runs the
quadratic form inside chunks and the recurrence between them. With a constant
:math:`a`, it is RetNet's retention.

Check the three forms and the duality with retention.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

# %%
# Three forms of one layer
# ------------------------

rng = np.random.default_rng(0)
T, N, P = 24, 4, 3
x = rng.normal(size=(T, P))
a = np.exp(-rc.softplus(rng.normal(size=T)))
B, C = rng.normal(size=(T, N)), rng.normal(size=(T, N))
rnn = rc.ssd_recurrent(x, a, B, C)
quad = rc.ssd_quadratic(x, a, B, C)
assert np.allclose(rnn.outputs, quad)
for chunk in (1, 4, 5, 24):
    chunked = rc.ssd_chunked(x, a, B, C, chunk=chunk)
    assert np.allclose(chunked.outputs, quad) and np.allclose(chunked.state, rnn.state)

# %%
# The mask by hand
# ----------------

L = rc.segsum_mask(a)
assert abs(L[7, 3] - a[4] * a[5] * a[6] * a[7]) < 1e-12
assert np.allclose(np.diag(L), 1.0) and np.allclose(np.triu(L, 1), 0.0)
assert np.allclose(quad, (L * (C @ B.T)) @ x)

# %%
# Constant decay is retention
# ---------------------------

gamma = 0.85
assert np.allclose(rc.ssd_quadratic(x, gamma, B, C), rc.retention_parallel(C, B, x, gamma))
assert np.allclose(rc.segsum_mask(np.full(T, gamma)), rc.decay_mask(T, gamma))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_heatmap(L, ax=axes[0], title="mask L (input-dependent decay)", xlabel="s", ylabel="t")
plots.plot_heatmap(L * (C @ B.T), ax=axes[1], title="L * C B^T", xlabel="s", ylabel="t")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that the final state of :func:`~generativeaikit.recurrent.ssd_recurrent` equals
# :math:`\sum_s L_{T-1,s} B_s^\top x_s`.
#
# A worked solution is in :doc:`/exercises/recurrent`.
