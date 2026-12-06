r"""
Parallelizing the delta rule over sequence length (2024)
========================================================

The delta rule of 2021 was a strictly sequential loop. Yang and colleagues showed
that the product of its Householder-like transitions :math:`I - \beta_t k_t^\top k_t`
inside a chunk has a compact WY form, so each chunk can be done with matrix products
and only the chunk-to-chunk state is sequential. Gated DeltaNet (Yang, Kautz and
Hatamizadeh, 2025) adds a decay :math:`\alpha_t` that forgets everything a little,

.. math::

   S_t = \alpha_t\,(I - \beta_t k_t^\top k_t)\, S_{t-1} + \beta_t\, k_t^\top v_t .

The decay lets the memory clear itself; the delta write still replaces one key exactly.

Check the chunked forms against the loop, then compare forgetting and recall.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

# %%
# Chunked equals recurrent
# ------------------------

rng = np.random.default_rng(0)
T, d = 22, 8
q = rng.normal(size=(T, d))
k = rng.normal(size=(T, d))
k /= np.linalg.norm(k, axis=1, keepdims=True)
v = rng.normal(size=(T, 4))
beta = rng.uniform(0.2, 1.0, size=T)
alpha = rng.uniform(0.8, 1.0, size=T)
ref = rc.delta_rule_recurrent(q, k, v, beta)
gref = rc.gated_delta_recurrent(q, k, v, alpha, beta)
for chunk in (1, 2, 4, 5, 8, 22):
    assert np.allclose(rc.delta_rule_chunked(q, k, v, beta, chunk=chunk).outputs, ref.outputs)
    gated = rc.gated_delta_chunked(q, k, v, alpha, beta, chunk=chunk)
    assert np.allclose(gated.outputs, gref.outputs)
    assert np.allclose(gated.state, gref.state)
assert np.allclose(rc.gated_delta_recurrent(q, k, v, 1.0, beta).outputs, ref.outputs)

# %%
# Forgetting
# ----------
# Write one pair, then 30 writes on keys orthogonal to it. The delta rule keeps the
# pair forever; the gated memory lets it fade as :math:`\alpha^t`.

basis = np.linalg.qr(rng.normal(size=(d, d)))[0]
keys = np.vstack([basis[0], basis[1 + np.arange(30) % (d - 1)]])
vals = np.vstack([np.ones(4), rng.normal(size=(30, 4))])
queries = np.repeat(basis[:1], 31, axis=0)
plain = rc.delta_rule_recurrent(queries, keys, vals).outputs[:, 0]
gated_read = rc.gated_delta_recurrent(queries, keys, vals, alpha=0.9).outputs[:, 0]
assert np.allclose(plain, 1.0)
assert np.allclose(gated_read, 0.9 ** np.arange(31))

# %%
# Induction against softmax
# -------------------------
# The induction task asks for the token that followed the last occurrence of the
# current token. Softmax attention stays perfect; every fixed-size memory degrades as
# the sequence grows, and retention, which forgets on purpose, degrades fastest.

curve = rc.induction_vs_length(
    (8, 16, 32, 64), methods=("softmax", "additive", "delta", "retention")
)
print(np.round(curve.accuracy, 2))
assert np.all(curve.of("softmax") == 1.0) and curve.of("delta")[-1] < 1.0
assert curve.of("retention")[-1] == curve.accuracy[:, -1].min()

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_sequence(
    np.column_stack([plain, gated_read]),
    ax=axes[0],
    labels=["delta rule", "gated, alpha = 0.9"],
    ylabel="read of first pair",
)
axes[0].set_xlabel("step")
plots.plot_recall_curve(curve, ax=axes[1], xlabel="sequence length")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that one delta step with :math:`\beta = 1` and unit key :math:`k` maps the state
# through the projection :math:`I - k^\top k`, so applying it twice changes nothing.
#
# A worked solution is in :doc:`/exercises/recurrent`.
