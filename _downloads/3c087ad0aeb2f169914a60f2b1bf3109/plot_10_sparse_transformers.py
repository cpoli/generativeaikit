r"""
Sparse transformers (Child et al., 2019)
========================================

Full attention compares every query with every earlier key, :math:`O(n^2)` pairs.
Child, Gray, Radford and Sutskever factorize it into heads that each keep about
:math:`\sqrt{n}` keys per query. The *strided* pattern keeps the last :math:`\ell` keys
and every :math:`\ell`-th key,

.. math::

   A^{(1)}_i = \{ j : 0 \le i - j < \ell \}, \qquad
   A^{(2)}_i = \{ j : (i - j) \bmod \ell = 0 \},

and the *fixed* pattern keeps the query's own block plus the last :math:`c` keys of
every block. With :math:`\ell \approx \sqrt{n}` each layer costs
:math:`O(n \sqrt{n})`, and two layers still connect every output to every earlier
input. The paper trains on images, text and audio of up to tens of thousands of steps.

Here each layer uses the union of both heads' sets. A two-layer model copies 8 symbols
(17 tokens) with dense, strided and fixed attention, and with the local part alone,
which cannot reach 9 tokens back in two layers.
"""

# %%
import functools

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.attention import (
    MaskedAttention,
    TransformerLM,
    density,
    fit_task,
    fixed_mask,
    reachable,
    strided_mask,
    task_accuracy,
    task_batch,
)
from generativeaikit.attention.visualizers import plot_bars, plot_curves, plot_mask

# %%
# The patterns
# ------------
n, stride = 17, 4
patterns = {
    "strided": functools.partial(strided_mask, stride=stride),
    "fixed": functools.partial(fixed_mask, stride=stride, c=1),
    "local": functools.partial(strided_mask, stride=stride, part="local"),
}
for name, p in patterns.items():
    reach = reachable([p(n), p(n)])
    print(f"{name:8s} density {density(p(n)):.2f}, two layers reach all: {reach[-1].all()}")
assert reachable([patterns["strided"](n)] * 2)[np.tril_indices(n)].all()
assert reachable([patterns["fixed"](n)] * 2)[np.tril_indices(n)].all()
assert not reachable([patterns["local"](n)] * 2)[n - 1, 0]

# %%
# Cost grows as n to the 3/2
# --------------------------
# Query :math:`i` keeps about :math:`\ell + i / \ell` keys, so the kept fraction of the
# :math:`n^2 / 2` causal pairs is about :math:`2 \ell / n + 1 / \ell`, which is
# :math:`3 / \sqrt{n}` at :math:`\ell = \sqrt{n}`: :math:`O(n \sqrt{n})` pairs in all.
lengths = np.array([16, 64, 256, 1024])
kept = np.array([density(strided_mask(int(m), int(np.sqrt(m)))) for m in lengths])
print("density at n =", lengths.tolist(), np.round(kept, 3).tolist())
print("density * sqrt(n):", np.round(kept * np.sqrt(lengths), 2).tolist())
assert np.allclose(kept * np.sqrt(lengths), 3.0, atol=0.6)
assert abs(kept[-1] * np.sqrt(lengths[-1]) - 3.0) < 0.1

# %%
# Copying through a sparse pattern
# --------------------------------
test = task_batch("copy", 512, 8, seed=999)
accuracy, losses = {}, {}
for name, p in {"dense": None, **patterns}.items():
    attention = None if p is None else functools.partial(MaskedAttention, pattern=p)
    lm = TransformerLM(9, 32, 2, 4, 64, seed=0, attention=attention)
    losses[name] = fit_task(lm, "copy", 8, steps=600, seed=0).losses
    accuracy[name] = task_accuracy(lm, *test)
print("copy accuracy:", {k: round(v, 3) for k, v in accuracy.items()})
assert accuracy["dense"] > 0.99 and accuracy["strided"] > 0.99
assert accuracy["fixed"] > 0.85
assert accuracy["local"] < 0.3

fig, axes = plt.subplots(1, 5, figsize=(17, 3.6))
for ax, (name, p) in zip(axes[:3], patterns.items(), strict=True):
    plot_mask(p(n), ax, title=f"{name}, stride {stride}")
plot_bars(accuracy, axes[3], ylabel="copy accuracy", title="8 symbols")
plot_curves(losses, axes[4], logy=True, title="training")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Count the pairs that the strided pattern keeps for a length :math:`n` and stride
# :math:`\ell`, and find the stride that minimizes them. See :doc:`/exercises/attention`.
