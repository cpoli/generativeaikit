r"""
Steering vectors and representation reading (Turner et al., 2023; Zou et al., 2023)
===================================================================================

If a concept is a direction in the residual stream, adding that direction should
switch the concept on. *Activation addition* takes the mean difference of
activations between paired prompts that differ only in the concept and adds a
multiple of it during a new run:

.. math::

   v = \frac1n\sum_{i=1}^n \bigl(h_\ell(x_i^+) - h_\ell(x_i^-)\bigr), \qquad
   h_\ell(x) \leftarrow h_\ell(x) + \alpha v.

Representation engineering *reads* the same direction as the first principal
component of the paired differences; projecting a new difference on it tells which
side of the pair it came from.

The model is the bundled 2-layer transformer trained on indirect-object prompts
("when A and B went to the store , B gave a drink to" :math:`\to` A). The concept is
the indirect object's name: name 0 against name 1.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.interpretability import (
    add_vector_hook,
    hooks,
    ioi_prompts,
    logit_difference,
    reading_vector,
    run_with_cache,
    steering_vector,
)
from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
from generativeaikit.interpretability.visualizers import plot_curves

model = unpack(checkpoint("ioi"), "model")
p = ioi_prompts(400, seed=3)
A, B = 0, 1
rows = np.flatnonzero(~np.isin(p.tokens[:, [1, 3, 9]], [A, B]).any(axis=1))


def with_io(name: int) -> np.ndarray:
    """The prompts with their indirect object replaced by ``name``."""
    x = p.tokens[rows].copy()
    x[np.arange(len(rows)), p.io_position[rows]] = name
    return x


positive, negative = with_io(A), with_io(B)
fit, test = slice(0, 60), slice(60, None)
base = p.tokens[rows][test]
print(f"{len(rows)} prompts without names {A} or {B}; 60 to build the vector")

# %%
# Build and add the vector
# ------------------------
# The vector is read at the last position after layer 1's attention
# (``blocks.1.hook_resid_mid``) and added there on held-out prompts whose answer is
# a third name. A random direction of the same norm is the control.

name = "blocks.1.hook_resid_mid"
v = steering_vector(model, positive[fit], negative[fit], name)
rng = np.random.default_rng(0)
random = rng.normal(size=v.shape)
random *= np.linalg.norm(v) / np.linalg.norm(random)
scales = np.linspace(0.0, 2.0, 9)
curves: dict[str, list[float]] = {"steering": [], "random": [], "A is top": []}
with nn.no_grad():
    for scale in scales:
        for label, vec in [("steering", v), ("random", random)]:
            with hooks(model, {name: add_vector_hook(vec, scale, positions=[13])}):
                logits = model(base).data
            curves[label].append(
                logit_difference(logits, np.full(len(base), A), np.full(len(base), B))
            )
            if label == "steering":
                curves["A is top"].append(float(np.mean(logits[:, -1].argmax(-1) == A)))
print({k: np.round(c, 2).tolist() for k, c in curves.items()})

# %%
# The logit difference between the two names rises with the scale along the
# steering vector and barely moves along the random one. At a large enough scale
# name A becomes the answer on every prompt, though it was never in them.

steer, control = np.array(curves["steering"]), np.array(curves["random"])
assert np.all(np.diff(steer) > 0)
assert steer[-1] - steer[0] > 5 * abs(control[-1] - control[0])
assert curves["A is top"][0] == 0.0 and curves["A is top"][-1] == 1.0

# %%
# Reading the direction
# ---------------------
# The reading vector is fitted on 60 paired differences at the same hook and
# position. Every held-out difference projects positively on it, and it points along
# the steering vector: here the paired differences are nearly identical (the name
# copied into the last position), so mean and principal direction agree.

with nn.no_grad():
    _, cache_a = run_with_cache(model, positive, names=[name])
    _, cache_b = run_with_cache(model, negative, names=[name])
diff = (cache_a[name] - cache_b[name])[:, -1]
r = reading_vector(diff[fit])
side = diff[test] @ r
print(f"held-out differences on the positive side: {np.mean(side > 0):.3f}")
cosine = r @ v / np.linalg.norm(v)
print(f"cosine(reading vector, steering vector) {cosine:.3f}")
assert np.all(side > 0)
assert cosine > 0.9

fig, ax = plt.subplots(figsize=(6, 3.5))
plot_curves(scales, {"steering vector": steer, "random direction": control}, ax, "scale")
ax.set_ylabel(f"logit({A}) - logit({B})")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Add the steering vector at every position instead of the last one only. Does the
# model still answer A at scale 2?
#
# A worked solution is in :doc:`/exercises/interpretability`.
