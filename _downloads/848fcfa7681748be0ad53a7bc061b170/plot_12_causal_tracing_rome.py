r"""
Locating and editing factual associations (Meng et al., 2022)
=============================================================

Where does a model store "the Eiffel Tower is in *Paris*"? Meng et al. answered with
*causal tracing*. Run the prompt with the subject's embeddings drowned in noise, so
the answer's probability collapses. Then restore one clean activation at a time and
see which ones bring it back:

.. math::

   \text{effect}(a) = P\bigl(o \mid \text{noised subject},\; a \leftarrow a_\text{clean}\bigr).

In GPT-J, mid-layer MLPs at the subject's last token stand out, so the authors read
an MLP's output matrix as a key-value memory and rewrote one fact with a rank-one
update (ROME). The key :math:`k` is the MLP's hidden activation, and the value
:math:`v^*` is optimized so that the new object wins:

.. math::

   W' = W + \frac{(C^{-1} k)\,(v^* - k W)^\top}{(C^{-1} k)^\top k}, \qquad
   C = \mathbb{E}[k k^\top].

The model is the bundled 2-layer transformer with MLPs, trained to recall
:func:`~generativeaikit.interpretability.facts`: 24 subjects named by two tokens, 2 relations
each, 48 facts in all.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.interpretability import causal_trace, facts, rome_edit
from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
from generativeaikit.interpretability.visualizers import plot_bars, plot_heatmap

model = unpack(checkpoint("facts"), "model")
task = facts()


def predictions(m: object) -> np.ndarray:
    with nn.no_grad():
        return m(task.tokens).data[:, -1].argmax(1)  # type: ignore[operator]


base = predictions(model)
assert np.all(base == task.objects)

# %%
# Trace the residual stream
# -------------------------
# Noising both subject tokens drops the answer's probability from 1.00 to about 0.24
# (the relation token alone still narrows the answer). Restoring a residual at the
# subject brings some of it back. Restoring the last position after block 0 brings
# back most of it: by then attention has moved the subject to where the answer is
# read.
trace = causal_trace(model, task.tokens, task.objects, [0, 1])
print(f"clean {trace.clean:.2f}, corrupt {trace.corrupt:.2f}")
print(trace.effects.round(2))
assert trace.clean > 0.99 and trace.corrupt < 0.3
assert trace.effects[1, 2] > 0.8
assert trace.effects[0, :2].max() < 0.6

# %%
# Trace the MLPs and attention
# ----------------------------
# Restoring single modules separates the steps. At the last position, block 0's
# attention restores the most (it carries the subject over), then both MLPs, which
# look the fact up there. At the subject positions no single module matters. With a
# 2-token subject the tiny model recalls *after* moving the subject, at the last
# token, not at the subject as GPT-J does.
kinds = ("hook_mlp_out", "attn.hook_z")
names = [f"blocks.{layer}.{kind}" for layer in range(2) for kind in kinds]
modules = causal_trace(model, task.tokens, task.objects, [0, 1], names=names)
print(dict(zip(names, modules.effects[:, -1].round(2).tolist(), strict=True)))
assert modules.effects[1, -1] > 0.8 and modules.effects[[0, 2], -1].min() > 0.5
assert modules.effects[:, :2].max() < 0.35

# %%
# Rewrite a fact
# --------------
# Edit MLP0's output matrix at the site the trace found. The edited model gives the
# new object for the edited fact, and the other 47 facts are almost untouched. As a
# control, the same edit at layer 1 on the subject's token changes nothing: no later
# layer reads that position.
i = 5
new = task.object_offset + (task.objects[i] - task.object_offset + 1) % 12
edited = rome_edit(model, task.tokens[i : i + 1], int(new), 0, 2, task.tokens)
after = predictions(edited)
others = np.arange(len(task.objects)) != i
specificity = float((after[others] == base[others]).mean())
print(f"fact {i}: {base[i]} -> {after[i]} (target {new}); specificity {specificity:.3f}")
assert after[i] == new and specificity > 0.9

control = predictions(rome_edit(model, task.tokens[i : i + 1], int(new), 1, 1, task.tokens))
assert np.all(control == base)

# %%
# Plots
# -----
fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
tokens = ["s1", "s2", "relation"]
plot_heatmap(trace.effects, axes[0], tokens, ["embed", "block 0", "block 1"], "residual")
plot_heatmap(modules.effects, axes[1], tokens, ["MLP0", "attn0", "MLP1", "attn1"], "modules")
plot_bars(
    np.array([trace.clean, trace.corrupt, specificity]),
    ["clean", "noised", "specificity"],
    axes[2],
    title="probability and edit specificity",
)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Edit every fourth fact at layer 0 with the key read at the subject's last token
# (``subject_position=1``), as in GPT-J, and at the last token (``2``). How often does
# each edit take?
#
# A worked solution is in :doc:`/exercises/interpretability`.
