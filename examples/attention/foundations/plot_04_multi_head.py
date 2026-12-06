r"""
Multi-head attention (Vaswani et al., 2017)
===========================================

One softmax gives each query one weighted average. Multi-head attention runs
:math:`h` smaller attentions in parallel, each in its own :math:`d_k = d/h`
subspace, and concatenates them:

.. math::

   \mathrm{MultiHead}(X) = [\mathrm{head}_1; \dots; \mathrm{head}_h] W^O, \qquad
   \mathrm{head}_i = \mathrm{Attention}(X W_i^Q, X W_i^K, X W_i^V).

The parameter count does not depend on :math:`h`. Here two-layer models of width 32
with 1, 2, 4 and 8 heads learn to copy eight symbols. Copying is easy enough that every
head count solves it; what the heads show is a division of labour. The input at
position :math:`t` predicts token :math:`t + 1`, a copy of the token :math:`L` places
back, and one head does that lookup.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.attention import fit_task, position_model, task_accuracy, task_batch
from generativeaikit.attention.visualizers import plot_attention, plot_bars, plot_curves

L = 8
heads = [1, 2, 4, 8]
models, losses, acc = {}, {}, {}
test = task_batch("copy", 256, L, seed=999)
for h in heads:
    lm = position_model("learned", "copy", n_heads=h, seed=0)
    losses[f"{h} heads"] = fit_task(lm, "copy", L, steps=500, seed=0).losses
    models[h], acc[f"{h} heads"] = lm, task_accuracy(lm, *test)

# %%
# Same parameters, different heads
# --------------------------------
counts = {h: m.non_embedding_parameters() for h, m in models.items()}
print("non-embedding parameters", counts)
print({k: round(v, 3) for k, v in acc.items()})
assert len(set(counts.values())) == 1
assert acc["4 heads"] > 0.95

# %%
# The copying head
# ----------------
# In the 4-head model, find the head whose weight on the key :math:`L` places back is
# largest over the copied half of the sequence. One layer-0 head does the lookup; the
# other heads spread their weight.
maps = models[4].attention_maps(test[0][:64, :-1]).mean(1)  # (layers, heads, T, T)
t = np.arange(L + 1, 2 * L)
offset = maps[:, :, t, t - L].mean(-1)
layer, head = np.unravel_index(offset.argmax(), offset.shape)
print(f"weight L back, per layer and head:\n{offset.round(2)}")
assert offset.max() > 0.8 and np.sort(offset.ravel())[-2] < 0.5

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
smooth = {k: np.convolve(v, np.ones(20) / 20, "valid") for k, v in losses.items()}
plot_curves(smooth, axes[0], logy=True)
plot_bars(acc, axes[1], ylabel="copy accuracy")
plot_attention(maps[layer, head], axes[2], title=f"layer {layer}, head {head}")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Count the parameters of a multi-head layer and show that they do not depend on
# :math:`h`. See :doc:`/exercises/attention`.
