r"""
Grouped-query attention (Ainslie et al., 2023)
==============================================

Multi-query attention shrinks the cache by the number of heads but can lose quality.
Ainslie and colleagues interpolate: :math:`H` query heads in :math:`G` groups, each
group sharing one key-value head,

.. math::

   \text{head}_h = \operatorname{softmax}\!\left(
   \frac{Q_h K_{g(h)}^\top}{\sqrt{d_k}}\right) V_{g(h)}, \qquad
   g(h) = \left\lfloor \frac{h G}{H} \right\rfloor ,

so :math:`G = H` is multi-head and :math:`G = 1` multi-query attention. A trained
multi-head checkpoint is converted by mean-pooling the key and value projections of
each group, then *uptrained* for about 5% of the original steps. The paper reports
quality close to multi-head attention at a speed close to multi-query attention.

Here a 4-head model trained on 8-pair recall for 600 steps is converted to
:math:`G = 4, 2, 1`, then uptrained for 60 steps. A model of the same shape trained from
scratch for 60 steps shows what the checkpoint buys.
"""

# %%
import functools

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.attention import (
    GroupedQueryAttention,
    TransformerLM,
    fit_task,
    mha_to_gqa,
    task_batch,
    task_loss,
)
from generativeaikit.attention.visualizers import plot_bars, plot_curves

# %%
# Train the multi-head checkpoint
# -------------------------------
test = task_batch("recall", 512, 8, seed=999)
mha = TransformerLM(16, 32, 2, 4, 64, seed=0)
fit_task(mha, "recall", 8, steps=600, seed=0)
checkpoint = mha.state_dict()
print(f"multi-head test loss {task_loss(mha, *test).item():.4f}")


def converted(groups: int) -> TransformerLM:
    lm = TransformerLM(16, 32, 2, 4, 64, seed=0)
    lm.load_state_dict(checkpoint)
    for block in lm.blocks:
        block.attn = mha_to_gqa(block.attn, groups)
    return lm


# %%
# Conversion
# ----------
# With :math:`G = H` every group is one head, the mean is the head itself, and the model
# is unchanged.
assert np.allclose(converted(4)(test[0][:4]).data, mha(test[0][:4]).data)

# %%
# Uptraining
# ----------
before, after, scratch, curves = {}, {}, {}, {}
for G in (4, 2, 1):
    lm = converted(G)
    before[f"G={G}"] = task_loss(lm, *test).item()
    curves[f"G={G}, uptrained"] = fit_task(lm, "recall", 8, steps=60, seed=1).losses
    after[f"G={G}"] = task_loss(lm, *test).item()
    attention = functools.partial(GroupedQueryAttention, n_kv_heads=G)
    fresh = TransformerLM(16, 32, 2, 4, 64, seed=0, attention=attention)
    curves[f"G={G}, scratch"] = fit_task(fresh, "recall", 8, steps=60, seed=1).losses
    scratch[f"G={G}"] = task_loss(fresh, *test).item()
print("loss after conversion:", {k: round(v, 3) for k, v in before.items()})
print("after 60 uptraining steps:", {k: round(v, 3) for k, v in after.items()})
print("after 60 steps from scratch:", {k: round(v, 3) for k, v in scratch.items()})
assert before["G=2"] > 1.0 and before["G=1"] > 1.0
assert max(after.values()) < 0.05
assert all(after[k] < scratch[k] / 10 for k in after)

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
plot_bars(before, axes[0], ylabel="test loss", title="right after conversion")
plot_bars(after, axes[1], ylabel="test loss", title="after 60 uptraining steps")
plot_curves(curves, axes[2], logy=True, title="uptraining against scratch")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Replace mean-pooling with keeping the first head of each group, and compare the loss
# right after conversion. See :doc:`/exercises/attention`.
