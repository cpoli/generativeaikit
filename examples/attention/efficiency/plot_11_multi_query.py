r"""
Multi-query attention (Shazeer, 2019)
=====================================

Generating one token re-reads the cached keys and values of every earlier token, so at
decode time memory bandwidth, not arithmetic, limits a transformer. Shazeer keeps a
query per head but shares a single key head and value head among all of them,

.. math::

   \text{head}_h = \operatorname{softmax}\!\left(\frac{Q_h K^\top}{\sqrt{d_k}}\right) V,
   \qquad K = X W_K, \; V = X W_V \text{ shared by every } h ,

which divides the cache by the number of heads :math:`H`. The paper reports much faster
incremental decoding with a small loss in quality.

Here a 4-head model and its multi-query version are trained on associative recall with
8 pairs. The MLP of the multi-query model is widened to match the parameter count, so
any difference in quality comes from sharing the key-value head.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.attention import (
    MultiQueryAttention,
    TransformerLM,
    cache_bytes,
    fit_task,
    task_accuracy,
    task_batch,
    task_loss,
)
from generativeaikit.attention.visualizers import plot_bars, plot_curves

# %%
# Equal parameters
# ----------------
# Sharing saves :math:`2 (d + 1)(d - d_k)` weights per layer; at :math:`d = 32` and
# :math:`d_k = 8` that is 1584, or 24 hidden units of the MLP.
variants = {"MHA": (None, 128), "MQA": (MultiQueryAttention, 152)}
models = {
    name: TransformerLM(16, 32, 2, 4, 64, seed=0, attention=att, mlp_hidden=hidden)
    for name, (att, hidden) in variants.items()
}
params = {name: lm.non_embedding_parameters() for name, lm in models.items()}
print("non-embedding parameters:", params)
assert abs(params["MQA"] - params["MHA"]) / params["MHA"] < 0.005

# %%
# The cache
# ---------
# Per token and layer the cache holds :math:`2 H d_k` numbers for multi-head attention and
# :math:`2 d_k` with one shared head.
test = task_batch("recall", 512, 8, seed=999)
T = test[0].shape[1]
nbytes = {}
for name, lm in models.items():
    cache = lm.new_cache()
    with nn.no_grad():
        lm(test[0][:1], kv_cache=cache)
    nbytes[name] = cache_bytes(cache)
print("cache bytes for", T, "tokens:", nbytes)
assert nbytes["MHA"] == 2 * 2 * 4 * 8 * T * 8
assert nbytes["MQA"] == nbytes["MHA"] // 4

# %%
# Decoding with the shared cache
# ------------------------------
# Feeding one token at a time through the cache gives the same logits as a full pass.
lm = models["MQA"]
ids = test[0][:2]
cache = lm.new_cache()
with nn.no_grad():
    full = lm(ids).data
    steps = [lm(ids[:, t : t + 1], kv_cache=cache).data for t in range(ids.shape[1])]
assert np.allclose(np.concatenate(steps, axis=1), full)

# %%
# Quality
# -------
losses, loss, accuracy = {}, {}, {}
for name, lm in models.items():
    losses[name] = fit_task(lm, "recall", 8, steps=600, seed=0).losses
    loss[name] = task_loss(lm, *test).item()
    accuracy[name] = task_accuracy(lm, *test)
print("test loss:", {k: round(v, 3) for k, v in loss.items()})
print("test accuracy:", {k: round(v, 3) for k, v in accuracy.items()})
assert accuracy["MHA"] > 0.99
assert 0.7 < accuracy["MQA"] < accuracy["MHA"]

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
plot_bars({k: v / 1024 for k, v in nbytes.items()}, axes[0], ylabel="cache (KiB)")
plot_bars(accuracy, axes[1], ylabel="recall accuracy, 8 pairs")
plot_curves(losses, axes[2], logy=True, title="training")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Derive the parameter saving of multi-query attention per layer, and the MLP width that
# restores the count. See :doc:`/exercises/attention`.
