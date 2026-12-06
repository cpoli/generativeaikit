r"""
Multi-head latent attention (DeepSeek-AI, 2024)
===============================================

Grouped-query attention shrinks the cache by sharing heads. DeepSeek-V2 instead caches
one low-rank latent per token and rebuilds every head's keys and values from it,

.. math::

   c_t = W^{DKV} x_t \in \mathbb{R}^{d_c}, \qquad
   k_t = W^{UK} c_t, \quad v_t = W^{UV} c_t ,

so the cache holds :math:`d_c` numbers per token and layer instead of :math:`2 H d_k`.
The paper chooses :math:`d_c = 4 d_k` and reports a much smaller cache than multi-head
attention with better quality, using a separate decoupled rotary key (left out here, so
these models use learned absolute positions).

Here five variants of the same 2-layer model, with the MLP width adjusted to equal
parameter counts, are trained on 8-pair recall: cache bytes against test loss. At this
tiny scale sharing heads keeps more quality per byte than the latent; the paper's
advantage is reported for large models.
"""

# %%
import functools

import matplotlib.pyplot as plt

from generativeaikit import neural as nn
from generativeaikit.attention import (
    GroupedQueryAttention,
    MultiHeadLatentAttention,
    MultiQueryAttention,
    TransformerLM,
    cache_bytes,
    fit_task,
    task_accuracy,
    task_batch,
    task_loss,
)
from generativeaikit.attention.visualizers import plot_curves, plot_tradeoff

# %%
# Five variants at equal parameters
# ---------------------------------
variants = {
    "MHA": (None, 128),
    "GQA-2": (functools.partial(GroupedQueryAttention, n_kv_heads=2), 144),
    "MQA": (MultiQueryAttention, 152),
    "MLA-16": (functools.partial(MultiHeadLatentAttention, d_latent=16), 136),
    "MLA-8": (functools.partial(MultiHeadLatentAttention, d_latent=8), 148),
}
models = {
    name: TransformerLM(16, 32, 2, 4, 64, seed=0, attention=att, mlp_hidden=hidden)
    for name, (att, hidden) in variants.items()
}
params = {name: lm.non_embedding_parameters() for name, lm in models.items()}
print("non-embedding parameters:", params)
assert max(params.values()) - min(params.values()) < 0.005 * params["MHA"]

# %%
# The cache
# ---------
# The latent is :math:`d_c` numbers per token and layer: :math:`d_c = 16` matches the
# single shared head of multi-query attention, :math:`2 d_k`.
test = task_batch("recall", 512, 8, seed=999)
T = test[0].shape[1]
nbytes = {}
for name, lm in models.items():
    cache = lm.new_cache()
    with nn.no_grad():
        lm(test[0][:1], kv_cache=cache)
    nbytes[name] = cache_bytes(cache)
print("cache bytes:", nbytes)
assert nbytes["MLA-8"] == 2 * 8 * T * 8
assert nbytes["MLA-16"] == nbytes["MQA"] == nbytes["MHA"] // 4

# %%
# Cache against quality
# ---------------------
losses, loss, accuracy = {}, {}, {}
for name, lm in models.items():
    losses[name] = fit_task(lm, "recall", 8, steps=600, seed=0).losses
    loss[name] = task_loss(lm, *test).item()
    accuracy[name] = task_accuracy(lm, *test)
print("test loss:", {k: round(v, 3) for k, v in loss.items()})
print("test accuracy:", {k: round(v, 3) for k, v in accuracy.items()})
assert accuracy["MHA"] > 0.99 and accuracy["GQA-2"] > 0.99
# Which latent size wins varies with the seed; that neither beats one shared head does not.
assert max(accuracy["MLA-8"], accuracy["MLA-16"]) <= accuracy["MQA"]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
plot_tradeoff({k: v / 1024 for k, v in nbytes.items()}, loss, axes[0], ylabel="test loss")
axes[0].set_xlabel("cache for 18 tokens (KiB)")
plot_curves(losses, axes[1], logy=True, title="training")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Show that the up-projection :math:`W^{UK}` can be absorbed into the query projection,
# so that scores are computed against the latents directly. See
# :doc:`/exercises/attention`.
