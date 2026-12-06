r"""
2023 -- SigLIP: a sigmoid loss for image-text pairs
===================================================

SigLIP (Zhai et al., 2023) replaces CLIP's batch-wide softmax by an independent binary
decision for every image-text pair, :math:`-\log \sigma(z_{ij}(t\, x_i \cdot y_j + b))`
with :math:`z_{ij} = \pm 1`. No normalization across the batch is needed, and the learned
bias :math:`b` starts strongly negative because almost every pair is a mismatch.
"""

# %%
import matplotlib.pyplot as plt

from generativeaikit.multimodal import (
    DualEncoder,
    image_text,
    retrieval_accuracy,
    train_dual_encoder,
)
from generativeaikit.multimodal.visualizers.plots import plot_curves

data = image_text(1500, seed=0)
test = image_text(600, seed=1)
held = {}
for kind in ("clip", "siglip"):
    for batch in (8, 32):
        m = DualEncoder(192, 16, hidden=64, scale=10.0, seed=0)
        train_dual_encoder(m, data, kind, steps=500, batch=batch, lr=3e-3, seed=0)
        held[kind, batch] = retrieval_accuracy(m, test, ~test.train)
        print(f"{kind:6s} batch {batch:2d}: held-out retrieval {held[kind, batch]:.2f}")
assert min(held.values()) > 0.3  # chance is 1/24
assert held["siglip", 32] > 0.5

m = DualEncoder(192, 16, hidden=64, scale=10.0, seed=0)
r = train_dual_encoder(m, data, "siglip", steps=500, batch=32, lr=3e-3, seed=0)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
plot_curves({"SigLIP loss": r.losses}, smooth=20, ax=ax1)
for kind in ("clip", "siglip"):
    ax2.plot([8, 32], [held[kind, 8], held[kind, 32]], "o-", label=kind)
ax2.set_xlabel("batch size")
ax2.set_ylabel("held-out retrieval")
ax2.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Start the bias at 0 instead of -10. What happens to the first hundred losses?
# See :doc:`/exercises/multimodal`.
