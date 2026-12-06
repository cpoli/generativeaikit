r"""
Muon: orthogonalized momentum (Jordan et al., 2024)
===================================================

The gradient of a weight matrix is usually close to low rank: a few
directions dominate and the rest barely move. Muon takes the momentum
:math:`M` of each hidden weight matrix and replaces it by the nearest
semi-orthogonal matrix, so every direction gets the same step:

.. math::

   M = U S V^\top \;\mapsto\; U V^\top,
   \qquad W \leftarrow W - \eta \sqrt{\max(1, \tfrac{\text{rows}}{\text{cols}})}\; U V^\top.

An SVD every step is too slow, so :math:`UV^\top` comes from five steps of a
Newton–Schulz iteration that uses only matrix products. Embeddings, the output
head and every vector stay with AdamW. Muon set speed records for small GPT
training runs, and Liu et al. (2025) scaled it to large language models.

Look at what Newton–Schulz does to the singular values, then train the same
Transformer on Shakespeare with AdamW alone and with Muon on its hidden
matrices.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import shakespeare_ids, windows
from generativeaikit.pretraining.visualizers import plot_curves

T, STEPS = 32, 600
checks = np.arange(100, STEPS + 1, 100)

tok, ids = shakespeare_ids("train")
_, val = shakespeare_ids("val")
held_out = pt.causal_lm(windows(val, T + 1, 256, np.random.default_rng(3)))

# %%
# Newton–Schulz
# -------------
# A matrix with a few large singular values, as a gradient tends to have.

rng = np.random.default_rng(0)
U, _ = np.linalg.qr(rng.normal(size=(32, 32)))
V, _ = np.linalg.qr(rng.normal(size=(32, 32)))
G = U @ np.diag(np.geomspace(10.0, 0.1, 32)) @ V.T
spectra = {
    "gradient (scaled)": np.linalg.svd(G / np.linalg.norm(G), compute_uv=False),
    "cubic, 30 steps": np.linalg.svd(
        pt.newton_schulz(G, 30, coefficients=(1.5, -0.5, 0)), compute_uv=False
    ),
    "Muon's quintic, 5 steps": np.linalg.svd(pt.newton_schulz(G), compute_uv=False),
}
for name, s in spectra.items():
    print(f"{name:24s} singular values from {s.min():.3f} to {s.max():.3f}")
quintic = spectra["Muon's quintic, 5 steps"]
# Five quintic steps squeeze a hundredfold spread into a band around 1.
assert quintic.min() > 0.6 and quintic.max() < 1.2

# %%
# AdamW against Muon
# ------------------


def train(optimizer):
    model = pt.TinyTransformer(tok.vocab_size, 32, 2, 4, T, seed=0)
    if optimizer == "AdamW":
        opt = nn.AdamW(model.parameters(), lr=3e-3)
    else:
        hidden, other = pt.muon_param_groups(model)
        opt = pt.OptimizerGroup([pt.Muon(hidden, lr=0.02), nn.AdamW(other, lr=3e-3)], [1.0, 0.15])
    rng = np.random.default_rng(0)
    losses, held = [], []
    for step in range(1, STEPS + 1):
        opt.zero_grad()
        loss = pt.objective_loss(model, pt.causal_lm(windows(ids, T + 1, 16, rng)))
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step in checks:
            with nn.no_grad():
                held.append(pt.objective_loss(model, held_out).item())
    return np.array(losses), np.array(held)


runs = {name: train(name) for name in ("AdamW", "Muon + AdamW")}
for name, (_, held) in runs.items():
    print(f"{name:13s} held-out loss every 100 steps", held.round(3))
adam, muon = (held for _, held in runs.values())
# Muon is ahead at every check and finishes clearly lower.
assert np.all(muon < adam)
assert muon[-1] < adam[-1] - 0.08

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
for name, s in spectra.items():
    axes[0].semilogy(s, ".-", label=name)
axes[0].set_xlabel("singular value index")
axes[0].set_ylabel("singular value")
axes[0].legend(fontsize=8)
plot_curves({name: losses for name, (losses, _) in runs.items()}, ax=axes[1], smooth=20)
axes[1].set_title("training loss")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Replace Newton–Schulz by the exact :math:`UV^\top` from an SVD. Is the
# training curve any better, and how much slower is each step?
#
# A worked solution is in :doc:`/exercises/pretraining`.
