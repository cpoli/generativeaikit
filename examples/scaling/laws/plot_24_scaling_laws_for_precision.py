r"""
Scaling laws for precision (2024)
=================================

Models are trained at high precision and often deployed at 4 bits or fewer. Kumar et al.
measured what the rounding costs, and found that it grows with the training data:

.. math:: \delta = C\, \frac{D^{\gamma_D}}{N^{\gamma_N}}\, e^{-P / \gamma_\mathrm{post}}

for :math:`D` tokens, :math:`N` parameters and :math:`P` bits. A model that has packed more into
its weights loses more when they are rounded, so longer training can end in a worse model.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

sc = generativeaikit.scaling

# %%
# Round trained models
# --------------------
# The checkpoint holds 18 Shakespeare models, three sizes at six run lengths, and the loss
# each gains when its weight matrices are rounded to 3-8 bits. At 6 and 8 bits the loss is
# too small to tell from evaluation noise, so the fit uses 3, 4 and 5.
table = sc.checkpoint_table("precision")
coarse = table["bits"] <= 5
delta = table["degradation"][:, coarse]
N, P = np.meshgrid(table["params"], table["bits"][coarse], indexing="ij")
D, _ = np.meshgrid(table["tokens"], table["bits"][coarse], indexing="ij")
fit = sc.fit_precision(N.ravel(), D.ravel(), P.ravel(), delta.ravel())
print(
    f"gamma_D = {fit.gamma_D:.2f}, gamma_N = {fit.gamma_N:.2f}, gamma_post = {fit.gamma_post:.2f}"
)
print(f"one more bit divides the added loss by {np.exp(1 / fit.gamma_post):.1f}")
assert fit.gamma_D > 0.5
assert np.exp(1 / fit.gamma_post) > 2.5

# %%
# More training, worse model
# --------------------------
# At full precision every run improves with more tokens. Rounded to 3 bits, each size has a
# best run length, after which training makes the rounded model worse.
sizes = np.unique(table["params"])
for size in sizes:
    rows = table["params"] == size
    full, rounded = table["loss"][rows], table["loss"][rows] + table["degradation"][rows, 0]
    best = int(np.argmin(rounded))
    print(f"N = {size:6.0f}: best 3-bit model after {table['tokens'][rows][best]:.0f} tokens")
    assert np.all(np.diff(full) < 0)
    assert 0 < best < rounded.size - 1
    assert rounded[-1] > rounded[best] + 0.3

# %%
# What the rounding costs
# -----------------------
# These models differ from the paper in one respect: larger ones are no more robust. Here
# :math:`\gamma_N` comes out at zero, so one line fits all three sizes, where the paper finds
# it positive.
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
for i, size in enumerate(sizes):
    rows = table["params"] == size
    tokens, full = table["tokens"][rows], table["loss"][rows]
    axes[0].loglog(
        tokens, table["degradation"][rows, 0], "o", color=f"C{i}", label=f"N = {size:.0f}"
    )
    axes[1].semilogx(tokens, full, "--", color=f"C{i}")
    axes[1].semilogx(tokens, full + table["degradation"][rows, 0], "o-", color=f"C{i}")
axes[0].loglog(tokens, fit.predict(sizes[1], tokens, 3), "k-", lw=1, label="fit")
axes[0].set(xlabel="training tokens", ylabel="added loss (nats)", title="Cost of 3 bits")
axes[1].plot([], [], "k--", label="full precision")
axes[1].plot([], [], "ko-", label="3 bits")
axes[1].set(xlabel="training tokens", ylabel="validation loss (nats)", title="Overtrained to round")
for ax in axes:
    ax.set_xticks([2e5, 1e6, 4e6], ["200k", "1M", "4M"])
    ax.minorticks_off()
    ax.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Find the best run length for each size at 4 bits. Does one more bit allow longer training?
#
# A worked solution is in :doc:`/exercises/scaling`.
