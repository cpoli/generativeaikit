r"""
Explaining scaling laws (2021)
==============================

Bahri et al. asked why losses are power laws at all, and found two different reasons. A
resource can be too small to *resolve* the target: the exponent is then set by the data,
through the decay of their spectrum. Or the resource is plentiful, and what remains is
random *variance* around the infinite limit, which falls as the inverse of the resource
for any data.

Linear regression shows both. The inputs have variance :math:`i^{-1-\alpha}` along
direction :math:`i`, and the student sees them through :math:`P` random projections.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

sc = generativeaikit.scaling

# %%
# Resolution-limited: the spectrum sets the exponent
# --------------------------------------------------
# Make one resource scarce and the other plentiful. With :math:`\alpha = 1`, theory gives
# :math:`L \propto D^{-1}` for a wide student and :math:`L \propto P^{-1}` with much data.
sizes = [8, 16, 32, 64, 128]
by_data = np.array([sc.spectral_regression_loss(n, 1000, trials=6) for n in sizes])
by_width = np.array([sc.spectral_regression_loss(1000, p, trials=6) for p in sizes])


def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


print(f"exponent in data  {slope(sizes, by_data):.2f}")
print(f"exponent in width {slope(sizes, by_width):.2f}")
assert np.isclose(slope(sizes, by_data), -1, atol=0.05)
assert np.isclose(slope(sizes, by_width), -1, atol=0.1)

# %%
# Variance-limited: always one over the width
# -------------------------------------------
# Fix 16 training points and widen the student far past them. The loss settles at the value
# of the infinitely wide student, and the excess over it falls as :math:`1/P`. A slower
# spectrum, :math:`\alpha = 0.5`, changes the size of the excess but not its exponent.
widths = [32, 64, 128, 256, 512]
excess = {}
for alpha in (0.5, 1.0):
    limit = sc.spectral_regression_loss(16, None, alpha=alpha, dim=500, trials=40)
    losses = [sc.spectral_regression_loss(16, p, alpha=alpha, dim=500, trials=40) for p in widths]
    excess[alpha] = np.array(losses) - limit
    tail = slope(widths[2:], excess[alpha][2:])
    print(f"alpha = {alpha}: excess falls as P^{tail:.2f}")
    assert np.isclose(tail, -1, atol=0.12)

# %%
# Two regimes, two reasons
# ------------------------
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
axes[0].loglog(sizes, by_data, "o-", label="data $D$, wide student")
axes[0].loglog(sizes, by_width, "s-", label="width $P$, much data")
axes[0].loglog(sizes, by_data[0] * sizes[0] / np.array(sizes), "k--", lw=1, label="slope $-1$")
axes[0].set(xlabel="scarce resource", ylabel="test loss", title="Resolution-limited")
for alpha, values in excess.items():
    axes[1].loglog(widths, values, "o-", label=rf"$\alpha = {alpha}$")
guide = excess[1.0][-1] * widths[-1] / np.array(widths)
axes[1].loglog(widths, guide, "k--", lw=1, label="slope $-1$")
axes[1].set(xlabel="width $P$", ylabel="loss above infinite width", title="Variance-limited")
axes[1].set_xticks(widths, [str(p) for p in widths])
axes[1].minorticks_off()
for ax in axes:
    ax.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Repeat the resolution-limited sweep with ``alpha=0.5``. Which exponent do you expect, and
# is it the same in data and in width?
#
# A worked solution is in :doc:`/exercises/scaling`.
