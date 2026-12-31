r"""
1936 -- Canonical correlation analysis: a shared space without a network
========================================================================

Hotelling (1936) asked how two sets of variables, measured on the same people, are related.
His answer is a pair of directions, one in each set, whose projections correlate the most;
then a second pair uncorrelated with the first, and so on. Applied to pixels and word
counts, it gives images and captions a common space from two covariance matrices and one
singular value decomposition.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.multimodal import (
    caption_counts,
    cca,
    cca_from_covariance,
    cca_retrieval,
    image_text,
)

# Hotelling's own example: reading speed and power against arithmetic speed and power.
r = np.array(
    [
        [1.0, 0.6328, 0.2412, 0.0586],
        [0.6328, 1.0, -0.0553, 0.0655],
        [0.2412, -0.0553, 1.0, 0.4248],
        [0.0586, 0.0655, 0.4248, 1.0],
    ]
)
school = cca_from_covariance(r[:2, :2], r[:2, 2:], r[2:, 2:])
print("Hotelling's canonical correlations:", school.correlations.round(4))
assert np.allclose(school.correlations, [0.3945, 0.0688], atol=1e-4)

data, test = image_text(4000, seed=0), image_text(500, seed=1)
x, y = data.pixels, caption_counts(data)
tx, ty = test.pixels, caption_counts(test)


def held_out(result):
    a, b = result.project_x(tx), result.project_y(ty)
    return np.array([np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(a.shape[1])])


few, many = cca(x[:100], y[:100], 8), cca(x, y, 8)
print("100 pairs, training:", few.correlations.round(2))
print("100 pairs, held out:", held_out(few).round(2))
print("4000 pairs, training:", many.correlations.round(2))
print("4000 pairs, held out:", held_out(many).round(2))
found = cca_retrieval(cca(x, y, 12), tx, ty)
chance = float(np.mean([np.isclose(ty, row).all(axis=1).mean() for row in ty]))
print(f"right caption found among 500: {found:.2f}, by chance {chance:.3f}")
assert few.correlations.min() > 0.95 and held_out(few).mean() < 0.7
assert np.allclose(held_out(many), many.correlations, atol=0.1)
assert found > 0.8

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
direction = np.arange(1, 9)
for result, name, colour in ((few, "100 pairs", "tab:red"), (many, "4000 pairs", "tab:blue")):
    ax1.plot(direction, result.correlations, "o--", color=colour, label=f"{name}, training")
    ax1.plot(direction, held_out(result), "o-", color=colour, label=f"{name}, held out")
ax1.set_xlabel("direction")
ax1.set_ylabel("correlation")
ax1.set_ylim(0, 1.05)
ax1.legend(fontsize=8)
u, v = many.project_x(tx)[:, 0], many.project_y(ty)[:, 0]
for size, name in enumerate(("small", "large")):
    ax2.scatter(u[test.size == size], v[test.size == size], s=10, label=name)
ax2.set_xlabel("image, first direction")
ax2.set_ylabel("caption, first direction")
ax2.legend(title="shape")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# With 100 pairs, how does ``reg`` change the training and held-out correlations?
# See :doc:`/exercises/multimodal`.
