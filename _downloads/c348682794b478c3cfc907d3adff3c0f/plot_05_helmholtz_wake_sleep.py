r"""
The Helmholtz machine and wake-sleep (1995)
===========================================

Dayan, Hinton, Neal and Zemel paired a top-down generative net :math:`p` with a
bottom-up recognition net :math:`q` and trained both with local delta rules. In the
wake phase :math:`q` infers causes of real data and :math:`p` learns to regenerate
them; in the sleep phase :math:`p` dreams and :math:`q` learns to invert the dreams:

.. math::

    \text{wake: } \max_p\ \mathbb{E}_{x \sim \text{data},\, h \sim q(h \mid x)} \log p(x, h),
    \qquad
    \text{sleep: } \max_q\ \mathbb{E}_{(x, h) \sim p} \log q(h \mid x).

The wake phase climbs the variational bound that the VAE would later optimise
directly. The task is Hinton's bars problem on 3x3 images, whose exact distribution is
known, so the fit is measured as :math:`\mathrm{KL}(\text{data} \,\|\, p)` in bits.
"""

# %%
import matplotlib.pyplot as plt

from generativeaikit import autoencoders as ae
from generativeaikit.autoencoders.visualizers import plot_curves, plot_image_grid

# %%
# Wake-sleep on the bars
# ----------------------
# A 9-6-1 machine: one top unit can choose the orientation, the six middle units the bars.

target = ae.bars_distribution(3)
data = ae.bars(2000, size=3, seed=0)
r = ae.wake_sleep(ae.init_helmholtz((9, 6, 1), seed=0), data, steps=2000, lr=0.2,
                  target=target, log_every=100, seed=0)  # fmt: skip
print(f"KL(data || model): {r.kl_bits[0]:.2f} -> {r.kl_bits[-1]:.2f} bits"
      f" (data entropy {target.entropy_bits:.2f} bits)")  # fmt: skip
assert r.kl_bits[0] > 6.0 and r.kl_bits[-1] < 2.5
assert (r.kl_bits > 0).all()  # Gibbs' inequality

# %%
# Dreams
# ------
# Ancestral samples of the generative net, top layer first.

dreams = ae.helmholtz_sample(r.machine, 24, seed=1)[0]

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
plot_curves({"wake-sleep": (r.steps, r.kl_bits)}, reference=0.0, reference_label="perfect fit",
            ylabel="KL (bits)", ax=left)  # fmt: skip
plot_image_grid(dreams.reshape(24, 3, 3), ncols=6, title="dreams", ax=right)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Replace the 9-6-1 machine by a 9-6 machine with no top layer of its own. Which
# property of the bars problem can it no longer represent, and how does the final KL
# change?
#
# A worked solution is in :doc:`/exercises/autoencoders`.
