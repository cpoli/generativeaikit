r"""
Relativistic GAN and R3GAN (2018, 2024)
=======================================

An ordinary discriminator judges one sample at a time. Alexia
Jolicoeur-Martineau let it judge a pair: is the real sample more realistic than
the generated one? In the paired form both players use only differences of the
critic :math:`C`:

.. math::

   L_D = \mathbb{E}\big[\mathrm{softplus}(C(G(z)) - C(x))\big], \qquad
   L_G = \mathbb{E}\big[\mathrm{softplus}(C(x) - C(G(z)))\big].

R3GAN, by Yiwen Huang and co-authors, adds gradient penalties on the real
samples (R1) and on the generated ones (R2). Find the optimal critic, see why
the loss alone still does not converge, and train with both penalties.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit import neural as nn
from generativeaikit.adversarial.visualizers import plots

# %%
# The optimal critic
# ------------------
# Take three outcomes and give the critic one free number for each. Use every
# pair of ten real and ten generated samples, in the exact proportions of
# :math:`p` and :math:`q`. The critic learns :math:`\log p/q`, as in an
# ordinary GAN, but only up to a constant.

p, q = np.array([0.5, 0.3, 0.2]), np.array([0.1, 0.3, 0.6])
real = np.repeat(np.arange(3), [5, 3, 2])
fake = np.repeat(np.arange(3), [1, 3, 6])
one_hot = np.eye(3)
pairs_real = nn.Tensor(one_hot[np.repeat(real, 10)])
pairs_fake = nn.Tensor(one_hot[np.tile(fake, 10)])

critic = nn.Tensor(np.zeros((3, 1)), requires_grad=True)
for _ in range(3000):
    critic.grad = None
    adv.discriminator_loss(pairs_real @ critic, pairs_fake @ critic, "relativistic").backward()
    critic.data -= 2.0 * critic.grad
learned = critic.data.ravel() - critic.data.mean()
exact = np.log(p / q) - np.log(p / q).mean()
print("learned ", learned.round(4))
print("log p/q ", exact.round(4))
assert np.allclose(learned, exact, rtol=1e-6)

# %%
# The generator sees the real samples
# -----------------------------------
# The nonsaturating generator loss depends on the generated samples only. Here
# the gradient on a generated sample also depends on the real one it is paired
# with: it is strong if the real sample is rated higher, and weak if the
# generated sample already wins.

gradients = {}
for rated in (-4.0, 0.0, 4.0):
    generated = nn.Tensor(np.zeros(1), requires_grad=True)
    adv.generator_loss(generated, "relativistic", real=nn.Tensor(np.array([rated]))).backward()
    gradients[rated] = abs(generated.grad[0])
    print(f"real sample rated {rated:+.0f}: gradient {gradients[rated]:.3f}")
assert np.allclose(list(gradients.values()), 1 / (1 + np.exp([4.0, 0.0, -4.0])), rtol=1e-6)

# %%
# Why R3GAN needs the penalties
# -----------------------------
# Put the data at 0, the generator at :math:`\theta`, and use the critic
# :math:`C(x) = \psi x`. Then :math:`C(x) - C(G(z)) = -\psi\theta`, and the
# relativistic game has the same gradients as the ordinary Dirac-GAN. Without a
# penalty it spirals outwards. R1 and R2 are both :math:`\gamma \psi^2 / 2`
# here, so together they act like R1 with weight :math:`2\gamma`.

psi, theta = nn.Tensor(np.array(0.7), requires_grad=True), 1.3
adv.discriminator_loss(psi * nn.Tensor(np.zeros(1)), psi * nn.Tensor(np.array([theta]))).backward()
ordinary = float(psi.grad)
psi.grad = None
adv.discriminator_loss(
    psi * nn.Tensor(np.zeros(1)), psi * nn.Tensor(np.array([theta])), "relativistic"
).backward()
assert np.isclose(float(psi.grad), ordinary, rtol=1e-6)

gamma = 0.25
spiral = adv.dirac_gan(1.0, 1.0, steps=300, lr=0.1)
damped = adv.dirac_gan(1.0, 1.0, steps=300, lr=0.1, gamma=2 * gamma)
print(f"distance to equilibrium: {spiral.distance[-1]:.2f} without, {damped.distance[-1]:.4f} with")
assert spiral.distance[-1] > spiral.distance[0] and damped.distance[-1] < 0.01

# %%
# Training on a ring of Gaussians
# -------------------------------
# With both penalties the loss covers all eight modes. So do the ordinary
# losses with R1 on this easy problem: the run shows that the recipe trains, not
# that it is better. The paper's evidence is on images, where it reports that
# the simpler loss and modern networks replace StyleGAN2's collection of tricks.

G = adv.mlp_generator(2, hidden=32, rng=0)
D = adv.Critic([2, 32, 32, 1], rng=10)
sample_real, means = adv.mixture_sampler(8), adv.mixture_means(8)
options = {"steps": 3000, "batch": 64, "lr_g": 2e-3, "lr_d": 2e-3, "seed": 0}
run = adv.train_gan(G, D, sample_real, 2, loss="relativistic", r1=0.1, r2=0.1, **options)
coverage = adv.mode_coverage(run.final_samples, means, scale=0.05)
print(f"{coverage.covered} of 8 modes, {coverage.high_quality:.0%} of samples near a mode")
assert coverage.covered == 8 and coverage.high_quality > 0.5

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
position = np.arange(3)
axes[0].bar(position - 0.2, exact, width=0.4, label=r"$\log p/q$, centred")
axes[0].bar(position + 0.2, learned, width=0.4, label="learned critic, centred")
axes[0].axhline(0, color="0.6", lw=0.8)
axes[0].set(xticks=position, xlabel="outcome", ylabel="critic", title="The optimal critic")
axes[0].legend()
trajectories = {"no penalty": spiral, "R1 and R2": damped}
plots.plot_trajectories(trajectories, ax=axes[1])
axes[1].set_title("Relativistic Dirac-GAN")
real_points = sample_real(np.random.default_rng(1), 500)
plots.plot_samples_2d(run.final_samples, means=means, real=real_points, ax=axes[2])
axes[2].set_title(f"Ring of Gaussians: {coverage.covered} of 8 modes")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Let the real samples be :math:`N(\mu, 1)` and the generated ones
# :math:`N(0, 1)`. What is the optimal critic, and what are the two losses at
# that critic? Compare the generator loss with that of an ordinary minimax GAN
# as :math:`\mu` grows.
#
# A worked solution is in :doc:`/exercises/adversarial`.
