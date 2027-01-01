r"""
Trust regions and generalized advantages (2015)
===============================================

Two papers by Schulman et al. made policy gradients dependable, and PPO is their
simplification. Trust region policy optimization (TRPO) limits how far one update may move
the policy,

.. math::

   \max_\theta\; \mathbb{E}\!\left[\frac{\pi_\theta(a|s)}{\pi_{\text{old}}(a|s)}
   \hat A(s, a)\right] \quad \text{subject to} \quad
   \mathbb{E}\big[\mathrm{KL}(\pi_{\text{old}} \,\|\, \pi_\theta)\big] \le \delta .

Generalized advantage estimation (GAE) supplies :math:`\hat A`, mixing estimates over all
horizons with one parameter :math:`\lambda`:

.. math::

   \hat A_t = \sum_{l \ge 0} (\gamma\lambda)^l \delta_{t+l}, \qquad
   \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t).
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

al = generativeaikit.alignment

# %%
# A chain that can be solved exactly
# ----------------------------------
# Eight states in a row, two actions (left, right) that go the wrong way one time in ten,
# and a reward of 1 whenever the last state is reached. Every value is a linear solve.

N, START, GAMMA = 8, 2, 0.95
move = np.zeros((N, 2, N))
for s in range(N):
    for a, step in enumerate((-1, 1)):
        move[s, a, np.clip(s + step, 0, N - 1)] += 0.9
        move[s, a, np.clip(s - step, 0, N - 1)] += 0.1
reward = (np.arange(N) == N - 1).astype(float)


def solve(logits):
    """Policy, advantages, visit frequencies and return of a softmax policy."""
    pi = np.exp(logits - logits.max(axis=1, keepdims=True))
    pi /= pi.sum(axis=1, keepdims=True)
    chain = np.einsum("sa,sat->st", pi, move)
    v = np.linalg.solve(np.eye(N) - GAMMA * chain, chain @ reward)
    visits = (1 - GAMMA) * np.linalg.inv(np.eye(N) - GAMMA * chain)[START]
    return pi, v, move @ (reward + GAMMA * v) - v[:, None], visits, (1 - GAMMA) * v[START]


# %%
# Generalized advantages: bias against variance
# ---------------------------------------------
# The learned value function is never right. Here it is off by random errors, half as large
# as the values. Small :math:`\lambda` trusts it, large :math:`\lambda` trusts the noisy
# return.

rng = np.random.default_rng(0)
pi, v, adv, _, _ = solve(np.zeros((N, 2)))
v_hat = v + 0.5 * np.abs(v).mean() * np.random.default_rng(1).normal(size=N)
n, horizon = 4000, 100
states, rewards = np.full((n, horizon + 1), START), np.zeros((n, horizon))
first = rng.integers(0, 2, n)
for t in range(horizon):
    a = first if t == 0 else (rng.random(n) < pi[states[:, t], 1]).astype(int)
    slips = np.where(rng.random(n) < 0.1, -1, 1)
    states[:, t + 1] = np.clip(states[:, t] + slips * (2 * a - 1), 0, N - 1)
    rewards[:, t] = reward[states[:, t + 1]]

lams = np.array([0.0, 0.3, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0])
bias, spread = [], []
for lam in lams:
    est = al.gae(rewards, v_hat[states], GAMMA, lam)[:, 0]
    gap = est[first == 1].mean() - est[first == 0].mean()
    bias.append(gap - (adv[START, 1] - adv[START, 0]))
    spread.append(np.sqrt(np.mean([est[first == k].var() for k in (0, 1)])))
bias, spread = np.array(bias), np.array(spread)
rmse = np.sqrt(bias**2 + 4 * spread**2 / 32)  # two means of 16 samples each, and 4/32 = 2/16
for row in zip(lams, bias, spread, rmse, strict=True):
    print("lambda {:.2f}: bias {:+.2f}, std {:.2f}, error with 16 samples {:.2f}".format(*row))
best = lams[rmse.argmin()]
print(f"best lambda: {best}")
assert 0.6 < best < 1.0 and abs(bias[0]) > 10 * abs(bias[-1])

# %%
# Trust region against plain gradient steps
# -----------------------------------------
# Exact gradients, so any difference is due to the step. The policy starts by preferring
# left. A plain gradient step is too short while the policy is bad and far too long soon
# after; TRPO measures the step in nats.


def climb(rule, size, steps=30):
    """Returns and KL divergences of a run with one update rule."""
    logits = np.zeros((N, 2))
    logits[:, 0] = 1.0
    returns, kls = [solve(logits)[4]], []
    for _ in range(steps):
        pi, _, adv, visits, _ = solve(logits)
        grad = visits[:, None] * pi * adv

        def surrogate(z, w=visits[:, None] * adv):
            p = np.exp(z - z.max(axis=1, keepdims=True))
            return float((w * p / p.sum(axis=1, keepdims=True)).sum())

        if rule == "TRPO":
            new = al.trust_region_step(logits, grad, visits, surrogate, delta=size)
        else:
            new = logits + size * grad
        kls.append(al.policy_kl(logits, new, visits))
        logits = new
        returns.append(solve(logits)[4])
    return np.array(returns), np.array(kls)


runs = {(r, s): climb(r, s) for r, s in [("gradient", 10), ("gradient", 1000), ("TRPO", 0.01)]}
for (rule, size), (returns, kls) in runs.items():
    print(f"{rule} {size}: return after 10 steps {returns[10]:.3f}, largest KL {kls.max():.3f}")
assert runs["TRPO", 0.01][1].max() < 0.0105
assert runs["TRPO", 0.01][0][10] > 10 * runs["gradient", 10][0][10]

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
axes[0].plot(lams, np.abs(bias), "o-", color="#94a3b8", label="|bias|")
axes[0].plot(lams, spread / np.sqrt(8), "s-", color="#f59e0b", label="standard error, 16 samples")
axes[0].plot(lams, rmse, "^-", color="#2563eb", label="total error")
axes[0].set_xlabel(r"$\lambda$")
axes[0].set_title("GAE: bias against variance")
axes[0].legend()
styles = ["#94a3b8", "#f59e0b", "#2563eb"]
for (key, (returns, kls)), color in zip(runs.items(), styles, strict=True):
    label = rf"TRPO, $\delta$ = {key[1]}" if key[0] == "TRPO" else f"gradient, step {key[1]}"
    axes[1].plot(returns, color=color, label=label)
    axes[2].semilogy(np.maximum(kls, 1e-7), color=color, label=label)
axes[1].set_title("return")
axes[2].axhline(0.01, color="k", ls=":", lw=1)
axes[2].set_title("KL of each update (nats)")
for ax in axes[1:]:
    ax.set_xlabel("update")
    ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that :math:`\lambda = 0` gives the one-step error :math:`\delta_t` and that
# :math:`\lambda = 1` gives the discounted return minus :math:`V(s_t)`. Check both with
# ``al.gae``.
#
# A worked solution is in :doc:`/exercises/alignment`.
