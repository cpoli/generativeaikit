"""Langevin dynamics as a sampler: unadjusted and annealed over noise levels.

The Langevin equation itself belongs to physicskit's statistical physics
(``https://cpoli.github.io/physicskit/history/statphys_breakthroughs.html``); here it is only
a Markov chain that needs nothing but a score.

References
----------
Roberts, G. O. & Tweedie, R. L. (1996). Exponential convergence of Langevin distributions
and their discrete approximations. Bernoulli 2(4), 341-363.
Song, Y. & Ermon, S. (2019). Generative modeling by estimating gradients of the data
distribution. NeurIPS. arXiv:1907.05600.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from generativeaikit.diffusion.core.base import FloatArray, Samples

__all__ = ["annealed_langevin", "langevin_sample"]


def langevin_sample(
    score_fn: Callable[[FloatArray], FloatArray],
    x0: FloatArray,
    step: float,
    n_steps: int,
    rng: np.random.Generator,
    save_every: int = 0,
) -> Samples:
    """The unadjusted Langevin algorithm ``x <- x + eps s(x) + sqrt(2 eps) z``.

    Its stationary law approaches ``p`` as ``eps -> 0``; for a standard normal it is
    exactly ``N(0, 2 / (2 - eps))``.

    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> out = langevin_sample(lambda x: -x, np.zeros((20000, 1)), 0.5, 200, rng)
    >>> bool(abs(out.x.var() - 2 / 1.5) < 0.05)
    True
    """
    x = np.array(x0, dtype=np.float64)
    path = [x]
    for i in range(n_steps):
        x = x + step * score_fn(x) + np.sqrt(2 * step) * rng.standard_normal(x.shape)
        if save_every and (i + 1) % save_every == 0:
            path.append(x)
    if path[-1] is not x:
        path.append(x)
    return Samples(x, np.stack(path), n_steps)


def annealed_langevin(
    score_fn: Callable[[FloatArray, float], FloatArray],
    x0: FloatArray,
    sigmas: FloatArray,
    rng: np.random.Generator,
    steps_per_level: int = 100,
    eps: float = 2e-5,
) -> Samples:
    """Song & Ermon (2019), algorithm 1: Langevin at each ``sigma_i``, largest first.

    The step at level ``i`` is ``alpha_i = eps sigma_i^2 / sigma_L^2``; ``path`` holds the
    state after each level. Large noise mixes between modes, small noise sharpens them.
    """
    x = np.array(x0, dtype=np.float64)
    path = [x]
    for sigma in sigmas:
        a = eps * float(sigma) ** 2 / float(sigmas[-1]) ** 2
        for _ in range(steps_per_level):
            x = x + 0.5 * a * score_fn(x, float(sigma)) + np.sqrt(a) * rng.standard_normal(x.shape)
        path.append(x)
    return Samples(x, np.stack(path), len(sigmas) * steps_per_level)
