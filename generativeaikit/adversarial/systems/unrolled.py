"""Unrolled GANs (Metz et al. 2017): the generator looks ``K`` discriminator steps ahead.

The surrogate loss is ``f_K(theta_G) = L_G(theta_G, theta_D^K(theta_G))``, where
``theta_D^{k+1} = theta_D^k - eta grad_D L_D(theta_D^k, theta_G)``. Its gradient runs
reverse mode through the ``K`` steps. With ``a_K = grad_D L_G`` at ``theta_D^K``,

.. math::

    \\nabla f_K = \\partial_G L_G - \\eta \\sum_k H_{GD}(\\theta_D^k)\\, a_{k+1}, \\qquad
    a_k = a_{k+1} - \\eta H_{DD}(\\theta_D^k)\\, a_{k+1},

and the two Hessian-vector products of ``L_D`` come from central differences of its
gradient at ``theta_D^k +- h a`` (Pearlmutter 1994), since the engine has no double
backward. The discriminator is restored afterwards; only the generator uses the
look-ahead.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.adversarial.core.base import UnrolledGradient
from generativeaikit.adversarial.systems.losses import discriminator_loss, generator_loss

__all__ = ["unrolled_gradient", "unrolled_surrogate"]

Array = npt.NDArray[np.float64]


def _grads(loss: nn.Tensor, params: list[nn.Tensor]) -> list[Array]:
    for p in params:
        p.grad = None
    loss.backward()
    return [np.zeros_like(p.data) if p.grad is None else p.grad.copy() for p in params]


def _set(params: list[nn.Tensor], values: list[Array]) -> None:
    for p, v in zip(params, values, strict=True):
        p.data = v.copy()


def _d_loss(
    generator: nn.Module, discriminator: nn.Module, z: Array, x: Array, loss: str, attach: bool
) -> nn.Tensor:
    fake = generator(nn.Tensor(z))
    if not attach:
        fake = nn.Tensor(fake.data)
    return discriminator_loss(discriminator(nn.Tensor(x)), discriminator(fake), loss)


def _unroll(
    generator: nn.Module,
    discriminator: nn.Module,
    z: Array,
    x_real: Array,
    steps: int,
    lr: float,
    loss: str,
) -> list[list[Array]]:
    params = discriminator.parameters()
    path = []
    for _ in range(steps):
        path.append([p.data.copy() for p in params])
        g = _grads(_d_loss(generator, discriminator, z, x_real, loss, False), params)
        _set(params, [p.data - lr * gi for p, gi in zip(params, g, strict=True)])
    return path


def unrolled_surrogate(
    generator: nn.Module,
    discriminator: nn.Module,
    z: Array,
    x_real: Array,
    steps: int,
    lr: float,
    loss: str = "nonsaturating",
) -> float:
    """The generator loss after ``steps`` SGD steps of the discriminator, ``f_K``.

    The discriminator's parameters are restored before returning.

    Parameters
    ----------
    generator, discriminator : ~generativeaikit.neural.Module
        The two players. The discriminator runs in evaluation mode.
    z : ndarray
        ``(B, latent_dim)`` latents, the same for every step.
    x_real : ndarray
        A real batch, the same for every step.
    steps : int
        ``K``, the number of discriminator steps; 0 gives the ordinary generator loss.
    lr : float
        Step size of the discriminator steps.
    loss : str
        One of ``LOSSES``.

    Returns
    -------
    float
        The generator loss against the updated discriminator.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import adversarial as adv
    >>> G, D = adv.mlp_generator(2, hidden=4, depth=1), adv.Critic([2, 4, 1], rng=1)
    >>> z, x = np.zeros((3, 2)), np.ones((3, 2))
    >>> w = D.layers[0].weight.data.copy()
    >>> f = unrolled_surrogate(G, D, z, x, steps=3, lr=0.1)
    >>> bool(np.array_equal(w, D.layers[0].weight.data))
    True
    """
    params = discriminator.parameters()
    saved = [p.data.copy() for p in params]
    mode = discriminator.training
    discriminator.eval()
    try:
        _unroll(generator, discriminator, z, x_real, steps, lr, loss)
        fake = generator(nn.Tensor(z))
        return generator_loss(discriminator(fake), loss, discriminator(nn.Tensor(x_real))).item()
    finally:
        _set(params, saved)
        discriminator.train(mode)


def unrolled_gradient(
    generator: nn.Module,
    discriminator: nn.Module,
    z: Array,
    x_real: Array,
    steps: int,
    lr: float,
    loss: str = "nonsaturating",
    eps: float = 1e-5,
) -> UnrolledGradient:
    """The gradient of :func:`unrolled_surrogate` with respect to the generator parameters.

    Parameters
    ----------
    generator, discriminator : ~generativeaikit.neural.Module
        The two players. The discriminator runs in evaluation mode (so spectral
        normalization holds still) and is restored afterwards.
    z : ndarray
        ``(B, latent_dim)`` latents, the same for every unrolled step.
    x_real : ndarray
        A real batch, the same for every unrolled step.
    steps : int
        ``K``, the number of unrolled discriminator steps; 0 gives the ordinary gradient.
    lr : float
        Step size ``eta`` of the unrolled SGD steps.
    loss : str
        One of ``LOSSES``.
    eps : float
        Length ``|h a|`` of the finite-difference step in the Hessian-vector products.

    Returns
    -------
    UnrolledGradient

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit import adversarial as adv
    >>> G, D = adv.mlp_generator(2, hidden=4, depth=1), adv.Critic([2, 4, 1], rng=1)
    >>> z = np.random.default_rng(0).normal(size=(8, 2))
    >>> r = unrolled_gradient(G, D, z, np.ones((8, 2)), steps=0, lr=0.1)
    >>> all(np.array_equal(a, b) for a, b in zip(r.grads, r.first_order))
    True
    """
    g_params = generator.parameters()
    d_params = discriminator.parameters()
    saved = [p.data.copy() for p in d_params]
    mode = discriminator.training
    discriminator.eval()
    try:
        path = _unroll(generator, discriminator, z, x_real, steps, lr, loss)
        real = discriminator(nn.Tensor(x_real))
        g_loss = generator_loss(discriminator(generator(nn.Tensor(z))), loss, real)
        both = g_params + d_params
        flat = _grads(g_loss, both)
        first = flat[: len(g_params)]
        a = flat[len(g_params) :]
        grads = [g.copy() for g in first]
        for theta in reversed(path):
            norm = float(np.sqrt(sum(float(np.sum(ai * ai)) for ai in a)))
            h = eps / max(norm, 1e-12)
            sides = []
            for sign in (1.0, -1.0):
                _set(d_params, [t + sign * h * ai for t, ai in zip(theta, a, strict=True)])
                sides.append(_grads(_d_loss(generator, discriminator, z, x_real, loss, True), both))
            hvp = [(p - m) / (2 * h) for p, m in zip(*sides, strict=True)]
            grads = [g - lr * hv for g, hv in zip(grads, hvp[: len(g_params)], strict=True)]
            a = [ai - lr * hv for ai, hv in zip(a, hvp[len(g_params) :], strict=True)]
        return UnrolledGradient(
            grads=tuple(grads), surrogate_loss=g_loss.item(), first_order=tuple(first)
        )
    finally:
        _set(d_params, saved)
        discriminator.train(mode)
        for p in g_params + d_params:
            p.grad = None
