"""Two-parameter games that expose GAN training dynamics in closed form.

The **Dirac-GAN** (Mescheder, Geiger and Nowozin 2018, sec. 2): the data is a point mass at
0, the generator a point mass at ``theta`` and the discriminator ``D(x) = psi x``. With
``f(t) = -log(1 + exp(-t))`` the game is ``L(theta, psi) = f(psi theta) + f(0)``; the
discriminator ascends it, the generator descends it, and the R1 penalty
``(gamma / 2) psi^2`` (the squared gradient of ``D`` on the data) is subtracted from the
discriminator's objective. The update field and its Jacobian at the equilibrium are

.. math::

    v(\\theta, \\psi) = \\begin{pmatrix} -\\psi f'(\\psi\\theta) \\\\
    \\theta f'(\\psi\\theta) - \\gamma\\psi \\end{pmatrix}, \\qquad
    J = \\begin{pmatrix} 0 & -f'(0) \\\\ f'(0) & -\\gamma \\end{pmatrix}.

Without R1 the eigenvalues ``+-i/2`` are purely imaginary: gradient flow circles the
equilibrium, simultaneous steps spiral out and alternating steps cycle.

The **quadratic game** ``f(x, y) = -(a/2) x^2 + b x y - (c/2) y^2`` (generator ``x``
minimizes, discriminator ``y`` maximizes, with step ``ratio * lr``) shows the two-time-
scale update rule (Heusel et al. 2017): when ``b^2 > a c`` the origin is a local minimax
point that is not a Nash equilibrium, and gradient descent-ascent is stable there exactly
when ``ratio > a / c`` (Jin, Netrapalli and Jordan 2020, Prop. 26).

Two update rules look ahead, and converge where plain steps circle. With the field ``v``
and step ``h``, **extragradient** (Korpelevich 1976) evaluates the field at a trial point,
``u' = u + h v(u + h v(u))``; the **optimistic** rule (Daskalakis et al. 2018) needs one
evaluation per step, ``u_{t+1} = u_t + 2 h v(u_t) - h v(u_{t-1})``. On the bilinear game
``b x y`` (``a = c = 0``) a simultaneous step multiplies the distance to the equilibrium
by ``sqrt(1 + (h b)^2)`` and an extragradient step by ``sqrt(1 - (h b)^2 + (h b)^4)``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation
from generativeaikit.adversarial.core.base import GameTrajectory

__all__ = [
    "METHODS",
    "dirac_field",
    "dirac_gan",
    "dirac_jacobian",
    "quadratic_game",
    "quadratic_game_field",
    "quadratic_game_jacobian",
]

Array = npt.NDArray[np.float64]
Field = Callable[[float, float], Array]

METHODS = ("simultaneous", "alternating", "extragradient", "optimistic")
"""tuple of str: Update rules for the two players."""


def _sigmoid(t: float) -> float:
    return float(1 / (1 + np.exp(-t)))


def dirac_field(theta: float, psi: float, gamma: float = 0.0) -> Array:
    """The Dirac-GAN update field ``(d theta / dt, d psi / dt)``.

    Parameters
    ----------
    theta : float
        Generator parameter, the position of its point mass.
    psi : float
        Discriminator parameter, the slope of ``D(x) = psi x``.
    gamma : float
        R1 weight; 0, the default, is the unregularized GAN.

    Returns
    -------
    ndarray
        ``(2,)``: the generator's descent and the discriminator's ascent direction.

    Examples
    --------
    >>> dirac_field(0.0, 0.0).tolist()
    [-0.0, 0.0]
    >>> dirac_field(1.0, 0.0).tolist()
    [-0.0, 0.5]
    """
    slope = _sigmoid(-psi * theta)  # f'(t) = sigmoid(-t)
    return np.array([-psi * slope, theta * slope - gamma * psi])


def dirac_jacobian(gamma: float = 0.0) -> Array:
    """The Jacobian of :func:`dirac_field` at the equilibrium ``(0, 0)``.

    Parameters
    ----------
    gamma : float
        R1 weight, at least 0.

    Returns
    -------
    ndarray
        ``(2, 2)``, rows and columns ordered ``(theta, psi)``. The game is locally stable when both
        eigenvalues have a negative real part, which needs ``gamma > 0``.

    Raises
    ------
    ValueError
        ``gamma`` is negative.

    Examples
    --------
    >>> dirac_jacobian(1.0).tolist()
    [[0.0, -0.5], [0.5, -1.0]]
    """
    if gamma < 0:
        raise ValueError("gamma must be at least 0")
    return np.array([[0.0, -0.5], [0.5, -float(gamma)]])


def quadratic_game_field(
    x: float, y: float, a: float = 1.0, b: float = 2.0, c: float = 0.5, ratio: float = 1.0
) -> Array:
    """Gradient descent-ascent field ``(-df/dx, ratio df/dy)`` of the quadratic game.

    Parameters
    ----------
    x, y : float
        Generator and discriminator parameters.
    a, b, c : float
        Coefficients of ``f(x, y) = -(a/2) x^2 + b x y - (c/2) y^2``.
    ratio : float
        Discriminator-to-generator learning-rate ratio.

    Returns
    -------
    ndarray
        ``(2,)``: the update directions of ``x`` and ``y``.

    Examples
    --------
    >>> quadratic_game_field(1.0, 0.0).tolist()
    [1.0, 2.0]
    """
    return np.array([a * x - b * y, ratio * (b * x - c * y)])


def quadratic_game_jacobian(
    a: float = 1.0, b: float = 2.0, c: float = 0.5, ratio: float = 1.0
) -> Array:
    """The (constant) Jacobian of :func:`quadratic_game_field`.

    Parameters
    ----------
    a, b, c : float
        Coefficients of ``f(x, y) = -(a/2) x^2 + b x y - (c/2) y^2``.
    ratio : float
        Discriminator-to-generator learning-rate ratio.

    Returns
    -------
    ndarray
        ``(2, 2)``, rows and columns ordered ``(x, y)``.

    Examples
    --------
    >>> quadratic_game_jacobian(ratio=4.0).tolist()
    [[1.0, -2.0], [8.0, -2.0]]
    """
    return np.array([[a, -b], [ratio * b, -ratio * c]])


def _run(field: Field, start: tuple[float, float], steps: int, lr: float, method: str) -> Array:
    _validation.integer(steps, "steps", minimum=1)
    _validation.positive(lr, "lr")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    path = np.empty((steps + 1, 2))
    path[0] = start
    g, d = start
    if method in ("extragradient", "optimistic"):
        previous = field(g, d)
        for t in range(steps):
            v = field(*path[t])
            if method == "extragradient":
                path[t + 1] = path[t] + lr * field(*(path[t] + lr * v))
            else:
                path[t + 1] = path[t] + lr * (2 * v - previous)
                previous = v
        return path
    for t in range(steps):
        dg = field(g, d)[0]
        if method == "alternating":
            g = g + lr * dg
            d = d + lr * field(g, d)[1]
        else:
            dd = field(g, d)[1]
            g, d = g + lr * dg, d + lr * dd
        path[t + 1] = g, d
    return path


def dirac_gan(
    theta: float,
    psi: float,
    steps: int,
    lr: float,
    gamma: float = 0.0,
    method: str = "simultaneous",
) -> GameTrajectory:
    """Run gradient descent-ascent on the Dirac-GAN (Mescheder et al. 2018, Fig. 1).

    Parameters
    ----------
    theta, psi : float
        Starting generator position and discriminator slope.
    steps : int
        Number of updates.
    lr : float
        Step size ``h``.
    gamma : float
        R1 weight; 0 is the unregularized GAN.
    method : {"simultaneous", "alternating", "extragradient", "optimistic"}
        ``alternating`` lets the discriminator see the generator's new position;
        ``extragradient`` and ``optimistic`` are described in the module introduction.

    Returns
    -------
    GameTrajectory

    Examples
    --------
    >>> traj = dirac_gan(1.0, 1.0, steps=200, lr=0.1, gamma=1.0)
    >>> bool(traj.distance[-1] < 0.1)
    True
    """
    eig = np.linalg.eigvals(dirac_jacobian(gamma)).astype(np.complex128)
    path = _run(lambda t, p: dirac_field(t, p, gamma), (theta, psi), steps, lr, method)
    return GameTrajectory(path=path, eigenvalues=eig)


def quadratic_game(
    x: float,
    y: float,
    steps: int,
    lr: float,
    a: float = 1.0,
    b: float = 2.0,
    c: float = 0.5,
    ratio: float = 1.0,
    method: str = "simultaneous",
) -> GameTrajectory:
    """Gradient descent-ascent on ``-(a/2) x^2 + b x y - (c/2) y^2`` with step ratio ``ratio``.

    Parameters
    ----------
    x, y : float
        Starting generator and discriminator parameters.
    steps : int
        Number of updates.
    lr : float
        Generator step size; the discriminator's is ``ratio * lr``.
    a, b, c : float
        Game coefficients.
    ratio : float
        Discriminator-to-generator learning-rate ratio, the TTUR knob.
    method : {"simultaneous", "alternating", "extragradient", "optimistic"}
        Update rule, as in :func:`dirac_gan`.

    Returns
    -------
    GameTrajectory

    Examples
    --------
    >>> fast = quadratic_game(1.0, 1.0, steps=1500, lr=0.05, ratio=4.0)
    >>> bool(fast.eigenvalues.real.max() < 0), bool(fast.distance[-1] < 0.01)
    (True, True)
    """
    _validation.positive(ratio, "ratio")
    eig = np.linalg.eigvals(quadratic_game_jacobian(a, b, c, ratio)).astype(np.complex128)
    path = _run(lambda u, v: quadratic_game_field(u, v, a, b, c, ratio), (x, y), steps, lr, method)
    return GameTrajectory(path=path, eigenvalues=eig)
