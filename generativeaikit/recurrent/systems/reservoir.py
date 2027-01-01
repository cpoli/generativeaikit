"""Echo state networks: a fixed random recurrent network with a trained linear readout.

Jaeger (2001) left the recurrent weights at their random initial values and fitted only the
output weights, by linear regression. It works when the network has the *echo state property*:
the state forgets where it started and depends only on the inputs, which in practice needs a
spectral radius near or below 1.
"""

from __future__ import annotations

import numpy as np

from generativeaikit import _validation
from generativeaikit.recurrent.core.base import Reservoir
from generativeaikit.recurrent.utils.checks import FloatArray, float_array

__all__ = ["echo_state_reservoir", "memory_capacity", "reservoir_states", "ridge_readout"]


def echo_state_reservoir(
    input_size: int,
    hidden_size: int,
    radius: float = 0.9,
    input_scale: float = 0.5,
    density: float = 0.1,
    seed: int = 0,
) -> Reservoir:
    """Draw a sparse random reservoir and scale it to a chosen spectral radius.

    Parameters
    ----------
    input_size
        Width of each input vector.
    hidden_size
        Number of reservoir units ``H``.
    radius
        Spectral radius of the recurrent weights, positive.
    input_scale
        Input weights are uniform in ``[-input_scale, input_scale]``.
    density
        Chance that a recurrent weight is not zero, in ``(0, 1]``.
    seed
        Seed of the weights.

    Returns
    -------
    Reservoir
        The fixed weights.

    Raises
    ------
    ValueError
        A parameter is out of range, or the drawn weights have spectral radius zero, as can
        happen in a small, very sparse reservoir.

    Examples
    --------
    >>> import numpy as np
    >>> r = echo_state_reservoir(1, 50, radius=0.8)
    >>> bool(np.isclose(np.max(np.abs(np.linalg.eigvals(r.weights))), 0.8, rtol=1e-6))
    True
    """
    _validation.integer(input_size, "input_size", 1)
    _validation.integer(hidden_size, "hidden_size", 1)
    _validation.positive(radius, "radius")
    _validation.positive(input_scale, "input_scale")
    _validation.seed(seed)
    if not 0.0 < density <= 1.0:
        raise ValueError("density must lie in (0, 1]")
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(hidden_size, hidden_size))
    W *= rng.random((hidden_size, hidden_size)) < density
    size = float(np.max(np.abs(np.linalg.eigvals(W))))
    if size < 1e-8:
        raise ValueError("the reservoir has no cycles; raise density or hidden_size")
    return Reservoir(
        input_weights=rng.uniform(-input_scale, input_scale, size=(input_size, hidden_size)),
        weights=W * (radius / size),
    )


def reservoir_states(
    reservoir: Reservoir, inputs: FloatArray, h0: FloatArray | None = None
) -> FloatArray:
    """Drive the reservoir: :math:`h_t = \\tanh(x_t W_{in} + h_{t-1} W)`.

    Parameters
    ----------
    reservoir
        The fixed weights, from :func:`echo_state_reservoir`.
    inputs
        ``(T, input_size)`` input vectors.
    h0
        ``(H,)`` initial state; zeros when omitted.

    Returns
    -------
    numpy.ndarray
        ``(T, H)`` states.

    Raises
    ------
    ValueError
        ``inputs`` or ``h0`` does not fit the reservoir.
    """
    x = float_array(inputs, "inputs", 2)
    if x.shape[1] != reservoir.input_weights.shape[0]:
        raise ValueError("inputs must have one column per reservoir input")
    H = reservoir.weights.shape[0]
    h = np.zeros(H) if h0 is None else float_array(h0, "h0", 1)
    if h.shape != (H,):
        raise ValueError("h0 must have one value per reservoir unit")
    drive = x @ reservoir.input_weights
    states = np.empty((x.shape[0], H))
    for t in range(x.shape[0]):
        h = np.tanh(drive[t] + h @ reservoir.weights)
        states[t] = h
    return states


def ridge_readout(states: FloatArray, targets: FloatArray, ridge: float = 1e-6) -> FloatArray:
    """Fit the only trained weights of an echo state network, in closed form.

    .. math::

        W_{out} = (H^\\top H + \\lambda I)^{-1} H^\\top Y

    Parameters
    ----------
    states
        ``(T, H)`` reservoir states, with the first steps (the washout) already removed. Add a
        column of ones for a bias.
    targets
        ``(T, K)`` outputs to fit.
    ridge
        The penalty :math:`\\lambda`, positive.

    Returns
    -------
    numpy.ndarray
        ``(H, K)`` output weights; predictions are ``states @ weights``.

    Raises
    ------
    ValueError
        ``states`` and ``targets`` differ in length.

    Examples
    --------
    >>> import numpy as np
    >>> ridge_readout(np.eye(2), np.array([[1.0], [2.0]]), ridge=1.0).tolist()
    [[0.5], [1.0]]
    """
    X, Y = float_array(states, "states", 2), float_array(targets, "targets", 2)
    _validation.positive(ridge, "ridge")
    if X.shape[0] != Y.shape[0]:
        raise ValueError("states and targets must have the same length")
    return np.linalg.solve(X.T @ X + ridge * np.eye(X.shape[1]), X.T @ Y)


def memory_capacity(
    reservoir: Reservoir, max_delay: int, steps: int = 4000, seed: int = 0
) -> FloatArray:
    """How well a linear readout recovers the input of ``k`` steps ago, for each delay ``k``.

    The reservoir reads uniform noise. One readout per delay is fitted on the first half of
    the run and scored on the second by the squared correlation with the true past input. The
    sum over all delays is the memory capacity, which cannot exceed the number of units
    (Jaeger, 2002).

    Parameters
    ----------
    reservoir
        A reservoir with one input.
    max_delay
        Largest delay to test; the first ``max_delay`` steps are the washout.
    steps
        Scored steps, half for fitting and half for testing.
    seed
        Seed of the input.

    Returns
    -------
    numpy.ndarray
        ``(max_delay,)`` squared correlations in ``[0, 1]``, for delays ``1 .. max_delay``.

    Raises
    ------
    ValueError
        The reservoir has more than one input, or a parameter is out of range.

    Examples
    --------
    >>> r = memory_capacity(echo_state_reservoir(1, 30, input_scale=0.1), 60)
    >>> bool(r[0] > 0.99 and r[-1] < 0.1 and r.sum() < 30)
    True
    """
    _validation.integer(max_delay, "max_delay", 1)
    _validation.integer(steps, "steps", 4)
    _validation.seed(seed)
    if reservoir.input_weights.shape[0] != 1:
        raise ValueError("memory_capacity needs a reservoir with one input")
    u = np.random.default_rng(seed).uniform(-1.0, 1.0, size=max_delay + steps)
    states = reservoir_states(reservoir, u[:, None])[max_delay:]
    past = np.stack([u[max_delay - k : -k] for k in range(1, max_delay + 1)], axis=1)
    half = steps // 2
    guess = states[half:] @ ridge_readout(states[:half], past[:half], ridge=1e-9)
    a, b = guess - guess.mean(axis=0), past[half:] - past[half:].mean(axis=0)
    return np.asarray(
        np.sum(a * b, axis=0) ** 2 / (np.sum(a * a, axis=0) * np.sum(b * b, axis=0)),
        dtype=np.float64,
    )
