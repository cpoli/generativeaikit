"""McCulloch and Pitts's threshold neuron and the logic it computes."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import _validation

__all__ = ["GATES", "gate", "threshold_unit", "xor_network"]

IntArray = npt.NDArray[np.int64]

#: Weights and threshold of one threshold unit for each logic gate.
GATES: dict[str, tuple[tuple[float, ...], float]] = {
    "AND": ((1.0, 1.0), 2.0),
    "OR": ((1.0, 1.0), 1.0),
    "NAND": ((-1.0, -1.0), -1.0),
    "NOR": ((-1.0, -1.0), 0.0),
    "NOT": ((-1.0,), 0.0),
}


def threshold_unit(x: np.ndarray, weights: Sequence[float], threshold: float) -> IntArray:
    """Fire (1) when the weighted input sum reaches ``threshold``, else stay silent (0).

    Parameters
    ----------
    x : numpy.ndarray
        Binary inputs, shape ``(n, d)``.
    weights : sequence of float
        One weight per input; negative weights are inhibitory.
    threshold : float

    Returns
    -------
    numpy.ndarray of int
        Shape ``(n,)``, values in ``{0, 1}``.

    References
    ----------
    W. S. McCulloch and W. Pitts, "A logical calculus of the ideas immanent in nervous
    activity", *Bulletin of Mathematical Biophysics* 5, 115-133, 1943.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.neural.systems.history import threshold_unit
    >>> threshold_unit(np.array([[0, 0], [0, 1], [1, 1]]), (1, 1), 2)
    array([0, 0, 1])
    """
    _validation.array(x, "x", ndim=2)
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (x.shape[1],):
        raise ValueError(f"need {x.shape[1]} weights, got {w.shape}")
    fired: IntArray = (x @ w >= threshold).astype(np.int64)
    return fired


def gate(name: str, x: np.ndarray) -> IntArray:
    """Apply the logic gate ``name`` from :data:`GATES` as a single threshold unit.

    Parameters
    ----------
    name : str
        Name of the gate, a key of :data:`GATES`.
    x : numpy.ndarray
        Pairs of 0 or 1, of shape ``(n, 2)``.

    Returns
    -------
    numpy.ndarray of int
        Outputs, 0 or 1, of shape ``(n,)``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.neural.systems.history import gate
    >>> gate("NAND", np.array([[0, 0], [1, 1]]))
    array([1, 0])
    """
    if name not in GATES:
        raise ValueError(f"gate must be one of {sorted(GATES)}")
    weights, threshold = GATES[name]
    return threshold_unit(x, weights, threshold)


def xor_network(x: np.ndarray) -> IntArray:
    """XOR as two layers of threshold units: ``AND(OR(a, b), NAND(a, b))``.

    No single unit computes XOR (Minsky and Papert, 1969), but a hidden layer does.

    Parameters
    ----------
    x : numpy.ndarray
        Pairs of 0 or 1, of shape ``(n, 2)``.

    Returns
    -------
    numpy.ndarray of int
        Outputs, 0 or 1, of shape ``(n,)``.

    Examples
    --------
    >>> import numpy as np
    >>> from generativeaikit.neural.systems.history import xor_network
    >>> xor_network(np.array([[0, 0], [0, 1], [1, 0], [1, 1]]))
    array([0, 1, 1, 0])
    """
    hidden = np.stack([gate("OR", x), gate("NAND", x)], axis=1)
    return gate("AND", hidden)
