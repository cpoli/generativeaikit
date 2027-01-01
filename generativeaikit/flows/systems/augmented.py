"""Augmented neural ODEs (Dupont, Doucet and Teh 2019).

Two solutions of an ODE never cross, so the map from ``x(0)`` to ``x(1)`` is a
homeomorphism: in one dimension it is increasing, and in two it cannot pull a disc out of
the ring around it. Appending ``extra`` coordinates that start at zero gives the
trajectories room to pass each other, and the lifted ODE followed by a linear readout can
represent maps that the plain one cannot.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from generativeaikit import neural as nn
from generativeaikit.constants import DEFAULT_SEED
from generativeaikit.flows.core.base import FitResult, as_tensor
from generativeaikit.flows.systems.continuous import rk4
from generativeaikit.flows.systems.networks import TanhMLP

__all__ = ["AugmentedODE", "fit_ode_map"]

Array = npt.NDArray[np.float64]


class AugmentedODE(nn.Module):
    """A neural ODE on ``(x, 0)``, with ``extra`` zero coordinates appended to the input.

    Parameters
    ----------
    dim : int
        Input dimension ``d``.
    extra : int
        Number of extra coordinates; 0 is a plain neural ODE.
    hidden : sequence of int
        Hidden widths of the tanh field.
    steps : int
        RK4 steps over ``[0, 1]``.
    readout : int or None
        Output dimension of a linear layer applied to the final state; ``None`` returns the
        first ``d`` coordinates of the final state instead.
    rng : Generator or int
        Initialization seed or generator.

    Raises
    ------
    ValueError
        ``extra`` below 0.

    References
    ----------
    Dupont, E., Doucet, A. and Teh, Y. W. (2019). Augmented neural ODEs. NeurIPS.

    Examples
    --------
    >>> AugmentedODE(2, extra=1, hidden=[8], rng=0)(np.zeros((5, 2))).shape
    (5, 2)
    """

    def __init__(
        self,
        dim: int,
        extra: int = 1,
        hidden: Sequence[int] = (32, 32),
        steps: int = 10,
        readout: int | None = None,
        rng: np.random.Generator | int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        if extra < 0:
            raise ValueError(f"extra must be at least 0, not {extra}")
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        self.dim, self.extra, self.steps = dim, extra, steps
        self.field = TanhMLP([dim + extra, *hidden, dim + extra], time=True, rng=gen)
        self.readout = None if readout is None else nn.Linear(dim + extra, readout, rng=gen)

    def _lift(self, x: nn.Tensor | npt.ArrayLike) -> nn.Tensor:
        xt = as_tensor(x)
        return nn.concat([xt, nn.Tensor(np.zeros((xt.shape[0], self.extra)))], axis=1)

    def _step(self, state: nn.Tensor, t0: float, t1: float, steps: int) -> nn.Tensor:
        return rk4(lambda s, t: (self.field(s[0], t),), (state,), t0, t1, steps)[0]

    def forward(self, x: nn.Tensor | npt.ArrayLike) -> nn.Tensor:
        """Lift, integrate from ``t = 0`` to ``t = 1`` and read out.

        Parameters
        ----------
        x : array_like or Tensor
            ``(n, d)`` inputs.

        Returns
        -------
        Tensor
            ``(n, readout)`` outputs, or ``(n, d)`` without a readout layer.
        """
        h = self._step(self._lift(x), 0.0, 1.0, self.steps)
        if self.readout is not None:
            out: nn.Tensor = self.readout(h)
            return out
        return nn.getitem(h, (slice(None), slice(0, self.dim)))

    def trajectory(self, x: npt.ArrayLike) -> Array:
        """The lifted state after every solver step, without gradients.

        Parameters
        ----------
        x : array_like
            ``(n, d)`` inputs.

        Returns
        -------
        numpy.ndarray
            ``(steps + 1, n, d + extra)`` states at equally spaced times from 0 to 1.
        """
        with nn.no_grad():
            path = [self._lift(x)]
            for i in range(self.steps):
                path.append(self._step(path[-1], i / self.steps, (i + 1) / self.steps, 1))
        return np.stack([p.data for p in path])


def fit_ode_map(
    model: AugmentedODE,
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    steps: int = 300,
    batch: int = 128,
    lr: float = 1e-2,
    seed: int = 0,
) -> FitResult:
    """Fit ``model(x)`` to ``y`` by least squares with Adam on random minibatches.

    Parameters
    ----------
    model : AugmentedODE
        The model, trained in place.
    x : array_like
        ``(n, d)`` inputs.
    y : array_like
        ``(n, out)`` targets.
    steps, batch : int
        Adam steps and minibatch size.
    lr : float
        Learning rate.
    seed : int
        Minibatch seed.

    Returns
    -------
    FitResult
        The squared error, summed over outputs and averaged over the batch, at every step.

    Examples
    --------
    >>> x = np.linspace(-1, 1, 16)[:, None]
    >>> r = fit_ode_map(AugmentedODE(1, extra=1, hidden=[16], rng=0), x, -x, steps=100)
    >>> bool(r.losses[-1] < 0.1 * r.losses[0])
    True
    """
    X, Y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    gen = np.random.default_rng(seed)
    opt = nn.Adam(model.parameters(), lr=lr)
    losses = np.empty(steps)
    start = time.perf_counter()
    for i in range(steps):
        idx = gen.integers(0, len(X), size=min(batch, len(X)))
        diff = model(X[idx]) - Y[idx]
        loss = (diff * diff).sum(axis=1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses[i] = loss.item()
    return FitResult(losses=losses, seconds=time.perf_counter() - start)
