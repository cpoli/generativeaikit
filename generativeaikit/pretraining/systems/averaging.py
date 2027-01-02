"""Averaging weights: along one training run, or across several fine-tuned models."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np

from generativeaikit import _validation
from generativeaikit import neural as nn
from generativeaikit.pretraining.core.base import FloatArray

__all__ = ["WeightAverage", "average_states", "greedy_soup"]

State = Mapping[str, FloatArray]


class WeightAverage:
    """Running average of a model's weights, uniform or exponential.

    After :math:`n` updates the uniform average is
    :math:`\\bar\\theta_n = \\bar\\theta_{n-1} + (\\theta_n - \\bar\\theta_{n-1})/n`
    (Polyak-Ruppert averaging, or SWA when fed once per cycle). With ``decay`` it is
    :math:`\\bar\\theta_n = \\beta \\bar\\theta_{n-1} + (1 - \\beta)\\theta_n`, started at
    the first weights seen. Training itself is unchanged.

    Parameters
    ----------
    decay : float, optional
        The factor :math:`\\beta`, in ``[0, 1]``. ``None`` gives the uniform average.

    References
    ----------
    B. T. Polyak and A. B. Juditsky, "Acceleration of stochastic approximation by
    averaging", *SIAM J. Control Optim.* 30, 838, 1992; P. Izmailov et al., "Averaging
    weights leads to wider optima and better generalization", *UAI*, 2018.

    Examples
    --------
    >>> from generativeaikit.pretraining.systems.averaging import WeightAverage
    >>> m, avg = generativeaikit.neural.Linear(1, 1, bias=False), WeightAverage()
    >>> for w in (1.0, 2.0, 6.0):
    ...     m.weight.data[:] = w
    ...     avg.update(m)
    >>> avg.count, round(float(avg.state["weight"][0, 0]), 6)
    (3, 3.0)
    """

    def __init__(self, decay: float | None = None) -> None:
        if decay is not None:
            _validation.probability(decay, "decay")
        self.decay = decay
        self.count = 0
        self.state: dict[str, FloatArray] = {}

    def update(self, model: nn.Module) -> None:
        """Add the model's current weights to the average.

        Parameters
        ----------
        model
            The model being trained; it is only read.
        """
        self.count += 1
        rate = 1.0 / self.count if self.decay is None else 1.0 - self.decay
        for name, value in model.state_dict().items():
            if self.count == 1:
                self.state[name] = np.array(value, dtype=np.float64)
            else:
                self.state[name] += rate * (value - self.state[name])


def average_states(states: Sequence[State]) -> dict[str, FloatArray]:
    """Uniform average of several models' weights, a "uniform soup".

    Parameters
    ----------
    states
        ``state_dict`` of each model; all with the same names and shapes.

    Returns
    -------
    dict of str to numpy.ndarray
        The averaged weights, for ``load_state_dict``.

    Examples
    --------
    >>> from generativeaikit.pretraining.systems.averaging import average_states
    >>> average_states([{"w": np.array([0.0, 2.0])}, {"w": np.array([4.0, 2.0])}])["w"].tolist()
    [2.0, 2.0]
    """
    if not states:
        raise ValueError("at least one state is needed")
    if any(s.keys() != states[0].keys() for s in states):
        raise ValueError("the states have different parameter names")
    return {name: np.mean([s[name] for s in states], axis=0) for name in states[0]}


def greedy_soup(
    states: Sequence[State], score: Callable[[State], float]
) -> tuple[dict[str, FloatArray], list[int]]:
    """Model soup that keeps an ingredient only if the average does not get worse.

    Models are tried from best to worst held-out score.

    Parameters
    ----------
    states
        ``state_dict`` of each fine-tuned model.
    score
        Maps weights to a held-out score, higher is better.

    Returns
    -------
    tuple
        The soup's weights and the indices of its ingredients, in the order added. Its
        score is never below that of the best single model.

    References
    ----------
    M. Wortsman et al., "Model soups: averaging weights of multiple fine-tuned models
    improves accuracy without increasing inference time", *ICML*, 2022, recipe 1.

    Examples
    --------
    >>> from generativeaikit.pretraining.systems.averaging import greedy_soup
    >>> states = [{"w": np.array([v])} for v in (-1.0, 1.5, 9.0)]
    >>> soup, used = greedy_soup(states, lambda s: -abs(float(s["w"][0])))
    >>> soup["w"].tolist(), used
    ([0.25], [0, 1])
    """
    if not states:
        raise ValueError("at least one state is needed")
    scores = [score(s) for s in states]
    ranked = sorted(range(len(states)), key=lambda i: -scores[i])
    used = [ranked[0]]
    best = scores[ranked[0]]
    for i in ranked[1:]:
        value = score(average_states([states[j] for j in [*used, i]]))
        if value >= best:
            used.append(i)
            best = value
    return average_states([states[j] for j in used]), used
