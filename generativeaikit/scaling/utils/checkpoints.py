"""Load the bundled scaling checkpoints: loss tables of sweeps, never weights."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from generativeaikit import _checkpoints
from generativeaikit.scaling.core.base import GrokkingRun, Sweep

__all__ = ["checkpoint_grokking", "checkpoint_sweep", "checkpoint_table"]


def checkpoint_table(slug: str) -> dict[str, npt.NDArray[Any]]:
    """The arrays of ``scaling_<slug>.npz``, without the ``__seed__``/``__version__`` metadata.

    The slugs and their arrays are listed in ``scripts/checkpoints/scaling.py``.

    Parameters
    ----------
    slug : str
        ``"data"``, ``"modalities"``, ``"grokking"``, ``"transfer"``, ``"emergence"``,
        ``"isoflop"`` or ``"precision"``.

    Returns
    -------
    dict of str to numpy.ndarray
        Array name to array.

    Examples
    --------
    >>> t = checkpoint_table("modalities")
    >>> sorted(t)[:2]
    ['image_loss', 'image_params']
    """
    data = _checkpoints.load(f"scaling_{slug}")
    return {k: v for k, v in data.items() if not k.startswith("__")}


def checkpoint_sweep(slug: str = "isoflop") -> Sweep:
    """The isoFLOP sweep of ``scaling_<slug>.npz`` as a :class:`~generativeaikit.scaling.Sweep`.

    Parameters
    ----------
    slug : str
        Checkpoint holding the sweep, as in :func:`checkpoint_table`.

    Returns
    -------
    Sweep
        One row per stored run.

    Examples
    --------
    >>> s = checkpoint_sweep()
    >>> len(s) > 15, bool(np.all(s.loss > 0))
    (True, True)
    """
    t = checkpoint_table(slug)
    p, d, loss, budget, head = (
        np.asarray(t[k], dtype=np.float64)
        for k in ("params", "tokens", "loss", "budget", "head_params")
    )
    return Sweep(p, d, loss, budget, head)


def checkpoint_grokking(tag: str = "wd1") -> GrokkingRun:
    """One stored grokking run: ``"wd1"`` (weight decay 1) or ``"wd0"`` (none).

    Parameters
    ----------
    tag : str
        ``"wd1"`` or ``"wd0"``.

    Returns
    -------
    GrokkingRun
        Accuracies at each evaluated step.

    Raises
    ------
    ValueError
        If ``tag`` is neither.

    Examples
    --------
    >>> run = checkpoint_grokking("wd1")
    >>> run.first_step("train") < run.first_step("val")
    True
    """
    t = checkpoint_table("grokking")
    fields = ("steps", "train_acc", "val_acc", "train_loss", "val_loss", "weight_norm")
    if f"{tag}_steps" not in t:
        raise ValueError(f"unknown grokking run {tag!r}; expected 'wd1' or 'wd0'")
    return GrokkingRun(*(t[f"{tag}_{f}"] for f in fields))
