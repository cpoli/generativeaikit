"""Load the bundled alignment checkpoints as float64 ``state_dict`` mappings."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from generativeaikit import _checkpoints

FloatArray = npt.NDArray[np.float64]

__all__ = ["CHECKPOINTS", "checkpoint_state"]

CHECKPOINTS = ("base", "sft", "rm")
"""tuple of str: The slugs of ``scripts/checkpoints/alignment.py``."""


def checkpoint_state(slug: str) -> dict[str, FloatArray]:
    """The weights in ``alignment_<slug>.npz`` as float64, without the metadata.

    Raises
    ------
    ValueError
        An unknown ``slug``.

    Examples
    --------
    >>> state = checkpoint_state("base")
    >>> all(v.dtype == np.float64 for v in state.values())
    True
    """
    if slug not in CHECKPOINTS:
        raise ValueError(f"slug must be one of {CHECKPOINTS}, not {slug!r}")
    data = _checkpoints.load(f"alignment_{slug}")
    return {k: np.asarray(v, dtype=np.float64) for k, v in data.items() if not k.startswith("__")}
