"""Load the bundled diffusion checkpoints as float64 ``state_dict`` mappings."""

from __future__ import annotations

import numpy as np

from generativeaikit import _checkpoints
from generativeaikit.diffusion.core.base import FloatArray

__all__ = ["checkpoint_state"]


def checkpoint_state(slug: str, prefix: str = "") -> dict[str, FloatArray]:
    """The arrays of ``diffusion_<slug>.npz`` whose names start with ``prefix``, as float64.

    The prefix is stripped, so the result feeds ``Module.load_state_dict`` directly; the
    ``__seed__`` and ``__version__`` metadata is left out. Checkpoints are stored as float32
    (PLAN.md D7) and produced by ``scripts/checkpoints/diffusion.py``.

    Parameters
    ----------
    slug : str
        Name of the checkpoint, such as ``"llada"``.
    prefix : str, default ""
        Start of the array names to keep, for a file that holds several networks.

    Returns
    -------
    dict
        Arrays by parameter name, without the prefix.

    Examples
    --------
    >>> state = checkpoint_state("llada")
    >>> all(v.dtype == np.float64 for v in state.values())
    True
    """
    data = _checkpoints.load(f"diffusion_{slug}")
    return {
        k[len(prefix) :]: np.asarray(v, dtype=np.float64)
        for k, v in data.items()
        if k.startswith(prefix) and not k.startswith("__")
    }
