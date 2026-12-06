"""Bundled checkpoints for examples that cannot train inside the runtime budget.

Each checkpoint is a seeded ``<domain>_<slug>.npz`` file in this directory, at
most 1 MB, and all of them together at most 5 MB (PLAN.md, D7). They are
written only by ``scripts/make_checkpoints.py``, which runs
``scripts/checkpoints/<domain>.py`` and records the seed and the package
version in every file. The package never downloads anything.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = ["DIRECTORY", "MAX_BYTES", "MAX_TOTAL_BYTES", "load", "save"]

DIRECTORY = Path(__file__).resolve().parent
"""pathlib.Path: Where the bundled ``.npz`` files live."""

MAX_BYTES = 1_000_000
"""int: Size limit of one checkpoint file."""

MAX_TOTAL_BYTES = 5_000_000
"""int: Size limit of all bundled checkpoints together."""

_NAME = re.compile(r"[a-z]+_[a-z0-9_]+")
_META = ("__seed__", "__version__")


def _check_name(name: str) -> str:
    """Validate ``<domain>_<slug>`` and return the domain."""
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError(f"checkpoint name must look like '<domain>_<slug>', not {name!r}")
    return name.split("_", 1)[0]


def load(name: str, directory: Path | None = None) -> dict[str, npt.NDArray[Any]]:
    """Load the checkpoint ``<name>.npz``.

    Parameters
    ----------
    name
        ``<domain>_<slug>``, for example ``"scaling_sweep"``.
    directory
        Where to look; defaults to :data:`DIRECTORY`.

    Returns
    -------
    dict
        Every stored array, including the scalar metadata ``"__seed__"`` and
        ``"__version__"``.

    Raises
    ------
    FileNotFoundError
        The file is missing; the message names the script that regenerates it.
    """
    domain = _check_name(name)
    path = (DIRECTORY if directory is None else directory) / f"{name}.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"checkpoint {name!r} not found at {path}; regenerate it with "
            f"`python scripts/make_checkpoints.py {domain}` "
            f"(runs scripts/checkpoints/{domain}.py)"
        )
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def save(
    name: str,
    arrays: Mapping[str, npt.NDArray[Any]],
    *,
    seed: int,
    version: str,
    directory: Path | None = None,
) -> Path:
    """Write ``<name>.npz`` with its seed and version; for ``scripts/`` only.

    Parameters
    ----------
    name
        ``<domain>_<slug>``.
    arrays
        The arrays to store. Names starting with ``"__"`` are reserved.
    seed
        The seed the checkpoint was trained with.
    version
        The ``generativeaikit.__version__`` that produced it.
    directory
        Where to write; defaults to :data:`DIRECTORY`.

    Returns
    -------
    pathlib.Path
        The written file.

    Raises
    ------
    ValueError
        A reserved array name, an empty mapping, or a file over :data:`MAX_BYTES`
        (which is then removed).
    """
    _check_name(name)
    if not arrays:
        raise ValueError("a checkpoint needs at least one array")
    reserved = sorted(key for key in arrays if key.startswith("__"))
    if reserved:
        raise ValueError(f"array names starting with '__' are reserved: {reserved}")
    path = (DIRECTORY if directory is None else directory) / f"{name}.npz"
    meta = {"__seed__": np.array(seed), "__version__": np.array(version)}
    # Typed as Any: the stubs read ** keys as possible ``allow_pickle`` flags.
    payload: dict[str, Any] = {**arrays, **meta}
    np.savez_compressed(path, **payload)
    size = path.stat().st_size
    if size > MAX_BYTES:
        path.unlink()
        raise ValueError(f"checkpoint {name!r} is {size} bytes, over the {MAX_BYTES}-byte limit")
    return path
