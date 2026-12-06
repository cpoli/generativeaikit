"""Constants shared across generativeaikit.

Every value a subpackage would otherwise hard-code twice lives here: the
default seed and the default floating-point dtype of the engine and the
datasets.

>>> from generativeaikit import constants
>>> constants.DEFAULT_DTYPE().dtype.itemsize
8
"""

import numpy as np

DEFAULT_SEED = 2026
"""int: Seed used by examples and tests when the caller does not pass one."""

DEFAULT_DTYPE = np.float64
"""type: Default floating-point dtype; float16 and float32 only where precision is the lesson."""
