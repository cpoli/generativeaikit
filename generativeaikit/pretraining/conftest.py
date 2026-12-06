"""Give doctests the names the docs' ``doctest_global_setup`` provides."""

import numpy as np
import pytest

import generativeaikit


@pytest.fixture(autouse=True)
def _doctest_names(doctest_namespace: dict[str, object]) -> None:
    doctest_namespace["np"] = np
    doctest_namespace["generativeaikit"] = generativeaikit
