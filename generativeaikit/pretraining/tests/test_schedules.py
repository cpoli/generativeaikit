import math

import pytest

from generativeaikit import pretraining as pt


def test_sgdr_restarts_with_growing_cycles() -> None:
    lrs = [pt.sgdr(s, 1.0, 2, mult=2, min_lr=0.1) for s in range(8)]
    assert [i for i, v in enumerate(lrs) if v == 1.0] == [0, 2, 6]
    assert abs(lrs[1] - 0.55) < 1e-10
    assert abs(lrs[4] - (0.1 + 0.45 * (1 + math.cos(math.pi / 2)))) < 1e-10


def test_linear_scaling_and_goyal_warmup() -> None:
    assert pt.linear_scaling(0.1, 1024) == 0.4
    assert [pt.goyal_warmup(s, 1.0, 4) for s in range(6)] == [0, 0.25, 0.5, 0.75, 1, 1]
    assert pt.goyal_warmup(0, 1.0, 0) == 1.0


def test_slanted_triangular_closed_form() -> None:
    total, f, r = 100, 0.1, 32.0
    assert abs(pt.slanted_triangular(0, 1.0, total, f, r) - 1 / r) < 1e-10
    assert abs(pt.slanted_triangular(10, 1.0, total, f, r) - 1.0) < 1e-10
    assert abs(pt.slanted_triangular(55, 1.0, total, f, r) - (1 + 0.5 * (r - 1)) / r) < 1e-10
    assert abs(pt.slanted_triangular(100, 1.0, total, f, r) - 1 / r) < 1e-10
    with pytest.raises(ValueError, match="strictly"):
        pt.slanted_triangular(0, 1.0, total, 1.0)


def test_wsd_phases() -> None:
    lrs = [pt.wsd(s, 1.0, 10, warmup=2, decay=0.4, min_lr=0.2) for s in range(11)]
    assert lrs[:2] == [0.5, 1.0]
    assert lrs[2:6] == [1.0] * 4
    assert abs(lrs[8] - 0.6) < 1e-10 and abs(lrs[10] - 0.2) < 1e-10
