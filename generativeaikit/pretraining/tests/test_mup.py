import numpy as np
import pytest

from generativeaikit import pretraining as pt


def test_parametrizations() -> None:
    sp = pt.CharMLP(7, 4, 3, 64, "sp", base_width=16, seed=0)
    mu = pt.CharMLP(7, 4, 3, 64, "mup", base_width=16, seed=0)
    assert sp.multiplier == 1.0 and mu.multiplier == 4.0
    assert np.all(mu.out.weight.data == 0)
    assert abs(sp.hidden.weight.data.std() - 64**-0.5) < 0.01
    assert mu.optimizer(0.1).scales[mu.parameters().index(mu.hidden.weight)] == 0.25
    assert set(sp.optimizer(0.1).scales) == {1.0}
    with pytest.raises(ValueError, match="parametrization"):
        pt.CharMLP(7, 4, 3, 8, "ntk")  # type: ignore[arg-type]


def test_mup_logits_do_not_grow_with_width() -> None:
    ids = np.random.default_rng(0).integers(0, 7, size=(16, 4))
    scales = []
    for width in (16, 128):
        m = pt.CharMLP(7, 4, 3, width, "mup", base_width=16, seed=0)
        m.out.weight.data[...] = (
            np.random.default_rng(1).normal(size=m.out.weight.shape) / width**0.5
        )
        scales.append(np.abs(m(ids).data).mean() * m.multiplier)
    assert scales[1] / scales[0] < 3


def test_sweep_marks_divergence() -> None:
    ids = np.arange(300) % 5
    s = pt.mup_sweep(ids, 5, [8], [1e-2, 1e200], "sp", steps=8, batch=4, context=3, embed=2)
    assert np.isfinite(s.losses[0, 0]) and s.losses[0, 1] == np.inf
    assert s.best_lrs.tolist() == [1e-2]
