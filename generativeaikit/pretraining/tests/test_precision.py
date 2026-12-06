import numpy as np
import pytest

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt


def test_float16_rounding() -> None:
    x = pt.to_float16(np.array([pt.FLOAT16_TINY, pt.FLOAT16_TINY / 4, 7e4, 1.0]))
    assert x.tolist() == [pt.FLOAT16_TINY, 0.0, np.inf, 1.0]
    assert pt.FLOAT16_MAX == 65504.0


def test_scaler_backoff_and_growth() -> None:
    s = pt.LossScaler(16.0, growth=2.0, backoff=0.5, growth_interval=2)
    assert not s.update(False) and s.scale == 8.0
    assert s.update(True) and s.scale == 8.0
    assert s.update(True) and s.scale == 16.0
    fixed = pt.LossScaler(4.0, dynamic=False)
    assert fixed.update(False) and fixed.scale == 4.0


def _problem(scale: float, shrink: float = 1.0):
    layer = nn.Linear(2, 1, rng=0)
    unused = nn.Linear(1, 1, rng=1)

    def batch(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        x = rng.normal(size=(8, 2))
        return x, scale * x.sum(axis=1, keepdims=True)

    def loss(m: nn.Module, b: tuple[np.ndarray, np.ndarray]) -> nn.Tensor:
        return ((m(nn.Tensor(b[0])) - b[1]) ** 2).mean() * shrink

    params = layer.parameters() + unused.parameters()
    return layer, batch, loss, nn.SGD(params, lr=0.05)


def test_small_gradients_underflow_without_scaling() -> None:
    layer, batch, loss, opt = _problem(1.0, 1e-9)
    plain = pt.mixed_precision_train(layer, batch, loss, opt, 5)
    assert plain.underflow.max() > 0.2
    layer, batch, loss, opt = _problem(1.0, 1e-9)
    scaled = pt.mixed_precision_train(layer, batch, loss, opt, 5, pt.LossScaler(2.0**15))
    assert scaled.underflow.max() == 0.0


def test_overflow_breaks_a_fixed_scale_and_is_skipped_by_a_dynamic_one() -> None:
    layer, batch, loss, opt = _problem(1.0)
    fixed = pt.mixed_precision_train(
        layer, batch, loss, opt, 6, pt.LossScaler(2.0**20, dynamic=False)
    )
    assert fixed.diverged
    layer, batch, loss, opt = _problem(1.0)
    dynamic = pt.mixed_precision_train(layer, batch, loss, opt, 60, pt.LossScaler(2.0**20))
    assert dynamic.skipped[:3].all() and not dynamic.diverged
    assert dynamic.scales[-1] < 2.0**20 and dynamic.losses[-1] < 1e-3


def test_iterable_batches() -> None:
    layer, batch, loss, opt = _problem(1.0)
    rng = np.random.default_rng(0)
    out = pt.mixed_precision_train(layer, [batch(rng) for _ in range(3)], loss, opt, 3)
    assert np.isfinite(out.losses).all()
    with pytest.raises(StopIteration):
        pt.mixed_precision_train(layer, [], loss, opt, 1)
