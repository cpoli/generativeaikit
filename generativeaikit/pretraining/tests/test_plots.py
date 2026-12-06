import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import pretraining as pt
from generativeaikit.pretraining import visualizers as viz


def teardown_function() -> None:
    plt.close("all")


def test_curves() -> None:
    ax = viz.plot_curves({"a": np.arange(10.0), "b": np.ones(3)}, smooth=4, log=True)
    assert len(ax.lines) == 2 and len(ax.lines[0].get_xdata()) == 7
    assert ax.get_yscale() == "log"
    assert viz.plot_curves({"a": np.ones(2)}).get_yscale() == "linear"


def test_objective() -> None:
    s = pt.special_tokens(10)
    ids = np.arange(20).reshape(2, 10) % 10
    ax = viz.plot_objective(pt.mask_tokens(ids, s, seed=0))
    assert ax.images[0].get_array().shape == (2, 10)
    replaced = pt.ObjectiveBatch(ids, ids, np.zeros_like(ids, bool))
    viz.plot_objective(replaced)
    viz.plot_objective(pt.multi_token_targets(ids, 2))


def test_result_plots() -> None:
    mp = pt.MixedPrecisionResult(
        np.ones(4), np.array([8.0, 4, 4, 8]), np.array([1, 0, 0, 0], bool), np.zeros(4)
    )
    assert len(viz.plot_loss_scale(mp).collections) == 1
    sweep = pt.MupSweep(
        "mup", np.array([8, 16]), np.array([0.1, 1.0]), np.array([[1.0, np.inf], [2.0, 1.5]])
    )
    assert viz.plot_mup_sweep(sweep).get_title() == "μP"
    assert len(viz.plot_extraction([1, 2, 4], {"x": np.array([0, 0.5, 1])}).lines) == 1
    dr = pt.DoReMiResult(("a", "b"), np.full((3, 2), 0.5), np.full(2, 0.5), np.zeros((3, 2)))
    assert len(viz.plot_doremi_weights(dr).collections) == 2
