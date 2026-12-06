import numpy as np
import pytest

from generativeaikit.tools import edge_weights, position_curve, recall_at_positions, train_recall


def test_edge_weights_closed_form_and_errors():
    w = edge_weights(4, np.log(2.0))
    assert np.allclose(w, np.array([2, 1, 1, 2]) / 6)
    with pytest.raises(ValueError, match="non-negative"):
        edge_weights(4, -1.0)


def test_recall_at_positions_follows_the_weights():
    t = recall_at_positions(3000, 3, np.array([3.0, 0.0, 1.0]), n_keys=6, n_values=6, seed=1)
    frac = np.bincount(t.query_index, minlength=3) / 3000
    assert frac[1] == 0 and abs(frac[0] - 0.75) < 0.03
    key = t.tokens[np.arange(3000), 2 * t.query_index]
    assert (t.tokens[:, -2] == key).all()
    assert (t.tokens[:, -1] == t.tokens[np.arange(3000), 2 * t.query_index + 1]).all()


def test_trained_model_recalls_a_single_pair():
    task = recall_at_positions(500, 1, np.array([1.0]), n_keys=4, n_values=4, seed=0)
    model = train_recall(task, 60, d_model=8, n_layers=1, n_heads=2, lr=3e-2)
    curve = position_curve(model, 1, n_per_position=50, n_keys=4, n_values=4)
    assert curve.accuracy[0] > 0.9
    assert model.num_parameters() < 25_000
