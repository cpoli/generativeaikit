import numpy as np
import pytest

import generativeaikit.evaluation as ev
from generativeaikit.evaluation.utils import kmeans, passages


def test_passages_are_disjoint_slices():
    text = "".join(chr(97 + i % 26) for i in range(1000))
    out = passages(text, 10, 50, seed=3)
    assert len(out) == 10 and all(len(p) == 50 for p in out)
    assert all(p in text for p in out)
    with pytest.raises(ValueError, match="too short"):
        passages(text, 21, 50, seed=0)


def test_kmeans_edge_cases():
    x = np.zeros((4, 2))
    with pytest.raises(ValueError, match="exceed"):
        kmeans(x, 5, seed=0)
    centers, labels = kmeans(x, 3, seed=0)  # duplicate points leave clusters empty
    assert np.allclose(centers, 0.0) and labels.shape == (4,)
    pts = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0]])
    _, one_step = kmeans(pts, 2, seed=1, iterations=1)
    assert one_step[0] == one_step[1] != one_step[2] == one_step[3]


def test_anchor_selection_skips_empty_clusters():
    responses = np.tile(np.array([[1], [0], [1]], dtype=np.int64), (1, 6))
    anchors, weights = ev.select_anchor_items(responses, 3, seed=0)
    assert len(anchors) == 1 and abs(weights.sum() - 1.0) < 1e-10
