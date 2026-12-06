"""Brown clustering: merge losses against explicit merges, and the class bigram model."""

import itertools

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import ngrams as ng


def _merged(P, a, b):
    Q = P.copy()
    Q[a] += Q[b]
    Q[:, a] += Q[:, b]
    return np.delete(np.delete(Q, b, 0), b, 1)


@settings(max_examples=25, deadline=None)
@given(st.lists(st.integers(0, 3), min_size=16, max_size=16))
def test_merge_losses_match_explicit_merges(entries):
    P = np.array(entries, dtype=float).reshape(4, 4) + np.eye(4)  # sparse, never all zero
    P /= P.sum()
    loss = ng.merge_losses(P)
    before = ng.average_mutual_information(P)
    for a, b in itertools.combinations(range(4), 2):
        after = ng.average_mutual_information(_merged(P, a, b))
        assert abs(loss[a, b] - (before - after)) < 1e-10 and abs(loss[b, a] - loss[a, b]) < 1e-10
    assert np.isinf(np.diag(loss)).all()


def test_brown_clusters_recovers_planted_classes():
    rng = np.random.default_rng(0)
    # Classes {0..3} and {4..7} alternate; words within a class are interchangeable.
    cls = np.arange(400) % 2
    ids = cls * 4 + rng.integers(0, 4, 400)
    result = ng.brown_clusters(ids, 9, 2)
    assert result.clusters[8] == -1  # never seen
    assert len(set(result.clusters[:4])) == 1 and len(set(result.clusters[4:8])) == 1
    assert result.clusters[0] != result.clusters[4]
    assert result.merges.tolist() == [[0, 1]] and len(result.mutual_information) == 6
    assert result.mutual_information[-1] > 0.9


def test_brown_merge_down_and_partial_vocabulary():
    ids = np.random.default_rng(1).integers(0, 6, 300)
    result = ng.brown_clusters(ids, 6, 4, n_words=5)
    assert (result.clusters == -1).sum() == 1 and result.mutual_information.shape == (1,)
    assert result.merges.shape == (3, 2)
    one = ng.brown_clusters(ids, 6, 1, n_words=1)
    assert one.merges.shape == (0, 2) and one.mutual_information.size == 0
    with pytest.raises(ValueError, match="at most"):
        ng.brown_clusters(ids, 7, 2, n_words=7)
    with pytest.raises(ValueError):
        ng.brown_clusters(ids, 6, 4, n_words=3)


def test_class_bigram_model_normalizes():
    ids = np.random.default_rng(2).integers(0, 6, 200)
    model = ng.class_bigram_model(ids, ng.brown_clusters(ids, 6, 3, n_words=5), alpha=0.5)
    assert model.order == 2 and model.vocab_size == 6
    for v in range(6):
        assert abs(model.prob(np.full((6, 1), v), np.arange(6)).sum() - 1) < 1e-10
    assert np.isfinite(ng.perplexity(model, ids))
    with pytest.raises(ValueError):
        ng.class_bigram_model(ids, ng.brown_clusters(ids, 6, 3), alpha=0.0)
