import numpy as np

from generativeaikit import pretraining as pt


def test_corruption_task_labels() -> None:
    ids = np.arange(200) % 7
    t = pt.corruption_task(ids, 7, 40, 10, rate=0.3, seed=0)
    assert t.labels.sum() == 20
    clean = t.ids[t.labels == 0]
    assert np.all((np.diff(clean, axis=1) % 7) == 1)
    dirty = t.ids[t.labels == 1]
    assert np.all((np.diff(dirty, axis=1) % 7 != 1).any(axis=1))


def test_probe_matches_least_squares() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 3))
    y = (x[:, 0] > 0).astype(int)
    out = pt.linear_probe(x, y, x[:10], y[:10], ridge=1e-9)
    X = np.concatenate([(x - x.mean(0)) / x.std(0), np.ones((50, 1))], axis=1)
    w, *_ = np.linalg.lstsq(X, 2.0 * y - 1, rcond=None)
    assert np.allclose(out.weights, w, atol=1e-6)
    assert out.train_accuracy > 0.8 and 0 <= out.test_accuracy <= 1


def test_pooled_features_batches_agree() -> None:
    m = pt.TinyTransformer(5, 8, 1, 2, 6, seed=0)
    ids = np.random.default_rng(0).integers(0, 5, size=(5, 6))
    assert np.allclose(pt.pooled_features(m, ids, 2), pt.pooled_features(m, ids, 5))


def test_classifier_and_discriminative_lrs() -> None:
    trunk = pt.TinyTransformer(5, 8, 2, 2, 6, seed=0)
    c = pt.Classifier(trunk, seed=0)
    ids, y = np.zeros((2, 6), dtype=int), np.array([0, 1])
    loss = pt.classification_loss(c, ids, y)
    with_lm = pt.classification_loss(c, ids, y, lm_weight=0.5)
    lm = pt.objective_loss(trunk, pt.causal_lm(ids)).item()
    assert abs(with_lm.item() - loss.item() - 0.5 * lm) < 1e-10
    opt = pt.discriminative_optimizer(c, 0.1, decay=2.0)
    assert len(opt.params) == len(c.parameters())
    loss.backward()
    before = trunk.tok.weight.data.copy()
    opt.step()
    assert not np.allclose(before, trunk.tok.weight.data)
    assert [o.lr for o in opt.optimizers] == [0.1, 0.05, 0.025, 0.0125]
