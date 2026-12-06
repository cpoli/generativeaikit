"""Inception Score, FID, PRD and MAUVE on synthetic features."""

import math

import numpy as np
import pytest

from generativeaikit import evaluation as ev

MEANS = 3.0 * np.eye(4)


def test_mixture_sampling_and_weights():
    fs = ev.gaussian_mixture_features(
        4000, MEANS, 0.5, seed=0, weights=np.array([0.7, 0.1, 0.1, 0.1])
    )
    assert abs((fs.labels == 0).mean() - 0.7) < 0.03
    assert np.allclose(fs.x[fs.labels == 1].mean(0), MEANS[1], atol=0.1)
    with pytest.raises(ValueError, match="probability vector"):
        ev.gaussian_mixture_features(5, MEANS, 0.5, seed=0, weights=np.ones(4))


def test_projection_is_fixed_and_checks_shape():
    a, b = ev.random_projection(4, 8, seed=1), ev.random_projection(4, 8, seed=1)
    assert np.array_equal(a.W, b.W)
    x = np.ones((3, 4))
    assert ev.extract(a, x).shape == (3, 8) and np.abs(ev.extract(a, x)).max() < 1
    with pytest.raises(ValueError, match="columns"):
        ev.extract(a, np.ones((3, 5)))


def test_inception_score_bounds_and_closed_form():
    assert abs(ev.inception_score(np.full((10, 5), 0.2)).mean - 1) < 1e-12
    p = np.array([[0.9, 0.1], [0.1, 0.9]])
    # KL(p(y|x) || [0.5, 0.5]) is the same for both rows
    kl = 0.9 * math.log(1.8) + 0.1 * math.log(0.2)
    assert abs(ev.inception_score(p).mean - math.exp(kl)) < 1e-12
    s = ev.inception_score(np.eye(6)[np.arange(60) % 6], splits=5)
    assert s.per_split.shape == (5,) and abs(s.mean - 6) < 1e-9 and s.std < 1e-9
    with pytest.raises(ValueError, match="splits"):
        ev.inception_score(np.eye(2), splits=3)


def test_mode_dropping_lowers_inception_score():
    full = ev.gaussian_mixture_features(2000, MEANS, 0.5, seed=2)
    dropped = ev.gaussian_mixture_features(2000, MEANS[:2], 0.5, seed=2)
    is_full = ev.inception_score(ev.class_posteriors(full.x, MEANS, 0.5)).mean
    is_drop = ev.inception_score(ev.class_posteriors(dropped.x, MEANS, 0.5)).mean
    assert 3.5 < is_full <= 4 and is_drop < 2.1


def test_frechet_closed_forms():
    assert (
        abs(
            ev.frechet_distance(
                np.array([1.0]), np.array([[4.0]]), np.array([3.0]), np.array([[9.0]])
            )
            - 5
        )
        < 1e-12
    )
    a, b = np.array([1.0, 2.0, 3.0]), np.array([4.0, 1.0, 0.25])
    fd = ev.frechet_distance(np.zeros(3), np.diag(a), np.ones(3), np.diag(b))
    assert abs(fd - (3 + ((np.sqrt(a) - np.sqrt(b)) ** 2).sum())) < 1e-10


def test_frechet_matches_eigenvalues_of_the_product():
    rng = np.random.default_rng(3)
    A, B = rng.standard_normal((2, 5, 5))
    C1, C2 = A @ A.T + np.eye(5), B @ B.T + np.eye(5)
    cross = np.sqrt(np.linalg.eigvals(C1 @ C2).real).sum()
    expected = np.trace(C1) + np.trace(C2) - 2 * cross
    assert abs(ev.frechet_distance(np.zeros(5), C1, np.zeros(5), C2) - expected) < 1e-8
    assert abs(ev.frechet_distance(np.zeros(5), C1, np.zeros(5), C1)) < 1e-8


def test_fid_grows_with_shift():
    proj = ev.random_projection(4, 16, seed=0)
    ref = ev.extract(proj, ev.gaussian_mixture_features(1500, MEANS, 0.5, seed=4).x)
    fids = [
        ev.fid(ref, ev.extract(proj, ev.gaussian_mixture_features(1500, MEANS + s, 0.5, seed=5).x))
        for s in (0.0, 0.5, 1.0)
    ]
    assert fids[0] < 0.05 < fids[1] < fids[2]
    with pytest.raises(ValueError, match="two samples"):
        ev.fid(ref[:1], ref)


def test_prd_identities():
    p = np.array([0.2, 0.3, 0.5])
    c = ev.prd_curve(p, p, 11)
    assert abs(c.f_beta(1.0) - 1) < 1e-12
    assert np.allclose(c.precision, np.minimum(c.lambdas, 1))
    disjoint = ev.prd_curve(np.array([1.0, 0.0]), np.array([0.0, 1.0]), 11)
    assert disjoint.f_beta(8) == 0.0
    q = np.array([0.6, 0.4, 0.0])
    c2 = ev.prd_curve(p, q, 101)
    lam = c2.lambdas
    raw = np.minimum(lam[:, None] * p, q).sum(1)
    assert np.allclose(c2.precision, np.minimum(raw, 1)) and np.allclose(
        c2.recall, np.minimum(raw / lam, 1)
    )
    with pytest.raises(ValueError, match="probability"):
        ev.prd_curve(np.array([0.5, 0.6]), p[:2])
    with pytest.raises(ValueError, match="same length"):
        ev.prd_curve(p, np.array([0.5, 0.5]))


def test_prd_separates_mode_dropping_from_noise():
    ref = ev.gaussian_mixture_features(800, MEANS, 0.4, seed=6).x
    dropped = ev.gaussian_mixture_features(800, MEANS[:2], 0.4, seed=7).x
    c = ev.prd_scores(ref, dropped, clusters=8, runs=2, seed=0, n_angles=201)
    # every dropped sample is realistic (precision high) but half the modes are missed
    assert c.f_beta(1 / 8) > 0.9 and c.f_beta(8) < 0.6


def test_mauve_identities_and_closed_form():
    assert ev.mauve(np.array([0.5, 0.5]), np.array([0.5, 0.5])).score == 1.0
    m = ev.mauve(np.array([1.0, 0.0]), np.array([0.0, 1.0]), scaling=5, n_points=4000)
    # x = (1-l)^c, y = l^c, so the area is c * B(c+1, c) = 5 * 5! 4! / 10!
    exact = 5 * math.factorial(5) * math.factorial(4) / math.factorial(10)
    assert abs(m.score - exact) < 1e-4
    p = np.array([0.4, 0.4, 0.2])
    scores = [
        ev.mauve(p, (1 - t) * p + t * np.array([0.0, 0.0, 1.0])).score for t in (0.1, 0.4, 0.8)
    ]
    assert scores[0] > scores[1] > scores[2]
    assert ev.kl_divergence(np.array([0.5, 0.5]), np.array([1.0, 0.0])) == float("inf")


def test_quantize_histograms_sum_to_one():
    ref = ev.gaussian_mixture_features(200, MEANS, 0.4, seed=8).x
    h = ev.quantize(ref, ref[:50], clusters=4, seed=0)
    assert abs(h.p.sum() - 1) < 1e-12 and abs(h.q.sum() - 1) < 1e-12 and h.centers.shape == (4, 4)
