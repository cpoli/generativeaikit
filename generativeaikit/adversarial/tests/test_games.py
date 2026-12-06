"""The Dirac-GAN (Mescheder et al. 2018) and the two-time-scale quadratic game."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from generativeaikit import adversarial as adv


def _numeric_jacobian(field, eps=1e-6):
    cols = []
    for j in range(2):
        e = np.zeros(2)
        e[j] = eps
        cols.append((field(*e) - field(*-e)) / (2 * eps))
    return np.stack(cols, axis=1)


@given(st.floats(0, 5))
@settings(max_examples=30, deadline=None)
def test_dirac_eigenvalues_match_the_closed_form(gamma):
    # Mescheder et al. (2018), sec. 2 and 3: +-i f'(0) unregularized, and
    # -gamma/2 +- sqrt(gamma^2/4 - f'(0)^2) with R1, where f'(0) = 1/2.
    J = adv.dirac_jacobian(gamma)
    assert np.allclose(J, _numeric_jacobian(lambda t, p: adv.dirac_field(t, p, gamma)))
    root = np.sqrt(complex(gamma**2 / 4 - 0.25))
    expected = np.sort_complex(np.array([-gamma / 2 + root, -gamma / 2 - root]))
    assert np.allclose(np.sort_complex(np.linalg.eigvals(J)), expected)
    traj = adv.dirac_gan(1.0, 1.0, steps=1, lr=0.1, gamma=gamma)
    assert np.allclose(np.sort_complex(traj.eigenvalues), expected)


def test_unregularized_dirac_gan_has_purely_imaginary_eigenvalues():
    eig = adv.dirac_gan(1.0, 0.0, steps=1, lr=0.1).eigenvalues
    assert np.allclose(eig.real, 0) and np.allclose(np.sort(eig.imag), [-0.5, 0.5])


def test_dirac_gan_simultaneous_diverges_alternating_cycles_r1_converges():
    sim = adv.dirac_gan(1.0, 1.0, steps=500, lr=0.1)
    assert np.all(np.diff(sim.distance) > 0)  # each step multiplies |.| by about sqrt(1 + h^2/4)
    alt = adv.dirac_gan(1.0, 1.0, steps=500, lr=0.1, method="alternating")
    assert alt.distance[-100:].min() > 0.5 and alt.distance.max() < 3
    r1 = adv.dirac_gan(1.0, 1.0, steps=500, lr=0.1, gamma=1.0)
    assert r1.distance[-1] < 1e-3 * r1.distance[0]
    assert r1.path.shape == (501, 2)


def test_dirac_gan_field_points_away_from_a_misplaced_generator():
    # With theta > 0 and psi > 0 the discriminator calls theta real and the
    # generator moves towards the data at 0.
    v = adv.dirac_field(1.0, 1.0)
    assert v[0] < 0 and v[1] > 0


@pytest.mark.parametrize("ratio", [0.5, 1.0, 2.5, 4.0])
def test_quadratic_game_stability_threshold(ratio):
    # Stable iff ratio > a / c when b^2 > a c (Jin et al. 2020, Prop. 26).
    a, b, c = 1.0, 2.0, 0.5
    J = adv.quadratic_game_jacobian(a, b, c, ratio)
    field = lambda x, y: adv.quadratic_game_field(x, y, a, b, c, ratio)  # noqa: E731
    assert np.allclose(J, _numeric_jacobian(field))
    tr, det = a - ratio * c, ratio * (b**2 - a * c)
    root = np.sqrt(complex(tr**2 - 4 * det))
    eig = adv.quadratic_game(1.0, 1.0, steps=1, lr=0.01, a=a, b=b, c=c, ratio=ratio).eigenvalues
    assert np.allclose(np.sort_complex(eig), np.sort_complex(np.array([tr + root, tr - root]) / 2))
    assert (eig.real.max() < 0) == (ratio > a / c)


def test_two_time_scales_converge_where_one_diverges():
    one = adv.quadratic_game(1.0, 1.0, steps=400, lr=0.05, ratio=1.0)
    two = adv.quadratic_game(1.0, 1.0, steps=1500, lr=0.05, ratio=4.0)
    assert one.distance[-1] > 10 * one.distance[0]
    assert two.distance[-1] < 1e-3 * two.distance[0]
    alt = adv.quadratic_game(1.0, 1.0, steps=1500, lr=0.05, ratio=4.0, method="alternating")
    assert alt.distance[-1] < 1e-3


def test_games_validate():
    with pytest.raises(ValueError, match="method"):
        adv.dirac_gan(1.0, 1.0, steps=1, lr=0.1, method="extragradient")
    with pytest.raises(ValueError):
        adv.dirac_gan(1.0, 1.0, steps=0, lr=0.1)
    with pytest.raises(ValueError):
        adv.quadratic_game(1.0, 1.0, steps=1, lr=-1.0)
    with pytest.raises(ValueError):
        adv.dirac_jacobian(-1.0)
