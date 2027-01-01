"""Neural autoregressive, residual, dequantized, augmented, manifold and equivariant flows."""

from __future__ import annotations

import numpy as np
import pytest

from generativeaikit import flows
from generativeaikit import neural as nn
from generativeaikit.flows.utils import brute_force_jacobian, brute_force_log_det


def perturb(model: nn.Module, scale: float = 0.3, seed: int = 0) -> None:
    """Move every parameter away from its special starting value."""
    gen = np.random.default_rng(seed)
    for p in model.parameters():
        p.data += scale * gen.normal(size=p.shape)


# --- neural autoregressive flows ---


@pytest.mark.parametrize("units", [1, 5])
def test_naf_inverts_and_reports_its_log_det(units: int) -> None:
    f = flows.NAF(3, hidden=[8], units=units, rng=0)
    perturb(f)
    x = np.random.default_rng(1).normal(size=(6, 3))
    z, ld = f.forward_and_log_det(nn.Tensor(x))
    back, ld_inv = f.inverse_and_log_det(z)
    assert np.allclose(back.data, x, rtol=1e-6, atol=1e-8)
    assert np.allclose(ld_inv.data, -ld.data, rtol=1e-6, atol=1e-6)
    brute = brute_force_log_det(lambda a: f(a).data, x)
    assert np.allclose(ld.data, brute, rtol=1e-5, atol=1e-6)


def test_naf_with_one_unit_is_affine_and_needs_a_unit() -> None:
    f = flows.NAF(1, hidden=[4], units=1, rng=0)
    perturb(f)
    z = f(np.linspace(-2, 2, 9)[:, None]).data[:, 0]
    assert np.allclose(np.diff(z), z[1] - z[0], rtol=1e-6)
    with pytest.raises(ValueError, match="units"):
        flows.NAF(2, units=0)


# --- residual flows ---


def test_russian_roulette_is_unbiased_where_truncation_is_not() -> None:
    J = np.array([[0.3, 0.2], [-0.1, 0.4]])
    exact = np.linalg.slogdet(np.eye(2) + J)[1]
    draws = flows.russian_roulette_log_det(nn.Tensor(np.tile(J, (40000, 1, 1))), p=0.5).data
    error = draws.std() / 200
    assert abs(draws.mean() - exact) < 4 * error
    assert abs(flows.power_series_log_det(nn.Tensor(J[None]), 1).item() - exact) > 20 * error


def test_russian_roulette_rejects_bad_arguments() -> None:
    J = nn.Tensor(np.zeros((1, 2, 2)))
    with pytest.raises(ValueError, match="p must"):
        flows.russian_roulette_log_det(J, p=1.0)
    with pytest.raises(ValueError, match="kept"):
        flows.russian_roulette_log_det(J, kept=0)


@pytest.mark.parametrize("rng", [0, np.random.default_rng(0)])
def test_residual_flow_with_roulette_keeps_the_map_and_averages_to_the_log_det(
    rng: int | np.random.Generator,
) -> None:
    f = flows.ResidualFlow(2, hidden=[8], terms=2, roulette=0.5, rng=rng)
    x = np.tile([[0.4, -0.7]], (5000, 1))
    z, ld = f.forward_and_log_det(nn.Tensor(x))
    exact = brute_force_log_det(lambda a: f(a).data, x[:1])[0]
    assert abs(ld.data.mean() - exact) < 4 * ld.data.std() / np.sqrt(5000)
    back, _ = f.inverse_and_log_det(z)
    assert np.allclose(back.data, x, rtol=1e-4)


# --- dequantization ---


def test_dequantization_noise_density_matches_its_jacobian() -> None:
    q = flows.VariationalDequantizer(2, 4, rng=0)
    perturb(q, 0.1)
    x = np.array([[0, 3], [2, 1]])
    eps = np.array([[0.3, -1.0], [0.8, 0.1]])
    u, log_q = q(x, eps)
    assert np.all((u.data > 0) & (u.data < 1))
    brute = brute_force_log_det(lambda e: q(x[: len(e)], e)[0].data, eps[:1])
    normal = -0.5 * (eps[:1] ** 2).sum() - np.log(2 * np.pi)
    assert np.allclose(log_q.data[:1], normal - brute, rtol=1e-5)


def test_exact_discrete_probabilities_sum_to_at_most_one() -> None:
    flow = flows.FlowSequence(flows.coupling_stack(2, 2, hidden=[8], seed=0))
    cells = np.stack(np.meshgrid(np.arange(4), np.arange(4)), axis=-1).reshape(-1, 2)
    total = np.exp(flows.discrete_log_prob(flow, cells, 4)).sum()
    # mass of the near-Gaussian start inside the square of half-width 2
    assert 0.8 < total < 1


@pytest.mark.parametrize("learned", [False, True])
def test_bound_lies_below_the_exact_value_and_tightens_with_samples(learned: bool) -> None:
    flow = flows.FlowSequence(flows.coupling_stack(2, 2, hidden=[8], seed=0))
    perturb(flow, 0.1)
    q = flows.VariationalDequantizer(2, 4, rng=0) if learned else None
    x = np.random.default_rng(0).integers(0, 4, size=(300, 2))
    exact = flows.discrete_log_prob(flow, x, 4).mean()
    one = flows.dequantized_log_prob(flow, x, 4, q, seed=np.random.default_rng(1)).data.mean()
    many = flows.dequantized_log_prob(flow, x, 4, q, samples=100).data.mean()
    assert one < many < exact + 0.02
    assert abs(many - exact) < 0.02


def test_fit_dequantized_trains_what_it_is_asked_to() -> None:
    x = np.random.default_rng(0).integers(0, 2, size=(200, 2)) * 3
    flow = flows.FlowSequence(flows.coupling_stack(2, 2, hidden=[8], seed=0))
    first = flows.fit_dequantized(flow, x, 4, steps=60, lr=0.02)
    assert first.losses[-10:].mean() < first.losses[:10].mean()
    before = [p.data.copy() for p in flow.parameters()]
    q = flows.VariationalDequantizer(2, 4, rng=0)
    start = [p.data.copy() for p in q.parameters()]
    flows.fit_dequantized(flow, x, 4, q, steps=3, train_flow=False)
    assert all(np.allclose(a, p.data) for a, p in zip(before, flow.parameters(), strict=True))
    assert not all(np.allclose(a, p.data) for a, p in zip(start, q.parameters(), strict=True))
    with pytest.raises(ValueError, match="nothing to train"):
        flows.fit_dequantized(flow, x, 4, train_flow=False)


# --- likelihood and typicality ---


def test_gaussian_likelihood_gap_matches_monte_carlo() -> None:
    P, Q = np.array([[2.0, 0.5], [0.5, 1.0]]), np.array([[0.5, 0.1], [0.1, 0.4]])
    shift = np.array([0.3, -0.2])
    gen = np.random.default_rng(0)
    p = gen.multivariate_normal(np.zeros(2), P, size=200000)
    q = gen.multivariate_normal(shift, Q, size=200000)
    prec = np.linalg.inv(P)
    energy = [-0.5 * np.einsum("ni,ij,nj->n", a, prec, a).mean() for a in (q, p)]
    assert np.isclose(flows.gaussian_likelihood_gap(P, Q, shift), energy[0] - energy[1], atol=0.01)


def test_typicality_scores_flag_both_sides_and_check_the_batch() -> None:
    assert np.allclose(flows.typicality_scores([1.0, 3.0], [2.0, 2.0]), [1.0, 1.0])
    assert np.allclose(flows.typicality_scores([1.0, 3.0, 9.0], [0.0], batch=2), [2.0])
    for batch in (0, 3):
        with pytest.raises(ValueError, match="batch"):
            flows.typicality_scores([1.0, 2.0], [0.0], batch=batch)


# --- augmented neural ODEs ---


def test_plain_ode_keeps_order_and_the_trajectory_ends_at_the_output() -> None:
    m = flows.AugmentedODE(1, extra=0, hidden=[16], rng=0)
    perturb(m)
    x = np.linspace(-2, 2, 50)[:, None]
    assert np.all(np.diff(m(x).data[:, 0]) > 0)
    path = m.trajectory(x)
    assert path.shape == (11, 50, 1)
    assert np.allclose(path[0], x) and np.allclose(path[-1], m(x).data, rtol=1e-6)


def test_extra_coordinate_beats_the_order_preserving_limit() -> None:
    x = np.linspace(-1, 1, 32)[:, None]
    m = flows.AugmentedODE(1, extra=1, hidden=[16], steps=5, rng=np.random.default_rng(0))
    fit = flows.fit_ode_map(m, x, -x, steps=150, lr=0.02)
    assert fit.losses[-1] < 0.05 < np.mean(x**2)


def test_augmented_ode_readout_shape_and_validation() -> None:
    m = flows.AugmentedODE(2, extra=1, hidden=[4], readout=3, rng=0)
    assert m(np.zeros((5, 2))).shape == (5, 3)
    with pytest.raises(ValueError, match="extra"):
        flows.AugmentedODE(2, extra=-1)


# --- tori and spheres ---


def test_mobius_stays_on_the_circle_and_is_undone_by_the_opposite_point() -> None:
    angle = np.linspace(-3, 3, 7)
    z = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    w = np.tile([0.4, -0.5], (7, 1))
    out, log_slope = flows.mobius(nn.Tensor(z), nn.Tensor(w))
    assert np.allclose(np.linalg.norm(out.data, axis=1), 1, rtol=1e-6)
    back, _ = flows.mobius(out, nn.Tensor(-w))
    assert np.allclose(back.data, z, rtol=1e-6, atol=1e-10)
    h = 1e-6
    moved = np.stack([np.cos(angle + h), np.sin(angle + h)], axis=1)
    speed = np.linalg.norm(flows.mobius(nn.Tensor(moved), nn.Tensor(w))[0].data - out.data, axis=1)
    assert np.allclose(np.log(speed / h), log_slope.data, atol=1e-4)


def test_torus_flow_density_integrates_to_one_and_has_no_seam() -> None:
    f = flows.TorusFlow(2, layers=4, hidden=[8], rng=np.random.default_rng(0))
    perturb(f, 0.2)
    n = 60
    a = np.arange(n) * 2 * np.pi / n - np.pi
    grid = np.stack(np.meshgrid(a, a), axis=-1).reshape(-1, 2)
    assert np.isclose(np.exp(f.log_prob(grid).data).sum() * (2 * np.pi / n) ** 2, 1, atol=1e-3)
    x = np.array([[np.pi, 0.3]])
    assert np.isclose(f.log_prob(x).item(), f.log_prob(x - [[2 * np.pi, 0]]).item(), rtol=1e-6)


def test_torus_flow_samples_follow_the_density_in_odd_dimension() -> None:
    f = flows.TorusFlow(3, layers=3, hidden=[8], rng=0)
    perturb(f, 0.3)
    x = f.sample(20000, seed=np.random.default_rng(1))
    assert x.shape == (20000, 3) and np.all(np.abs(x) <= np.pi)
    # E_p[1 / p] is the volume of the torus
    inverse = np.exp(-f.log_prob(x).data)
    assert abs(inverse.mean() - (2 * np.pi) ** 3) < 5 * inverse.std() / np.sqrt(len(x))
    with pytest.raises(ValueError, match="dim"):
        flows.TorusFlow(1)


def test_fit_torus_learns_a_cluster_on_the_seam() -> None:
    gen = np.random.default_rng(0)
    data = np.pi + 0.4 * gen.normal(size=(500, 2))
    f = flows.TorusFlow(2, layers=2, hidden=[8], rng=0)
    fit = flows.fit_torus(f, data, steps=100, lr=0.02)
    assert fit.losses[-10:].mean() < 2 * np.log(2 * np.pi) - 1


def test_sphere_geodesics_have_unit_radius_and_the_right_velocity() -> None:
    a, b = flows.uniform_sphere(20, seed=0), flows.uniform_sphere(20, np.random.default_rng(1))
    t = np.linspace(0.05, 0.9, 20)
    x, v = flows.sphere_geodesic(a, b, t)
    assert np.allclose(np.linalg.norm(x, axis=1), 1, rtol=1e-6)
    h = 1e-6
    ahead, behind = (flows.sphere_geodesic(a, b, t + s)[0] for s in (h, -h))
    assert np.allclose(v, (ahead - behind) / (2 * h), atol=1e-6)
    assert np.allclose(flows.sphere_geodesic(a, b, 1.0)[0], b, rtol=1e-6)
    still, zero = flows.sphere_geodesic(a, a, 0.5)
    assert np.allclose(still, a, rtol=1e-6) and np.allclose(zero, 0, atol=1e-7)


def test_sphere_field_is_tangent_and_its_divergence_is_intrinsic() -> None:
    field = flows.SphereField(hidden=[16], rng=0)
    x = flows.uniform_sphere(5, seed=2)
    assert np.allclose((field(nn.Tensor(x), 0.3).data * x).sum(axis=1), 0, atol=1e-12)

    def extended(y: np.ndarray) -> np.ndarray:  # constant along rays, so its trace is intrinsic
        unit = y / np.linalg.norm(y, axis=1, keepdims=True)
        return field(nn.Tensor(unit), 0.3).data

    trace = np.trace(brute_force_jacobian(extended, x), axis1=1, axis2=2)
    assert np.allclose(field.divergence(nn.Tensor(x), 0.3).data, trace, atol=1e-5)


def test_sphere_flow_integrates_to_one_and_matching_learns_a_cluster() -> None:
    gen = np.random.default_rng(0)
    data = np.array([0.0, 0.0, 1.0]) + 0.4 * gen.normal(size=(500, 3))
    data /= np.linalg.norm(data, axis=1, keepdims=True)
    field = flows.SphereField(hidden=[16], rng=0)
    fit = flows.fit_sphere_matching(field, data, steps=200, lr=0.02)
    assert fit.method == "geodesic"
    assert flows.integrate_sphere(field, flows.uniform_sphere(500), steps=5)[:, 2].mean() > 0.6
    H, L = np.meshgrid((np.arange(60) + 0.5) / 30 - 1, (np.arange(20) + 0.5) * np.pi / 10)
    r = np.sqrt(1 - H**2)
    grid = np.stack([r * np.cos(L), r * np.sin(L), H], axis=-1).reshape(-1, 3)
    mass = 4 * np.pi * np.exp(flows.sphere_log_prob(field, grid, steps=10)).mean()
    assert np.isclose(mass, 1, atol=0.01)


# --- equivariant flows ---


def test_particle_energy_of_a_pair_and_sampling() -> None:
    x = np.array([[0.0, 0.0, 5.0, 0.0]])
    assert np.allclose(flows.particle_energy(x), -4 + 0.9)
    assert np.allclose(flows.particle_energy(x, a=2.0), -4 + 0.9 + 2)
    s = flows.sample_particles(200, particles=2, steps=300, seed=0).reshape(-1, 2, 2)
    assert np.allclose(s.mean(axis=1), 0, atol=1e-12)
    distance = np.linalg.norm(s[:, 0] - s[:, 1], axis=1)
    wells = np.abs(np.abs(distance - 4) - np.sqrt(4 / 1.8))
    assert np.mean(wells < 0.6) > 0.8


def test_mean_free_basis_is_orthonormal_and_ignores_translations() -> None:
    basis = flows.mean_free_basis(4, space=3)
    assert basis.shape == (12, 9)
    assert np.allclose(basis.T @ basis, np.eye(9), atol=1e-12)
    assert np.allclose(np.tile([1.0, -2.0, 3.0], 4) @ basis, 0, atol=1e-12)


def make_equivariant(space: int = 2) -> flows.EquivariantFlow:
    f = flows.EquivariantFlow(3, space=space, steps=20)
    perturb(f, 0.05)
    return f


def test_radial_field_divergence_matches_the_jacobian() -> None:
    f = make_equivariant(space=3)
    x = np.random.default_rng(0).normal(size=(4, 9)) * 2
    jac = brute_force_jacobian(
        lambda a: f.field.velocity_and_divergence(nn.Tensor(a), 0.3)[0].data, x
    )
    div = f.field.velocity_and_divergence(nn.Tensor(x), 0.3)[1].data
    assert np.allclose(div, np.trace(jac, axis1=1, axis2=2), rtol=1e-5, atol=1e-6)


def test_equivariant_flow_commutes_with_rotations_and_permutations() -> None:
    f = make_equivariant()
    gen = np.random.default_rng(0)
    x = gen.normal(size=(6, 3, 2)) * 2
    c, s = np.cos(0.7), np.sin(0.7)
    R = np.array([[c, -s], [s, c]])
    moved = (x @ R.T)[:, [2, 0, 1]]
    z = f(x.reshape(6, -1)).data.reshape(6, 3, 2)
    z_moved = f(moved.reshape(6, -1)).data.reshape(6, 3, 2)
    assert np.allclose(z_moved, (z @ R.T)[:, [2, 0, 1]], rtol=1e-6, atol=1e-10)
    lp = [flows.centred_log_prob(f, a.reshape(6, -1)).data for a in (x, moved)]
    assert np.allclose(*lp, rtol=1e-6)


def test_equivariant_flow_inverts_and_has_a_normalized_centred_density() -> None:
    f = make_equivariant()
    basis = flows.mean_free_basis(3)
    x = np.random.default_rng(0).normal(size=(4, 4)) @ basis.T
    z, ld = f.forward_and_log_det(nn.Tensor(x))
    back, ld_inv = f.inverse_and_log_det(z)
    assert np.allclose(back.data, x, atol=1e-5) and np.allclose(ld.data, -ld_inv.data, atol=1e-5)
    # change of variables in the four centred coordinates
    brute = brute_force_log_det(lambda y: f(y @ basis.T).data @ basis, x @ basis)
    expected = -0.5 * (z.data**2).sum(axis=1) - 2 * np.log(2 * np.pi) + brute
    assert np.allclose(flows.centred_log_prob(f, x).data, expected, atol=1e-4)
