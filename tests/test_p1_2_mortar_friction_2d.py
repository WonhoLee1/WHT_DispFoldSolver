"""P1-2 T3 (seam S3, class level): 2D finite-sliding mortar contact with Coulomb friction.

A slave chain of length LENGTH is pressed by PEN into a longer flat main chain of unequal segments: the
pressure is P = K * PEN, so the resultants per unit thickness are closed form. GAMMA is the elastic slip.
"""
from __future__ import annotations

import pickle

import numpy as np
import pytest
from scipy.sparse import coo_matrix

from dispsolver.constraint.finite_sliding_mortar2d import FiniteSlidingMortar2D
from dispsolver.constraint3d.finite_sliding_mortar3d import FiniteSlidingDualMortar3D

K, PEN, MU, GAMMA = 1.0e3, 0.01, 0.3, 1.0e-3
P = K * PEN
SLAVE = np.array([0.0, 0.3, 0.75, 1.2])
MAIN = np.array([-3.0, -1.9, -1.1, 0.1, 0.5, 1.45, 2.2, 3.4, 5.0])
LENGTH, NS = 1.2, len(SLAVE)


def _geometry(main=MAIN):
    """Positions, slave and main segments; both ordered with their body on the left."""
    x = np.vstack([np.column_stack([s, np.zeros(len(s))]) for s in (SLAVE, main)])
    slave = [(i, i + 1) for i in range(NS - 1)]
    return x, slave, [(NS + i + 1, NS + i) for i in range(len(main) - 1)]


def _contact(main=MAIN, label=lambda i: i, **kw):
    x, slave, segments = _geometry(main)
    named = lambda faces: [tuple(label(n) for n in f) for f in faces]
    kw = {"friction_coefficient": MU, "elastic_slip": GAMMA, **kw}
    return FiniteSlidingMortar2D(slave_segments=named(slave), master_segments=named(segments),
                                 nid_to_idx={label(i): i for i in range(len(x))}, coords=x,
                                 penalty_stiffness=K, **kw), x


def _press(x, shift=0.0, pen=PEN):
    u = np.zeros_like(x)
    u[:NS] = [shift, -pen]
    return u


def _on_slave(c, u):
    """Resultant contact force ON the slave (assemble returns the internal force)."""
    f = np.asarray(c.assemble(u.ravel())[0]).reshape(-1, 2)
    np.testing.assert_allclose(f.sum(0), 0.0, atol=1e-10)
    return -f[:NS].sum(0)


def _turn(angle):
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


@pytest.mark.parametrize("mortar_type", ["DUAL", "STANDARD"])
def test_stick_then_slip_then_reversal(mortar_type):
    c, x = _contact(mortar_type=mortar_type)
    c.commit_friction_state(_press(x).ravel())
    for shift, expected in [(0.4e-3, 0.4), (1.0e-3, 1.0), (5.0e-3, 1.0), (4.0e-3, 0.0), (3.5e-3, -0.5), (0.0, -1.0)]:
        u = _press(x, shift)
        np.testing.assert_allclose(_on_slave(c, u), [-expected * MU * P * LENGTH, P * LENGTH], atol=1e-7 * P)
        c.commit_friction_state(u.ravel())


def test_statistics_are_per_unit_thickness():
    c, x = _contact()
    stats = c.assemble(_press(x).ravel())[2]
    assert stats["total_normal_force"] == pytest.approx(P * LENGTH, rel=1e-9)
    assert stats["max_penetration"] == pytest.approx(PEN, rel=1e-9)
    assert stats["n_active"] == NS


def test_default_elastic_slip_is_the_abaqus_fraction_of_the_mean_segment():
    assert _contact(elastic_slip=None)[0].elastic_slip == pytest.approx(0.005 * LENGTH / 3)
    assert _contact(elastic_slip=None, slip_tolerance=0.02)[0].elastic_slip == pytest.approx(0.02 * LENGTH / 3)


@pytest.mark.parametrize("increments", [1, 37])
def test_long_slide_does_not_depend_on_the_number_of_increments(increments):
    c, x = _contact()
    c.commit_friction_state(_press(x).ravel())
    for s in np.linspace(0.0, 2.3, increments + 1)[1:]:
        u = _press(x, s)
        assert _on_slave(c, u)[0] == pytest.approx(-MU * P * LENGTH, rel=1e-8)
        c.commit_friction_state(u.ravel())
    assert _on_slave(c, _press(x, 2.3 - 0.5 * GAMMA))[0] == pytest.approx(-0.5 * MU * P * LENGTH, rel=1e-6)


@pytest.mark.parametrize("angle", [np.pi / 2, -np.pi / 2, np.pi, 0.4])
def test_rigid_rotation_turns_the_stored_friction_with_the_bodies(angle):
    c, x = _contact()
    c.commit_friction_state(_press(x).ravel())
    u = _press(x, 0.4e-3)
    c.commit_friction_state(u.ravel())
    before = np.asarray(c.assemble(u.ravel())[0]).reshape(-1, 2)
    assert -before[:NS, 0].sum() == pytest.approx(-0.4 * MU * P * LENGTH, rel=1e-7)
    R = _turn(angle)
    after = np.asarray(c.assemble(((x + u) @ R.T - x).ravel())[0]).reshape(-1, 2)
    np.testing.assert_allclose(after, before @ R.T, atol=1e-9 * P)


def test_a_node_that_lands_within_the_increment_only_counts_the_slip_after_touching():
    c, x = _contact()
    c.commit_friction_state(_press(x, pen=-PEN).ravel())
    assert _on_slave(c, _press(x, GAMMA))[0] == pytest.approx(-0.5 * MU * P * LENGTH, rel=1e-7)


@pytest.mark.parametrize("thickness", [0.35, 2.0])
def test_equals_a_3d_strip_of_any_thickness(thickness):
    """Plane strain: a 3D strip with a curved, unevenly loaded interface, divided by its thickness."""
    c, x = _contact()
    n = len(x)
    _, slave, main = _geometry()
    quad = lambda faces: [(a, b, b + n, a + n) for a, b in faces]
    X = np.vstack([np.column_stack([x, np.full(n, z)]) for z in (0.0, thickness)])
    strip = FiniteSlidingDualMortar3D(quad(slave), quad(main), {i: i for i in range(2 * n)}, X, K,
                                      friction_coefficient=MU, elastic_slip=GAMMA)
    noise = np.random.default_rng(3).uniform(-4e-3, 4e-3, x.shape)
    lift = lambda u: np.tile(np.column_stack([u, np.zeros(n)]), (2, 1)).ravel()
    for shift in (0.0, 0.3 * GAMMA, 0.4):
        u = _press(x, shift) + noise
        f3 = np.asarray(strip.assemble(lift(u))[0]).reshape(2, n, 3).sum(0) / thickness
        assert np.abs(f3).max() > 0.1 * P
        np.testing.assert_allclose(np.asarray(c.assemble(u.ravel())[0]).reshape(-1, 2), f3[:, :2], atol=1e-9 * P)
        c.commit_friction_state(u.ravel())
        strip.commit_friction_state(lift(u))


@pytest.mark.parametrize("covered", [1.2, 0.9, 0.4, 0.05])
def test_pressure_acts_on_the_covered_part_only(covered):
    c, x = _contact(main=np.array([covered - 3.0, covered - 1.0, covered]), friction_coefficient=0.0)
    f = np.asarray(c.assemble(_press(x).ravel())[0]).reshape(-1, 2)
    for side, sign in ((slice(None, NS), -1.0), (slice(NS, None), 1.0)):
        assert sign * f[side, 1].sum() == pytest.approx(P * covered, rel=1e-8)
        assert sign * (x[side, 0] @ f[side, 1]) == pytest.approx(0.5 * P * covered ** 2, rel=1e-7)


@pytest.mark.parametrize("mortar_type", ["DUAL", "STANDARD"])
@pytest.mark.parametrize("hanging", [False, True])
@pytest.mark.parametrize("state", ["stick", "slip", "landing", "frictionless"])
def test_tangent_is_the_derivative_of_force(state, hanging, mortar_type):
    """Rotated bodies, kinked surfaces, stored slip, partly covered segments."""
    main = np.array([0.4, 0.9, 1.7]) if hanging else MAIN
    c, x = _contact(main, mortar_type=mortar_type, **({"friction_coefficient": 0.0} if state == "frictionless" else {}))
    noise = np.random.default_rng(1).uniform(-1e-3, 1e-3, x.shape)
    if state == "landing":
        c.commit_friction_state(_press(x, pen=-PEN).ravel())
        shift, noise = 0.5 * GAMMA, 0.1 * noise
    else:
        c.commit_friction_state(_press(x, pen=0.8 * PEN).ravel())
        c.commit_friction_state(_press(x, 0.3 * GAMMA, pen=0.9 * PEN).ravel())
        shift, noise = (0.2 * GAMMA, 0.1 * noise) if state == "stick" else (20.0 * GAMMA, noise)
    R = _turn(np.radians(25))
    u = ((x + _press(x, shift) + noise) @ R.T - x).ravel()
    assert bool(c.get_friction_state(u)) == (state == "slip")
    f, (rows, cols, data), _ = c.assemble(u)
    tangent = coo_matrix((data, (rows, cols)), shape=(u.size, u.size)).toarray()
    h = 1e-7
    numerical = np.column_stack([(np.asarray(c.assemble(u + h * e)[0]) - np.asarray(c.assemble(u - h * e)[0])) / (2 * h)
                                 for e in np.eye(u.size)])
    assert np.linalg.norm(f) > 0.1 * P
    assert np.linalg.norm(tangent - numerical) < 1e-6 * np.linalg.norm(numerical)


def test_output_is_on_the_given_nodes_with_the_2d_tangent():
    """The contact normal enters the slave (+y), its tangent is -x: slip and shear along +x are negative."""
    label = lambda i: 100 - 7 * i
    c, x = _contact(label=label)
    c.commit_friction_state(_press(x).ravel())
    u = _press(x, 0.2)
    c.commit_friction_state(u.ravel())
    R = _turn(np.pi / 2)
    for moved in (u, (x + u) @ R.T - x):
        out = c.nodal_output(moved.ravel())
        assert sorted(out.node_ids) == sorted(label(i) for i in range(NS))
        np.testing.assert_allclose(out.pressure, P, rtol=1e-8)
        np.testing.assert_allclose(out.opening, -PEN, rtol=1e-8)
        np.testing.assert_allclose(out.shear, np.full((NS, 1), -MU * P), rtol=1e-7)
        np.testing.assert_allclose(out.slip, np.full((NS, 1), -0.2), rtol=1e-7)
        assert out.sliding.all()


@pytest.mark.parametrize("angle", np.radians([0.0, 90.0, 180.0, 270.0, 33.0]))
def test_output_sign_does_not_depend_on_the_reference_orientation(angle):
    """The 3D output tangents switch axis when the normal is the global 1-axis."""
    x, slave, main = _geometry()
    R = _turn(angle)
    c = FiniteSlidingMortar2D(slave, main, {i: i for i in range(len(x))}, x @ R.T, K,
                              friction_coefficient=MU, elastic_slip=GAMMA)
    c.commit_friction_state((_press(x) @ R.T).ravel())
    out = c.nodal_output((_press(x, 0.2) @ R.T).ravel())
    np.testing.assert_allclose(out.shear, np.full((NS, 1), -MU * P), rtol=1e-7)


def test_active_friction_and_frozen_sets_hold_nodes_of_the_mesh():
    c, x = _contact()
    everything = frozenset(range(NS))
    assert c.get_active_set(_press(x).ravel()) == everything
    assert c.get_active_set(_press(x, pen=-PEN).ravel()) == frozenset()
    c.commit_friction_state(_press(x).ravel())
    assert c.get_friction_state(_press(x, 0.5).ravel()) == everything
    c.frozen_active_nodes = {0, 1}
    assert c.frozen_active_nodes == {0, 1}
    pulled = _press(x, pen=-PEN)  # frozen nodes keep the linear branch, also in tension
    assert c.get_active_set(pulled.ravel()) == {0, 1}
    assert _on_slave(c, pulled)[1] == pytest.approx(-P * (0.15 + 0.375), rel=1e-8)  # their tributary lengths
    c.frozen_active_nodes = None
    assert _on_slave(c, pulled)[1] == 0.0


def test_augmentation_converges_to_the_pressure_of_the_multiplier():
    """lam <- lam + K pen at fixed penetration: the pressure grows by P per update."""
    c, x = _contact(augmented_lagrange=True, friction_coefficient=0.0)
    u = _press(x).ravel()
    assert c.augmentation_tolerance == pytest.approx(0.05 * np.diff(MAIN).mean())
    assert c.augmentation_residual(u) == pytest.approx(PEN, rel=1e-8)
    for k in (1, 2):
        c.update_augmented_multipliers(u)
        assert _on_slave(c, u.reshape(-1, 2))[1] == pytest.approx((k + 1) * P * LENGTH, rel=1e-8)
    c.update_augmented_multipliers(np.zeros_like(u))
    assert c.augmentation_residual(np.zeros_like(u)) < 1e-12


def test_allowed_penetration_is_given_per_mesh_node():
    c, x = _contact()
    u = _press(x).ravel()
    assert c.penetration(u) == pytest.approx({n: PEN for n in range(NS)}, rel=1e-8)
    c.set_allowed_penetration(dict.fromkeys(range(NS), 0.25 * PEN))
    assert _on_slave(c, u.reshape(-1, 2))[1] == pytest.approx(0.75 * P * LENGTH, rel=1e-8)


def test_history_survives_a_restart_file_and_a_cutback():
    old, x = _contact(augmented_lagrange=True)
    old.commit_friction_state(_press(x).ravel())
    old.update_augmented_multipliers(_press(x).ravel())
    old.commit_friction_state(_press(x, 0.5e-3).ravel())
    u = _press(x, 0.8e-3)
    expected, state = _on_slave(old, u), pickle.loads(pickle.dumps(old.capture_state()))
    assert expected[0] == pytest.approx(-0.8 * MU * 2 * P * LENGTH, rel=1e-7)
    old.commit_friction_state(_press(x, -0.5).ravel())
    old.update_augmented_multipliers(_press(x).ravel())
    assert not np.allclose(_on_slave(old, u), expected)
    for c in (old, _contact(augmented_lagrange=True)[0]):
        c.restore_state(state)
        np.testing.assert_allclose(_on_slave(c, u), expected, rtol=1e-12)


@pytest.mark.parametrize("dim", [2, 3])
def test_interior_points_orient_the_main_normal(dim):
    """A point of the main body (three components from the model layer) tells that the reference
    overclosure is contact, not a gap."""
    x, slave, main = _geometry()
    x[:NS, 1] -= PEN
    inside = {s: np.array([x[list(s), 0].mean(), -1.0, 0.0][:dim]) for s in main}
    c = FiniteSlidingMortar2D(slave, main, {i: i for i in range(len(x))}, x, K, master_interior=inside)
    assert _on_slave(c, np.zeros_like(x))[1] == pytest.approx(P * LENGTH, rel=1e-8)


def test_higher_order_segments_are_refused():
    x, slave, main = _geometry()
    with pytest.raises(NotImplementedError, match="two-node"):
        FiniteSlidingMortar2D([(0, 1, 2)], main, {i: i for i in range(len(x))}, x, K)
