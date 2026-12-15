"""P1-2 T1 (seam S1): Coulomb friction of the finite-sliding mortar contact class.

Flat unit slave facet grid pressed by PEN into a large master: pressure P = K * PEN, so every
expected value below is closed form. GAMMA is the elastic slip at which a node starts to slide.
"""
from __future__ import annotations

import pickle

import numpy as np
import pytest
from scipy.sparse import coo_matrix

from dispsolver.constraint3d.finite_sliding_mortar3d import FiniteSlidingDualMortar3D
from tests.test_p1_1_mortar_kernel import _grid, _pair, _rotation

K, PEN, MU, GAMMA = 1.0e3, 0.01, 0.3, 1.0e-3
P = K * PEN


def _contact(slave=None, master=None, **kw):
    slave = slave or _grid(3, 3, 0.0, up=False, distort=0.06)
    if master is None:
        master = _grid(7, 6, 0.0, lx=8.0, ly=8.0, distort=0.1)
        master[0][:, :2] -= 3.3
    x, fs, fm = _pair(slave, master)
    ns = len(slave[0])
    below = {f: np.array([0.0, 0.0, -5.0]) + x[list(f)].mean(0) for f in fm}
    kw = {"friction_coefficient": MU, "elastic_slip": GAMMA, **kw}
    return FiniteSlidingDualMortar3D(slave_faces=fs, master_faces=fm, nid_to_idx={i: i for i in range(len(x))},
                                     coords=x, penalty_stiffness=K, master_interior=below, **kw), x, ns


def _press(x, ns, shift=(0.0, 0.0), pen=PEN):
    u = np.zeros_like(x)
    u[:ns] = [*shift, -pen]
    return u


def _friction(c, u, ns):
    """Resultant friction force ON the slave (f is the internal force)."""
    f = np.asarray(c.assemble(u.ravel())[0]).reshape(-1, 3)
    np.testing.assert_allclose(f.sum(0), 0.0, atol=1e-10)
    return -f[:ns].sum(0)


@pytest.mark.parametrize("mortar_type", ["DUAL", "STANDARD"])
def test_stick_then_slip_then_reversal(mortar_type):
    c, x, ns = _contact(mortar_type=mortar_type)
    c.commit_friction_state(_press(x, ns).ravel())
    for shift, expected in [(0.4e-3, 0.4), (1.0e-3, 1.0), (5.0e-3, 1.0), (4.0e-3, 0.0), (3.5e-3, -0.5), (0.0, -1.0)]:
        u = _press(x, ns, (shift, 0.0))
        f = _friction(c, u, ns)
        assert f[0] == pytest.approx(-expected * MU * P, abs=1e-8 * P)
        assert f[1] == pytest.approx(0.0, abs=1e-8 * P)
        assert f[2] == pytest.approx(P, rel=1e-8)
        c.commit_friction_state(u.ravel())


def test_oblique_slip_opposes_the_motion_and_reports_the_slipping_nodes():
    c, x, ns = _contact()
    c.commit_friction_state(_press(x, ns).ravel())
    assert c.get_friction_state(_press(x, ns, (0.5e-3, 0.0)).ravel()) == frozenset()
    beta = 0.7
    u = _press(x, ns, (0.1 * np.cos(beta), 0.1 * np.sin(beta)))
    np.testing.assert_allclose(_friction(c, u, ns), [-MU * P * np.cos(beta), -MU * P * np.sin(beta), P], rtol=1e-7)
    assert c.get_friction_state(u.ravel()) == frozenset(range(ns))


@pytest.mark.parametrize("increments", [1, 37])
def test_long_slide_does_not_depend_on_the_number_of_increments(increments):
    """3.7 slave facets along x, then 0.5 GAMMA back: the result needs the history, not only the last state."""
    c, x, ns = _contact()
    c.commit_friction_state(_press(x, ns).ravel())
    for s in np.linspace(0.0, 3.7 / 3, increments + 1)[1:]:
        u = _press(x, ns, (s, 0.0))
        assert _friction(c, u, ns)[0] == pytest.approx(-MU * P, rel=1e-8)
        c.commit_friction_state(u.ravel())
    assert _friction(c, _press(x, ns, (3.7 / 3 - 0.5 * GAMMA, 0.0)), ns)[0] == pytest.approx(-0.5 * MU * P, rel=1e-6)


@pytest.mark.parametrize("axis", [(0, 0, 1), (0, 1, 0), (1, 0.3, 0.2)])
def test_rigid_rotation_turns_the_stored_friction_with_the_bodies(axis):
    """90 degrees in one increment, about the normal, a tangent and a general axis."""
    c, x, ns = _contact()
    c.commit_friction_state(_press(x, ns).ravel())
    u = _press(x, ns, (0.4e-3, 0.3e-3))
    c.commit_friction_state(u.ravel())
    Q = _rotation(axis, np.pi / 2)
    before = np.asarray(c.assemble(u.ravel())[0]).reshape(-1, 3)
    assert np.hypot(*before[:ns, :2].sum(0)) == pytest.approx(0.5 * MU * P, rel=1e-7)
    after = np.asarray(c.assemble(((x + u) @ Q.T - x).ravel())[0]).reshape(-1, 3)
    np.testing.assert_allclose(after, before @ Q.T, atol=1e-9 * P)


def test_closing_along_the_normal_creates_no_friction():
    c, x, ns = _contact()
    c.commit_friction_state(_press(x, ns).ravel())
    np.testing.assert_allclose(_friction(c, _press(x, ns, pen=5 * PEN), ns), [0, 0, 5 * P], atol=1e-8 * P)


def test_a_node_that_lands_within_the_increment_only_counts_the_slip_after_touching():
    """From 0.01 above to 0.01 below while moving 1 GAMMA sideways: half of the path is in contact."""
    c, x, ns = _contact()
    c.commit_friction_state(_press(x, ns, pen=-PEN).ravel())
    assert _friction(c, _press(x, ns, (GAMMA, 0.0)), ns)[0] == pytest.approx(-0.5 * MU * P, rel=1e-7)


def test_opening_forgets_the_elastic_slip():
    c, x, ns = _contact()
    for u in (_press(x, ns), _press(x, ns, (0.8e-3, 0.0)), _press(x, ns, (0.8e-3, 0.0), pen=-PEN),
              _press(x, ns, (0.8e-3, 0.0))):
        c.commit_friction_state(u.ravel())
    assert abs(_friction(c, _press(x, ns, (0.8e-3, 0.0)), ns)[0]) < 1e-8 * P


def test_capture_and_restore_bring_back_the_friction_history():
    c, x, ns = _contact()
    c.commit_friction_state(_press(x, ns).ravel())
    c.commit_friction_state(_press(x, ns, (0.5e-3, 0.0)).ravel())
    u = _press(x, ns, (0.8e-3, 0.0))
    before, state = _friction(c, u, ns), c.capture_state()
    c.commit_friction_state(_press(x, ns, (-0.5, 0.2)).ravel())
    assert not np.allclose(_friction(c, u, ns), before)
    c.restore_state(state)
    np.testing.assert_allclose(_friction(c, u, ns), before, atol=1e-12)


def test_friction_history_survives_a_restart_file():
    """Solver restart records pickle the constraint states; the new run builds new constraint objects."""
    old, x, ns = _contact()
    old.commit_friction_state(_press(x, ns).ravel())
    old.commit_friction_state(_press(x, ns, (0.5e-3, 0.2e-3)).ravel())
    new = _contact()[0]
    new.restore_state(pickle.loads(pickle.dumps(old.capture_state())))
    u = _press(x, ns, (0.6e-3, 0.0))
    expected = _friction(old, u, ns)
    assert abs(expected[0]) > 0.1 * MU * P
    np.testing.assert_allclose(_friction(new, u, ns), expected, rtol=1e-12)


STATES = {"stick": 0.2, "slip": 20.0, "landing": None}


@pytest.mark.parametrize("mortar_type", ["DUAL", "STANDARD"])
@pytest.mark.parametrize("hanging", [False, True])
@pytest.mark.parametrize("state", STATES)
def test_tangent_is_the_derivative_of_force_with_friction(state, hanging, mortar_type):
    """Warped facets, stored slip, rotated bodies, partly covered facets."""
    master = _grid(3, 3, 0.0, x0=0.4 if hanging else -0.5, lx=2.0, ly=2.0, distort=0.1)
    master[0][:, 1] -= 0.5
    c, x, ns = _contact(_grid(2, 2, 0.0, up=False, distort=0.06), master, mortar_type=mortar_type)
    noise = np.random.default_rng(1).uniform(-1e-3, 1e-3, x.shape)
    if state == "landing":
        c.commit_friction_state(_press(x, ns, pen=-PEN).ravel())
        shift, noise = 0.5 * GAMMA, 0.1 * noise
    else:
        c.commit_friction_state(_press(x, ns, pen=0.8 * PEN).ravel())
        c.commit_friction_state(_press(x, ns, (0.2 * GAMMA, 0.3 * GAMMA), pen=0.9 * PEN).ravel())
        shift, noise = STATES[state] * GAMMA, noise * (0.1 if state == "stick" else 1.0)
    Q = _rotation((1, 0.3, 0.2), np.radians(25))
    u = ((x + _press(x, ns, (shift, 0.4 * shift)) + noise) @ Q.T - x).ravel()
    f, (rows, cols, data), _ = c.assemble(u)
    slipping = c.get_friction_state(u)
    assert bool(slipping) == (state == "slip")
    tangent = coo_matrix((data, (rows, cols)), shape=(u.size, u.size)).toarray()
    h = 1e-7
    numerical = np.empty_like(tangent)
    for i in range(u.size):
        du = np.zeros(u.size)
        du[i] = h
        numerical[:, i] = (np.asarray(c.assemble(u + du)[0]) - np.asarray(c.assemble(u - du)[0])) / (2 * h)
    assert np.linalg.norm(tangent - numerical) < 1e-6 * np.linalg.norm(numerical)
