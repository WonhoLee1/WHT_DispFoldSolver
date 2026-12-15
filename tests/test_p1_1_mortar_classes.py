"""P1-1 T3 (seam S2): both 3D mortar contact classes on the shared geometry kernel.

A rigid penetration `PEN` of two flat surfaces has the closed-form answer
pressure = k * PEN everywhere, so the force is k * PEN * (overlap area) whatever
the facet shapes -- the geometric content of the Puso-Laursen patch test.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import coo_matrix

from dispsolver.constraint3d.dual_mortar_clipping3d import DualMortarClippedContactConstraint3D
from dispsolver.constraint3d.finite_sliding_mortar3d import FiniteSlidingDualMortar3D
from tests.test_p1_1_mortar_kernel import _grid, _pair, _rotation

K, PEN = 1.0e3, 0.01
CLASSES = [DualMortarClippedContactConstraint3D, FiniteSlidingDualMortar3D]


def _turned_master(n, degrees):
    """n x n facets over a 2 x 2 square centered on the unit slave, turned in its plane."""
    x, f = _grid(n, n, 0.0, lx=2.0, ly=2.0)
    x[:, :2] -= 0.5
    c = np.array([0.5, 0.5, 0.0])
    return (x - c) @ _rotation((0, 0, 1), np.radians(degrees)).T + c, f


GEOMETRIES = {
    "aligned": lambda: (_grid(3, 3, 0.1, up=False), _grid(4, 5, 0.0)),
    "distorted": lambda: (_grid(3, 3, 0.1, up=False, distort=0.06), _grid(4, 5, 0.0, distort=0.05)),
    "one large turned master facet": lambda: (_grid(3, 3, 0.1, up=False), _turned_master(1, 30)),
    "turned master grid": lambda: (_grid(3, 3, 0.1, up=False, distort=0.06), _turned_master(4, 30)),
}


def _build(cls, slave, master, **kw):
    x, fs, fm = _pair(slave, master)
    c = cls(slave_faces=fs, master_faces=fm, nid_to_idx={i: i for i in range(len(x))}, coords=x,
            penalty_stiffness=K, **kw)
    return c, x, len(slave[0])


@pytest.mark.parametrize("mortar_type", ["DUAL", "STANDARD"])
@pytest.mark.parametrize("geometry", GEOMETRIES)
@pytest.mark.parametrize("cls", CLASSES)
def test_uniform_penetration_gives_uniform_pressure(cls, geometry, mortar_type):
    c, x, ns = _build(cls, *GEOMETRIES[geometry](), mortar_type=mortar_type)
    u = np.zeros(x.size)
    u[2:3 * ns:3] = -(0.1 + PEN)
    f, _, stats = c.assemble(u)
    f = np.asarray(f).reshape(-1, 3)
    assert stats["max_penetration"] == pytest.approx(PEN, rel=1e-9)
    assert abs(f[:ns, 2].sum()) == pytest.approx(K * PEN, rel=1e-9)
    np.testing.assert_allclose(f[:ns].sum(axis=0), -f[ns:].sum(axis=0), atol=1e-12)
    # same lever arm on both sides: no net moment
    np.testing.assert_allclose(np.cross(x + u.reshape(-1, 3), f).sum(axis=0), 0.0, atol=1e-9)


@pytest.mark.parametrize("mortar_type", ["DUAL", "STANDARD"])
@pytest.mark.parametrize("n, distort", [(1, 0.0), (3, 0.06)])
@pytest.mark.parametrize("covered", [0.999, 0.7, 0.5, 0.1, 1e-3])
@pytest.mark.parametrize("cls", CLASSES)
def test_facets_hanging_over_the_master_edge_carry_pressure_times_covered_area(cls, covered, n, distort, mortar_type):
    """The master ends at x = `covered` of the unit slave: the uniform pressure K * PEN acts on
    that part only, with its resultant at the centroid of the part."""
    master, fm = _grid(1, 1, 0.0, lx=2.0, ly=2.0)
    c, x, ns = _build(cls, _grid(n, n, 0.1, up=False, distort=distort),
                      (master + [covered - 2.0, -0.5, 0.0], fm), mortar_type=mortar_type)
    u = np.zeros(x.size)
    u[2:3 * ns:3] = -(0.1 + PEN)
    f, _, stats = c.assemble(u)
    f = np.asarray(f).reshape(-1, 3)
    force = K * PEN * covered
    assert stats["max_penetration"] == pytest.approx(PEN, rel=1e-8)
    for side, sign in ((slice(None, ns), -1.0), (slice(ns, None), 1.0)):
        assert sign * f[side, 2].sum() == pytest.approx(force, rel=1e-8)
        assert sign * (x[side, 0] @ f[side, 2]) == pytest.approx(force * covered / 2, rel=1e-7)
        assert sign * (x[side, 1] @ f[side, 2]) == pytest.approx(force / 2, rel=1e-7)


@pytest.mark.parametrize("cls", CLASSES)
def test_initial_overclosure_is_penetration_when_the_master_body_is_known(cls):
    """Surfaces already overlapping in the reference configuration: the side the master
    body lies on, not the initial gap sign, decides what is penetration."""
    slave, master = _grid(2, 2, -PEN, up=False), _grid(3, 3, 0.0)
    below = {tuple(n + len(slave[0]) for n in f): np.array([0.5, 0.5, -1.0]) for f in master[1]}
    c, x, ns = _build(cls, slave, master, master_interior=below)
    f, _, stats = c.assemble(np.zeros(x.size))
    assert stats["max_penetration"] == pytest.approx(PEN, rel=1e-9)
    assert abs(np.asarray(f).reshape(-1, 3)[:ns, 2].sum()) == pytest.approx(K * PEN, rel=1e-9)


def _master_around(n, distort=0.0):
    """n x n facets over a 2 x 2 square centered on the unit slave."""
    x, f = _grid(n, n, 0.0, lx=2.0, ly=2.0, distort=distort)
    x[:, :2] -= 0.5
    return x, f


@pytest.mark.parametrize("degrees", [40, 120])
@pytest.mark.parametrize("body_known", [True, False])
@pytest.mark.parametrize("cls", CLASSES)
def test_rigid_rotation_of_both_bodies_does_not_change_the_contact(cls, body_known, degrees):
    slave, master = _grid(2, 2, 0.1, up=False), _master_around(3)
    below = {tuple(n + len(slave[0]) for n in f): np.array([0.5, 0.5, -1.0]) for f in master[1]}
    c, x, ns = _build(cls, slave, master, **({"master_interior": below} if body_known else {}))
    if hasattr(c, "bind_solver"):
        c.bind_solver(SimpleNamespace(nlgeom=True))  # small sliding follows the rotation under NLGEOM only
    moved = x.copy()
    moved[:ns, 2] -= 0.1 + PEN
    u = (moved @ _rotation((1, 0.3, 0.2), np.radians(degrees)).T - x).ravel()
    _, _, stats = c.assemble(u)
    assert stats["max_penetration"] == pytest.approx(PEN, rel=1e-9)
    assert stats["total_normal_force"] == pytest.approx(K * PEN, rel=1e-9)


TANGENT_GEOMETRIES = {
    "covered": lambda: (_grid(2, 2, 0.1, up=False), _master_around(3)),
    "covered, distorted": lambda: (_grid(2, 2, 0.1, up=False, distort=0.06), _master_around(3, 0.1)),
    "slave overhangs the master": lambda: (_grid(2, 2, 0.1, up=False), _grid(3, 3, 0.0, x0=0.4)),
}


@pytest.mark.parametrize("mortar_type", ["DUAL", "STANDARD"])
@pytest.mark.parametrize("degrees", [0, 40])
@pytest.mark.parametrize("geometry", TANGENT_GEOMETRIES)
@pytest.mark.parametrize("cls", CLASSES)
def test_tangent_is_the_derivative_of_the_contact_force(cls, geometry, degrees, mortar_type):
    """Warped facets, arbitrary overlap polygons, rotated configuration (PRD R7)."""
    c, x, ns = _build(cls, *TANGENT_GEOMETRIES[geometry](), mortar_type=mortar_type)
    if hasattr(c, "bind_solver"):
        c.bind_solver(SimpleNamespace(nlgeom=True))
    moved = x.copy()
    moved[:ns, 2] -= 0.115
    moved += np.random.default_rng(1).uniform(-0.003, 0.003, x.shape)
    u = (moved @ _rotation((1, 0.3, 0.2), np.radians(degrees)).T - x).ravel()

    f, (rows, cols, data), stats = c.assemble(u)
    assert stats["max_penetration"] > 0.01
    tangent = coo_matrix((data, (rows, cols)), shape=(u.size, u.size)).toarray()
    h = 1e-6
    numerical = np.empty_like(tangent)
    for i in range(u.size):
        du = np.zeros(u.size)
        du[i] = h
        numerical[:, i] = (np.asarray(c.assemble(u + du)[0]) - np.asarray(c.assemble(u - du)[0])) / (2 * h)
    assert np.linalg.norm(tangent - numerical) < 1e-6 * np.linalg.norm(numerical)


@pytest.mark.parametrize("cls", CLASSES)
def test_contact_status_is_reported_to_the_solver_and_can_be_frozen(cls):
    """The solver skips its line search while the status changes and freezes a chattering one."""
    c, x, ns = _build(cls, _grid(2, 2, 0.1, up=False), _master_around(3))
    closed, opened = np.zeros(x.size), np.zeros(x.size)
    closed[2:3 * ns:3], opened[2:3 * ns:3] = -0.11, -0.09
    assert c.get_active_set(opened) == frozenset()
    assert len(c.get_active_set(closed)) == ns
    assert not np.any(c.assemble(opened)[0])
    c.frozen_active_nodes = set(c.get_active_set(closed))
    assert len(c.get_active_set(opened)) == ns
    f, (rows, cols, data), _ = c.assemble(opened)
    tangent = coo_matrix((data, (rows, cols)), shape=(x.size, x.size))
    du = closed - opened
    np.testing.assert_allclose(tangent @ du, np.asarray(c.assemble(closed)[0]) - f, atol=1e-9 * np.abs(f).max())


@pytest.mark.parametrize("cls, degenerate", [(DualMortarClippedContactConstraint3D, False),
                                             (FiniteSlidingDualMortar3D, False), (FiniteSlidingDualMortar3D, True)])
def test_facets_without_a_four_node_basis_are_refused(cls, degenerate):
    """Triangles (tet and wedge faces), also written as a quad with a repeated node."""
    x = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]] * 2)
    s, m = ((0, 1, 2, 2), (3, 5, 4, 4)) if degenerate else ((0, 1, 2), (3, 5, 4))
    with pytest.raises(NotImplementedError, match="four-node"):
        cls(slave_faces=[s], master_faces=[m], nid_to_idx={i: i for i in range(6)}, coords=x, penalty_stiffness=1.0)
