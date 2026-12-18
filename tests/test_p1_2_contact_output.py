"""P1-2 T4 (seam S4): CPRESS, COPEN, CSTATUS, CSHEAR and CSLIP of the contact classes."""
from __future__ import annotations

import numpy as np
import pytest

from dispsolver.constraint.dual_mortar_contact import DualMortarContactConstraint2D
from dispsolver.constraint.surface_contact2d import SurfaceContactConstraint2D
from dispsolver.constraint.surface_contact2d_deformable import DeformableSurfaceContactConstraint2D
from dispsolver.constraint3d.dual_mortar_clipping3d import DualMortarClippedContactConstraint3D
from dispsolver.constraint3d.finite_sliding_mortar3d import FiniteSlidingDualMortar3D
from dispsolver.constraint3d.nitsche_contact3d import NitscheContactConstraint3D
from dispsolver.constraint3d.pressure_overclosure import ExponentialSoftLaw
from dispsolver.constraint3d.surface_contact3d import SurfaceContactConstraint3D
from dispsolver.constraint3d.surface_contact3d_deformable import DeformableSurfaceContactConstraint3D
from dispsolver.contact.general_contact3d import GeneralContact3D
from dispsolver.contact.nodal_output import SlaveArea
from dispsolver.output.contact_fields import recover_contact_fields
from tests.test_p1_2_friction_model import MU, _deck, _reaction, _run

K, DEPTH = 100.0, 0.01


def _plates(gap=0.0):
    """Slave 2 x 2 facets of unequal size over [0, 1]^2 above one large main facet, both seen from z."""
    nodes, faces = {}, []
    ids = np.arange(1, 10).reshape(3, 3)
    for j, y in enumerate((0.0, 0.3, 1.0)):
        for i, x in enumerate((0.0, 0.6, 1.0)):
            nodes[int(ids[j, i])] = (x, y, gap)
    for j in range(2):
        for i in range(2):  # outward normal -z
            faces.append(tuple(int(n) for n in (ids[j, i], ids[j + 1, i], ids[j + 1, i + 1], ids[j, i + 1])))
    nodes.update({10: (-1.0, -1.0, 0.0), 11: (2.0, -1.0, 0.0), 12: (2.0, 2.0, 0.0), 13: (-1.0, 2.0, 0.0)})
    return nodes, faces, [(10, 11, 12, 13)]


AREA = np.outer([0.15, 0.5, 0.35], [0.3, 0.5, 0.2]).ravel()  # tributary areas of nodes 1..9


def _build3d(kind, **kw):
    nodes, slave, main = _plates()
    index = {n: i for i, n in enumerate(nodes)}
    X = np.array(list(nodes.values()))
    inside = {main[0]: np.array([0.5, 0.5, -1.0])}
    if kind == "finite_mortar":
        c = FiniteSlidingDualMortar3D(slave, main, index, X, K, master_interior=inside, **kw)
    elif kind == "small_mortar":
        c = DualMortarClippedContactConstraint3D(slave, main, index, X, K, master_interior=inside)
    elif kind == "nitsche":
        c = NitscheContactConstraint3D(slave, main, index, X, gamma=K, master_interior=inside, consistency=False)
    elif kind == "general":
        c = GeneralContact3D(slave + main, X, index, gamma=K, **kw)
    elif kind == "node_to_surface":
        c = DeformableSurfaceContactConstraint3D(list(range(1, 10)), main, index, X, K, master_interior=inside, **kw)
    else:
        c = SurfaceContactConstraint3D(list(range(1, 10)), np.zeros(3), np.array([0.0, 0.0, 1.0]), index, X, K, **kw)
    if kind in ("node_to_surface", "rigid_plane"):
        c.slave_area = SlaveArea(slave, index, X, current=False)
    u = np.zeros((13, 3))
    u[:9, 2] = -DEPTH
    return c, u


@pytest.mark.parametrize("kind", ["finite_mortar", "small_mortar", "nitsche", "general"])
def test_surface_classes_report_the_uniform_pressure(kind):
    c, u = _build3d(kind)
    out = c.nodal_output(u.ravel())
    slave = np.isin(out.node_ids, np.arange(1, 10))
    np.testing.assert_allclose(out.pressure[slave], K * DEPTH, rtol=1e-9)
    if kind.endswith("mortar"):
        np.testing.assert_allclose(out.opening, -DEPTH, rtol=1e-9)
    else:
        assert np.isnan(out.opening).all()  # not available, hence not zero


@pytest.mark.parametrize("kind", ["node_to_surface", "rigid_plane"])
@pytest.mark.parametrize("option", ["hard", "augmented", "soft"])
def test_nodal_force_classes_report_force_per_slave_area(kind, option):
    law = ExponentialSoftLaw(c0=0.02, p0=3.0)
    c, u = _build3d(kind, **{"hard": {}, "augmented": {"augmented_lagrange": True}, "soft": {"law": law}}[option])
    if option == "soft":
        # Pressure-soft law scales nodal force by tributary area (ctc_normalinteraction.txt 64-71),
        # so CPRESS recovers uniform p(h) with slave_area and falls back to unit area without it.
        expected_p = law.evaluate(DEPTH)[0]
        out = c.nodal_output(u.ravel())
        np.testing.assert_allclose(out.pressure, expected_p, rtol=1e-9)
        np.testing.assert_allclose(out.opening, -DEPTH, rtol=1e-9)
        c.slave_area = None
        np.testing.assert_allclose(c.nodal_output(u.ravel()).pressure, expected_p, rtol=1e-9)
        return
    force = np.full(9, K * DEPTH)
    if option == "augmented":
        c._lam = {n: 0.2 * n for n in range(1, 10)}
        force = K * DEPTH + 0.2 * np.arange(1, 10)
    out = c.nodal_output(u.ravel())
    np.testing.assert_allclose(out.pressure, force / AREA, rtol=1e-9)
    np.testing.assert_allclose(out.opening, -DEPTH, rtol=1e-9)
    c.slave_area = None  # a surface given as nodes only: unit area (Abaqus default)
    np.testing.assert_allclose(c.nodal_output(u.ravel()).pressure, force, rtol=1e-9)


def test_slave_area_follows_the_deformation_only_when_asked():
    nodes, slave, _ = _plates()
    index = {n: i for i, n in enumerate(nodes)}
    X = np.array(list(nodes.values()))
    stretch = (X * [1.0, 0.0, 0.0]).ravel()
    np.testing.assert_allclose(SlaveArea(slave, index, X, False)(stretch)[:9], AREA, rtol=1e-12)
    np.testing.assert_allclose(SlaveArea(slave, index, X, True)(stretch)[:9], 2.0 * AREA, rtol=1e-12)


@pytest.mark.parametrize("kind", ["finite_mortar", "node_to_surface", "rigid_plane"])
def test_shear_stress_and_status_in_full_slip(kind):
    c, u = _build3d(kind, friction_coefficient=MU)
    c.commit_friction_state(u.ravel())
    moved = u.copy()
    moved[:9, :2] += [0.12, 0.16]
    for _ in range(2):  # before and after the increment is committed
        out = c.nodal_output(moved.ravel())
        np.testing.assert_allclose(out.shear, MU * out.pressure[:, None] * [0.6, 0.8], rtol=1e-6)
        assert out.sliding.all()
        c.commit_friction_state(moved.ravel())


def test_mortar_slip_sums_the_increments_in_contact():
    c, u = _build3d("finite_mortar", friction_coefficient=MU)
    c.commit_friction_state(u.ravel())
    for dx, dz in ((0.1, 0.0), (0.05, 0.0), (0.0, 5 * DEPTH), (0.1, 0.0), (0.0, -5 * DEPTH), (-0.02, 0.0)):
        u[:9] += [dx, 0.0, dz]  # slides, lifts off, moves while open, lands, slides back
        c.commit_friction_state(u.ravel())
    out = c.nodal_output(u.ravel())
    np.testing.assert_allclose(out.slip, np.tile([0.13, 0.0], (9, 1)), atol=1e-9)


def test_mortar_output_tangents_rotate_with_the_surface():
    c, u = _build3d("finite_mortar", friction_coefficient=MU)
    c.commit_friction_state(u.ravel())
    X = np.asarray(c.coords)
    R = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # 90 degrees about y
    u = (X + u) @ R.T - X
    c.commit_friction_state(u.ravel())
    u[:9] += R @ [0.03, 0.04, 0.0]
    out = c.nodal_output(u.ravel())
    np.testing.assert_allclose(out.shear, MU * K * DEPTH * np.tile([0.6, 0.8], (9, 1)), rtol=1e-6)


def _build2d(kind, **kw):
    X = np.array([[0.0, 0.0], [0.6, 0.0], [1.0, 0.0], [-1.0, 0.0], [2.0, 0.0]])
    index = {i + 1: i for i in range(5)}
    slave, main = [(1, 2), (2, 3)], [(5, 4)]
    if kind == "rigid_line":
        c = SurfaceContactConstraint2D([1, 2, 3], np.zeros(2), np.array([0.0, 1.0]), index, X, K)
    elif kind == "node_to_segment":
        c = DeformableSurfaceContactConstraint2D([1, 2, 3], main, index, X, K,
                                                 master_interior={main[0]: np.array([0.5, -1.0])}, **kw)
    else:
        c = DualMortarContactConstraint2D(slave, [(4, 5)], index, X, K, formulation=kind)
    c.slave_area = SlaveArea(slave, index, X, current=False)
    u = np.zeros((5, 2))
    u[:3, 1] = -DEPTH
    return c, u


@pytest.mark.parametrize("kind", ["rigid_line", "node_to_segment", "dual_mortar", "nitsche"])
def test_2d_pressure(kind):
    c, u = _build2d(kind)
    expected = K * DEPTH * np.ones(3) / (np.array([0.3, 0.5, 0.2]) if "_" in kind and kind != "dual_mortar" else 1.0)
    out = c.nodal_output(u.ravel())
    np.testing.assert_allclose(out.pressure, expected, rtol=1e-9)
    if kind != "nitsche":
        np.testing.assert_allclose(out.opening, -DEPTH, rtol=1e-9)


def test_2d_shear_and_accumulated_slip():
    c, u = _build2d("node_to_segment", friction_coefficient=MU, tangential_stiffness_ratio=1.0)
    c.commit_friction_state(u.ravel())
    for dx in (-0.1, -0.2, 0.05):
        u[:3, 0] += dx
        c.commit_friction_state(u.ravel())
    out = c.nodal_output(u.ravel())
    np.testing.assert_allclose(out.slip, 0.25, rtol=1e-9)  # the local tangent of the normal +y is -x
    np.testing.assert_allclose(out.shear[:, 0], -MU * out.pressure, rtol=1e-9)
    assert out.sliding.all()


@pytest.mark.parametrize("discretization", ["SURFACE TO SURFACE", "NODE TO SURFACE"])
def test_fields_of_a_dragged_block_balance_the_reactions(tmp_path, discretization):
    """Deck to field output: the stresses integrate to the reactions of the base."""
    path = _deck(tmp_path, behavior=("*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD",))
    text = open(path).read().replace("TYPE=SURFACE TO SURFACE", f"TYPE={discretization}")
    open(path, "w").write(text)
    executor = _run(path)
    solver = executor.solver
    fx, _, fz = _reaction(executor)
    fields = recover_contact_fields(solver, ["CPRESS", "COPEN", "CSTATUS", "CSHEAR", "CSLIP"], 3)
    pressure = fields["CPRESS"].data
    contact, = [c for c in solver.constraints if hasattr(c, "nodal_output")]
    nodal = contact.nodal_output(solver.dof_map.gather_translational(solver.u))
    rows = [solver.mesh.node_id_to_index()[n] for n in nodal.node_ids]
    if discretization == "SURFACE TO SURFACE":
        area = contact._nodal_area()
        slip = fields["CSLIP"].data[rows]
        assert np.all((slip[:, 0] > 0.6) & (slip[:, 0] < 0.71)) and np.all(abs(slip[:, 1]) < 0.02)
    else:
        area = contact.slave_area(solver.dof_map.gather_translational(solver.u))[rows]
        assert area.sum() == pytest.approx(1.0, abs=0.05)
        assert np.isnan(fields["CSLIP"].data).all()
    assert pressure[rows] @ area == pytest.approx(abs(fz), rel=1e-3)
    closed = pressure[rows] > 0.0
    assert closed.sum() >= 4
    np.testing.assert_allclose(np.linalg.norm(fields["CSHEAR"].data[rows], axis=1), MU * pressure[rows], rtol=1e-3)
    assert fields["CSHEAR"].data[rows, 0] @ area == pytest.approx(abs(fx), rel=1e-2)
    assert set(fields["CSTATUS"].data[rows][closed]) == {2.0}
    off = np.setdiff1d(np.arange(len(pressure)), rows)
    assert not pressure[off].any() and np.isnan(fields["COPEN"].data[off]).all()
