"""P1-2 review items R1 (node labels), R2 (pressure from nodal forces) and R3 (unused elastic slip input)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from dispsolver.constraint.surface_contact2d import SurfaceContactConstraint2D
from dispsolver.constraint3d.pressure_overclosure import HardLaw
from dispsolver.constraint3d.surface_contact3d import SurfaceContactConstraint3D
from dispsolver.contact.general_contact3d import GeneralContact3D
from dispsolver.mesh2d import Mesh2D
from dispsolver.mesh3d import Mesh3D
from dispsolver.model.interaction import ContactPair, ContactProperty, GeneralContact
from dispsolver.output.recovery2d import recover_2d_fields
from dispsolver.output.recovery3d import recover_3d_fields
from dispsolver.solver2d.dynamic2d import DynamicSolver2D
from dispsolver.solver3d.dynamic3d import DynamicSolver3D

K, DEPTH = 1000.0, 0.01
SQUARE = {10: (0.0, 0.0), 20: (1.0, 0.0), 30: (1.0, 1.0), 40: (0.0, 1.0)}
CUBE = {**{n: (*x, 0.0) for n, x in SQUARE.items()}, **{n + 40: (*x, 1.0) for n, x in SQUARE.items()}}


# ------------------------------------------------------------------ R1: labels name the rows of the data
def _solver(kind):
    """One element whose nodes are added from the highest number down; every node moves by its number / 1000."""
    points = CUBE if kind == "3d" else SQUARE
    mesh = {"3d": Mesh3D, "2d": Mesh2D}[kind]()
    for n in sorted(points, reverse=True):
        mesh.add_node(n, *points[n])
    if kind == "3d":
        mesh.add_element(1, list(points), "C3D8")
        solver = DynamicSolver3D(mesh, {"E": 100.0, "nu": 0.3})
    else:
        mesh.add_element(1, list(points), elem_type="CPE4")
        solver = DynamicSolver2D(mesh, materials={"E": 100.0, "nu": 0.3})
    row = mesh.node_id_to_index()
    dim = len(points[10])
    for n in points:
        solver.u[dim * row[n]:dim * row[n] + dim] = n / 1000.0
    return solver, points, row


@pytest.mark.parametrize("kind", ["2d", "3d"])
def test_nodal_fields_are_labelled_with_their_own_node(kind):
    solver, points, row = _solver(kind)
    dim = len(points[10])
    solver.f_int = np.array(solver.u) * 7.0
    solver.fixed_dofs = list(range(solver.num_dofs))
    if dim == 3:
        contact = SurfaceContactConstraint3D([10, 20], np.array([0.0, 0.0, 0.03]), np.array([0.0, 0.0, 1.0]), row,
                                             solver.mesh.nodes_array(), K, strain_free_adjust=False)
        # node 10 is at z = 0.010 and node 20 at z = 0.020: penetrations 0.020 and 0.010
    else:
        contact = SurfaceContactConstraint2D([10, 20], np.array([0.0, 0.03]), np.array([0.0, 1.0]), row,
                                             solver.mesh.nodes_array(), K)
    solver.constraints = [contact]
    recover = recover_3d_fields if dim == 3 else recover_2d_fields
    fields = recover(solver, ["U", "COORD", "RF", "CPRESS", "COPEN"])
    for name, expected in {
        "U": {n: np.full(dim, n / 1000.0) for n in points},
        "RF": {n: np.full(dim, 7.0 * n / 1000.0) for n in points},
        "COORD": {n: np.array(x) + n / 1000.0 for n, x in points.items()},
        "CPRESS": {n: {10: 0.020 * K, 20: 0.010 * K}.get(n, 0.0) for n in points},
        "COPEN": {n: {10: -0.020, 20: -0.010}.get(n, np.nan) for n in points},
    }.items():
        assert set(fields[name].labels) == set(points)
        for label, value in zip(fields[name].labels, fields[name].data):
            np.testing.assert_allclose(value, expected[int(label)], rtol=1e-9, err_msg=f"{name} of node {label}")


# ------------------------------------------------------------------ R2: pressure and status from nodal forces
def _cube_on_plate(mu, slope=0.0):
    """Unit cube, all six faces in the contact domain, pressed by DEPTH into a large block's top face."""
    X = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
         (-1, -1, 0), (2, -1, 0), (2, 2, 0), (-1, 2, 0)]
    faces = [(1, 4, 3, 2), (5, 6, 7, 8), (1, 2, 6, 5), (2, 3, 7, 6), (3, 4, 8, 7), (4, 1, 5, 8), (9, 10, 11, 12)]
    c, s = np.cos(slope), np.sin(slope)
    R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    contact = GeneralContact3D(faces, np.array(X, dtype=float) @ R.T, {i + 1: i for i in range(12)}, gamma=K,
                               law=HardLaw(K), friction_coefficient=mu, tangential_stiffness_ratio=1.0)

    def u(dx, dy=0.0, depth=DEPTH):
        out = np.zeros((12, 3))
        out[:8] = R @ [dx, dy, -depth]
        return out.ravel()

    contact.commit_friction_state(u(0.0))
    return contact, u


@pytest.mark.parametrize("slope", [0.0, 0.4])
@pytest.mark.parametrize("mu", [0.3, 0.8, 1.5])
def test_general_contact_stress_and_status_in_full_slip(mu, slope):
    contact, u = _cube_on_plate(mu, slope)
    out = contact.nodal_output(u(0.06, 0.08))  # elastic slip limit mu * DEPTH <= 0.015
    bottom, rest = np.isin(out.node_ids, [1, 2, 3, 4]), np.isin(out.node_ids, [5, 6, 7, 8])
    np.testing.assert_allclose(out.pressure[bottom], K * DEPTH, rtol=1e-9)
    np.testing.assert_allclose(out.shear[bottom], mu * K * DEPTH * np.tile([0.6, 0.8], (4, 1)), rtol=1e-9)
    assert out.sliding[bottom].all()
    assert not out.pressure[rest].any() and not out.sliding[rest].any()


@pytest.mark.parametrize("mu", [0.3, 0.8, 1.5])
def test_general_contact_stress_and_status_while_sticking(mu):
    contact, u = _cube_on_plate(mu)
    slip = 0.5 * mu * DEPTH
    out = contact.nodal_output(u(slip))
    bottom = np.isin(out.node_ids, [1, 2, 3, 4])
    np.testing.assert_allclose(out.pressure[bottom], K * DEPTH, rtol=1e-9)
    np.testing.assert_allclose(out.shear[bottom], np.tile([K * slip, 0.0], (4, 1)), rtol=1e-9, atol=1e-9)
    assert not out.sliding.any()


def test_general_contact_open():
    contact, u = _cube_on_plate(0.8)
    out = contact.nodal_output(u(0.1, depth=-0.02))
    assert not out.pressure.any() and not out.shear.any() and not out.sliding.any()


# ------------------------------------------------------------------ R3: elastic slip input that is not used
def _blocks2d():
    mesh = Mesh2D()
    for n, (x, y) in enumerate([(-1, -1), (2, -1), (2, 0), (-1, 0), (0, 0), (1, 0), (1, 1), (0, 1)], start=1):
        mesh.add_node(n, float(x), float(y))
    mesh.add_element(1, [1, 2, 3, 4], elem_type="CPE4", pid=1)
    mesh.add_element(2, [5, 6, 7, 8], elem_type="CPE4", pid=1)
    return mesh, [(4, 3)], [(5, 6)]


def _blocks3d():
    mesh = Mesh3D()
    for k, z in enumerate((-1.0, 0.0, 0.0, 1.0)):
        for i, xy in enumerate([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
            mesh.add_node(4 * k + i + 1, *xy, z)
    mesh.add_element(1, list(range(1, 9)), "C3D8", pid=1)
    mesh.add_element(2, list(range(9, 17)), "C3D8", pid=1)
    return mesh


def _build(kind, options):
    prop = ContactProperty("P")
    prop.TangentialBehavior(formulation="PENALTY", table=((0.2,),), **options)
    materials = {1: {"E": 100.0, "nu": 0.3}}
    if kind == "general":
        mesh = _blocks3d()
        contact = GeneralContact(name="C", interaction_property=prop)
    else:
        mesh, main, slave = _blocks2d()
        contact = ContactPair(name="C", main=main, secondary=slave, interaction_property=prop)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        contact.build_runtime_constraint(mesh, mesh.node_id_to_index(), mesh.nodes_array(), materials=materials)
    return [str(w.message) for w in caught if "ELASTIC SLIP" in str(w.message)]


@pytest.mark.parametrize("kind", ["pair2d", "general"])
@pytest.mark.parametrize("options", [{"fraction": 0.02}, {"absoluteDistance": 1e-4}])
def test_unused_elastic_slip_is_reported(kind, options):
    message, = _build(kind, options)
    assert "'C'" in message


@pytest.mark.parametrize("kind", ["pair2d", "general"])
def test_default_elastic_slip_is_not_reported(kind):
    assert _build(kind, {}) == []
